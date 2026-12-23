use std::{collections::VecDeque, io};

use faer::{Col, Mat, Side, linalg::solvers::Solve};
use serde::Serialize;

use super::{
    Settings, System,
    gpu::{Engine, OrbitalBasis},
    properties::Properties,
};

const ENERGY_TOLERANCE: f64 = 1e-9;
const RESIDUAL_TOLERANCE: f64 = 1e-6;

#[derive(Debug, Serialize)]
pub struct Energy {
    pub total: f64,
    pub nuclear: f64,
    pub one_electron: f64,
    pub coulomb: f64,
    pub exact_exchange: f64,
    pub xc: f64,
    pub vv10: f64,
    pub dispersion: f64,
    pub gcp: f64,
    pub pcm: f64,
    #[serde(skip)]
    pub properties: Properties,
    pub iterations: u32,
    pub basis_functions: usize,
    pub grid_points: u64,
    pub jk_seconds: f64,
    pub xc_seconds: f64,
    pub residual: f64,
}

pub struct Iteration {
    pub step: u32,
    pub energy: f64,
    pub delta: Option<f64>,
    pub residual: f64,
}

fn eigen(matrix: &Mat<f64>) -> io::Result<(Vec<f64>, Mat<f64>)> {
    if !matrix.is_all_finite() {
        return Err(io::Error::other("Nonfinite SCF matrix."));
    }

    let eig = matrix
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| io::Error::other("Eigendecomposition failed."))?;
    let values = (0..matrix.nrows()).map(|i| eig.S()[i]).collect();

    Ok((values, eig.U().to_owned()))
}

fn orthogonalizer(s: &Mat<f64>, occupied: usize) -> io::Result<(Mat<f64>, Mat<f64>)> {
    let (values, vectors) = eigen(s)?;
    let first = values.partition_point(|&v| v < 1e-8);
    let rank = values.len() - first;
    if rank < occupied || values[0] < -1e-8 {
        return Err(io::Error::other(
            "Invalid or rank-deficient overlap matrix.",
        ));
    }

    let x = Mat::from_fn(s.nrows(), rank, |i, j| {
        vectors[(i, j + first)] / values[j + first].sqrt()
    });

    Ok((x, vectors.get(.., first..).to_owned()))
}

#[derive(Default)]
struct Diis {
    history: VecDeque<(Mat<f64>, Mat<f64>)>,
}

impl Diis {
    fn extrapolate(&mut self, fock: Mat<f64>, error: Mat<f64>) -> Mat<f64> {
        if self.history.len() == 8 {
            self.history.pop_front();
        }

        self.history.push_back((fock, error));

        // Remove redundant iterates if the constrained least-squares system is singular.
        while self.history.len() > 1 {
            let n = self.history.len();
            let mut gram = Mat::<f64>::zeros(n + 1, n + 1);
            for i in 0..n {
                gram[(n, i)] = 1.;
                gram[(i, n)] = 1.;
                for j in 0..=i {
                    let dot = self.history[i]
                        .1
                        .col_iter()
                        .zip(self.history[j].1.col_iter())
                        .map(|(a, b)| a.transpose() * b)
                        .sum::<f64>();
                    gram[(i, j)] = dot;
                    gram[(j, i)] = dot;
                }
            }

            let mut rhs = Col::<f64>::zeros(n + 1);
            rhs[n] = 1.;
            let weights = gram.partial_piv_lu().solve(&rhs);
            if (0..n).all(|i| weights[i].abs() < 1e3) {
                let mut next = &self.history[0].0 * weights[0];
                for i in 1..n {
                    next += &self.history[i].0 * weights[i];
                }

                return next;
            }

            self.history.pop_front();
        }

        self.history[0].0.clone()
    }
}

/// All energies in Hartree. The callback can cancel between iterations.
pub fn solve(
    system: &System,
    settings: &Settings,
    mut progress: impl FnMut(Iteration) -> io::Result<()>,
) -> io::Result<Energy> {
    system.validate(settings)?;
    let basis = OrbitalBasis::new(system, settings)?;
    let nuclear = system.nuclear_repulsion(&basis.charges)?;
    let (dispersion, gcp) = system.corrections(settings.method)?;
    let mut engine = Engine::new(system, settings, &basis)?;
    let n = engine.n;
    let occ = basis.occupied;
    let (s, h) = engine.one_electron(system, &basis.charges)?;
    let matrix = |m: &[f64]| Mat::from_fn(n, n, |i, j| m[i * n + j]);
    let overlap = matrix(&s);
    drop(s);
    let (x, overlap_vectors) = orthogonalizer(&overlap, occ)?;
    let transform = |f: &Mat<f64>| x.transpose() * f * &x;
    let mut fock = transform(&matrix(&h));
    let mut diis = Diis::default();
    let mut previous = None;

    for step in 1..=settings.max_iterations {
        let (_, u) = eigen(&fock)?;
        let occupied = u.get(.., ..occ);
        let c = &x * occupied;
        let d = &c * c.transpose();

        // D is per spin. cuEST expects the occupied orbitals as rows.
        let density: Vec<_> = d.col_iter().flat_map(|col| col.iter().copied()).collect();
        let coefficients: Vec<_> = c.col_iter().flat_map(|col| col.iter().copied()).collect();
        let terms = engine.evaluate(&density, &coefficients)?;

        let trace = |a: &[f64]| density.iter().zip(a).map(|(p, q)| p * q).sum::<f64>();
        let one_electron = 2.0 * trace(&h);
        let coulomb = 2.0 * trace(&terms.j);
        let exact_exchange = -terms.k.as_deref().map_or(0.0, trace);
        let xc = terms.exc;
        let vv10 = terms.vv10;
        let pcm = terms.pcm;
        let total =
            nuclear + one_electron + coulomb + exact_exchange + xc + vv10 + dispersion + gcp + pcm;

        let ao = Mat::from_fn(n, n, |i, j| {
            let p = i * n + j;

            h[p] + 2.0 * terms.j[p] - terms.k.as_ref().map_or(0.0, |k| k[p])
                + terms.potential.as_ref().map_or(0.0, |v| v[p])
        });
        let next = transform(&ao);
        let fd = &next * occupied * occupied.transpose();
        let error = &fd - fd.transpose();
        let residual = error.norm_l2();
        if !total.is_finite() || !residual.is_finite() {
            return Err(io::Error::other(
                "Nonfinite cuEST energy or orbital gradient.",
            ));
        }

        let delta = previous.map(|e: f64| total - e);
        progress(Iteration {
            step,
            energy: total,
            delta,
            residual,
        })?;

        if delta.is_some_and(|change| change.abs() < ENERGY_TOLERANCE)
            && residual < RESIDUAL_TOLERANCE
        {
            // Canonicalize the converged physical Fock matrix after DIIS.
            drop(diis);
            let properties = Properties::new(
                system,
                &mut engine,
                basis,
                &overlap,
                &x,
                &overlap_vectors,
                eigen(&next)?,
            )?;

            return Ok(Energy {
                total,
                nuclear,
                one_electron,
                coulomb,
                exact_exchange,
                xc,
                vv10,
                dispersion,
                gcp,
                pcm,
                properties,
                iterations: step,
                basis_functions: n,
                grid_points: engine.grid_points,
                jk_seconds: engine.jk_time.as_secs_f64(),
                xc_seconds: engine.xc_time.as_secs_f64(),
                residual,
            });
        }

        previous = Some(total);
        fock = diis.extrapolate(next, error);
    }

    Err(io::Error::other(format!(
        "SCF did not converge in {} iterations.",
        settings.max_iterations
    )))
}
