//! Self-consistent field (SCF) solver for fixed nuclei.
//! Each iteration updates the orbitals and rebuilds the effective Hamiltonian from their density.

use std::{collections::VecDeque, fmt, io};

use faer::{Col, Mat, Side, linalg::solvers::Solve};
use serde::Serialize;

use super::{
    Settings, System,
    gpu::{Engine, OrbitalBasis},
    properties::Properties,
};

const ENERGY_TOLERANCE: f64 = 1e-9;
const RESIDUAL_TOLERANCE: f64 = 1e-6;

/// The SCF iteration limit was reached. The geometry optimizer can retry with a smaller step.
#[derive(Debug)]
struct Unconverged(u32);

impl fmt::Display for Unconverged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SCF did not converge in {} iterations.", self.0)
    }
}

impl std::error::Error for Unconverged {}

pub(super) fn is_unconverged(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|e| e.is::<Unconverged>())
}

/// Converged total energy and its components in Hartree, plus molecular properties and SCF statistics.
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

/// Energy, energy change and residual used to track SCF convergence at each iteration.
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

/// Combines recent Fock matrices to minimize the estimated SCF error and speed up convergence.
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
    progress: impl FnMut(Iteration) -> io::Result<()>,
) -> io::Result<Energy> {
    calculate(system, settings, None, None, progress)
}

/// Energy and Cartesian derivatives in Hartree/bohr, in input atom order.
pub fn gradient(
    system: &System,
    settings: &Settings,
    progress: impl FnMut(Iteration) -> io::Result<()>,
) -> io::Result<(Energy, Vec<f64>)> {
    gradient_from(system, settings, None, progress)
}

pub(super) fn gradient_from(
    system: &System,
    settings: &Settings,
    previous: Option<&Properties>,
    progress: impl FnMut(Iteration) -> io::Result<()>,
) -> io::Result<(Energy, Vec<f64>)> {
    let mut g = vec![0.; system.xyz.len()];
    let energy = calculate(system, settings, Some(&mut g), previous, progress)?;

    Ok((energy, g))
}

fn calculate(
    system: &System,
    settings: &Settings,
    mut gradient: Option<&mut [f64]>,
    guess: Option<&Properties>,
    mut progress: impl FnMut(Iteration) -> io::Result<()>,
) -> io::Result<Energy> {
    system.validate(settings)?;

    let basis = OrbitalBasis::new(system, settings)?;
    let nuclear = system.nuclear_repulsion(&basis.charges, gradient.as_deref_mut())?;
    let (dispersion, gcp) = system.corrections(settings.method, gradient.as_deref_mut())?;
    let tolerance = if gradient.is_some() {
        1e-7
    } else {
        RESIDUAL_TOLERANCE
    };

    let mut engine = Engine::new(system, settings, &basis)?;

    let n = engine.n;
    let occ = basis.occupied;
    let (s, h) = engine.one_electron(system, &basis.charges)?;
    let matrix = |m: &[f64]| Mat::from_fn(n, n, |i, j| m[i * n + j]);
    let overlap = matrix(&s);

    drop(s);

    let (x, overlap_vectors) = orthogonalizer(&overlap, occ)?;
    let transform = |f: &Mat<f64>| x.transpose() * f * &x;
    let mut fock = if let Some(previous) = guess {
        // Project the previous occupied span into the new orthonormal basis.
        let y = x.transpose() * (&overlap * previous.coefficients.get(.., ..occ));

        -(&y * y.transpose())
    } else {
        transform(&matrix(&h))
    };

    let mut diis = Diis::default();
    let mut previous = None;

    for step in 1..=settings.max_iterations {
        let (_, u) = eigen(&fock)?;
        let occupied = u.get(.., ..occ);
        let c = &x * occupied;

        // The density matrix, d. Per-spin.
        // A density matrix is a compact representation from which we can evaluate the
        // electron density anywhere in space.

        // todo: solver stores the density matrix per spin.
        // todo Other implementations often store a spin-summed density matrix \(P=2D\).
        // As a result, we have factors of 2 elsewhere in the code.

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

        if delta.is_some_and(|change| change.abs() < ENERGY_TOLERANCE) && residual < tolerance {
            drop(diis);
            if let Some(g) = gradient {
                // Use the occupied block of the physical Fock matrix, before DIIS extrapolation.
                let weighted = &c * (occupied.transpose() * &next * occupied) * c.transpose();
                let w: Vec<_> = weighted
                    .col_iter()
                    .flat_map(|col| col.iter().copied())
                    .collect();
                engine.gradient(system, &basis.charges, &density, &w, g)?;
            }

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

    Err(io::Error::other(Unconverged(settings.max_iterations)))
}
