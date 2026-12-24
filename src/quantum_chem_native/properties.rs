//! Computes charges and the dipole from converged orbitals and writes orbitals in Molden format.

use std::io::{self, Write};

use faer::Mat;
use hartree::{BasisSet, Element};
use serde::Serialize;

use super::{
    System,
    gpu::{Engine, OrbitalBasis},
};

/// Canonical orbitals and energies, molecular dipole, and Mulliken and Löwdin atomic charges.
#[derive(Debug, Serialize)]
pub struct Properties {
    pub orbital_energies: Vec<f64>,
    pub occupied: usize,
    pub dipole_debye: [f64; 3],
    pub mulliken: Vec<f64>,
    pub lowdin: Vec<f64>,
    pub elements: Vec<&'static str>,
    /// Columns are canonical orbitals in cuEST spherical AO order.
    #[serde(skip)]
    pub coefficients: Mat<f64>,
    #[serde(skip)]
    pub system: System,
    #[serde(skip)]
    basis: BasisSet,
}

impl Properties {
    pub(super) fn new(
        system: &System,
        engine: &mut Engine,
        basis: OrbitalBasis,
        overlap: &Mat<f64>,
        orthogonalizer: &Mat<f64>,
        overlap_vectors: &Mat<f64>,
        eigenpairs: (Vec<f64>, Mat<f64>),
    ) -> io::Result<Self> {
        let (orbital_energies, u) = eigenpairs;
        let occupied = basis.occupied;
        let coefficients = orthogonalizer * &u;
        let c = coefficients.get(.., ..occupied);
        let sc = overlap * c;
        // S^(1/2) X is the retained set of overlap eigenvectors.
        let lowdin_c = overlap_vectors * u.get(.., ..occupied);
        let mut mulliken = Vec::with_capacity(system.numbers.len());
        let mut lowdin = Vec::with_capacity(system.numbers.len());
        let mut elements = Vec::with_capacity(system.numbers.len());
        let mut row = 0;

        for (&z, &charge) in system.numbers.iter().zip(&basis.charges) {
            elements.push(Element::from_z(z).map_err(io::Error::other)?.symbol());
            let mut m = f64::from(charge);
            let mut l = m;
            let shells = basis
                .orbitals
                .shells_for(z)
                .ok_or_else(|| io::Error::other("Missing orbital basis."))?;
            for shell in shells {
                for _ in 0..=2 * shell.l {
                    for j in 0..occupied {
                        m -= 2.0 * c[(row, j)] * sc[(row, j)];
                        l -= 2.0 * lowdin_c[(row, j)].powi(2);
                    }
                    row += 1;
                }
            }

            mulliken.push(m);
            lowdin.push(l);
        }

        let density = c * c.transpose();
        let total: Vec<_> = density
            .col_iter()
            .flat_map(|col| col.iter().map(|x| 2.0 * x))
            .collect();
        let dipole_debye = engine.dipole(system, &basis.charges, &total)?;
        if !dipole_debye
            .iter()
            .chain(&lowdin)
            .chain(&mulliken)
            .all(|v| v.is_finite())
        {
            return Err(io::Error::other("Nonfinite dipole or atomic charges."));
        }

        Ok(Self {
            orbital_energies,
            occupied,
            dipole_debye,
            mulliken,
            lowdin,
            elements,
            coefficients,
            system: system.clone(),
            basis: basis.orbitals,
        })
    }

    pub fn dipole_magnitude(&self) -> f64 {
        self.dipole_debye.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    pub fn write_molden(&self, mut out: impl Write) -> io::Result<()> {
        let system = &self.system;
        writeln!(out, "[Molden Format]\n[Atoms] AU")?;
        for (i, (&z, xyz)) in system
            .numbers
            .iter()
            .zip(system.xyz.chunks_exact(3))
            .enumerate()
        {
            let symbol = self.elements[i];
            writeln!(
                out,
                "{symbol} {} {z} {:.15} {:.15} {:.15}",
                i + 1,
                xyz[0],
                xyz[1],
                xyz[2]
            )?;
        }

        writeln!(out, "[GTO]")?;
        let mut order = Vec::with_capacity(self.coefficients.nrows());
        for (i, &z) in system.numbers.iter().enumerate() {
            writeln!(out, "{} 0", i + 1)?;
            let shells = self
                .basis
                .shells_for(z)
                .ok_or_else(|| io::Error::other("Missing Molden basis."))?;
            for shell in shells {
                let l = shell.l as usize;
                let label = ["s", "p", "d", "f", "g"]
                    .get(l)
                    .ok_or_else(|| io::Error::other("Unsupported Molden shell."))?;
                writeln!(out, " {label} {} 1.0", shell.exponents.len())?;
                for (a, c) in shell.exponents.iter().zip(&shell.coefficients) {
                    writeln!(out, " {a:.16e} {c:.16e}")?;
                }

                let first = order.len();
                if l == 1 {
                    // cuEST uses z,x,y for p. Higher spherical shells already follow Molden.
                    order.extend([first + 1, first + 2, first]);
                } else {
                    order.extend(first..=first + 2 * l);
                }
            }
            writeln!(out)?;
        }

        if order.len() != self.coefficients.nrows() {
            return Err(io::Error::other("Molden basis size mismatch."));
        }

        writeln!(out, "[5D]\n[7F]\n[9G]\n[MO]")?;
        for (j, energy) in self.orbital_energies.iter().enumerate() {
            let occupation = if j < self.occupied { 2 } else { 0 };
            writeln!(
                out,
                " Sym= A\n Ene= {energy:.16e}\n Spin= Alpha\n Occup= {occupation}.0"
            )?;
            for (i, &row) in order.iter().enumerate() {
                writeln!(out, " {} {:.16e}", i + 1, self.coefficients[(row, j)])?;
            }
        }

        out.flush()
    }
}
