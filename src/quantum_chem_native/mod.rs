//! Restricted Hartree–Fock and Kohn–Sham calculations using NVIDIA cuEST on Linux.
//!
//! A native Rust electronic structure solver with cuEST as its GPU computational backend.
//! We may move this into a dedicated library at some point.

mod dispersion;
mod ffi;
mod gpu;
mod grid;
mod method;
mod optimize;
mod properties;
mod scf;

use std::io;

use serde::{Deserialize, Serialize};

pub use grid::Grid;
pub use method::Method;
pub use optimize::{Optimization, OptimizationEvent, optimize};
pub use scf::{Iteration, gradient, solve};

const BOHR_ANGSTROM: f64 = 0.529_177_210_92;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Basis {
    #[default]
    Svp,
    Tzvp,
    Tzvpp,
    CcPvdz,
}

impl Basis {
    pub fn name(self) -> &'static str {
        match self {
            Self::Svp => "def2-SVP",
            Self::Tzvp => "def2-TZVP",
            Self::Tzvpp => "def2-TZVPP",
            Self::CcPvdz => "cc-pVDZ",
        }
    }

    pub fn fitting_basis(self) -> Option<&'static str> {
        match self {
            Self::Svp | Self::Tzvp | Self::Tzvpp => Some("def2-universal-jkfit"),
            Self::CcPvdz => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Solvation {
    #[default]
    Vacuum,
    Cpcm,
    Cosmo,
}

impl Solvation {
    pub fn name(self) -> &'static str {
        match self {
            Self::Vacuum => "Gas phase",
            Self::Cpcm => "C-PCM",
            Self::Cosmo => "COSMO",
        }
    }
}

fn water_epsilon() -> f64 {
    78.3553
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub method: Method,
    pub basis: Basis,
    #[serde(default)]
    pub solvation: Solvation,
    #[serde(default = "water_epsilon")]
    pub dielectric: f64,
    /// Use fitting where available. Older saved runs always used direct integrals.
    #[serde(default)]
    pub density_fitting: bool,
    pub grid: Grid,
    #[serde(default)]
    pub prune_grid: bool,
    pub max_iterations: u32,
}

impl Settings {
    pub fn set_interactive(&mut self) {
        let defaults = Self::default();
        self.density_fitting = defaults.density_fitting && !self.method.range_separated();
        self.prune_grid = defaults.prune_grid;
        self.grid = defaults.grid;
    }

    pub fn set_reference(&mut self) {
        self.density_fitting = false;
        self.prune_grid = false;
        self.grid = Grid::Fine;
    }

    pub fn basis_name(&self) -> &'static str {
        self.method
            .fixed_basis()
            .unwrap_or_else(|| self.basis.name())
    }

    pub fn fitting_basis(&self) -> Option<&'static str> {
        if self.method.fixed_basis().is_some() {
            return Some("def2-universal-jkfit");
        }

        self.basis.fitting_basis()
    }

    pub fn auxiliary_basis(&self) -> Option<&'static str> {
        self.fitting_basis().filter(|_| self.density_fitting)
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            method: Method::default(),
            basis: Basis::default(),
            solvation: Solvation::Vacuum,
            dielectric: water_epsilon(),
            density_fitting: true,
            grid: Grid::default(),
            prune_grid: true,
            max_iterations: 100,
        }
    }
}

#[derive(Clone, Debug)]
pub struct System {
    numbers: Vec<u32>,
    xyz: Vec<f64>,
    charge: i32,
    occupied: usize,
}

impl System {
    pub fn positions_angstrom(&self) -> impl Iterator<Item = [f64; 3]> + '_ {
        self.xyz
            .chunks_exact(3)
            .map(|p| [p[0], p[1], p[2]].map(|v| v * BOHR_ANGSTROM))
    }

    pub fn validate(&self, settings: &Settings) -> io::Result<()> {
        self.validate_method(settings.method)?;

        if settings.solvation != Solvation::Vacuum {
            if !settings.dielectric.is_finite() || settings.dielectric <= 1.0 {
                return Err(io::Error::other(
                    "The solvent dielectric constant must exceed 1.",
                ));
            }

            for &z in &self.numbers {
                gpu::cavity_radius(z)?;
            }
        }

        Ok(())
    }

    /// Atomic numbers and positions in Å.
    pub fn new(atoms: &[(u32, [f64; 3])], charge: i32, multiplicity: u32) -> io::Result<Self> {
        if atoms.is_empty() {
            return Err(io::Error::other("Enter a geometry."));
        }

        let electrons = atoms.iter().map(|(z, _)| i64::from(*z)).sum::<i64>() - i64::from(charge);
        if multiplicity != 1 || electrons <= 0 || electrons % 2 != 0 {
            return Err(io::Error::other(
                "cuEST currently supports closed-shell singlets with a positive, even electron count.",
            ));
        }

        let mut numbers = Vec::with_capacity(atoms.len());
        let mut xyz = Vec::with_capacity(3 * atoms.len());
        for &(z, pos) in atoms {
            if !(1..=118).contains(&z) || !pos.iter().all(|x| x.is_finite()) {
                return Err(io::Error::other("Invalid atomic number or position."));
            }

            numbers.push(z);
            xyz.extend(pos.map(|x| x / BOHR_ANGSTROM));
        }

        Ok(Self {
            numbers,
            xyz,
            charge,
            occupied: (electrons / 2) as usize,
        })
    }

    fn nuclear_repulsion(
        &self,
        charges: &[u32],
        mut gradient: Option<&mut [f64]>,
    ) -> io::Result<f64> {
        let mut total = 0.;
        for (i, a) in self.xyz.chunks_exact(3).enumerate() {
            for (j, b) in self.xyz.chunks_exact(3).take(i).enumerate() {
                let r = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if !r.is_finite() || r < 1e-8 {
                    return Err(io::Error::other(format!(
                        "Invalid distance between atoms {} and {}.",
                        j + 1,
                        i + 1
                    )));
                }

                let pair = f64::from(charges[i]) * f64::from(charges[j]) / r;
                total += pair;
                if let Some(g) = gradient.as_deref_mut() {
                    for axis in 0..3 {
                        let value = pair * (b[axis] - a[axis]) / (r * r);
                        g[3 * i + axis] += value;
                        g[3 * j + axis] -= value;
                    }
                }
            }
        }

        Ok(total)
    }
}
