//! Restricted Hartree–Fock and Kohn–Sham DFT calculations using NVIDIA cuEST. Molchanica implements
//! the SCF algorithm in the `scf` module; `cuEST` provides computationally expensive building blocks,
//! including integrals and exchange-correlation calculations. This module assembles them into a solution.
//!
//! DFT note: The Hohenberg–Kohn theorems establish that the ground-state density determines the ground-state
//! properties of the system, and that the correct ground-state density minimizes the
//! appropriate energy functional.
//!
//! We may move this into a dedicated library at some point.
//!
//! This file defines the molecular system and calculation settings for closed-shell singlets.

mod dispersion;
mod ffi;
mod gpu;
mod grid;
mod method;
mod optimize;
mod properties;
mod scf;

use std::io;

pub use grid::Grid;
pub use method::Method;
pub use optimize::{Optimization, OptimizationEvent, optimize};
pub use scf::{Iteration, gradient, solve};
use serde::{Deserialize, Serialize};

const BOHR_ANGSTROM: f64 = 0.529_177_210_92;

/// todo: source
const WATER_EPS: f64 = 78.3553;

fn default_dielectric() -> f64 {
    WATER_EPS
}

/// Gaussian basis functions used to represent molecular orbitals in both HF and DFT.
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

/// Implicit solvation models.
/// Selects a gas-phase calculation or a model of the surrounding solvent as a dielectric.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Solvation {
    #[default]
    Vacuum,
    /// C-PCM (Conductor-like Polarizable Continuum Model). Avoids solving the full dielectric boundary
    /// condition directly.
    /// This is a good default implicit solvent for PES exploration, polar solvents (e.g. water), and
    /// ions.
    Cpcm,
    /// COSMO (COnductor-like Screening MOdel). Similar to C-PCM, but uses a different dialectric scaling.
    /// A good choice for neutral solutes in nonpolar solvents. (e.g. toluene, hexane).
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

/// Method, basis, solvent, integration grid and numerical options for the SCF solver.
/// These can be configured, for example, in a job setup GUI, and stored in the run log's
/// input section (e.g. the same idea as an ORCA .inp file)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub method: Method,
    pub basis: Basis,
    #[serde(default)]
    pub solvation: Solvation,
    #[serde(default = "default_dielectric")]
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
        self.density_fitting = defaults.density_fitting;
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
            dielectric: WATER_EPS,
            density_fitting: true,
            grid: Grid::default(),
            prune_grid: true,
            max_iterations: 100,
        }
    }
}

/// This is the ~complete physical input for a single-point calculation. E.g water:
/// numbers = [8, 1, 1]; charge = 0; occupied = 5;
/// Atomic numbers, positions in bohr, net charge and electron pair count including core electrons.
#[derive(Clone, Debug)]
pub struct System {
    numbers: Vec<u32>,
    /// Atom positions. todo: Are these packed in sets of 3?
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

    /// Atomic numbers and positions in Å. Among other things, calculates the number of occupied orbitals.
    /// This implementation supports restricted, closed-shell singlets: alpha-spin and beta-spin
    /// electrons share the same spatial orbitals. This approximation/assumption simplifies the
    /// mathematics, but means systems such as radicals and ground-state molecular oxygen require functionality
    /// beyond this native solver's [current] scope.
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
            // Converts from Å to bohr.
            xyz.extend(pos.map(|x| x / BOHR_ANGSTROM));
        }

        Ok(Self {
            numbers,
            xyz,
            charge,
            occupied: (electrons / 2) as usize,
        })
    }

    /// The nucleus-nucleus repulsion, taking advantage of the Born-Oppenheimer approximation.
    /// This is ordinary coulomb repulsion. Nuclei are stationary during one electrostatic
    /// calculation.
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
