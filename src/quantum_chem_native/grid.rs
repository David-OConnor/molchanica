//! Sets Mura–Knowles shell radii, weights and Lebedev point counts for cuEST's exchange-correlation grid.

use serde::{Deserialize, Serialize};

use super::BOHR_ANGSTROM;

/// Sets the number of radial shells per atom and the maximum angular points per shell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Grid {
    #[default]
    Medium,
    Fine,
    VeryFine,
}

impl Grid {
    pub fn name(self) -> &'static str {
        match self {
            Self::Medium => "Medium",
            Self::Fine => "Fine",
            Self::VeryFine => "Very fine",
        }
    }

    /// Radial shells and maximum angular points per shell.
    pub fn points(self) -> (usize, u64) {
        match self {
            Self::Medium => (75, 302),
            Self::Fine => (99, 590),
            Self::VeryFine => (150, 974),
        }
    }

    pub(super) fn shells(self, z: u32, prune: bool) -> impl Iterator<Item = (f64, f64, u64)> {
        let (radial, angular) = self.points();
        let scale = if matches!(z, 3 | 4 | 11 | 12 | 19 | 20) {
            7.0
        } else {
            5.2
        };

        (0..radial).map(move |i| {
            let x = (i as f64 + 0.5) / radial as f64;
            let r = -scale * (-x.powi(3)).ln_1p();
            let weight = r * r * 3.0 * scale * x * x / (radial as f64 * (1.0 - x.powi(3)));
            let count = if prune {
                self.pruned_count(z, r)
            } else {
                angular
            };

            (r, weight, count)
        })
    }

    // NWChem pruning as in PySCF's dft.gen_grid.nwchem_prune. Radii in Å, H–Kr.
    fn pruned_count(self, z: u32, r: f64) -> u64 {
        #[rustfmt::skip]
        const BRAGG: [f64; 36] = [
            0.35, 1.40,
            1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 1.50,
            1.80, 1.50, 1.25, 1.10, 1.00, 1.00, 1.00, 1.80,
            2.20, 1.80, 1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35,
            1.30, 1.25, 1.15, 1.15, 1.15, 1.90,
        ];

        let (_, full) = self.points();
        let Some(&radius) = BRAGG.get(z as usize - 1) else {
            return full;
        };

        let limits = match z {
            1..=2 => [0.25, 0.5, 1.0, 4.5],
            3..=10 => [0.1667, 0.5, 0.9, 3.5],
            _ => [0.1, 0.4, 0.8, 2.5],
        };
        let reduced = match self {
            Self::Medium => 266,
            Self::Fine => 434,
            Self::VeryFine => 770,
        };
        let relative = r * BOHR_ANGSTROM / radius;
        let zone = limits.partition_point(|&cut| relative > cut);

        [50, 86, reduced, full, reduced][zone]
    }
}
