pub mod atom_order;
pub mod axtb_qc;
pub mod hartree_qc;
pub mod input_geometry;
pub mod orca;
pub mod progress;
pub mod runs;
pub mod rustiq;
pub mod trajectory;
pub mod xtb;
pub mod xtb_qc;

use std::{sync::OnceLock, thread};

use sysinfo::System;

pub(crate) const KCAL_PER_HARTREE: f64 = 627.509_474;

/// CPU threads for a run, by default: the physical cores, less one per eight for the rest of the
/// system, e.g. 14 of 16. Hyperthreads rarely speed up QC's floating-point work. Counted once.
pub fn default_threads() -> u32 {
    static THREADS: OnceLock<u32> = OnceLock::new();

    *THREADS.get_or_init(|| {
        let cores = System::physical_core_count()
            .ok()
            .or_else(|| thread::available_parallelism().ok().map(|n| n.get()))
            .unwrap_or(1);

        (cores - cores.div_ceil(8)).max(1) as u32
    })
}

/// The highest-energy frame of a scan, with energies in hartree.
pub(crate) struct ScanPeak {
    pub step: usize,
    points: usize,
    energy: f64,
    first_energy: f64,
}

impl ScanPeak {
    pub fn from_energies(mut energies: impl Iterator<Item = f64>) -> Option<Self> {
        let first_energy = energies.next()?;
        let mut peak = Self {
            step: 1,
            points: 1,
            energy: first_energy,
            first_energy,
        };

        for energy in energies {
            peak.points += 1;
            if energy > peak.energy {
                peak.step = peak.points;
                peak.energy = energy;
            }
        }

        Some(peak)
    }

    pub fn details(&self, filename: &str, xyz: Option<String>) -> serde_json::Value {
        serde_json::json!({
            "step": self.step,
            "points": self.points,
            "energy_hartree": self.energy,
            "relative_to_first_hartree": self.energy - self.first_energy,
            "filename": filename,
            "xyz": xyz,
        })
    }
}
