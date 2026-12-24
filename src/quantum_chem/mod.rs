//! Adapters for quantum chemistry programs and shared tools for preparing inputs and reviewing runs.
//! The native cuEST solver lives in our `pauli_effect` crate.

pub mod atom_order;
pub mod axtb_qc;
#[cfg(cuest)]
pub mod cuest;
pub mod hartree_qc;
pub mod input_geometry;
pub mod orca;
pub(crate) mod pes;
pub(crate) mod pocket;
pub mod progress;
pub mod runs;
#[cfg(feature = "rustiq")]
pub mod rustiq;
pub mod trajectory;
pub(crate) mod vibrations;
pub mod xtb;
pub mod xtb_qc;

use std::{sync::OnceLock, thread};

pub(crate) use bio_files::{
    qc::{Choice, ScanPeak, electron_count, overridden},
    qc_keyword_enum as keyword_enum,
};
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
