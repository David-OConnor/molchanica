//! Molchanica adapter for Pauli Effect.

use std::{fs, io};

pub use pauli_effect::job::{
    GRADIENT, HESSIAN, LAST, MODES, MOLDEN, OPTIMIZED, OUTPUT, TRAJECTORY, Task,
};
use pauli_effect::{FrequencyOptions, MathMode, Optimization, Settings, job::Job};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{
    input_geometry,
    runs::{self, MolTarget},
};
use crate::{
    external_tools::{RunControl, shared_adapter::AdapterResult},
    project::qc,
};

/// Geometry, charge, multiplicity and calculation settings saved with a cuEST run.
#[derive(Clone, Serialize, Deserialize)]
pub struct Params {
    #[serde(default)]
    pub task: Task,
    #[serde(default)]
    pub optimization: Optimization,
    #[serde(default)]
    pub frequencies: FrequencyOptions,
    pub geometry: String,
    pub charge: i32,
    pub multiplicity: u32,
    pub settings: Settings,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            task: Task::default(),
            optimization: Optimization::default(),
            frequencies: FrequencyOptions::default(),
            geometry: String::new(),
            charge: 0,
            multiplicity: 1,
            settings: Settings {
                math_mode: Self::DEFAULT_MATH_MODE,
                ..Settings::default()
            },
        }
    }
}

impl Params {
    pub(crate) const DEFAULT_MATH_MODE: MathMode = MathMode::Auto;

    pub fn job(&self) -> io::Result<Job> {
        if let Some(error) = input_geometry::geometry_error(&self.geometry) {
            return Err(io::Error::other(error));
        }

        let atoms = input_geometry::geometry_atoms(&self.geometry).ok_or_else(|| {
            io::Error::other("Expected element symbols and Cartesian coordinates.")
        })?;
        let atoms: Vec<_> = atoms
            .into_iter()
            .map(|(el, p)| (u32::from(el.atomic_number()), [p.x, p.y, p.z]))
            .collect();

        Ok(Job {
            atoms,
            charge: self.charge,
            multiplicity: self.multiplicity,
            settings: self.settings.clone(),
            task: self.task,
            optimization: self.optimization,
            frequencies: self.frequencies,
        })
    }
}

#[cfg(windows)]
fn run_wsl(
    job: &Job,
    directory: &std::path::Path,
    control: &RunControl,
    settings: &crate::external_tools::wsl::Settings,
) -> io::Result<serde_json::Value> {
    use super::progress::{ProgressParser, ProgressWatcher};
    use crate::external_tools::wsl;

    struct Notes(Option<String>);

    impl ProgressParser for Notes {
        fn line(&mut self, line: &str) {
            self.0 = Some(line.to_owned());
        }

        fn summary(&self) -> Option<String> {
            self.0.clone()
        }
    }

    fs::write(
        directory.join("pauli_job.json"),
        serde_json::to_vec_pretty(job)?,
    )?;
    let log = directory.join("pauli.log");
    let progress = log.clone();
    let _watcher = ProgressWatcher::start(control, Notes(None), move || Some(progress.clone()));
    settings.run(wsl::Job::Pauli, directory, control, &log)?;

    let path = directory.join("pauli_result.json");
    let bytes = fs::read(&path).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("Could not read the Pauli Effect CLI result: {e}"),
        )
    })?;
    let mut details: serde_json::Value = serde_json::from_slice(&bytes)?;
    let has = |file: &str| directory.join(file).is_file();
    let converged = details["optimization_converged"] == true;
    let mut complete = job.task == Task::SinglePoint || has(GRADIENT);
    if job.task.optimizes() {
        complete &= has(if converged { OPTIMIZED } else { LAST }) && has(TRAJECTORY);
    }
    if job.task.hessian() && (!job.task.optimizes() || converged) {
        complete &= has(HESSIAN);
        if job.task.frequencies() {
            complete &= has(MODES) && details["vibrational_modes"].is_array();
        }
    }

    if !complete || !details["energy_hartree"].is_number() || !directory.join(MOLDEN).is_file() {
        return Err(io::Error::other(
            "Incomplete Pauli Effect result. Check the WSL executable version.",
        ));
    }

    details["execution"] = json!("wsl");
    fs::remove_file(path)?;

    Ok(details)
}

pub fn run(
    params: Params,
    title: &str,
    target: Option<MolTarget>,
    inputs: qc::Inputs,
    control: &RunControl,
    #[cfg(windows)] wsl: &crate::external_tools::wsl::Settings,
) -> io::Result<AdapterResult> {
    let check_cancelled = || {
        if control.is_abort_requested() {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"));
        }

        Ok(())
    };

    check_cancelled()?;
    let job = params.job()?;
    let directory = runs::create_results_dir("cuest")?;
    control.set_directory(&directory);
    runs::save_form(&directory, runs::params_form(&params, title).as_ref());
    qc::save(&directory, "geometry.xyz", &inputs)?;
    let geometry = directory.join("geometry.xyz");
    fs::write(&geometry, input_geometry::xyz_file(&params.geometry, title))?;

    #[cfg(windows)]
    let mut details = run_wsl(&job, &directory, control, wsl).map_err(|e| {
        io::Error::new(e.kind(), format!("{e}\nRun files: {}", directory.display()))
    })?;

    #[cfg(target_os = "linux")]
    let mut details = pauli_effect::job::run(&job, &directory, |note| {
        check_cancelled()?;
        control.set_note(note);

        Ok(())
    })?;

    check_cancelled()?;
    details["input_geometry"] = json!(geometry);
    if details["optimization_converged"] == true {
        details["final_geometry"] = json!(directory.join(OPTIMIZED));
    }

    runs::save_parameter_result(directory, "cuest", target.as_ref(), details)
}
