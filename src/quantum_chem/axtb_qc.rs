//! Molchanica's in-process xTB and g-xTB quantum chemistry adapter.

use std::{io, path::PathBuf, thread, time::Duration};

use bio_files::xtb::axtb;
pub use bio_files::xtb::axtb::{
    AxtbConventions, AxtbMethod, AxtbParams, AxtbTask, BOND_ORDER_THRESHOLD, DOCS, GXTB_DOCS,
};
use serde_json::Value;

use super::runs::{self, MolTarget, create_results_dir};
use crate::external_tools::{RunControl, shared_adapter::AdapterResult};

/// An in-process axtb calculation with the molecular inputs and form needed to reopen the run.
pub struct AxtbJob {
    calculation: axtb::AxtbJob,
    target: Option<MolTarget>,
    pub(crate) inputs: crate::project::qc::Inputs,
    pub activity: String,
    form: Option<Value>,
}

impl AxtbJob {
    pub fn new(params: &AxtbParams, title: &str, target: Option<MolTarget>) -> io::Result<Self> {
        Ok(Self {
            calculation: axtb::AxtbJob::new(params, title)?,
            target,
            inputs: Default::default(),
            activity: format!("{} of {title}", params.task.label().to_lowercase()),
            form: runs::params_form(params, title),
        })
    }
}

pub fn run(job: AxtbJob, control: &RunControl) -> io::Result<AdapterResult> {
    run_in(job, control, create_results_dir("axtb")?)
}

pub(super) fn run_in(
    job: AxtbJob,
    control: &RunControl,
    directory: PathBuf,
) -> io::Result<AdapterResult> {
    control.set_directory(&directory);
    crate::project::experiment::record_native(&directory, "axtb");
    runs::save_form(&directory, job.form.as_ref());
    crate::project::qc::save(&directory, "geometry.xyz", &job.inputs)?;

    // Return on cancellation while the calculation winds down at its next check.
    let worker = {
        let directory = directory.clone();
        let control = control.clone();
        let calculation = job.calculation;
        thread::Builder::new().name("axtb".into()).spawn(move || {
            calculation.run_in(&directory, control.cancel_flag(), |note| {
                control.set_note(note)
            })
        })?
    };
    while !worker.is_finished() {
        if control.is_abort_requested() {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"));
        }
        thread::sleep(Duration::from_millis(100));
    }

    let details = match worker.join() {
        Ok(Ok(details)) => details,
        Ok(Err(error)) if error.kind() == io::ErrorKind::Interrupted => return Err(error),
        Ok(Err(error)) => {
            return Err(io::Error::other(format!(
                "{error}\nRun files: {}",
                directory.display()
            )));
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_default();

            return Err(io::Error::other(format!(
                "axtb stopped unexpectedly. {message}\nRun files: {}",
                directory.display()
            )));
        }
    };

    runs::save_parameter_result(directory, "axtb", job.target.as_ref(), details)
}
