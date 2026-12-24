//! Molchanica's xTB and g-xTB quantum chemistry adapter.

use std::{
    io,
    path::{Path, PathBuf},
    process::Command,
};

use bio_files::xtb::qc;
pub use bio_files::xtb::qc::{
    DOCS, GFN_SOLVATIONS, GXTB_DOCS, OptLevel, SOLVENTS, XtbMethod, XtbParams, XtbProgram,
    XtbSolvation, XtbTask,
};
use serde_json::{Value, json};

use super::{
    progress::{self, ProgressWatcher},
    runs::{self, MolTarget, create_results_dir},
};
use crate::external_tools::{
    RunControl, Tool, find_executable, remote, run_tool_logged, shared_adapter::AdapterResult,
};

/// An xTB or g-xTB calculation with its source molecules and saved form settings.
pub struct XtbJob {
    calculation: qc::XtbJob,
    target: Option<MolTarget>,
    pub(crate) inputs: crate::project::qc::Inputs,
    pub activity: String,
    params: XtbParams,
    title: String,
}

impl XtbJob {
    pub fn new(params: &XtbParams, title: &str, target: Option<MolTarget>) -> io::Result<Self> {
        Ok(Self {
            calculation: qc::XtbJob::new(params, title)?,
            target,
            inputs: Default::default(),
            activity: format!("{} of {title}", params.task.label().to_lowercase()),
            params: params.clone(),
            title: title.to_owned(),
        })
    }

    fn save_inputs(&self, directory: &Path, control: &RunControl) -> io::Result<()> {
        control.set_directory(directory);
        let form = runs::params_form(&self.params, &self.title);
        runs::save_form(directory, form.as_ref());

        crate::project::qc::save(directory, "geometry.xyz", &self.inputs)
    }

    pub fn run_remote(
        self,
        token: Option<String>,
        control: &RunControl,
    ) -> io::Result<AdapterResult> {
        let backend = tool(self.calculation.program());
        let mut result = remote::run_prepared(backend, token, control, |directory| {
            self.save_inputs(directory, control)?;

            Ok(remote_payload(&self.params))
        })?;

        if let Some(target) = self.target
            && let Err(error) = result.record_molecule(target.to_json())
        {
            result.details["molecule_warning"] =
                json!(format!("Could not save the source molecule: {error}"));
        }

        Ok(result)
    }
}

fn remote_payload(params: &XtbParams) -> Value {
    json!({
        "coordinates": params.geometry,
        "calculation": params.task,
        "method": params.method(),
        "opt_level": params.opt_level,
        "opt_cycles": params.opt_cycles,
        "charge": params.charge,
        "multiplicity": params.multiplicity,
        "solvation": params.solvation,
        "solvent": params.solvent(),
        "electronic_temp": params.electronic_temp,
        "accuracy": params.accuracy,
        "max_scc_iters": params.max_scc_iters,
        "threads": params.threads,
        "molden": params.molden,
        "density_cube": params.writes_cube(),
        "cube_step": params.cube_step,
        "extra_args": params.extra_args,
        "detailed_input": params.detailed_input,
    })
}

fn tool(program: XtbProgram) -> Tool {
    match program {
        XtbProgram::Xtb => Tool::Xtb,
        XtbProgram::Gxtb => Tool::Gxtb,
    }
}

pub(super) fn gfn0_data_path(command: &mut Command) {
    if let Ok(executable) = find_executable(Tool::Xtb) {
        qc::set_gfn0_data_path(command, &executable);
    }
}

pub fn run(job: XtbJob, control: &RunControl) -> io::Result<AdapterResult> {
    let program = job.calculation.program();

    run_in(
        job,
        control,
        create_results_dir(program.slug())?,
        &find_executable(tool(program))?,
    )
}

pub(super) fn run_in(
    job: XtbJob,
    control: &RunControl,
    directory: PathBuf,
    executable: &Path,
) -> io::Result<AdapterResult> {
    let program = job.calculation.program();
    job.save_inputs(&directory, control)?;

    let details = job.calculation.run_with(
        &directory,
        executable,
        control.cancel_flag(),
        |command, output| {
            let log = output.to_owned();
            let _watcher = ProgressWatcher::start(control, progress::Xtb::default(), move || {
                Some(log.clone())
            });

            run_tool_logged(
                command,
                tool(program),
                "a quantum chemistry calculation",
                Some(control),
                Some(output),
            )
        },
    )?;

    runs::save_parameter_result(directory, program.slug(), job.target.as_ref(), details)
}
