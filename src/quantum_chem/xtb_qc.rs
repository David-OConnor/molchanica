//! Molchanica's xTB and g-xTB quantum chemistry adapter.

use std::{
    io,
    path::{Path, PathBuf},
    process::Command,
};

use bio_files::xtb::qc;
pub use bio_files::xtb::qc::{
    DOCS, GFN_SOLVATIONS, GXTB_DOCS, OptLevel, SOLVENTS, XtbMethod, XtbParams, XtbProgram,
    XtbSolvation, XtbTask, geometry_error, geometry_rows, xyz,
};
use serde_json::Value;

use super::{
    orca::{MolTarget, create_results_dir},
    progress::{self, ProgressWatcher},
    runs,
};
use crate::external_tools::{
    RunControl, Tool, find_executable, run_tool_logged, shared_adapter::AdapterResult,
};

pub struct XtbJob {
    calculation: qc::XtbJob,
    target: Option<MolTarget>,
    pub(crate) inputs: crate::project::qc::Inputs,
    pub activity: String,
    form: Option<Value>,
}

impl XtbJob {
    pub fn new(params: &XtbParams, title: &str, target: Option<MolTarget>) -> io::Result<Self> {
        Ok(Self {
            calculation: qc::XtbJob::new(params, title)?,
            target,
            inputs: Default::default(),
            activity: format!("{} of {title}", params.task.label().to_lowercase()),
            form: runs::params_form(params, title),
        })
    }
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
    control.set_directory(&directory);
    runs::save_form(&directory, job.form.as_ref());
    crate::project::qc::save(&directory, "geometry.xyz", &job.inputs)?;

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
