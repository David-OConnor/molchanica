use std::{collections::HashMap, env, io, path::Path};

use bio_tools::{
    adapters,
    run::{self, CaptureLimits, CommandSpec},
};
use serde_json::json;

use super::{Tool, manage::managed_installer};

const DESKTOP: &str =
    "import runpy; runpy.run_module('bio_tool_adapters.desktop', run_name='__main__')";

fn python(tool: Tool) -> io::Result<CommandSpec> {
    let recipe = tool
        .spec()
        .recipe()
        .ok_or_else(|| io::Error::other("No managed Python runtime"))?;
    Ok(managed_installer()?.tool_python_command(recipe))
}

pub(super) fn package_version(tool: Tool) -> Option<String> {
    let package = match tool {
        Tool::Psi4 => "psi4",
        Tool::PyScf => "pyscf",
        _ => return None,
    };

    let command = python(tool).ok()?.args([
        "-I",
        "-c",
        "import importlib.metadata, sys; print(importlib.metadata.version(sys.argv[1]))",
        package,
    ]);
    let output = run::run(&command).ok()?;
    let version = std::str::from_utf8(&output.stdout).ok()?.trim();

    (!version.is_empty()).then(|| version.to_owned())
}

fn with_adapter(python: CommandSpec, script: &str) -> io::Result<CommandSpec> {
    let bootstrap = format!(
        "import sys; sys.path.insert(0,sys.argv.pop(1)); \
         import bio_tools_desktop; bio_tools_desktop.install();\n{script}"
    );

    Ok(python
        .args(["-B", "-X", "utf8", "-c"])
        .arg(bootstrap)
        .arg(adapters::package_path()?)
        .env("BIO_TOOLS_ADAPTER_HOST", env::current_exe()?))
}

pub(super) fn coordinator(tool: Tool) -> io::Result<CommandSpec> {
    super::find_executable(tool)?;

    with_adapter(python(tool)?, DESKTOP)
}

/// Convert editable input modes through the same parser and writer as bio_web.
pub(crate) fn project(
    tool: Tool,
    values: HashMap<String, String>,
    target: &str,
) -> io::Result<HashMap<String, String>> {
    let mut python = python(tool)?;
    if !Path::new(&python.program).is_file() {
        python = CommandSpec::new(if cfg!(windows) { "python" } else { "python3" }).arg("-I");
    }

    let converter = match tool {
        Tool::Psi4 => super::psi4::CONVERT,
        Tool::PyScf => include_str!("pyscf_export.py"),
        _ => return Err(io::Error::other("No Python input converter for this tool.")),
    };
    let command = with_adapter(python, converter)?
        .stdin(serde_json::to_vec(
            &json!({ "values": values, "target": target }),
        )?)
        .capture_limits(CaptureLimits::new(2_000_000, 16_000));
    let output = run::run(&command).map_err(|error| {
        if error.io_error_kind() == Some(io::ErrorKind::NotFound) {
            io::Error::other(format!(
                "Input conversion needs {tool} or Python 3 on PATH."
            ))
        } else {
            io::Error::other(error)
        }
    })?;
    let result: Projection = serde_json::from_slice(&output.stdout)?;

    match result {
        Projection::Values { values } => Ok(values),
        Projection::Error { error } => Err(io::Error::other(error)),
    }
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum Projection {
    Values { values: HashMap<String, String> },
    Error { error: String },
}
