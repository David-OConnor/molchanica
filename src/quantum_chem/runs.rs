//! Finding quantum chemistry runs on disk, for the quantum chemistry window's "Recent runs"
//! dropdown and "Open saved run" dialog. Each run is kept in
//! `<process_executables>/results/<backend slug>/<timestamp>-<pid>`, with its `result.json`.

use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, UNIX_EPOCH},
};

use chrono::{DateTime, Local};
use serde_json::Value;

use crate::external_tools::{Tool, process_executables_dir};

/// How many runs the dropdown lists.
const MAX_RUNS: usize = 40;

pub struct RecentRun {
    pub directory: PathBuf,
    pub tool: Tool,
    /// E.g. "Dec 5 15:11 · ORCA · Chorismic acid · r2SCAN-3c, Single-point energy".
    pub label: String,
}

fn root() -> Option<PathBuf> {
    process_executables_dir()
        .ok()
        .map(|dir| dir.join("results"))
}

/// The folder holding `tool`'s runs, or every backend's if it has none yet. `None` if neither
/// exists.
pub fn folder(tool: Tool) -> Option<PathBuf> {
    let root = root()?;
    let folder = root.join(tool.spec().catalog_slug);

    if folder.is_dir() {
        return Some(folder);
    }

    root.is_dir().then_some(root)
}

/// The newest finished runs of `tools`, newest first. Failed and cancelled runs are left out.
pub fn recent(tools: &[Tool]) -> Vec<RecentRun> {
    let Some(root) = root() else {
        return Vec::new();
    };

    let mut runs: Vec<(u64, Tool, PathBuf)> = tools
        .iter()
        .flat_map(|&tool| {
            fs::read_dir(root.join(tool.spec().catalog_slug))
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(move |entry| {
                    let directory = entry.path();
                    let stamp = run_stamp(&directory)?;

                    Some((stamp, tool, directory))
                })
        })
        .collect();

    runs.sort_by(|a, b| b.0.cmp(&a.0));

    // Lazily, so only as many results are read as are listed.
    runs.into_iter()
        .filter_map(|(stamp, tool, directory)| entry(stamp, tool, directory))
        .take(MAX_RUNS)
        .collect()
}

/// When the run started, in nanoseconds since the Unix epoch, from its folder's name.
fn run_stamp(directory: &Path) -> Option<u64> {
    let name = directory.file_name()?.to_str()?;
    let (stamp, _pid) = name.split_once('-')?;

    stamp.parse().ok()
}

fn entry(stamp: u64, tool: Tool, directory: PathBuf) -> Option<RecentRun> {
    let bytes = fs::read(directory.join("result.json")).ok()?;
    let envelope: Value = serde_json::from_slice(&bytes).ok()?;

    // A failed run's envelope has an error instead.
    let details = envelope
        .get("result")
        .filter(|details| details.is_object())?;

    // Psi4 and PySCF record their parameters only in the form submitted.
    let form: Value = fs::read(directory.join("submitted-form.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default();

    let text = |value: &Value| {
        value
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    };

    let molecule = text(&details["molecule"]["ident"]).or_else(|| text(&form["molecule_name"]));
    let method = text(&details["summary"]["method"]).or_else(|| text(&form["method"]));
    let task = text(&details["summary"]["task"]).or_else(|| text(&form["calculation"]));

    let started: DateTime<Local> = (UNIX_EPOCH + Duration::from_nanos(stamp)).into();

    let mut parts = vec![
        started.format("%b %-d %H:%M").to_string(),
        tool.spec().name().to_owned(),
    ];
    parts.extend(molecule);

    let calculation: Vec<_> = method.into_iter().chain(task).collect();
    if !calculation.is_empty() {
        parts.push(calculation.join(", "));
    }

    Some(RecentRun {
        directory,
        tool,
        label: parts.join(" · "),
    })
}
