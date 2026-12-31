//! Finding quantum chemistry runs for "Recent", "Open run from disk", and File → Open. Each run is kept in
//! `<process_executables>/results/<backend slug>/<timestamp>-<pid>`, with its `result.json`, and
//! the form it was set up with.

use std::{
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use bio_apis::athanortools;
use chrono::{DateTime, Local};
use mol_defs::molecules::MolType;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use crate::external_tools::{
    Tool, process_executables_dir,
    registry::REGISTRY,
    shared_adapter::{self, AdapterResult},
};

/// The form a run was set up with: its input mode, title, and parameters or field values.
pub const FORM_FILE: &str = "form.json";
const RESULT_FILE: &str = "result.json";
/// Psi4's and PySCF's payload to their adapter.
const SUBMITTED_FILE: &str = "submitted-form.json";
const ARCHIVE: &str = "raw-results.zip";
/// The archive, unpacked: by hand, or when loading.
const UNPACKED: &str = "raw-results";
/// Where remote runs unpack their archive.
const REMOTE: &str = "remote";
/// How far above a chosen file or folder its run is looked for.
const MAX_DEPTH: usize = 6;

/// Files written when a run starts.
const INPUT_FILES: &[&str] = &[
    FORM_FILE,
    SUBMITTED_FILE,
    "input.inp",
    #[cfg(feature = "rustiq")]
    "calculation.toml",
    "geometry.xyz",
    "molecule.xyz",
    "xtb.out",
    "axtb.out",
    "hartree.out",
    "cuest.out",
];

/// How many runs the dropdown lists.
const MAX_RUNS: usize = 40;

/// The molecule a run was made from, to apply its results to.
#[derive(Clone, Debug, PartialEq)]
pub struct MolTarget {
    pub mol_type: MolType,
    pub index: usize,
    /// Confirms the molecule at `index` is still the one the run was for.
    pub ident: String,
    pub atom_count: usize,
    pub atom_ids: Vec<(u32, u8)>,
}

impl MolTarget {
    pub fn to_json(&self) -> Value {
        let mol_type = match self.mol_type {
            MolType::Peptide => "peptide",
            MolType::Ligand => "ligand",
            MolType::NucleicAcid => "nucleic_acid",
            MolType::Lipid => "lipid",
            MolType::Pocket => "pocket",
            MolType::Water => "water",
        };

        json!({
            "mol_type": mol_type,
            "index": self.index,
            "ident": self.ident,
            "atom_count": self.atom_count,
            "atom_ids": self.atom_ids,
        })
    }

    pub fn from_json(value: &Value) -> Option<Self> {
        let mol_type = match value["mol_type"].as_str()? {
            "peptide" => MolType::Peptide,
            "ligand" => MolType::Ligand,
            "nucleic_acid" => MolType::NucleicAcid,
            "lipid" => MolType::Lipid,
            "pocket" => MolType::Pocket,
            _ => return None,
        };

        Some(Self {
            mol_type,
            index: value["index"].as_u64()? as usize,
            ident: value["ident"].as_str()?.to_owned(),
            atom_count: value["atom_count"].as_u64()? as usize,
            atom_ids: serde_json::from_value(value["atom_ids"].clone()).unwrap_or_default(),
        })
    }
}

/// `<process_executables>/results/<slug>/<timestamp>-<pid>`, created fresh.
pub(crate) fn create_results_dir(slug: &str) -> io::Result<PathBuf> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let directory = process_executables_dir()?
        .join("results")
        .join(slug)
        .join(format!("{stamp}-{}", std::process::id()));

    fs::create_dir_all(&directory)?;
    if matches!(slug, "hartree" | "rustiq") {
        crate::project::experiment::record_native(&directory, slug);
    }

    Ok(directory)
}

/// A recent calculation listed with its backend and results directory.
pub struct RecentRun {
    pub directory: PathBuf,
    pub tool: Tool,
    /// Start time, tool, molecule and calculation.
    pub label: String,
}

fn root() -> Option<PathBuf> {
    process_executables_dir()
        .ok()
        .map(|dir| dir.join("results"))
}

pub(crate) fn recent_pockets() -> Vec<(PathBuf, String)> {
    let Some(dirs) = root().and_then(|root| fs::read_dir(root.join("pocket")).ok()) else {
        return Vec::new();
    };
    let mut dirs: Vec<_> = dirs
        .flatten()
        .filter_map(|entry| {
            let dir = entry.path();

            Some((run_stamp(&dir)?, dir))
        })
        .collect();
    dirs.sort_by_key(|(stamp, _)| std::cmp::Reverse(*stamp));

    dirs.into_iter()
        .filter_map(|(stamp, dir)| {
            let manifest = read_json(&dir.join("pocket.json"))?;
            let name = text(&manifest["name"])?;
            let start: DateTime<Local> = (UNIX_EPOCH + Duration::from_nanos(stamp)).into();
            let model = if manifest["settings"]["water"] == true {
                "Water"
            } else {
                "QM/MM"
            };

            Some((
                dir,
                format!("{} · {model} · {name}", start.format("%b %-d %H:%M")),
            ))
        })
        .take(MAX_RUNS)
        .collect()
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

/// When the run started, in nanoseconds since the Unix epoch, from its folder's name:
/// `<timestamp>-<pid>`.
fn run_stamp(directory: &Path) -> Option<u64> {
    let name = directory.file_name()?.to_str()?;
    let (stamp, pid) = name.split_once('-')?;
    pid.parse::<u32>().ok()?;

    stamp.parse().ok()
}

fn text(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn start_label(stamp: u64) -> String {
    let started: DateTime<Local> = (UNIX_EPOCH + Duration::from_nanos(stamp)).into();

    started.format("%b %-d %H:%M").to_string()
}

#[derive(Default)]
pub struct ResultLabels {
    pub title: String,
    pub calculation: String,
}

/// Copies may have been renamed. Use the original run directory for the start time.
pub fn result_labels(tool: Tool, result: &AdapterResult) -> ResultLabels {
    let details = &result.details;
    let summary = &details["summary"];
    let submitted = read_json(&result.directory.join(SUBMITTED_FILE)).unwrap_or_default();
    let stamp = details["run_log_dir"]
        .as_str()
        .and_then(|dir| dir.rsplit(['/', '\\']).next())
        .and_then(|name| run_stamp(Path::new(name)))
        .or_else(|| run_stamp(&result.directory));
    let title = read_json(&result.directory.join(FORM_FILE))
        .and_then(|form| text(&form["title"]))
        .or_else(|| text(&details["molecule"]["ident"]))
        .or_else(|| text(&submitted["molecule_name"]))
        .or_else(|| text(&submitted["calculation"]))
        .or_else(|| text(&summary["task"]));

    let title = stamp
        .into_iter()
        .map(start_label)
        .chain(title)
        .collect::<Vec<_>>()
        .join(" · ");

    let backend = match tool {
        Tool::Axtb => "axtb",
        #[cfg(cuest)]
        Tool::Cuest => "cuEST",
        _ => tool.spec().name(),
    };
    let task = text(&summary["task"])
        .or_else(|| text(&details["cosmors_solvent"]).map(|s| format!("COSMO-RS ({s})")))
        .or_else(|| text(&submitted["calculation"]));
    let mut method = text(&summary["method"]).or_else(|| text(&submitted["method"]));
    if let Some(method) = &mut method
        && let Some(basis) = text(&summary["basis"]).or_else(|| text(&submitted["basis"]))
    {
        method.push('/');
        method.push_str(&basis);
    }

    let calculation = [Some(backend.to_owned()), task, method]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" · ");

    ResultLabels { title, calculation }
}

fn entry(stamp: u64, tool: Tool, directory: PathBuf) -> Option<RecentRun> {
    let envelope = read_json(&directory.join(RESULT_FILE))?;

    // A failed run's envelope has an error instead.
    let details = envelope
        .get("result")
        .filter(|details| details.is_object())?;

    // Psi4 and PySCF record their parameters only in the form submitted.
    let form = read_json(&directory.join(SUBMITTED_FILE)).unwrap_or_default();

    let molecule = text(&details["molecule"]["ident"]).or_else(|| text(&form["molecule_name"]));
    let method = text(&details["summary"]["method"]).or_else(|| text(&form["method"]));
    let task = text(&details["summary"]["task"]).or_else(|| text(&form["calculation"]));

    let mut parts = vec![start_label(stamp), tool.spec().name().to_owned()];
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

// ---------------------------------------------------------------------------------------------
// Locating runs
// ---------------------------------------------------------------------------------------------

/// The tool whose runs are kept under `slug`.
pub fn tool_for_slug(slug: &str) -> Option<Tool> {
    REGISTRY
        .iter()
        .find(|spec| spec.catalog_slug == slug || spec.adapter_slug() == Some(slug))
        .map(|spec| spec.tool)
}

/// A saved run, as found from one of its files or folders.
pub struct RunLocation {
    pub directory: PathBuf,
    /// `None` if nothing in the run says.
    pub tool: Option<Tool>,
}

/// The run `path` is in: a run folder, a file or folder in one, or an unpacked
/// `raw-results.zip`. A zip on its own is unpacked beside it.
pub fn locate(path: &Path) -> io::Result<RunLocation> {
    let ancestors = || path.ancestors().take(MAX_DEPTH);

    let directory = match ancestors().find(|dir| is_run_dir(dir)) {
        Some(directory) => directory.to_owned(),
        None if is_zip(path) => unpack_beside(path)?,
        None => ancestors()
            .find(|dir| is_unpacked(dir))
            .map(Path::to_owned)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("{} isn't part of a saved run.", path.display()),
                )
            })?,
    };
    let tool = run_tool(&directory);

    Ok(RunLocation { directory, tool })
}

/// Whether File → Open treats `path` as part of a saved run, by its name. Folders are checked
/// with [`locate`] instead.
pub fn is_run_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let name = name.to_ascii_lowercase();

    matches!(
        name.as_str(),
        RESULT_FILE | SUBMITTED_FILE | FORM_FILE | ARCHIVE
    ) || (cfg!(feature = "rustiq") && matches!(name.as_str(), "calculation.toml" | "input.toml"))
        || name.ends_with(".inp")
        || name.ends_with(".out")
}

fn is_zip(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
}

/// A results folder: with a result envelope, or, if unfinished, named and filled like one.
fn is_run_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }

    if let Some(result) = read_json(&dir.join(RESULT_FILE)) {
        return result.get("result").is_some() || result.get("error").is_some();
    }

    let in_tool_folder = dir
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .and_then(tool_for_slug)
        .is_some();
    let started = INPUT_FILES.iter().any(|name| dir.join(name).is_file());

    in_tool_folder && run_stamp(dir).is_some() && started
}

/// An unpacked `raw-results.zip`: the adapter's own `result.json`, without the envelope.
fn is_unpacked(dir: &Path) -> bool {
    let Some(result) = read_json(&dir.join(RESULT_FILE)).filter(Value::is_object) else {
        return false;
    };

    result.get("result").is_none()
        && result.get("error").is_none()
        && (dir.join("outputs").is_dir() || dir.join(SUBMITTED_FILE).is_file())
}

/// Unpack a results archive into a folder beside it, named for it, unless already there.
fn unpack_beside(archive: &Path) -> io::Result<PathBuf> {
    let destination = archive.with_extension("");
    if !destination.exists() {
        athanortools::extract_raw_results(archive, &destination)?;
    }

    if is_unpacked(&destination) {
        return Ok(destination);
    }

    // Archived with a top folder.
    fs::read_dir(&destination)?
        .flatten()
        .map(|entry| entry.path())
        .find(|dir| is_unpacked(dir))
        .ok_or_else(|| {
            io::Error::other(format!(
                "{} doesn't hold a run's results.",
                archive.display()
            ))
        })
}

/// The backend a run is from: as its results record it, by its folder, or by its files.
fn run_tool(dir: &Path) -> Option<Tool> {
    let details = details(dir).unwrap_or_default();
    let has = |name: &str| dir.join(name).is_file();

    if let Some(tool) = details["tool_slug"].as_str().and_then(tool_for_slug) {
        return Some(tool);
    }

    let folder = dir
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .and_then(tool_for_slug);
    if folder.is_some() {
        return folder;
    }

    if has("input.inp") {
        return Some(Tool::Orca);
    }
    #[cfg(feature = "rustiq")]
    if has("calculation.toml") || has("rustiq.out") {
        return Some(Tool::RustIq);
    }
    if has("axtb.out") {
        return Some(Tool::Axtb);
    }
    if has("hartree.out") {
        return Some(Tool::Hartree);
    }
    #[cfg(cuest)]
    if has("cuest.out") {
        return Some(Tool::Cuest);
    }
    if has("xtb.out") {
        let gxtb = details["summary"]["method"] == "g-xTB";
        return Some(if gxtb { Tool::Gxtb } else { Tool::Xtb });
    }

    // Fields only one of the two has.
    let submitted = read_json(&dir.join(SUBMITTED_FILE)).unwrap_or_default();
    let has_field = |names: &[&str]| names.iter().any(|name| submitted.get(name).is_some());
    if has_field(&["pyscf_input", "pyscf_input_file", "spin", "memory_mb"]) {
        return Some(Tool::PyScf);
    }
    if has_field(&[
        "psi4_input",
        "psi4_input_file",
        "multiplicity",
        "memory_mib",
    ]) || details.get("input_format").is_some()
    {
        return Some(Tool::Psi4);
    }

    None
}

// ---------------------------------------------------------------------------------------------
// Loading results
// ---------------------------------------------------------------------------------------------

/// The run's results, as its adapter reported them.
fn details(dir: &Path) -> io::Result<Value> {
    let path = dir.join(RESULT_FILE);
    if !path.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "This run has no results. It may have been cancelled, or still be running.",
        ));
    }

    let value: Value = serde_json::from_slice(&fs::read(path)?)?;
    if let Some(error) = value.get("error") {
        let error = text(error).unwrap_or_else(|| error.to_string());
        return Err(io::Error::other(format!("This run failed: {error}")));
    }

    Ok(value.get("result").cloned().unwrap_or(value))
}

/// A saved run's results. Outputs that have moved since, with their folder or into its
/// unpacked archive, are found there.
pub fn load_result(dir: &Path) -> io::Result<AdapterResult> {
    let mut details = details(dir)?;
    // A saved run may have crossed platforms.
    let recorded_path = |s: &str| {
        if cfg!(windows) {
            PathBuf::from(s)
        } else {
            PathBuf::from(s.replace('\\', "/"))
        }
    };
    let log = details["run_log_dir"].as_str().map(recorded_path);

    let mut files: Vec<PathBuf> = match details["output_files"].as_array() {
        Some(outputs) => outputs
            .iter()
            .filter_map(Value::as_str)
            .map(recorded_path)
            .collect(),
        None => {
            let mut files = Vec::new();
            if let Some(log) = &log {
                shared_adapter::collect_files(&log.join("outputs"), &mut files)?;
            }
            files
        }
    };

    let mut recovery = Recovery {
        directory: dir,
        log,
        unpacked: false,
    };

    // Prefer the chosen copy even when the original run still exists.
    if recovery.log.as_deref() != Some(dir)
        || files.is_empty()
        || files.iter().any(|file| !file.exists())
    {
        files = recovery.files(files)?;
    }
    for key in ["final_geometry", "input_geometry"] {
        if let Some(path) = details[key].as_str().map(recorded_path)
            && let Some(found) = recovery.find(&path)
        {
            details[key] = json!(found);
        }
    }
    files.sort();

    if details["tool_slug"] == "orca"
        && details["energy_hartree"].as_f64() == Some(0.)
        && let Ok(text) = fs::read_to_string(dir.join("input.out"))
        && let Some(total) = super::orca::qmmm_energy(&text)
    {
        details["energy_hartree"] = json!(total);
        details["qmmm_energy_hartree"] = json!(total);
        if let Some(first) = super::orca::initial_qmmm_energy(&text) {
            details["initial_energy_hartree"] = json!(first);
        }
    }

    if details["tool_slug"] == "orca"
        && details["irc_stopped_directions"].is_null()
        && files.iter().any(|path| {
            path.ends_with("input_IRC_F_trj.xyz")
                || path.ends_with("input_IRC_B_trj.xyz")
                || path.ends_with("input_IRC_Full_trj.xyz")
        })
        && let Some(output) = files.iter().find(|path| path.ends_with("input.out"))
        && let Ok(text) = fs::read_to_string(output)
    {
        super::orca::irc::read_status(&text, &mut details);
    }

    // Reopen old COSMO-RS runs without rereading large, unrelated ORCA logs.
    if details["tool_slug"] == "orca"
        && details["solvation_hartree"].is_null()
        && files.iter().any(|path| {
            path.extension().is_some_and(|ext| ext == "orcacosmo")
                || path.ends_with("input_opencosmors_out.json")
        })
        && let Some(output) = files.iter().find(|path| path.ends_with("input.out"))
        && let Ok(text) = fs::read_to_string(output)
    {
        super::orca::read_cosmors(&text, &mut details);
    }

    Ok(AdapterResult {
        archive: dir.join(ARCHIVE),
        directory: dir.to_owned(),
        files,
        details,
    })
}

/// Finds a run's outputs where they are now.
struct Recovery<'a> {
    directory: &'a Path,
    /// Where the run wrote its outputs.
    log: Option<PathBuf>,
    /// Whether the archive was unpacked, if it needed to be.
    unpacked: bool,
}

impl Recovery<'_> {
    /// Where outputs may be now: the run folder, its run log, or its unpacked archive.
    fn roots(&self) -> Vec<PathBuf> {
        let mut roots = vec![self.directory.to_owned()];
        if let Some(name) = self.log.as_deref().and_then(Path::file_name) {
            roots.push(self.directory.join("run_logs").join(name));
        }
        roots.push(self.directory.join(UNPACKED));
        roots.push(self.directory.join(REMOTE));

        roots
    }

    fn unpack(&mut self) {
        if self.unpacked {
            return;
        }
        self.unpacked = true;

        let archive = self.directory.join(ARCHIVE);
        let destination = self.directory.join(UNPACKED);
        if archive.is_file() && !destination.exists() {
            let _ = athanortools::extract_raw_results(&archive, &destination);
        }
    }

    /// Where `path`, as recorded, is now.
    fn find(&mut self, path: &Path) -> Option<PathBuf> {
        let relative = path.strip_prefix(self.log.as_deref()?).ok()?;
        let search = |roots: Vec<PathBuf>| {
            roots
                .into_iter()
                .filter_map(|root| crate::project::experiment::resolve(&root, relative).ok())
                .find(|path| path.is_file())
        };

        search(self.roots()).or_else(|| {
            self.unpack();
            search(self.roots())
        })
    }

    /// `recorded`, where each is now. If none are found, the unpacked outputs.
    fn files(&mut self, recorded: Vec<PathBuf>) -> io::Result<Vec<PathBuf>> {
        let mut files: Vec<PathBuf> = recorded
            .iter()
            .filter_map(|file| {
                self.find(file)
                    .or_else(|| file.is_file().then(|| file.clone()))
            })
            .collect();

        if files.is_empty() {
            self.unpack();
            for root in self.roots() {
                shared_adapter::collect_files(&root.join("outputs"), &mut files)?;
                if !files.is_empty() {
                    break;
                }
            }
        }

        Ok(files)
    }
}

// ---------------------------------------------------------------------------------------------
// Saved inputs
// ---------------------------------------------------------------------------------------------

/// The form saved with a run from parameters.
pub fn params_form(params: &impl Serialize, title: &str) -> Option<Value> {
    let params = serde_json::to_value(params).ok()?;

    Some(json!({ "input_mode": "parameters", "title": title, "params": params }))
}

/// Save the form a run was set up with, to restore it later. Best-effort.
pub fn save_form(directory: &Path, form: Option<&Value>) {
    if let Some(form) = form
        && let Ok(bytes) = serde_json::to_vec_pretty(form)
    {
        let _ = fs::write(directory.join(FORM_FILE), bytes);
    }
}

/// Whether a file in a run folder is an output, rather than the run's own record.
pub fn is_output(path: &Path) -> bool {
    !crate::project::qc::files::is_input(path)
        && path.file_name().is_some_and(|name| {
            name != RESULT_FILE
                && name != FORM_FILE
                && name != crate::project::qc::FILE
                && name != "backend.json"
        })
}

pub(super) fn save_parameter_result(
    directory: PathBuf,
    slug: &str,
    target: Option<&MolTarget>,
    mut details: Value,
) -> io::Result<AdapterResult> {
    let mut files = Vec::new();
    shared_adapter::collect_files(&directory, &mut files)?;
    files.retain(|path| is_output(path));
    files.sort();

    details["tool_slug"] = json!(slug);
    details["input_mode"] = json!("parameters");
    details["run_log_dir"] = json!(directory);
    details["output_files"] = json!(files);
    if let Some(target) = target {
        details["molecule"] = target.to_json();
    }

    fs::write(
        directory.join(RESULT_FILE),
        serde_json::to_vec_pretty(&json!({ "result": details }))?,
    )?;

    Ok(AdapterResult {
        archive: directory.join(ARCHIVE),
        directory,
        files,
        details,
    })
}

/// What a saved run was set up with, to restore its form.
pub struct SavedInput {
    pub directory: PathBuf,
    /// [`FORM_FILE`]. Null for runs from before it was saved.
    pub form: Value,
    /// The run's results. Null if it didn't finish.
    pub details: Value,
    /// Psi4's and PySCF's payload.
    pub submitted: Value,
}

impl SavedInput {
    pub fn read(directory: &Path) -> Self {
        Self {
            directory: directory.to_owned(),
            form: read_json(&directory.join(FORM_FILE)).unwrap_or_default(),
            details: details(directory).unwrap_or_default(),
            submitted: read_json(&directory.join(SUBMITTED_FILE)).unwrap_or_default(),
        }
    }

    pub fn input_mode(&self) -> Option<&str> {
        [&self.form, &self.details, &self.submitted]
            .into_iter()
            .find_map(|value| value["input_mode"].as_str())
    }

    pub fn params<T: DeserializeOwned>(&self) -> Option<T> {
        serde_json::from_value(self.form.get("params")?.clone()).ok()
    }

    /// The molecules the geometry came from.
    pub fn title(&self) -> Option<String> {
        text(&self.form["title"])
            .or_else(|| text(&self.details["molecule"]["ident"]))
            .or_else(|| text(&self.submitted["molecule_name"]))
    }

    pub fn target(&self) -> Option<MolTarget> {
        MolTarget::from_json(&self.details["molecule"])
    }

    pub fn summary(&self) -> &Value {
        &self.details["summary"]
    }

    /// The summary's `key`: one of `options`, by its label.
    pub fn summary_option<T: Copy>(
        &self,
        key: &str,
        options: &[T],
        label: impl Fn(T) -> &'static str,
    ) -> Option<T> {
        let text = self.summary()[key].as_str()?;

        options
            .iter()
            .copied()
            .find(|&option| label(option) == text)
    }

    /// The summary's charge and multiplicity.
    pub fn charge_multiplicity(&self) -> (i32, u32) {
        let summary = self.summary();

        (
            summary["charge"].as_i64().unwrap_or(0) as i32,
            summary["multiplicity"].as_u64().unwrap_or(1) as u32,
        )
    }

    /// The summary's solvation, e.g. `ALPB (water)`, as the model's label and the solvent.
    pub fn solvation(&self) -> Option<(&str, &str)> {
        let (model, solvent) = self.summary()["solvation"].as_str()?.split_once(" (")?;

        Some((model, solvent.strip_suffix(')')?))
    }

    pub fn file(&self, name: &str) -> Option<String> {
        fs::read_to_string(self.directory.join(name)).ok()
    }

    /// The rows of the first of these XYZ files that's valid.
    pub fn geometry(&self, names: &[&str]) -> Option<String> {
        names.iter().find_map(|name| xyz_rows(&self.file(name)?))
    }
}

/// An XYZ file's first frame, as rows of element, then x, y, z.
pub fn xyz_rows(xyz: &str) -> Option<String> {
    let mut lines = xyz.lines();
    let count: usize = lines.next()?.trim().parse().ok().filter(|&n| n > 0)?;
    let rows: Vec<&str> = lines.skip(1).take(count).map(str::trim).collect();

    (rows.len() == count && rows.iter().all(|row| row.split_whitespace().count() >= 4))
        .then(|| rows.join("\n"))
}
