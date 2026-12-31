//! Project inputs and calculation records.

pub(crate) mod archive;

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

use bincode::Decode;
use dynamics::{MdConfig, MolDynamics, snapshot::SnapshotEnergyData};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    external_tools::{Tool, shared_adapter::AdapterResult},
    md::{MdBackend, get_mols_sel_for_md, viewer::SnapshotViewer},
    quantum_chem::runs::{MolTarget, create_results_dir, tool_for_slug},
    state::State,
};

pub(crate) fn resolve(root: &Path, relative: &Path) -> std::io::Result<PathBuf> {
    if relative.as_os_str().is_empty()
        || relative
            .components()
            .any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        return Err(super::invalid("Invalid experiment path"));
    }

    Ok(root.join(relative))
}

#[derive(Default, Decode)]
pub(crate) struct Experiment {
    pub originals: HashMap<PathBuf, Arc<[u8]>>,
    pub runs: Vec<Run>,
}

impl Experiment {
    pub fn remember_input(&mut self, path: &Path) {
        if !self.originals.contains_key(path)
            && let Ok(bytes) = fs::read(path)
        {
            self.originals.insert(path.to_owned(), bytes.into());
        }
    }

    pub fn add(&mut self, run: Run) {
        if let Some(old) = self.runs.iter_mut().find(|old| {
            old.directory == run.directory
                || (old.directory.file_name() == run.directory.file_name()
                    && old
                        .directory
                        .canonicalize()
                        .is_ok_and(|path| path == run.directory))
        }) {
            *old = run;
        } else {
            self.runs.push(run);
        }
    }

    pub fn add_md(&mut self, directory: &Path, backend: MdBackend, name: String) {
        let slug = match backend {
            MdBackend::Dynamics => "dynamics",
            MdBackend::Gromacs => "gromacs",
            MdBackend::xTb => "xtb",
            MdBackend::Gxtb => "gxtb",
            MdBackend::Orca => "orca",
        };

        self.add(Run::new(Kind::Dynamics, directory, slug, name));
    }
}

#[derive(Clone, Copy, PartialEq, Decode, Serialize, Deserialize)]
pub(crate) enum Kind {
    Quantum,
    Dynamics,
    Tool,
    Pocket,
    FrameAnalysis,
    Energy,
    LogP,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Quantum => "Quantum chemistry",
            Self::Dynamics => "Dynamics",
            Self::Tool => "Tool result",
            Self::Pocket => "Pocket reaction",
            Self::FrameAnalysis => "Trajectory analysis",
            Self::Energy => "Potential energy",
            Self::LogP => "LogP",
        }
    }
}

#[derive(Clone, Decode, Serialize, Deserialize)]
pub(crate) struct Run {
    pub kind: Kind,
    pub directory: PathBuf,
    pub name: String,
    pub backend: String,
    pub version: Option<String>,
    pub properties: BTreeMap<String, String>,
    #[serde(skip)]
    pub target: Option<String>,
    pub geometry: Option<PathBuf>,
}

impl Run {
    pub fn new(kind: Kind, directory: &Path, backend: &str, name: String) -> Self {
        let directory = fs::canonicalize(directory).unwrap_or_else(|_| directory.to_owned());
        let version = recorded_version(&directory, backend);

        Self {
            kind,
            directory,
            name,
            backend: backend.into(),
            version,
            properties: Default::default(),
            target: None,
            geometry: None,
        }
    }

    pub fn from_result(tool: Tool, result: &AdapterResult, quantum: bool) -> Self {
        let dir = &result.directory;
        let details = &result.details;
        let kind = if quantum { Kind::Quantum } else { Kind::Tool };
        let name = details["molecule"]["ident"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| {
                let bytes = fs::read(dir.join("form.json")).ok()?;
                let form: Value = serde_json::from_slice(&bytes).ok()?;

                Some(form["title"].as_str()?.to_owned())
            })
            .unwrap_or_else(|| {
                dir.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            });
        let mut run = Self::new(kind, dir, tool.spec().catalog_slug, name);
        run.target =
            MolTarget::from_json(&details["molecule"]).map(|_| details["molecule"].to_string());

        for key in [
            "backend_version",
            "tool_version",
            "xtb_version",
            "orca_version",
        ] {
            if let Some(v) = details[key].as_str().filter(|v| !v.trim().is_empty()) {
                run.version = Some(v.to_owned());
                break;
            }
        }

        for object in [&details["summary"], details] {
            if let Some(fields) = object.as_object() {
                for (key, value) in fields {
                    let text = match value {
                        Value::Number(_) | Value::Bool(_) => value.to_string(),
                        Value::String(s) if s.len() < 160 && !s.contains(['\n', '/', '\\']) => {
                            s.clone()
                        }
                        _ => continue,
                    };
                    if !text.is_empty()
                        && !matches!(key.as_str(), "tool_slug" | "stdout" | "stderr")
                    {
                        run.properties.insert(key.clone(), text);
                    }
                }
            }
        }

        run.geometry = ["final_geometry", "input_geometry"]
            .iter()
            .filter_map(|key| details[key].as_str())
            .map(Path::new)
            .chain(result.files.iter().map(PathBuf::as_path))
            .filter(|p| {
                p.extension().is_some_and(|ext| {
                    matches!(
                        ext.to_str(),
                        Some("xyz" | "sdf" | "mol" | "mol2" | "cif" | "pdbqt")
                    )
                })
            })
            .find_map(|p| p.strip_prefix(dir).ok().map(Path::to_owned))
            .or_else(|| {
                ["geometry.xyz", "input.xyz"]
                    .into_iter()
                    .find(|p| dir.join(p).is_file())
                    .map(PathBuf::from)
            });

        run
    }

    pub fn backend_name(&self) -> &str {
        if self.backend == "dynamics" {
            return "Dynamics";
        }

        tool_for_slug(&self.backend).map_or(&self.backend, |t| t.spec().name())
    }

    pub fn citation(&self) -> String {
        let url = if self.backend == "dynamics" {
            "https://crates.io/crates/dynamics"
        } else if let Some(tool) = tool_for_slug(&self.backend) {
            tool.spec()
                .catalog()
                .and_then(|c| c.spec.paper_url)
                .unwrap_or_else(|| tool.spec().url())
        } else {
            ""
        };

        let mut citation = format!(
            "{} {}  {url}",
            self.backend_name(),
            self.version.as_deref().unwrap_or("(version unrecorded)")
        );
        if self.backend == "axtb" || self.version.as_deref().is_some_and(|v| v.contains("(axtb")) {
            let gxtb = self
                .properties
                .get("method")
                .is_some_and(|v| v.to_ascii_lowercase().contains("g-xtb"))
                || self
                    .version
                    .as_deref()
                    .is_some_and(|v| v.contains("(axtb-gxtb") && self.backend == "dynamics");
            let method = if gxtb { Tool::Gxtb } else { Tool::Xtb };
            if let Some(paper) = method.spec().catalog().and_then(|c| c.spec.paper_url) {
                citation.push_str(&format!("  {}  {paper}", method.spec().name()));
            }
        }

        citation
    }
}

pub(crate) fn save_energy(
    state: &State,
    mols: &[MolDynamics],
    energy: &SnapshotEnergyData,
) -> std::io::Result<Run> {
    use std::fmt::Write;

    let dir = create_results_dir("energy")?;
    let inputs = get_mols_sel_for_md(state);
    let mut viewer = SnapshotViewer::default();
    viewer.add_mol_set(&inputs, 0);
    // Match the single-point settings used by dynamics::compute_energy_snapshot.
    let config = MdConfig {
        integrator: dynamics::Integrator::VerletVelocity { thermostat: None },
        hydrogen_constraint: dynamics::HydrogenConstraint::Flexible,
        max_init_relaxation_iters: None,
        solvent: dynamics::Solvent::None,
        snapshot_handlers: dynamics::snapshot::SnapshotHandlers {
            memory: Some(1),
            ..Default::default()
        },
        ..MdConfig::for_family(state.force_fields.family)
    };
    super::save_md_inputs(state, &viewer.mol_sets[0], &config, &dir)?;
    record_dynamics(&dir, config.ff_family);

    let name = inputs
        .iter()
        .map(|(_, m, _)| m.ident.as_str())
        .collect::<Vec<_>>()
        .join(" + ");
    let mut run = Run::new(Kind::Energy, &dir, "dynamics", name);
    run.properties = BTreeMap::from([
        (
            "Potential (kcal/mol)".into(),
            energy.energy_potential.to_string(),
        ),
        (
            "Nonbonded (kcal/mol)".into(),
            energy.energy_potential_nonbonded.to_string(),
        ),
        (
            "Bonded (kcal/mol)".into(),
            energy.energy_potential_bonded.to_string(),
        ),
        ("Force field".into(), format!("{:?}", config.ff_family)),
        (
            "Static peptide".into(),
            state.ui.md.peptide_static.to_string(),
        ),
        (
            "Near ligands only".into(),
            state.ui.md.peptide_only_near_ligs.to_string(),
        ),
    ]);
    fs::write(
        dir.join("energy.json"),
        serde_json::to_vec_pretty(&run.properties)?,
    )?;

    let count: usize = mols.iter().map(|m| m.atoms.len()).sum();
    let mut xyz = format!("{count}\nPotential energy input\n");
    for mol in mols {
        for (i, atom) in mol.atoms.iter().enumerate() {
            let p = mol
                .atom_posits
                .as_ref()
                .map_or(atom.posit, |positions| positions[i]);
            writeln!(xyz, "{} {} {} {}", atom.element.to_letter(), p.x, p.y, p.z).unwrap();
        }
    }
    fs::write(dir.join("geometry.xyz"), xyz)?;
    run.geometry = Some("geometry.xyz".into());

    Ok(run)
}

pub(crate) fn record_dynamics(dir: &Path, family: dynamics::ForceFieldFamily) {
    let library = match family {
        dynamics::ForceFieldFamily::Gfn2Native => concat!("axtb ", env!("MC_VERSION_axtb")),
        dynamics::ForceFieldFamily::GxtbNative => {
            concat!("axtb-gxtb ", env!("MC_VERSION_axtb-gxtb"))
        }
        dynamics::ForceFieldFamily::GfnffNative => {
            concat!("axtb-gfnff ", env!("MC_VERSION_axtb-gfnff"))
        }
        _ => return record_native(dir, "dynamics"),
    };
    let version = format!("{} ({library})", env!("MC_VERSION_dynamics"));

    record_version(dir, "dynamics", &version);
}

/// Record linked library versions at calculation time.
pub(crate) fn record_native(dir: &Path, slug: &str) {
    let version = match slug {
        "hartree" => env!("MC_VERSION_hartree"),
        "axtb" => concat!(
            env!("MC_VERSION_axtb"),
            " (axtb-gxtb ",
            env!("MC_VERSION_axtb-gxtb"),
            ")"
        ),
        "dynamics" => env!("MC_VERSION_dynamics"),
        #[cfg(feature = "rustiq")]
        "rustiq" => env!("MC_VERSION_rustiq-chem-core"),
        _ => return,
    };

    record_version(dir, slug, version);
}

pub(crate) fn record_version(dir: &Path, slug: &str, version: &str) {
    let data = serde_json::json!({
        "backend": slug, "version": version,
        "molchanica": env!("CARGO_PKG_VERSION"), "bio_tools": env!("MC_VERSION_bio_tools"),
    });

    if let Err(e) = fs::write(dir.join("backend.json"), data.to_string()) {
        eprintln!("Could not save {slug} version: {e}");
    }
}

pub(crate) fn recorded_version(dir: &Path, backend: &str) -> Option<String> {
    if let Ok(bytes) = fs::read(dir.join("backend.json"))
        && let Ok(data) = serde_json::from_slice::<Value>(&bytes)
        && data["backend"] == backend
        && let Some(version) = data["version"].as_str()
    {
        return Some(version.to_owned());
    }

    let (logs, marker): (&[&str], &str) = match backend {
        "orca" => (&["input.out"], "Program Version"),
        "xtb" | "gxtb" => (&["xtb.out", "stdout.log"], "xtb version"),
        "gromacs" => (&["md.log", "gromacs.log", "mdrun.log"], "GROMACS version:"),
        "hartree" => (&["hartree.out"], "Hartree "),
        _ => return None,
    };

    for file in logs {
        let Ok(input) = fs::File::open(dir.join(file)) else {
            continue;
        };
        let mut bytes = Vec::new();
        input.take(128 * 1024).read_to_end(&mut bytes).ok()?;
        let text = String::from_utf8_lossy(&bytes);

        if let Some(token) = text.lines().find_map(|line| {
            let (_, tail) = line.split_once(marker)?;

            tail.split_whitespace()
                .next()
                .filter(|v| v.contains('.') && v.chars().any(|c| c.is_ascii_digit()))
        }) {
            return Some(token.trim_end_matches(',').to_owned());
        }
    }

    None
}
