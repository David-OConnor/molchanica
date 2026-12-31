//! Portable project and run folders.

use std::{
    collections::{BTreeSet, HashSet},
    fs::{self, File},
    io::{self, Read, Seek, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use graphics::Scene;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use zip::{ZipWriter, write::SimpleFileOptions};

use super::{Kind, Run};
use crate::{md::trajectory::TrajectorySource, project, selection::expression, state::State};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn extension(path: &Path) -> &str {
    path.extension()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or("bin")
}

pub(crate) fn original_path(i: usize, path: &Path) -> PathBuf {
    format!("inputs/{:04}/original.{}", i + 1, extension(path)).into()
}

pub(crate) fn wavefunction_path(i: usize) -> String {
    format!("results/wavefunction-{}.molden", i + 1)
}

fn replay(run: &Run) -> &'static str {
    match run.kind {
        Kind::Quantum => {
            "Use File → Open run folders. Select this folder, review the restored job setup and run it with the recorded backend."
        }
        Kind::Dynamics if run.backend == "orca" => {
            "Use the recorded ORCA version to run input.inp in a working copy of this folder."
        }
        Kind::Dynamics => {
            "In Molecular dynamics, choose Open MD run, select this folder, check the restored settings and choose Run."
        }
        Kind::FrameAnalysis => {
            "Open each frame folder with File → Open run folders. Compare the recalculated energies with results.tsv."
        }
        Kind::LogP => {
            "Select View saved geometry for this result in the Project Table. Choose Calc LogP (Q chem) in the sidebar. Compare with logp.json."
        }
        Kind::Energy => {
            "In the Project Table, select this result and choose Rerun energy. This uses the saved placement in geometry.xyz."
        }
        Kind::Pocket => {
            "Inspect the workflow settings and rerun the stage input decks in order with the recorded ORCA version."
        }
        Kind::Tool => {
            "Use submitted-form.json with the corresponding bio_tools adapter and the recorded backend."
        }
    }
}

pub(crate) struct Bundle {
    project: File,
    files: Vec<(String, Arc<[u8]>)>,
    folders: Vec<PathBuf>,
    trajectories: Vec<(String, PathBuf)>,
    manifest: Value,
    warnings: Vec<String>,
    notes: String,
}

impl Bundle {
    pub fn capture(state: &State, scene: &Scene, included: &HashSet<PathBuf>) -> io::Result<Self> {
        let title = state
            .project
            .as_ref()
            .map(|p| p.display_name())
            .unwrap_or_else(|| "Untitled experiment".into());
        let mut warnings = Vec::new();
        let mut notes = format!(
            "{}\nMolchanica {VERSION}\n\nExtract the whole ZIP. Open project.mcproj in Molchanica for the saved scene and Project Table. Use a working copy of the files for reruns. Install the listed backend versions and any required data separately. Results may vary with hardware and random seeds.\n\nStructures\n",
            title
        );
        let mut files = Vec::new();
        let mut molecules = Vec::new();
        for (i, (kind, _, mol)) in expression::objects(state).into_iter().enumerate() {
            let m = mol.common();
            let name = mol.name();
            let current = format!("inputs/{:04}/scene.xyz", i + 1);
            let mut xyz = format!("{}\n{}\n", m.atoms.len(), name.replace(['\r', '\n'], " "));
            for (atom, p) in m.atoms.iter().zip(&m.atom_posits) {
                use std::fmt::Write;

                writeln!(xyz, "{} {} {} {}", atom.element.to_letter(), p.x, p.y, p.z).unwrap();
            }
            files.push((current.clone(), Arc::from(xyz.into_bytes())));
            let original = m.path.as_ref().and_then(|path| {
                let bytes = state.experiment.originals.get(path)?;
                let entry = original_path(i, path).to_string_lossy().into_owned();
                files.push((entry.clone(), bytes.clone()));

                Some(entry)
            });
            if original.is_none() && m.path.is_some() {
                warnings.push(format!("{name} has no captured source file. Only scene coordinates and the project structure are available."));
            }
            notes.push_str(&format!(
                "\n- {name} ({kind}, {} atoms) — {current}",
                m.atoms.len()
            ));
            if let Some(path) = &original {
                notes.push_str(&format!(" · imported file {path}"));
            }
            molecules.push(json!({
                "name": name, "id": m.ident, "kind": kind.to_string(), "atoms": m.atoms.len(),
                "source_filename": m.path.as_ref().and_then(|p| p.file_name()).map(|s| s.to_string_lossy()),
                "original": original, "coordinates_angstrom": current, "metadata": m.metadata,
                "md_copies": m.selected_for_md,
            }));
        }

        for (i, item) in state.wavefunctions.iter().enumerate() {
            files.push((wavefunction_path(i), Arc::from(item.source.as_bytes())));
        }
        for (i, set) in state.small_mol_topologies.iter().enumerate() {
            let mut data = Vec::new();
            set.to_mol2_set()?.write_to(&mut data)?;
            files.push((format!("inputs/conformers-{}.mol2c", i + 1), data.into()));
        }

        let mut citations = BTreeSet::from([format!(
            "Molchanica {VERSION}  https://github.com/David-OConnor/molchanica"
        )]);
        let mut folders = Vec::new();
        let mut runs = Vec::new();
        notes.push_str("\n\nCalculations\n");
        for source in &state.experiment.runs {
            if !included.contains(&source.directory) {
                continue;
            }

            let mut run = source.clone();
            let slug = &run.backend;
            if slug.is_empty()
                || !slug
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            {
                return Err(project::invalid("Invalid backend name"));
            }

            let folder = format!("runs/{slug}/{:04}", runs.len() + 1);
            if run.version.is_none() {
                warnings.push(format!("{folder} has no recorded {slug} version."));
            }
            if run.kind == Kind::Quantum
                && ![
                    "form.json",
                    "submitted-form.json",
                    "input.inp",
                    "calculation.toml",
                ]
                .iter()
                .any(|f| source.directory.join(f).is_file())
            {
                warnings.push(format!("{folder} has no saved job form or input deck. Check the output log before rerunning."));
            }
            if matches!(run.kind, Kind::Quantum | Kind::Tool)
                && !source.directory.join("result.json").is_file()
            {
                warnings.push(format!(
                    "{folder} lacks result.json. Some results may be unavailable when reopened."
                ));
            }

            let md_inputs = project::MdInputs::file_name(&source.directory);
            if run.backend == "dynamics" && md_inputs.is_none() {
                warnings.push(format!("{folder} lacks the native MD input snapshot."));
            }

            notes.push_str(&format!(
                "\n{folder} · {} · {} · {}\n{}\n",
                run.name,
                run.kind.label(),
                run.citation(),
                replay(&run)
            ));
            let records = [
                "form.json",
                "submitted-form.json",
                "input.inp",
                "calculation.toml",
                "result.json",
                "energy.json",
                "logp.json",
                "results.tsv",
            ]
            .into_iter()
            .filter(|f| source.directory.join(f).is_file())
            .chain(md_inputs)
            .collect::<Vec<_>>();
            if !records.is_empty() {
                notes.push_str(&format!(
                    "Files in this folder include {}\n",
                    records.join(", ")
                ));
            }
            if let Some(energy) = run.properties.get("energy_hartree") {
                notes.push_str(&format!("Energy {energy} Eh\n"));
            }
            if let Some(energy) = run.properties.get("Potential (kcal/mol)") {
                notes.push_str(&format!("Potential energy {energy} kcal/mol\n"));
            }
            citations.insert(run.citation());
            folders.push(source.directory.clone());
            if let Some(path) = &run.geometry {
                let relative = PathBuf::from(path.to_string_lossy().replace('\\', "/"));
                if !super::resolve(&source.directory, &relative)?.is_file() {
                    warnings.push(format!(
                        "{folder} lacks the recorded geometry {}",
                        relative.display()
                    ));
                }
                run.geometry = Some(relative);
            }
            run.directory = folder.into();
            runs.push(run);
        }
        let omitted = state.experiment.runs.len() - runs.len();
        if omitted > 0 {
            notes.push_str(&format!(
                "\nCalculation folders omitted at export: {omitted}\n"
            ));
        }
        if runs.is_empty() {
            notes.push_str("\nNo calculation folders included.\n");
        }

        let mut trajectories = Vec::new();
        let mut trajectory_info = Vec::new();
        for t in &state.trajectories {
            if let TrajectorySource::File(path) = &t.source
                && included.contains(path)
                && !folders.iter().any(|dir| path.starts_with(dir))
            {
                let file = format!(
                    "results/trajectory-{}.{}",
                    trajectories.len() + 1,
                    extension(path)
                );
                notes.push_str(&format!(
                    "\nOpen {file} with File → Open for {} ({} frames).\n",
                    t.display_name, t.num_frames
                ));
                trajectory_info.push(json!({
                    "name": t.display_name, "path": file, "frames": t.num_frames, "atoms": t.num_atoms, "dt_ps": t.dt,
                }));
                trajectories.push((file, path.clone()));
            }
        }

        let md = &state.to_save.md;
        let settings = json!({
            "description": "Workspace settings at export. Use the input files in each run folder for the calculation settings.",
            "pH": state.to_save.ph, "md_backend": md.backend.to_string(), "steps": md.num_steps,
            "dt_ps": md.dt, "temperature_K": md.config.temp_target, "integrator": format!("{:?}", md.config.integrator),
            "force_field": format!("{:?}", md.config.ff_family),
        });
        files.push((
            "settings.json".into(),
            serde_json::to_vec_pretty(&settings)?.into(),
        ));
        let citations: Vec<_> = citations.into_iter().collect();
        files.push((
            "citations.txt".into(),
            format!("{}\n", citations.join("\n")).into_bytes().into(),
        ));
        let mut project = tempfile::tempfile()?;
        project::encode_snapshot(state, scene, &mut project, Some(&runs))?;
        project.rewind()?;
        let manifest = json!({
            "schema": "molchanica-experiment-1", "name": title, "project": "project.mcproj",
            "exported_utc": chrono::Utc::now().to_rfc3339(),
            "exporter": {"molchanica": VERSION, "bio_tools": env!("MC_VERSION_bio_tools"), "os": std::env::consts::OS, "arch": std::env::consts::ARCH},
            "settings": "settings.json", "structures": molecules, "runs": runs, "citations": citations,
            "omitted_runs": omitted,
            "trajectories": trajectory_info,
            "embedded_trajectory_frames": state.volatile.md_local.viewer.snapshots.len(),
        });

        Ok(Self {
            project,
            files,
            folders,
            trajectories,
            manifest,
            warnings,
            notes,
        })
    }

    pub fn write(mut self, destination: &Path) -> io::Result<usize> {
        if !destination
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
        {
            return Err(project::invalid("Choose a .zip destination"));
        }

        let destination = std::path::absolute(destination)?;
        let parent = destination
            .parent()
            .ok_or_else(|| project::invalid("Missing ZIP destination"))?;
        let root = parent.canonicalize()?;
        if self
            .folders
            .iter()
            .any(|dir| dir.canonicalize().is_ok_and(|dir| root.starts_with(dir)))
        {
            return Err(project::invalid(
                "Save the archive outside the included run folders",
            ));
        }

        let temp = tempfile::NamedTempFile::new_in(parent)?;
        let mut archive = Writer {
            zip: ZipWriter::new(temp),
            inventory: Vec::new(),
        };
        archive.add("project.mcproj", self.project)?;
        for (name, bytes) in self.files {
            archive.add(&name, bytes.as_ref())?;
        }
        for (name, path) in &self.trajectories {
            archive.add(name, File::open(path)?)?;
        }
        for (i, dir) in self.folders.iter().enumerate() {
            let prefix = self.manifest["runs"][i]["directory"].as_str().unwrap();
            let before = archive.inventory.len();
            archive
                .folder(dir, prefix, &mut self.warnings, 0)
                .map_err(|e| io::Error::other(format!("{}: {e}", dir.display())))?;
            if before == archive.inventory.len() {
                return Err(project::invalid(format!(
                    "Empty run folder {}",
                    dir.display()
                )));
            }
        }

        self.notes.push_str("\nSee settings.json for workspace settings and citations.txt for references. Each run folder contains its saved inputs and outputs. The file list and SHA-256 checksums are in manifest.json.\n");
        if !self.warnings.is_empty() {
            self.notes.push_str("\nLimitations\n");
            for warning in &self.warnings {
                self.notes.push_str(&format!("\n- {warning}"));
            }
        }
        self.notes.push('\n');
        archive.add("MANIFEST.txt", self.notes.as_bytes())?;
        self.manifest["warnings"] = json!(self.warnings);
        self.manifest["files"] = Value::Array(std::mem::take(&mut archive.inventory));
        archive.add(
            "manifest.json",
            serde_json::to_vec_pretty(&self.manifest)?.as_slice(),
        )?;
        let temp = archive.zip.finish()?;
        temp.as_file().sync_all()?;
        temp.persist(destination)?;

        Ok(self.warnings.len())
    }
}

struct Writer {
    zip: ZipWriter<tempfile::NamedTempFile>,
    inventory: Vec<Value>,
}

impl Writer {
    fn add(&mut self, name: &str, mut input: impl Read) -> io::Result<()> {
        self.zip
            .start_file(name, SimpleFileOptions::default().large_file(true))?;
        let mut hash = Sha256::new();
        let mut buffer = [0; 65536];
        let mut size = 0u64;
        loop {
            let n = input.read(&mut buffer)?;
            if n == 0 {
                break;
            }

            self.zip.write_all(&buffer[..n])?;
            hash.update(&buffer[..n]);
            size += n as u64;
        }
        let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        self.inventory
            .push(json!({"path": name, "bytes": size, "sha256": digest}));

        Ok(())
    }

    fn folder(
        &mut self,
        dir: &Path,
        prefix: &str,
        warnings: &mut Vec<String>,
        depth: usize,
    ) -> io::Result<()> {
        if depth > 40 || !fs::symlink_metadata(dir)?.is_dir() {
            return Err(project::invalid("Invalid run directory"));
        }

        let mut entries = fs::read_dir(dir)?.collect::<io::Result<Vec<_>>>()?;
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| project::invalid("Non-UTF-8 filename"))?;
            let relative = format!("{prefix}/{name}");
            let kind = entry.file_type()?;
            if name.contains(['\\', ':'])
                || name.chars().any(char::is_control)
                || name == ".git"
                || name == ".env"
                || kind.is_symlink()
            {
                warnings.push(format!("Skipped {relative}"));
                continue;
            }

            if kind.is_dir() {
                self.folder(&entry.path(), &relative, warnings, depth + 1)?;
            } else if kind.is_file() {
                self.add(&relative, File::open(entry.path())?)?;
            }
        }

        Ok(())
    }
}
