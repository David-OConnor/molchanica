use std::{
    collections::HashSet,
    fs,
    io::{self, BufRead},
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

use bio_files::{
    AtomGeneric, FrameSlice,
    gromacs::{
        GromacsTopology, MdpParams, OutputEnergy,
        gro::Gro,
        top_parse::{TopAtomType, TopMoleculeType},
    },
    xtb::{
        MD_RESTART_INPUT, XtbMdMethod, XtbMdOptions, XtbOptimizer, XtbSolvent, XtbSolventModel,
        read_trajectory_stepped,
    },
    xyz::Xyz,
};
use dynamics::{ForceFieldFamily, Integrator, MdConfig, snapshot::Snapshot};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{Atom, Bond, MolType, common::MoleculeCommon};
use na_seq::Element;

use super::{
    MdBackend,
    trajectory::{
        AutoLoad, LoadKind, Trajectory, load_summary, posits_frame_bytes, xtb_frame_bytes,
    },
    viewer::{self, SnapshotViewer, ViewerMolSet, ViewerMolecule},
};
use crate::{
    cam::{VIEW_DIR_FRONT, reset_camera},
    project::{MD_INPUTS_FILE, MD_MOLECULE_SET_FILE, MdInputs, load_md_mol_set},
    state::State,
    util::{handle_err, handle_success},
};

pub const OUTPUT_DIR: &str = "md_out";
const TRAJECTORIES: &[&str] = &["trr", "xtc", "dcd"];

pub struct RecentRun {
    pub directory: PathBuf,
    pub legacy: Option<String>,
    pub name: String,
    modified: SystemTime,
}

#[derive(Clone)]
pub enum RunInputs {
    Gromacs(Box<crate::md::gromacs::Setup>),
    Xtb {
        method: XtbMdMethod,
        geometry: Vec<AtomGeneric>,
        mols: Vec<(dynamics::FfMolType, MoleculeCommon, usize)>,
    },
}

impl RunInputs {
    pub fn backend(&self) -> MdBackend {
        match self {
            Self::Gromacs(_) => MdBackend::Gromacs,
            Self::Xtb { method, .. } => xtb_backend(*method),
        }
    }
}

fn xtb_backend(method: XtbMdMethod) -> MdBackend {
    match method {
        XtbMdMethod::Gxtb => MdBackend::Gxtb,
        _ => MdBackend::xTb,
    }
}

pub fn running(state: &State) -> bool {
    let md = &state.volatile.md_local;
    md.running()
        || md.launching
        || state.volatile.thread_receivers.xtb_md.is_some()
        || state.volatile.thread_receivers.orca_md.is_some()
        || state.volatile.thread_receivers.gromacs_md_avail.is_some()
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .collect();
    files.sort();

    files
}

fn named(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names
        .iter()
        .map(|name| dir.join(name))
        .find(|path| path.is_file())
}

fn extension(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case(ext))
}

fn topology_path(path: &Path) -> Option<PathBuf> {
    let dir = path.parent()?;
    let same_stem = path.with_extension("top");
    if same_stem.is_file() {
        return Some(same_stem);
    }

    named(dir, &["topo.top", "topol.top"]).or_else(|| {
        let mut candidates = files(dir)
            .into_iter()
            .filter(|p| p.is_file() && extension(p, "top"));
        let only = candidates.next()?;

        candidates.next().is_none().then_some(only)
    })
}

fn production_file(path: &Path) -> bool {
    let name = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    !matches!(
        name.as_str(),
        "em" | "ions" | "minim" | "minimize" | "energy_minimization"
    ) && !name.starts_with("em_")
        && !name.starts_with("ions_")
}

fn trajectory_files(dir: &Path) -> Vec<PathBuf> {
    let files = files(dir);
    let mut result = Vec::new();
    for ext in TRAJECTORIES {
        let path = dir.join(format!("traj.{ext}"));
        if path.is_file() {
            result.push(path);
        }
    }
    for path in files {
        if path.is_file()
            && TRAJECTORIES.iter().any(|ext| extension(&path, ext))
            && production_file(&path)
            && !result.contains(&path)
        {
            result.push(path);
        }
    }

    result
}

fn run_entry(dir: PathBuf) -> Option<RecentRun> {
    let path = named(&dir, &["xtb.trj"])
        .or_else(|| trajectory_files(&dir).into_iter().next())
        .or_else(|| named(&dir, &["confout.gro"]))?;
    let modified = path.metadata().ok()?.modified().ok()?;
    let name = dir.file_name()?.to_string_lossy().into_owned();

    Some(RecentRun {
        directory: dir,
        legacy: None,
        name,
        modified,
    })
}

pub fn recent(opened: &[PathBuf]) -> Vec<RecentRun> {
    let root = Path::new(OUTPUT_DIR);
    let entries = files(root);
    let mut result: Vec<_> = entries
        .iter()
        .filter(|path| path.is_dir())
        .cloned()
        .filter_map(run_entry)
        .collect();

    for path in &entries {
        let Some(index) = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| stem.strip_prefix("traj_"))
            .filter(|index| index.parse::<usize>().is_ok())
        else {
            continue;
        };
        if !TRAJECTORIES.iter().any(|ext| extension(path, ext))
            || result
                .iter()
                .any(|run| run.legacy.as_deref() == Some(index))
        {
            continue;
        }
        let name = if root.join(format!("traj_{index}.gro")).is_file() {
            format!("Dynamics {index}")
        } else if root.join(format!("mols_in_{index}.gro")).is_file()
            && !result
                .iter()
                .any(|run| run.directory == root.join(format!("gromacs_{index}")))
        {
            format!("GROMACS {index}")
        } else {
            continue;
        };
        let modified = path
            .metadata()
            .and_then(|md| md.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        result.push(RecentRun {
            directory: root.to_owned(),
            legacy: Some(index.into()),
            name,
            modified,
        });
    }

    result.sort_by(|a, b| b.modified.cmp(&a.modified).then(a.name.cmp(&b.name)));
    for dir in opened.iter().rev() {
        if !result
            .iter()
            .any(|run| run.directory.canonicalize().ok().as_ref() == Some(dir))
            && let Some(run) = run_entry(dir.clone())
        {
            result.insert(0, run);
        }
    }

    result
}

struct LoadedRun {
    backend: MdBackend,
    trajectory: Trajectory,
    snapshots: Vec<Arc<Snapshot>>,
    mol_set: ViewerMolSet,
    config: Option<(MdConfig, u32, f32)>,
    inputs: Option<RunInputs>,
    native_inputs: Option<MdInputs>,
    xtb_options: Option<XtbSettings>,
    /// What was loaded into memory, for the Out section.
    load_info: String,
}

struct XtbSettings {
    method: XtbMdMethod,
    charge: Option<f64>,
    solvent: Option<XtbSolvent>,
    options: XtbMdOptions,
}

pub fn open(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    dir: &Path,
    legacy: Option<&str>,
) {
    if running(state) {
        handle_err(
            &mut state.ui,
            "Wait for the active MD run to finish.".into(),
        );

        return;
    }

    let max_gb = state.to_save.md.max_traj_auto_load_gb;
    let result = dir.canonicalize().and_then(|dir| {
        let run = load(&dir, legacy, max_gb)?;
        let backend = run.backend;
        let name = run.trajectory.display_name.clone();
        let message = run.install(state, scene, updates, &dir)?;

        // Legacy trajectories share a directory with unrelated runs.
        if legacy.is_none() {
            state.experiment.add_md(&dir, backend, name);
        }

        Ok(message)
    });
    match result {
        Ok(message) => {
            if legacy.is_none()
                && let Ok(dir) = dir.canonicalize()
                && !Path::new(OUTPUT_DIR)
                    .canonicalize()
                    .is_ok_and(|root| dir.parent() == Some(&root))
            {
                let recent = &mut state.to_save.recent_md_runs;
                recent.retain(|path| path != &dir);
                recent.insert(0, dir);
                recent.truncate(30);
                state.to_save.save_flag = true;
            }
            handle_success(&mut state.ui, message);
        }
        Err(error) => handle_err(&mut state.ui, format!("Could not open MD run: {error}")),
    }
}

/// `max_gb`: The max trajectory auto load size.
fn load(dir: &Path, legacy: Option<&str>, max_gb: f32) -> io::Result<LoadedRun> {
    if legacy.is_none() && dir == Path::new(OUTPUT_DIR).canonicalize().unwrap_or_default() {
        return Err(io::Error::other(
            "Choose an individual run folder or pick a run from Recent MD runs.",
        ));
    }
    if legacy.is_none() && dir.join("xtb.trj").is_file() {
        return load_xtb(dir, max_gb);
    }

    let (paths, structures, backend) = if let Some(index) = legacy {
        let dynamics_gro = dir.join(format!("traj_{index}.gro"));
        let dynamics = dynamics_gro.is_file();
        let gro = if dynamics {
            dynamics_gro
        } else {
            dir.join(format!("mols_in_{index}.gro"))
        };
        let paths = TRAJECTORIES
            .iter()
            .map(|ext| dir.join(format!("traj_{index}.{ext}")))
            .filter(|path| path.is_file())
            .collect();
        (
            paths,
            vec![gro],
            if dynamics {
                MdBackend::Dynamics
            } else {
                MdBackend::Gromacs
            },
        )
    } else {
        let is_dynamics = dir.join(MD_INPUTS_FILE).is_file()
            || dir
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .starts_with("dynamics_");
        let preferred = [
            "em.gro",
            "ionized.gro",
            "mols_in_solvated.gro",
            "conf.gro",
            "confout.gro",
        ];
        let mut structures: Vec<_> = preferred
            .iter()
            .map(|name| dir.join(name))
            .filter(|p| p.is_file())
            .collect();
        for path in files(dir) {
            if extension(&path, "gro") && production_file(&path) && !structures.contains(&path) {
                structures.push(path);
            }
        }
        (
            trajectory_files(dir),
            structures,
            if is_dynamics {
                MdBackend::Dynamics
            } else {
                MdBackend::Gromacs
            },
        )
    };

    let mut error = io::Error::other("No MD trajectory found. Select an individual run folder.");
    for path in paths {
        match load_binary_run(dir, &path, &structures, backend, legacy.is_some(), max_gb) {
            Ok(run) => return Ok(run),
            Err(e) => error = e,
        }
    }
    if backend == MdBackend::Gromacs
        && legacy.is_none()
        && let Some(path) = named(dir, &["confout.gro"])
    {
        return load_gromacs_structure(dir, &path);
    }

    Err(error)
}

fn load_binary_run(
    dir: &Path,
    path: &Path,
    structures: &[PathBuf],
    backend: MdBackend,
    legacy: bool,
    max_gb: f32,
) -> io::Result<LoadedRun> {
    let mut trajectory = Trajectory::new(path)?;
    if trajectory.num_atoms == 0 || trajectory.num_frames == 0 {
        return Err(io::Error::other(
            "The trajectory contains no coordinate frames.",
        ));
    }

    let auto = trajectory.auto_load(max_gb);
    trajectory.ui_step = auto.step;
    let slice = FrameSlice::Index {
        start: None,
        end: None,
        step: auto.step,
    };
    if !legacy
        && let Some(path) = named(dir, &["energy_out.xvg", "energy.xvg"])
        && let Ok(mut energies) = OutputEnergy::from_xvg(&path)
    {
        energies.retain(|en| en.time.is_finite());
        energies.sort_by(|a, b| a.time.total_cmp(&b.time));
        trajectory.energies = energies;
    }
    trajectory.run_mol_set_path = Some(path.to_owned());
    let snapshots = trajectory.load_snaps(slice)?;
    if snapshots.is_empty()
        || snapshots
            .iter()
            .any(|snap| snap.atom_posits.len() != trajectory.num_atoms)
    {
        return Err(io::Error::other(
            "The trajectory has missing or inconsistent coordinates.",
        ));
    }
    let load_info = auto.summary(&snapshots, trajectory.num_frames);

    let stem = path
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let coordinates = structures.iter().find_map(|path| {
        let gro = Gro::load(path).ok()?;
        (gro.atoms.len() == trajectory.num_atoms).then_some((path, gro))
    });
    let topology = topology_path(path)
        .or_else(|| {
            coordinates
                .as_ref()
                .and_then(|(path, _)| topology_path(path))
        })
        .or_else(|| files(dir).into_iter().find(|path| extension(path, "top")));

    let mut native_inputs = if !legacy && backend == MdBackend::Dynamics {
        named(dir, &[MD_INPUTS_FILE]).and_then(|path| match MdInputs::load(&path) {
            Ok(saved) => Some(saved),
            Err(error) => {
                eprintln!("Could not restore {}: {error}", path.display());

                None
            }
        })
    } else {
        None
    };
    if native_inputs
        .as_ref()
        .is_some_and(|saved| saved.viewer.atom_count != trajectory.num_atoms)
    {
        native_inputs = None;
    }
    let saved_set = if !legacy && backend == MdBackend::Gromacs {
        load_md_mol_set(&dir.join(MD_MOLECULE_SET_FILE))
            .ok()
            .filter(|set| set.atom_count == trajectory.num_atoms)
    } else {
        None
    };
    let mut mol_set = if let Some(set) = saved_set {
        set
    } else if let Some(saved) = native_inputs.as_mut() {
        std::mem::replace(
            &mut saved.viewer,
            ViewerMolSet::new(None, String::new(), Vec::new()),
        )
    } else {
        let (path, gro) = coordinates.as_ref().ok_or_else(|| {
            io::Error::other("No GRO structure matches the trajectory atom count.")
        })?;

        load_topology_mol_set(path, gro, topology.as_deref())
            .unwrap_or_else(|| SnapshotViewer::infer_gro_mol_set(path, gro, &[]))
    };

    let name = run_name(dir, path, legacy);
    mol_set.name = name.clone();
    mol_set.path = Some(path.to_owned());
    trajectory.display_name = name;

    let mdp_path = (!legacy)
        .then(|| {
            let named_mdp = dir.join(format!("{stem}.mdp"));
            named_mdp
                .is_file()
                .then_some(named_mdp)
                .or_else(|| named(dir, &["md.mdp", "mdout.mdp"]))
                .or_else(|| {
                    files(dir)
                        .into_iter()
                        .find(|path| extension(path, "mdp") && production_file(path))
                })
        })
        .flatten();
    let mdp_text = mdp_path
        .as_deref()
        .and_then(|path| fs::read_to_string(path).ok());
    let config = (backend != MdBackend::Gromacs)
        .then_some(mdp_text.as_deref())
        .flatten()
        .and_then(|text| MdpParams::from_mdp_str(text).ok())
        .and_then(|mdp| {
            let dt = mdp.dt;
            let steps = u32::try_from(mdp.nsteps).ok()?;
            if !dt.is_finite() || dt <= 0. {
                return None;
            }
            let cfg = native_inputs
                .as_ref()
                .map(|saved| saved.config.clone())
                .unwrap_or_else(|| gromacs_config(&mdp));

            Some((cfg, steps, dt))
        });
    let inputs = match (backend, coordinates, topology, mdp_text) {
        (MdBackend::Gromacs, Some((path, _)), Some(topology), Some(mdp)) => {
            Some(gromacs_inputs(dir, stem, path, topology, mdp_path, mdp))
        }
        _ => None,
    };

    Ok(LoadedRun {
        backend,
        trajectory,
        snapshots,
        mol_set,
        config,
        inputs,
        native_inputs,
        xtb_options: None,
        load_info,
    })
}

fn gromacs_inputs(
    dir: &Path,
    stem: &str,
    coordinates: &Path,
    topology: PathBuf,
    mdp_path: Option<PathBuf>,
    mdp: String,
) -> RunInputs {
    let index = named(dir, &[&format!("{stem}.ndx"), "index.ndx"])
        .or_else(|| files(dir).into_iter().find(|path| extension(path, "ndx")));
    let mut restart_files = files(&dir.join("continuation"))
        .into_iter()
        .filter(|path| path.is_file());
    let continuation = restart_files
        .next()
        .filter(|_| restart_files.next().is_none());
    let replay = dir.join("replay.mdp");
    let (mdp_path, mdp) = match fs::read_to_string(&replay) {
        Ok(text) => (Some(replay), text),
        Err(_) => (mdp_path, mdp),
    };

    RunInputs::Gromacs(Box::new(crate::md::gromacs::Setup {
        coordinates: Some(coordinates.to_owned()),
        topology: Some(topology),
        mdp: Some(mdp),
        mdp_path,
        index,
        reference: named(dir, &["restraint.gro"]),
        continuation,
        ..Default::default()
    }))
}

fn load_gromacs_structure(dir: &Path, path: &Path) -> io::Result<LoadedRun> {
    let gro = Gro::load(path)?;
    let top_path = topology_path(path);
    let snapshot = Snapshot {
        atom_posits: gro
            .atoms
            .iter()
            .map(|atom| (atom.posit * 10.).into())
            .collect(),
        ..Default::default()
    };
    let mut mol_set = restore_gro_mol_set(path, &gro)
        .unwrap_or_else(|| SnapshotViewer::infer_gro_mol_set(path, &gro, &[]));
    let name = run_name(dir, path, false);
    mol_set.name = name.clone();
    mol_set.path = Some(path.to_owned());
    let snapshots = vec![Arc::new(snapshot)];
    let load_info = load_summary(&snapshots, Some(1), 1, None);
    let mut trajectory = Trajectory::new_in_memory(snapshots.clone(), name, 0.);
    trajectory.ui_active = true;

    let inputs = top_path.and_then(|top| {
        let mdp = named(dir, &["md.mdp"])?;
        let text = fs::read_to_string(&mdp).ok()?;
        let coordinates = named(
            dir,
            &["em.gro", "ionized.gro", "mols_in_solvated.gro", "conf.gro"],
        )?;

        Some(gromacs_inputs(
            dir,
            "confout",
            &coordinates,
            top,
            Some(mdp),
            text,
        ))
    });

    Ok(LoadedRun {
        backend: MdBackend::Gromacs,
        trajectory,
        snapshots,
        mol_set,
        config: None,
        inputs,
        native_inputs: None,
        xtb_options: None,
        load_info,
    })
}

pub(super) fn restore_gro_mol_set(path: &Path, gro: &Gro) -> Option<ViewerMolSet> {
    let dir = path.parent()?;
    let mut saved = None;
    if let Some(sidecar) = named(dir, &[MD_MOLECULE_SET_FILE])
        && matches_run_gro(path, gro, &["confout.gro"])
    {
        saved = load_md_mol_set(&sidecar).ok();
    } else if let Some(sidecar) = named(dir, &[MD_INPUTS_FILE])
        && matches_run_gro(path, gro, &["confout.gro", "conf.gro"])
    {
        saved = MdInputs::load(&sidecar).ok().map(|inputs| inputs.viewer);
    }

    if let Some(mut set) = saved
        && set.atom_count == gro.atoms.len()
        && set.range_covered == (0, gro.atoms.len())
        && !set.range_overlaps
    {
        for entry in &mut set.mols {
            let (start, end) = entry.range;
            for ((atom, posit), coord) in entry
                .mol
                .atoms
                .iter_mut()
                .zip(&mut entry.mol.atom_posits)
                .zip(&gro.atoms[start..end])
            {
                *posit = coord.posit * 10.;
                atom.posit = *posit;
            }
        }
        set.path = Some(path.to_owned());
        set.name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();

        return Some(set);
    }

    load_topology_mol_set(path, gro, topology_path(path).as_deref())
}

fn matches_run_gro(path: &Path, gro: &Gro, reference_names: &[&str]) -> bool {
    let Some(reference) = path.parent().and_then(|dir| named(dir, reference_names)) else {
        return false;
    };

    path == reference
        || Gro::load(&reference).is_ok_and(|reference| {
            gro.atoms.len() == reference.atoms.len()
                && gro.atoms.iter().zip(&reference.atoms).all(|(a, b)| {
                    a.mol_id == b.mol_id && a.mol_name == b.mol_name && a.atom_type == b.atom_type
                })
        })
}

fn load_topology_mol_set(path: &Path, gro: &Gro, top_path: Option<&Path>) -> Option<ViewerMolSet> {
    let top = GromacsTopology::load(top_path?).ok()?;
    let weights: Vec<_> = (1..=Element::Lead.atomic_number())
        .filter_map(|n| Element::from_atomic_number(n).ok())
        .map(|element| (element, f64::from(element.atomic_weight())))
        .collect();
    let mut mols = Vec::new();
    let mut start = 0usize;

    for (name, count) in &top.molecules {
        let template = top.molecule_type(name)?;
        let len = template.atoms.len();
        if len == 0 || start.checked_add(count.checked_mul(len)?)? > gro.atoms.len() {
            return None;
        }

        let elements: Vec<_> = template
            .atoms
            .iter()
            .map(|atom| topology_element(top.atom_types.get(&atom.atom_type), atom.mass, &weights))
            .collect();
        let bonds = topology_bonds(template);
        for _ in 0..*count {
            let end = start + len;
            let atoms = gro.atoms[start..end]
                .iter()
                .zip(&template.atoms)
                .zip(&elements)
                .enumerate()
                .map(|(i, ((coord, atom), element))| {
                    if !gro_name_matches(&coord.atom_type, &atom.name)
                        || !gro_name_matches(&coord.mol_name, &atom.residue)
                    {
                        return None;
                    }

                    Some(Atom {
                        serial_number: (i + 1) as u32,
                        posit: coord.posit * 10.,
                        element: element.unwrap_or(coord.element),
                        type_in_res_general: Some(atom.name.clone()),
                        force_field_type: Some(atom.atom_type.clone()),
                        partial_charge: Some(atom.charge as f32),
                        hetero: true,
                        ..Default::default()
                    })
                })
                .collect::<Option<Vec<_>>>()?;
            let mol =
                MoleculeCommon::new(name.clone(), atoms, bonds.clone(), Default::default(), None);
            let mol_type = if !template.settles.is_empty() {
                MolType::Water
            } else {
                viewer::gro_molecule_type(&gro.atoms[start..end], &mol)
            };
            mols.push(ViewerMolecule {
                mol_type,
                mol,
                range: (start, end),
            });
            start = end;
        }
    }

    (start == gro.atoms.len()).then(|| ViewerMolSet::for_gro(path, mols))
}

fn gro_name_matches(gro: &str, topology: &str) -> bool {
    gro == topology || (gro.len() == 5 && topology.starts_with(gro))
}

fn topology_element(
    atom_type: Option<&TopAtomType>,
    mass: f64,
    weights: &[(Element, f64)],
) -> Option<Element> {
    if mass == 0. {
        return Some(Element::Other);
    }

    if let Some(element) = atom_type
        .and_then(|t| t.atomic_number)
        .filter(|&n| n != 0)
        .and_then(|n| u8::try_from(n).ok())
        .and_then(|n| Element::from_atomic_number(n).ok())
    {
        return Some(element);
    }

    for mass in [atom_type.map_or(mass, |t| t.mass), mass] {
        let mut matches = weights
            .iter()
            .filter(|(_, weight)| (mass - weight).abs() < 0.25);
        if let Some(&(element, _)) = matches.next()
            && matches.next().is_none()
        {
            return Some(element);
        }
    }

    None
}

fn topology_bonds(template: &TopMoleculeType) -> Vec<Bond> {
    let mut seen = HashSet::new();

    template
        .bonds
        .iter()
        .filter(|term| matches!(term.funct, 1..=5 | 7 | 8))
        .chain(template.constraints.iter().filter(|term| term.funct == 1))
        .filter_map(|term| match term.atoms.as_slice() {
            &[a, b] => Some((a, b)),
            _ => None,
        })
        .chain(
            template
                .settles
                .iter()
                .flat_map(|term| [(term.o, term.o + 1), (term.o, term.o + 2)]),
        )
        .filter(|&(a, b)| {
            a != b && a.max(b) < template.atoms.len() && seen.insert((a.min(b), a.max(b)))
        })
        .map(|(a, b)| Bond {
            atom_0: a,
            atom_1: b,
            atom_0_sn: (a + 1) as u32,
            atom_1_sn: (b + 1) as u32,
            bond_type: bio_files::BondType::Single,
            non_integer_bond_order: None,
            is_backbone: false,
        })
        .collect()
}

fn run_name(dir: &Path, path: &Path, legacy: bool) -> String {
    if legacy {
        path.file_stem()
    } else {
        dir.file_name()
    }
    .unwrap_or_default()
    .to_string_lossy()
    .into_owned()
}

pub(crate) fn gromacs_config(mdp: &MdpParams) -> MdConfig {
    let mut cfg = MdConfig::from(mdp.clone());
    if mdp.integrator == bio_files::gromacs::mdp::Integrator::Md
        && let Integrator::VerletVelocity { thermostat } = cfg.integrator
    {
        cfg.integrator = Integrator::Leapfrog { thermostat };
    }
    cfg.max_init_relaxation_iters = None;

    cfg
}

/// Estimated frame count, from the file size and first frame, and atom count of an xTB trajectory.
fn xtb_traj_dims(path: &Path, velocities: bool) -> io::Result<(usize, usize)> {
    let len = fs::metadata(path)?.len() as usize;
    let mut lines = io::BufReader::new(fs::File::open(path)?).lines();

    // Counts newlines; CRLF files undercount, which overestimates frames.
    let mut bytes = 0;
    let header = loop {
        let line = lines
            .next()
            .transpose()?
            .ok_or_else(|| io::Error::other("The xTB trajectory is empty."))?;
        bytes += line.len() + 1;

        if !line.trim().is_empty() {
            break line;
        }
    };

    let n_atoms: usize = header
        .trim()
        .parse()
        .map_err(|_| io::Error::other("Invalid xTB atom count"))?;
    let n_lines = 1 + n_atoms * if velocities { 2 } else { 1 };
    for line in lines.take(n_lines) {
        bytes += line?.len() + 1;
    }

    Ok((len.div_ceil(bytes), n_atoms))
}

fn load_xtb(dir: &Path, max_gb: f32) -> io::Result<LoadedRun> {
    let (cfg, steps, dt, settings) = xtb_config(dir)?;
    let method = settings
        .as_ref()
        .map_or(XtbMdMethod::Gfnff, |set| set.method);
    let interval = cfg.snapshot_handlers.memory.unwrap_or(1) as f64 * f64::from(dt);
    let path = dir.join("xtb.trj");
    let velocities = settings.as_ref().is_some_and(|set| set.options.velocities);

    let (n_est, n_atoms) = xtb_traj_dims(&path, velocities)?;
    let auto = AutoLoad::new(
        n_est,
        posits_frame_bytes(n_atoms),
        xtb_frame_bytes(n_atoms),
        max_gb,
        LoadKind::Disk,
    );
    let (frames, total) = read_trajectory_stepped(&path, interval, velocities, auto.step)?;

    let first = frames
        .first()
        .ok_or_else(|| io::Error::other("The xTB trajectory is empty."))?;
    let elements: Vec<_> = first
        .geometry
        .atoms
        .iter()
        .map(|atom| atom.element)
        .collect();
    let xyz = named(dir, &["geometry.xyz", "coord.xyz"]).or_else(|| {
        files(dir).into_iter().find(|path| {
            extension(path, "xyz")
                && !path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .starts_with("xtb")
        })
    });
    let geometry = xyz.as_deref().map(Xyz::load).transpose()?;
    if frames.iter().any(|frame| {
        !frame
            .geometry
            .atoms
            .iter()
            .map(|a| a.element)
            .eq(elements.iter().copied())
    }) || geometry.as_ref().is_some_and(|xyz| {
        !xyz.atoms
            .iter()
            .map(|a| a.element)
            .eq(elements.iter().copied())
    }) {
        return Err(io::Error::other(
            "xTB geometry and trajectory atom sequences differ.",
        ));
    }

    let name = run_name(dir, &path, false);
    let saved = crate::project::load_md_mol_set(&dir.join(crate::project::MD_MOLECULE_SET_FILE))
        .ok()
        .filter(|set| set.atom_count == elements.len());
    let mut mol_set = if let Some(set) = saved {
        set
    } else if let Some(mut gro) = named(dir, &["molecules.gro"])
        .and_then(|p| Gro::load(&p).ok())
        .filter(|gro| gro.atoms.len() == elements.len())
    {
        for (atom, element) in gro.atoms.iter_mut().zip(elements) {
            atom.element = element;
        }
        SnapshotViewer::infer_gro_mol_set(&path, &gro, &[])
    } else {
        let source = geometry.as_ref().unwrap_or(&first.geometry);
        let atoms: Vec<Atom> = source.atoms.iter().map(Into::into).collect();
        let bonds = bio_files::create_bonds(&source.atoms)
            .iter()
            .filter_map(|b| Bond::from_generic(b, &atoms).ok())
            .collect();
        let mol = MoleculeCommon::new(
            "xTB geometry".into(),
            atoms,
            bonds,
            Default::default(),
            None,
        );
        ViewerMolSet::from_mols(name.clone(), &[(MolType::Ligand, mol, 1)])
    };
    mol_set.name = name.clone();
    mol_set.path = Some(path);

    let snapshots = crate::quantum_chem::xtb::trajectory_snapshots(frames);
    let load_info = auto.summary(&snapshots, total);

    let mut trajectory = Trajectory::new_in_memory(snapshots.clone(), name, dt);
    trajectory.source_frame_step = auto.step;
    trajectory.ui_active = true;
    let inputs = geometry
        .filter(|_| settings.is_some())
        .map(|xyz| RunInputs::Xtb {
            method,
            geometry: xyz.atoms,
            mols: mol_set
                .mols
                .iter()
                .map(|mol| {
                    let kind = match mol.mol_type {
                        MolType::Peptide => dynamics::FfMolType::Peptide,
                        MolType::NucleicAcid => dynamics::FfMolType::Dna,
                        MolType::Lipid => dynamics::FfMolType::Lipid,
                        _ => dynamics::FfMolType::SmallOrganic,
                    };

                    (kind, mol.mol.clone(), 1)
                })
                .collect(),
        });
    Ok(LoadedRun {
        backend: xtb_backend(method),
        trajectory,
        snapshots,
        mol_set,
        config: settings.is_some().then_some((cfg, steps, dt)),
        inputs,
        native_inputs: None,
        xtb_options: settings,
        load_info,
    })
}

fn xtb_config(dir: &Path) -> io::Result<(MdConfig, u32, f32, Option<XtbSettings>)> {
    let path = named(dir, &["md.inp", "xcontrol"])
        .or_else(|| files(dir).into_iter().find(|path| extension(path, "inp")));
    let has_settings = path.is_some();
    let text = path
        .map(fs::read_to_string)
        .transpose()?
        .unwrap_or_default();
    let mut section = "";
    let mut settings = std::collections::HashMap::new();
    let mut options = XtbMdOptions::default();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.starts_with('$') {
            section = line.split_whitespace().next().unwrap_or_default();
        } else if matches!(section, "$constrain" | "$ffnb") && !line.is_empty() {
            let body = if section == "$constrain" {
                &mut options.restraints
            } else {
                &mut options.neighbors
            };
            body.push_str(line);
            body.push('\n');
        } else if let Some((key, value)) = line.split_once('=') {
            settings
                .entry((section, key.trim()))
                .or_insert(value.trim());
        }
    }
    let cmd = fs::read_to_string(dir.join("command.txt")).unwrap_or_default();
    let arg = |names: &[&str]| {
        cmd.split_whitespace()
            .zip(cmd.split_whitespace().skip(1))
            .find_map(|(option, value)| names.contains(&option).then_some(value))
    };
    let flag = |name, default| {
        settings.get(&("$md", name)).map_or(default, |v| {
            matches!(v.to_ascii_lowercase().as_str(), "true" | "1" | "yes")
        })
    };
    let number = |key, default: f64| -> io::Result<f64> {
        match settings.get(&("$md", key)) {
            Some(value) => value
                .replace(['D', 'd'], "E")
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.)
                .ok_or_else(|| io::Error::other(format!("Invalid xTB MD setting: {key}"))),
            None => Ok(default),
        }
    };
    let step = number("step", 0.5)?;
    let time = number("time", 50.)?;
    let dump = ["dump", "dumpxyz", "dumptrj"]
        .into_iter()
        .find(|key| settings.contains_key(&("$md", key)))
        .map_or(Ok(50.), |key| number(key, 50.))?;
    let dt = step / 1000.;
    let steps = (time / dt + 1e-7).floor();
    if steps > f64::from(u32::MAX) || steps < 1. {
        return Err(io::Error::other("Invalid xTB MD run length."));
    }
    let method = XtbMdMethod::from_command(&cmd);
    let family = match method {
        XtbMdMethod::Gfnff => ForceFieldFamily::Gfnn,
        XtbMdMethod::Gfn2 => ForceFieldFamily::Gfn2,
        XtbMdMethod::Gxtb => ForceFieldFamily::Gxtb,
    };
    let mut cfg = MdConfig::for_family(family);
    cfg.temp_target = number("temp", 298.15)? as f32;
    let nvt = flag("nvt", true);
    cfg.integrator = Integrator::VerletVelocity {
        thermostat: nvt.then_some(dynamics::TAU_TEMP_DEFAULT),
    };
    cfg.snapshot_handlers.memory = Some((dump / step + 1e-9).floor().max(1.) as usize);
    cfg.max_init_relaxation_iters = settings
        .get(&("$opt", "maxcycle"))
        .and_then(|v| v.parse().ok())
        .or_else(|| cmd.split_whitespace().any(|v| v == "--omd").then_some(0));

    options.hydrogen_mass = settings
        .get(&("$md", "hmass"))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    options.shake = settings
        .get(&("$md", "shake"))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    options.shake_print = flag("shakeprint", false);
    options.velocities = flag("velo", false);
    options.checkpoint_each_frame = flag("forcewrrestart", false);
    options.coordinate_dump_fs = number("sdump", number("dumpcoord", options.coordinate_dump_fs)?)?;
    if flag("restart", false) {
        options.restart = named(dir, &[MD_RESTART_INPUT]);
    }
    options.threads = arg(&["--parallel", "-P"])
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    options.optimizer = match settings.get(&("$opt", "engine")).copied() {
        Some("lbfgs" | "l-ancopt") => XtbOptimizer::Lbfgs,
        Some("inertial" | "fire") => XtbOptimizer::Fire,
        _ => XtbOptimizer::Ancopt,
    };

    let charge = arg(&["--chrg", "-c", "--charge"])
        .and_then(|s| s.parse().ok())
        .or_else(|| {
            fs::read_to_string(dir.join(".CHRG"))
                .ok()?
                .trim()
                .parse()
                .ok()
        });
    let settings = XtbSettings {
        method,
        charge,
        solvent: XtbSolvent::from_command(&cmd),
        options,
    };

    Ok((
        cfg,
        steps as u32,
        dt as f32,
        has_settings.then_some(settings),
    ))
}

impl LoadedRun {
    fn install(
        mut self,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        dir: &Path,
    ) -> io::Result<String> {
        let name = self.trajectory.display_name.clone();
        let has_setup = self.inputs.is_some() || self.native_inputs.is_some();
        let has_settings =
            self.config.is_some() || matches!(&self.inputs, Some(RunInputs::Gromacs(_)));

        if let Some((mut cfg, steps, dt)) = self.config
            && !matches!(&self.inputs, Some(RunInputs::Gromacs(_)))
        {
            state
                .select_force_field(cfg.ff_family)
                .map_err(io::Error::other)?;
            cfg.ff_family = state.force_fields.family;
            state.to_save.md.config = cfg;
            state.to_save.md.backend = self.backend;
            state.to_save.md.num_steps = steps;
            state.to_save.md.dt = dt;
            state.ui.md.sync(&state.to_save.md.config, dt);
        }
        if self.native_inputs.is_none() {
            state.ui.md.peptide_only_near_ligs = false;
            state.ui.md.peptide_static = false;
            state.ui.md.alchemical_enabled = false;
        }
        if let Some(saved) = self.native_inputs.take() {
            saved.apply(state, dir);
        }
        if let Some(settings) = self.xtb_options {
            state.volatile.md_local.xtb_options = settings.options;
            let alpb = settings
                .solvent
                .as_ref()
                .filter(|s| s.model == XtbSolventModel::Alpb)
                .map(|s| s.name.clone());
            state.volatile.md_local.gxtb_solvent = settings
                .solvent
                .filter(|s| s.model != XtbSolventModel::Alpb);
            if let Some(set) = state
                .force_fields
                .params
                .as_mut()
                .and_then(|p| p.gfnff_mut())
            {
                set.total_charge = settings.charge;
                set.alpb_solvent = alpb;
                set.parameter_file = named(dir, &[".param_gfnff.xtb"]);
                state.force_fields.invalidate();
            }
        }
        let md = &mut state.volatile.md_local;
        md.opened_inputs = match self.inputs {
            Some(RunInputs::Gromacs(setup)) => {
                state.to_save.md.backend = MdBackend::Gromacs;
                md.gromacs_setup = *setup;

                None
            }
            inputs => inputs,
        };
        md.gromacs_output = None;
        md.pep_atom_set.clear();
        md.mol_dynamics = None;

        show_playback(
            state,
            scene,
            updates,
            self.trajectory,
            self.snapshots,
            self.mol_set,
        );

        let mut message = format!("Opened {name}. {}", self.load_info);
        if !has_settings {
            message.push_str(" Saved MD settings are unavailable.");
        } else if !has_setup {
            message.push_str(" Select molecules to start a new run with these settings.");
        }

        Ok(message)
    }
}

fn show_playback(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    trajectory: Trajectory,
    snapshots: Vec<Arc<Snapshot>>,
    mol_set: ViewerMolSet,
) {
    let md = &mut state.volatile.md_local;
    md.viewer.playing = false;
    md.viewer.playback_accum = 0.;
    md.viewer.slider_posit_ui = 0;
    let path = mol_set.path.clone();
    let mut trajectory = trajectory;
    let set_i = path.as_ref().and_then(|path| {
        md.viewer
            .mol_sets
            .iter()
            .position(|set| set.path.as_ref() == Some(path))
    });
    let set_i = match set_i {
        Some(i) => {
            md.viewer.mol_sets[i] = mol_set;
            i
        }
        None => {
            md.viewer.mol_sets.push(mol_set);
            md.viewer.mol_sets.len() - 1
        }
    };
    md.viewer.mol_set_active = Some(set_i);
    md.replace_snaps(snapshots);

    super::trajectory::set_viewed(&mut state.trajectories, None);
    trajectory.run_mol_set_path = path.clone();
    if let Some(traj) = state
        .trajectories
        .iter_mut()
        .find(|traj| traj.run_mol_set_path.is_some() && traj.run_mol_set_path == path)
    {
        *traj = trajectory;
    } else {
        state.trajectories.push(trajectory);
    }
    reset_camera(state, scene, updates, VIEW_DIR_FRONT);
    viewer::draw_mols(state, scene, updates);
}

/// Loads a finished run's trajectory into the viewer: the first of `trajectories` that loads, else
/// any in `dir`. Returns what was loaded into memory, if anything.
fn show_run_output(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    dir: &Path,
    trajectories: &[PathBuf],
    structures: &[PathBuf],
    backend: MdBackend,
) -> io::Result<Option<String>> {
    let max_gb = state.to_save.md.max_traj_auto_load_gb;
    let run = trajectories
        .iter()
        .find_map(|traj| load_binary_run(dir, traj, structures, backend, false, max_gb).ok())
        .map(Ok)
        .unwrap_or_else(|| load(dir, None, max_gb));
    let run = match run {
        Ok(run) => run,
        Err(_) if trajectories.is_empty() => return Ok(None),
        Err(error) => return Err(error),
    };

    state
        .experiment
        .add_md(dir, backend, run.trajectory.display_name.clone());

    show_playback(
        state,
        scene,
        updates,
        run.trajectory,
        run.snapshots,
        run.mol_set,
    );

    Ok(Some(run.load_info))
}

/// Returns what was loaded into memory, if anything.
pub(crate) fn show_gromacs_output(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    output: &bio_files::gromacs::GromacsOutput,
) -> io::Result<Option<String>> {
    let Some(path) = output.gro_path.as_ref() else {
        return Ok(None);
    };

    let dir =
        gromacs_run_dir(path).ok_or_else(|| io::Error::other("Missing GROMACS run folder"))?;
    let trajectories: Vec<_> = output
        .trr_path
        .iter()
        .chain(&output.xtc_path)
        .cloned()
        .collect();

    show_run_output(
        state,
        scene,
        updates,
        &dir,
        &trajectories,
        &[path.clone()],
        MdBackend::Gromacs,
    )
}

/// Returns what was loaded into memory, if anything.
pub(super) fn show_dynamics_output(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    dir: &Path,
) -> io::Result<Option<String>> {
    let dir = dir.canonicalize()?;
    let trajectories: Vec<_> = [dir.join("traj.trr")]
        .into_iter()
        .filter(|path| path.is_file())
        .collect();

    show_run_output(
        state,
        scene,
        updates,
        &dir,
        &trajectories,
        &[dir.join("conf.gro")],
        MdBackend::Dynamics,
    )
}

/// GROMACS output files live directly in their run folder.
pub(crate) fn gromacs_run_dir(path: &Path) -> Option<PathBuf> {
    path.parent()?.canonicalize().ok()
}

/// Saves the final frame as the trajectory, if the run saved none.
pub(super) fn save_final_frame(dir: &Path, md: &dynamics::MdState, dt: f32) -> io::Result<()> {
    if md.step_count == 0
        || TRAJECTORIES
            .iter()
            .any(|ext| dir.join(format!("traj.{ext}")).is_file())
    {
        return Ok(());
    }

    dynamics::snapshot::write_trr_snapshots(&dir.join("traj.trr"), &[Snapshot::new(md)], dt)
}
