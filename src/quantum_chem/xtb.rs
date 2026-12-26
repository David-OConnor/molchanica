//! Native xTB MD (GFN-FF, GFN2-xTB, or g-xTB in its xtb build) and trajectory playback.

use std::{
    collections::HashSet,
    io,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

use bio_files::{
    gromacs::OutputEnergy,
    xtb::{XtbFrame, XtbInput, XtbMdMethod, XtbOutput, XtbSolvent, XtbSolventModel},
};
use dynamics::{
    FfMolType, Integrator,
    params::{
        gfnff::{GfnffEngine, XtbMethod},
        potential::SystemPotentialBackend,
    },
    snapshot::Snapshot,
};
use graphics::{EngineUpdates, Scene};
use lin_alg::f32::Vec3;
use mol_defs::molecules::common::MoleculeCommon;

use crate::{
    cam::{VIEW_DIR_FRONT, reset_camera},
    external_tools::find_executable,
    file_io::save_mol_set_as_gro,
    md::{
        self, MdBackend,
        force_fields::xtb_tool,
        trajectory::{AutoLoad, LoadKind, Trajectory, posits_frame_bytes, xtb_frame_bytes},
    },
    state::{ComputationType, State},
    util::{format_elapsed, handle_err, handle_success},
};

type ViewerMols = Vec<(FfMolType, MoleculeCommon, usize)>;

pub(crate) const DEFAULT_FRAME_INTERVAL: usize = 10;

/// xTB dynamics input and the atom mapping needed to display the trajectory.
struct PreparedInput {
    input: XtbInput,
    mols: ViewerMols,
    peptide_atoms: HashSet<(usize, usize)>,
}

/// Completed xTB trajectory with timing, frame selection and molecule data for playback.
struct RunResult {
    backend: MdBackend,
    output: XtbOutput,
    mols: ViewerMols,
    peptide_atoms: HashSet<(usize, usize)>,
    dt: f32,
    elapsed: Duration,
    /// The frame step the worker read with.
    auto_load: AutoLoad,
    /// Frames in `xtb.trj`.
    total_frames: usize,
}

/// Receives the background dynamics result and cancels the run when dropped.
pub struct XtbRun {
    receiver: Receiver<Result<RunResult, String>>,
    cancel: Arc<AtomicBool>,
}

impl XtbRun {
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for XtbRun {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// bio_files' equivalent.
pub(crate) fn md_method(method: XtbMethod) -> XtbMdMethod {
    match method {
        XtbMethod::Gfnff => XtbMdMethod::Gfnff,
        XtbMethod::Gfn2 => XtbMdMethod::Gfn2,
        XtbMethod::Gxtb => XtbMdMethod::Gxtb,
    }
}

fn prepare_input(state: &State) -> io::Result<PreparedInput> {
    let family = state.force_fields.family;
    if !family.is_xtb() {
        return Err(io::Error::other(
            "The xTB backend requires an xTB family force field.",
        ));
    }

    let placed = md::place_system(state, family, &state.to_save.md.backend.to_string())?;
    let atoms = placed
        .molecules
        .into_iter()
        .flat_map(|(atoms, _)| atoms)
        .collect();
    let input = native_input(state, atoms)?;

    Ok(PreparedInput {
        input,
        mols: placed.mols,
        peptide_atoms: placed.peptide_atoms,
    })
}

pub(crate) fn thermostat_enabled(integrator: &Integrator) -> bool {
    match integrator {
        Integrator::Leapfrog { thermostat } | Integrator::VerletVelocity { thermostat } => {
            thermostat.is_some()
        }
        Integrator::LangevinMiddle { .. } => true,
    }
}

fn native_input(state: &State, atoms: Vec<bio_files::AtomGeneric>) -> io::Result<XtbInput> {
    let set = state
        .selected_force_field()
        .gfnff()
        .ok_or_else(|| io::Error::other("xTB parameters are not loaded"))?;
    let method = md_method(set.method);
    let backend = MdBackend::for_xtb_method(set.method);
    if state.to_save.md.backend != backend {
        return Err(io::Error::other(format!(
            "{} MD runs on the {backend} backend.",
            method.name()
        )));
    }

    // Validate as the program runs it; native sets otherwise differ in ALPB.
    let mut program_set = set.clone();
    program_set.engine = GfnffEngine::Executable;
    let cfg = &state.to_save.md.config;
    program_set
        .validate_config(cfg)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let charge = set.charge().map_err(|e| io::Error::other(e.to_string()))?;
    let gfnff = method == XtbMdMethod::Gfnff;
    let (elements, positions) = topology_system(&atoms);
    let topology = gfnff
        .then(|| set.cached_topology(&elements, &positions).ok().flatten())
        .flatten();
    // Native sets don't resolve the program.
    let executable = set
        .executable
        .clone()
        .or_else(|| find_executable(xtb_tool(set.method)).ok());
    let solvent = if backend == MdBackend::Gxtb {
        state.volatile.md_local.gxtb_solvent.clone()
    } else {
        set.alpb_solvent.as_deref().map(|name| XtbSolvent {
            model: XtbSolventModel::Alpb,
            name: name.trim().to_owned(),
        })
    };
    let input = XtbInput {
        method,
        atoms,
        dt: state.to_save.md.dt as f64,
        num_steps: state.to_save.md.num_steps as usize,
        temperature: cfg.temp_target as f64,
        thermostat: thermostat_enabled(&cfg.integrator),
        output_interval: cfg
            .snapshot_handlers
            .memory
            .unwrap_or(DEFAULT_FRAME_INTERVAL),
        relaxation_iters: cfg.max_init_relaxation_iters,
        charge,
        solvent,
        parameter_file: set.parameter_file.clone().filter(|_| gfnff),
        executable,
        timeout: None,
        topology,
        frame_step: 1,
    };
    input.validate_with_options(&state.volatile.md_local.xtb_options)?;

    Ok(input)
}

/// Elements and positions for GFN-FF topology cache keys.
fn topology_system(atoms: &[bio_files::AtomGeneric]) -> (Vec<na_seq::Element>, Vec<Vec3>) {
    atoms
        .iter()
        .map(|a| (a.element, Vec3::from(a.posit)))
        .unzip()
}

fn prepare_run(state: &State) -> io::Result<PreparedInput> {
    if let Some(md::runs::RunInputs::Xtb { geometry, mols, .. }) =
        &state.volatile.md_local.opened_inputs
    {
        let input = native_input(state, geometry.clone())?;

        return Ok(PreparedInput {
            input,
            mols: mols.clone(),
            peptide_atoms: HashSet::new(),
        });
    }

    prepare_input(state)
}

pub fn save_input_files(state: &State, path: &Path) -> io::Result<()> {
    prepare_run(state)?
        .input
        .save_with_options(path, &state.volatile.md_local.xtb_options)
}

pub fn launch_md(state: &mut State) {
    if state.volatile.thread_receivers.xtb_md.is_some() {
        handle_err(&mut state.ui, "An xTB MD run is already active.".into());

        return;
    }

    let mut prepared = match prepare_run(state) {
        Ok(input) => input,
        Err(error) => {
            handle_err(&mut state.ui, error.to_string());

            return;
        }
    };

    // Read only every nth frame once the run is done, so they fit the auto load limits.
    let total_frames = prepared.input.num_frames();
    let n_atoms = prepared.input.atoms.len();
    let auto_load = AutoLoad::new(
        total_frames,
        posits_frame_bytes(n_atoms),
        xtb_frame_bytes(n_atoms),
        state.to_save.md.max_traj_auto_load_gb,
        LoadKind::Pending,
    );
    prepared.input.frame_step = auto_load.step;

    let options = state.volatile.md_local.xtb_options.clone();
    let backend = state.to_save.md.backend.to_string();
    let method = prepared.input.method;
    let gfnff = state
        .selected_force_field()
        .gfnff()
        .filter(|_| method == XtbMdMethod::Gfnff)
        .cloned();
    let (tx, receiver) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = cancel.clone();
    let computation = state.volatile.ongoing_computations.start(
        ComputationType::MolecularDynamics,
        &backend,
        Some(format!("{} steps", prepared.input.num_steps)),
    );
    state.volatile.md_local.run = None;
    state.volatile.md_local.launching = false;
    state.volatile.md_local.mol_dynamics = None;

    thread::spawn(move || {
        let start = Instant::now();
        let result = prepared
            .input
            .run_with_options(&options, &worker_cancel)
            .map(|output| {
                if let Some(set) = &gfnff {
                    let (elements, positions) = topology_system(&prepared.input.atoms);
                    let topology = output.directory.join("gfnff_topo");
                    if let Err(error) = set.cache_topology(&elements, &positions, &topology) {
                        eprintln!("Error caching the GFN-FF topology: {}", error.descrip);
                    }
                }

                let mols: Vec<_> = prepared
                    .mols
                    .iter()
                    .map(|(kind, mol, count)| ((*kind).into(), mol.clone(), *count))
                    .collect();
                let set = md::viewer::ViewerMolSet::from_mols("xTB MD".into(), &mols);
                let set_path = output.directory.join(crate::project::MD_MOLECULE_SET_FILE);
                if let Err(error) = crate::project::save_md_mol_set(&set_path, &set) {
                    eprintln!("Error saving xTB molecule set: {error}");
                }
                if let Err(error) =
                    save_mol_set_as_gro(&set, &output.directory.join("molecules.gro"))
                {
                    eprintln!("Error saving xTB viewer molecules: {error}");
                }

                RunResult {
                    backend: if method == XtbMdMethod::Gxtb {
                        MdBackend::Gxtb
                    } else {
                        MdBackend::xTb
                    },
                    output,
                    mols: prepared.mols,
                    peptide_atoms: prepared.peptide_atoms,
                    dt: prepared.input.dt as f32,
                    elapsed: start.elapsed(),
                    auto_load,
                    total_frames,
                }
            })
            .map_err(|error| error.to_string());
        drop(computation);
        let _ = tx.send(result);
    });
    state.volatile.thread_receivers.xtb_md = Some(XtbRun { receiver, cancel });

    let mut msg = format!("Running {} MD in {backend}...", method.name());
    if let Some(limit) = auto_load.limit {
        msg += &format!(
            " Frame step {} on load, {}.",
            auto_load.step,
            limit.describe()
        );
    }
    handle_success(&mut state.ui, msg);
}

pub(crate) fn trajectory_snapshots(
    frames: impl IntoIterator<Item = XtbFrame>,
) -> Vec<Arc<Snapshot>> {
    frames
        .into_iter()
        .map(|frame| {
            Arc::new(Snapshot {
                time: frame.time,
                atom_posits: frame
                    .geometry
                    .atoms
                    .iter()
                    .map(|a| a.posit.into())
                    .collect(),
                energy_data: frame.energy_hartree.map(|energy| {
                    OutputEnergy {
                        potential_energy: Some((energy * 627.509_474_063_1 * 4.184) as f32),
                        kinetic_energy: Some(f32::NAN),
                        temperature: Some(f32::NAN),
                        pressure: Some(f32::NAN),
                        volume: Some(f32::NAN),
                        density: Some(f32::NAN),
                        ..Default::default()
                    }
                    .into()
                }),
                ..Default::default()
            })
        })
        .collect()
}

pub fn poll_md(state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates) {
    let result = match state
        .volatile
        .thread_receivers
        .xtb_md
        .as_ref()
        .map(|run| run.receiver.try_recv())
    {
        Some(Ok(result)) => result,
        Some(Err(TryRecvError::Disconnected)) => Err("xTB MD worker disconnected".into()),
        _ => return,
    };
    state.volatile.thread_receivers.xtb_md = None;
    let result = match result {
        Ok(result) => result,
        Err(error) => {
            handle_err(&mut state.ui, error);

            return;
        }
    };

    // The worker read with a step chosen at launch. Step further if the estimate fell short.
    let frames = result.output.frames;
    let frame_bytes = posits_frame_bytes(frames.first().map_or(0, |f| f.geometry.atoms.len()));
    let post = AutoLoad::new(
        frames.len(),
        frame_bytes,
        frame_bytes,
        state.to_save.md.max_traj_auto_load_gb,
        LoadKind::InMemory,
    );
    let snaps = trajectory_snapshots(frames.into_iter().step_by(post.step));
    let load = result.auto_load.then(post);
    let load_info = load.summary(&snaps, result.total_frames);

    let mol_refs: Vec<_> = result
        .mols
        .iter()
        .map(|(kind, mol, count)| (*kind, mol, *count))
        .collect();
    state.volatile.md_local.viewer.add_mol_set(&mol_refs, 0);
    state.volatile.md_local.viewer.mol_set_active =
        Some(state.volatile.md_local.viewer.mol_sets.len() - 1);
    let run_path = result.output.directory.join("xtb.trj");
    if let Some(set) = state.volatile.md_local.viewer.mol_sets.last_mut() {
        set.name = "xTB MD".into();
        set.path = Some(run_path.clone());
    }
    state.volatile.md_local.pep_atom_set = result.peptide_atoms;

    crate::md::trajectory::set_viewed(&mut state.trajectories, None);

    let mut trajectory = Trajectory::new_in_memory(
        snaps.clone(),
        format!("xTB run {}", state.trajectories.len() + 1),
        result.dt,
    );

    trajectory.source_frame_step = load.step;
    trajectory.ui_active = true;
    trajectory.run_mol_set_path = Some(run_path);
    state.experiment.add_md(
        &result.output.directory,
        result.backend,
        trajectory.display_name.clone(),
    );
    state.trajectories.push(trajectory);
    state.volatile.md_local.replace_snaps(snaps);
    reset_camera(state, scene, updates, VIEW_DIR_FRONT);
    md::viewer::draw_mols(state, scene, updates);

    handle_success(
        &mut state.ui,
        format!(
            "xTB MD complete in {}. Files: {}. {load_info}",
            format_elapsed(result.elapsed),
            result.output.directory.display()
        ),
    );
}
