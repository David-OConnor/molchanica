//! MD in ORCA, with SURFF. ORCA evaluates SURFF and integrates; Dynamics can't evaluate it.

use std::{
    collections::{HashMap, HashSet},
    io,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

use bio_files::{
    AtomGeneric, BondGeneric,
    gromacs::OutputEnergy,
    orca::{
        OrcaInput, OrcaOutput, Task,
        dynamics::{Dynamics, DynamicsOutput, MdEnergies, MdFrame, Thermostat},
        method::Method,
        run::RunOptions,
    },
};
use dynamics::{
    FfMolType, ForceFieldFamily, params::potential::SystemPotentialBackend, snapshot::Snapshot,
};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::common::MoleculeCommon;

use crate::{
    cam::{VIEW_DIR_FRONT, reset_camera},
    file_io::save_mol_set_as_gro,
    md::{
        self,
        trajectory::{AutoLoad, LoadKind, Trajectory, orca_frame_bytes, posits_frame_bytes},
    },
    quantum_chem::{orca::check_mpi, xtb::DEFAULT_FRAME_INTERVAL},
    state::{ComputationType, State},
    util::{format_elapsed, handle_err, handle_success},
};

type ViewerMols = Vec<(FfMolType, MoleculeCommon, usize)>;

/// kJ/mol per Eₕ.
const KJ_PER_HARTREE: f64 = 2_625.499_639;

/// ORCA settings beyond the shared MD config.
#[derive(Clone, Debug)]
pub struct OrcaMdOptions {
    /// `%pal nprocs`. Above 1 needs MPI.
    pub cores: u32,
    pub thermostat: Thermostat,
    /// Thermostat coupling time, in fs.
    pub timecon_fs: f32,
    /// Remove center-of-mass motion.
    pub center_com: bool,
    /// Caps each atom's displacement per step, in Å.
    pub step_limit: Option<f32>,
}

impl Default for OrcaMdOptions {
    fn default() -> Self {
        Self {
            cores: 1,
            thermostat: Thermostat::Csvr,
            timecon_fs: 100.,
            center_com: true,
            step_limit: None,
        }
    }
}

struct Prepared {
    input: OrcaInput,
    mols: ViewerMols,
    peptide_atoms: HashSet<(usize, usize)>,
}

struct RunResult {
    output: DynamicsOutput,
    mols: ViewerMols,
    peptide_atoms: HashSet<(usize, usize)>,
    /// ps.
    dt: f32,
    elapsed: Duration,
    /// The frame step the worker read with.
    auto_load: AutoLoad,
}

pub struct OrcaMdRun {
    receiver: Receiver<Result<RunResult, String>>,
    cancel: Arc<AtomicBool>,
    step: Arc<AtomicU64>,
    /// Includes minimization steps, which ORCA counts first.
    pub num_steps: u64,
}

impl OrcaMdRun {
    /// Stops after the current step, keeping the trajectory so far.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn stopping(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub fn step(&self) -> u64 {
        self.step.load(Ordering::Relaxed)
    }
}

impl Drop for OrcaMdRun {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// One system: serial numbers from 1, so bonds between copies' atoms stay distinct.
fn combine(
    molecules: Vec<(Vec<AtomGeneric>, Vec<BondGeneric>)>,
) -> (Vec<AtomGeneric>, Vec<BondGeneric>) {
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();

    for (mol_atoms, mol_bonds) in molecules {
        let offset = atoms.len() as u32 + 1;
        let serials: HashMap<_, _> = mol_atoms
            .iter()
            .enumerate()
            .map(|(i, a)| (a.serial_number, offset + i as u32))
            .collect();

        bonds.extend(mol_bonds.into_iter().filter_map(|b| {
            Some(BondGeneric {
                atom_0_sn: *serials.get(&b.atom_0_sn)?,
                atom_1_sn: *serials.get(&b.atom_1_sn)?,
                ..b
            })
        }));
        atoms.extend(mol_atoms.into_iter().enumerate().map(|(i, a)| AtomGeneric {
            serial_number: offset + i as u32,
            ..a
        }));
    }

    (atoms, bonds)
}

/// The `%md` block, from the shared MD settings and the ORCA options.
fn dynamics_block(state: &State) -> Dynamics {
    let cfg = &state.to_save.md.config;
    let options = &state.volatile.md_local.orca_options;
    let stride = cfg
        .snapshot_handlers
        .memory
        .unwrap_or(DEFAULT_FRAME_INTERVAL)
        .max(1);

    Dynamics {
        // ps to fs.
        timestep: state.to_save.md.dt * 1_000.,
        init_vel: Some(cfg.temp_target),
        thermostat: options.thermostat,
        thermostat_temp: cfg.temp_target,
        thermostat_timecon: options.timecon_fs,
        dump_stride: stride as u32,
        steps: state.to_save.md.num_steps,
        minimize_steps: cfg
            .max_init_relaxation_iters
            .filter(|&n| n > 0)
            .map(|n| n as u32),
        center_com: options.center_com,
        step_limit: options.step_limit,
        ..Default::default()
    }
}

fn prepare_input(state: &State) -> io::Result<Prepared> {
    if state.force_fields.family != ForceFieldFamily::OrcaSurff {
        return Err(io::Error::other("The ORCA backend requires SURFF."));
    }

    let set = state
        .selected_force_field()
        .surff()
        .ok_or_else(|| io::Error::other("SURFF parameters are not loaded"))?;
    let err = |e: dynamics::ParamError| io::Error::other(e.descrip);
    set.validate_config(&state.to_save.md.config).map_err(err)?;
    let charge = set.charge().map_err(err)?;
    let alpb_solvent = set
        .validated_alpb_solvent()
        .map_err(err)?
        .map(str::to_owned);

    let placed = md::place_system(state, ForceFieldFamily::OrcaSurff, "ORCA")?;
    let (atoms, bonds) = combine(placed.molecules);
    let cores = state.volatile.md_local.orca_options.cores;

    let input = OrcaInput {
        task: Task::MolDynamics(dynamics_block(state)),
        method: Method::Surff,
        atoms,
        bonds: (!bonds.is_empty()).then_some(bonds),
        charge,
        nprocs: (cores > 1).then_some(cores),
        surff: (!set.options.is_default()).then(|| set.options.clone()),
        alpb_solvent,
        ..Default::default()
    };

    Ok(Prepared {
        input,
        mols: placed.mols,
        peptide_atoms: placed.peptide_atoms,
    })
}

/// Writes `input.inp`, and `topology.mol` for the bonds.
pub fn save_input_files(state: &State, path: &Path) -> io::Result<()> {
    prepare_input(state)?.input.save_files(path)
}

pub fn launch_md(state: &mut State) {
    if state.volatile.thread_receivers.orca_md.is_some() {
        handle_err(&mut state.ui, "An ORCA MD run is already active.".into());

        return;
    }

    let prepared = prepare_input(state).and_then(|p| {
        let executable = state
            .selected_force_field()
            .surff()
            .map(|set| set.executable.clone())
            .ok_or_else(|| io::Error::other("SURFF parameters are not loaded"))?
            .map_or_else(
                || {
                    crate::external_tools::paths::find_executable_if_ready(
                        crate::external_tools::Tool::Orca,
                    )
                },
                Ok,
            )?;
        check_mpi(&executable, &p.input.make_inp())?;

        let directory = std::path::absolute(bio_files::md_out::create_run_dir("orca")?)?;

        Ok((p, executable, directory))
    });
    let (prepared, executable, directory) = match prepared {
        Ok(v) => v,
        Err(error) => {
            handle_err(&mut state.ui, error.to_string());

            return;
        }
    };
    let Task::MolDynamics(md_block) = &prepared.input.task else {
        unreachable!()
    };

    // Read only every nth frame once the run is done, so they fit the auto load limits.
    let total_frames = md_block.num_frames();
    let n_atoms = prepared.input.atoms.len();
    let auto_load = AutoLoad::new(
        total_frames,
        posits_frame_bytes(n_atoms),
        orca_frame_bytes(n_atoms),
        state.to_save.md.max_traj_auto_load_gb,
        LoadKind::Pending,
    );
    let num_steps = u64::from(md_block.steps) + u64::from(md_block.minimize_steps.unwrap_or(0));
    let dt = state.to_save.md.dt;

    let (tx, receiver) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let step = Arc::new(AtomicU64::new(0));
    let (worker_cancel, worker_step) = (cancel.clone(), step.clone());
    let computation = state.volatile.ongoing_computations.start(
        ComputationType::MolecularDynamics,
        "ORCA",
        Some(format!("{} steps", md_block.steps)),
    );
    state.volatile.md_local.run = None;
    state.volatile.md_local.launching = false;
    state.volatile.md_local.mol_dynamics = None;

    thread::spawn(move || {
        let start = Instant::now();
        let options = RunOptions {
            executable: Some(&executable),
            cancel: Some(&worker_cancel),
            md_step: Some(&worker_step),
            frame_step: auto_load.step,
            ..Default::default()
        };

        let result = prepared
            .input
            .run_in(&directory, &options)
            .and_then(|output| match output {
                OrcaOutput::Dynamics(output) => Ok(output),
                _ => Err(io::Error::other("ORCA returned no MD output")),
            })
            .map(|output| {
                save_viewer_mols(&prepared.mols, &output.directory);

                RunResult {
                    output,
                    mols: prepared.mols,
                    peptide_atoms: prepared.peptide_atoms,
                    dt,
                    elapsed: start.elapsed(),
                    auto_load,
                }
            })
            .map_err(|error| error.to_string());

        drop(computation);
        let _ = tx.send(result);
    });

    state.volatile.thread_receivers.orca_md = Some(OrcaMdRun {
        receiver,
        cancel,
        step,
        num_steps,
    });

    let mut msg = String::from("Running ORCA MD...");
    if let Some(limit) = auto_load.limit {
        msg += &format!(
            " Frame step {} on load, {}.",
            auto_load.step,
            limit.describe()
        );
    }
    handle_success(&mut state.ui, msg);
}

/// So the run folder opens later with its molecules.
fn save_viewer_mols(mols: &ViewerMols, directory: &Path) {
    let mols: Vec<_> = mols
        .iter()
        .map(|(kind, mol, count)| ((*kind).into(), mol.clone(), *count))
        .collect();
    let set = md::viewer::ViewerMolSet::from_mols("ORCA MD".into(), &mols);

    let set_path = directory.join(crate::project::MD_MOLECULE_SET_FILE);
    if let Err(error) = crate::project::save_md_mol_set(&set_path, &set) {
        eprintln!("Error saving the ORCA molecule set: {error}");
    }
    if let Err(error) = save_mol_set_as_gro(&set, &directory.join("molecules.gro")) {
        eprintln!("Error saving the ORCA viewer molecules: {error}");
    }
}

fn snapshots(frames: Vec<MdFrame>, energies: &[MdEnergies], step: usize) -> Vec<Arc<Snapshot>> {
    let by_step: HashMap<_, _> = energies.iter().map(|e| (e.step, e)).collect();

    frames
        .into_iter()
        .step_by(step.max(1))
        .map(|frame| {
            let row = frame.step.and_then(|s| by_step.get(&s));
            let potential = frame
                .energy_potential
                .or_else(|| row.map(|r| r.potential * KJ_PER_HARTREE));
            let energy_data = potential.map(|potential| {
                OutputEnergy {
                    potential_energy: Some(potential as f32),
                    kinetic_energy: Some(
                        row.map_or(f32::NAN, |r| (r.kinetic * KJ_PER_HARTREE) as f32),
                    ),
                    temperature: Some(row.map_or(f32::NAN, |r| r.temperature as f32)),
                    pressure: Some(f32::NAN),
                    volume: Some(f32::NAN),
                    density: Some(f32::NAN),
                    ..Default::default()
                }
                .into()
            });

            Arc::new(Snapshot {
                // fs to ps.
                time: frame.time / 1_000.,
                atom_posits: frame
                    .geometry
                    .atoms
                    .iter()
                    .map(|a| a.posit.into())
                    .collect(),
                energy_data,
                ..Default::default()
            })
        })
        .collect()
}

pub fn poll_md(state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates) {
    let result = match state
        .volatile
        .thread_receivers
        .orca_md
        .as_ref()
        .map(|run| run.receiver.try_recv())
    {
        Some(Ok(result)) => result,
        Some(Err(TryRecvError::Disconnected)) => Err("ORCA MD worker disconnected".into()),
        _ => return,
    };
    state.volatile.thread_receivers.orca_md = None;

    let result = match result {
        Ok(result) => result,
        Err(error) => {
            handle_err(&mut state.ui, error);

            return;
        }
    };

    // The worker read with a step chosen at launch. Step further if the estimate fell short.
    let output = result.output;
    let n_atoms = output.frames.first().map_or(0, |f| f.geometry.atoms.len());
    let post = AutoLoad::new(
        output.frames.len(),
        posits_frame_bytes(n_atoms),
        posits_frame_bytes(n_atoms),
        state.to_save.md.max_traj_auto_load_gb,
        LoadKind::InMemory,
    );
    let snaps = snapshots(output.frames, &output.energies, post.step);
    let load = result.auto_load.then(post);
    let load_info = load.summary(&snaps, output.total_frames);

    if snaps.is_empty() {
        handle_err(
            &mut state.ui,
            format!(
                "ORCA MD wrote no frames. Files: {}",
                output.directory.display()
            ),
        );

        return;
    }

    let mol_refs: Vec<_> = result
        .mols
        .iter()
        .map(|(kind, mol, count)| (*kind, mol, *count))
        .collect();
    let viewer = &mut state.volatile.md_local.viewer;
    viewer.add_mol_set(&mol_refs, 0);
    viewer.mol_set_active = Some(viewer.mol_sets.len() - 1);

    let run_path = output.directory.join(crate::project::MD_MOLECULE_SET_FILE);
    if let Some(set) = viewer.mol_sets.last_mut() {
        set.name = "ORCA MD".into();
        set.path = Some(run_path.clone());
    }
    state.volatile.md_local.pep_atom_set = result.peptide_atoms;

    md::trajectory::set_viewed(&mut state.trajectories, None);

    let mut trajectory = Trajectory::new_in_memory(
        snaps.clone(),
        format!("ORCA run {}", state.trajectories.len() + 1),
        result.dt,
    );
    trajectory.source_frame_step = load.step;
    trajectory.ui_active = true;
    trajectory.run_mol_set_path = Some(run_path);
    state.experiment.add_md(
        &output.directory,
        crate::md::MdBackend::Orca,
        trajectory.display_name.clone(),
    );
    state.trajectories.push(trajectory);

    state.volatile.md_local.replace_snaps(snaps);
    reset_camera(state, scene, updates, VIEW_DIR_FRONT);
    md::viewer::draw_mols(state, scene, updates);

    // SURFF in ORCA 7.0.0 can blow up within a few steps.
    let target = state.to_save.md.config.temp_target as f64;
    if let Some(hot) = output
        .energies
        .iter()
        .find(|e| !e.temperature.is_finite() || e.temperature > (10. * target).max(5_000.))
    {
        handle_err(
            &mut state.ui,
            format!(
                "ORCA MD became unstable: {:.3e} K at step {}. Files: {}",
                hot.temperature,
                hot.step,
                output.directory.display()
            ),
        );

        return;
    }

    let status = if output.stopped {
        "stopped"
    } else {
        "complete"
    };
    handle_success(
        &mut state.ui,
        format!(
            "ORCA MD {status} in {}. Files: {}. {load_info}",
            format_elapsed(result.elapsed),
            output.directory.display()
        ),
    );
}
