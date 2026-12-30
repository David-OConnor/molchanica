//! Quantum chemistry forms share the tool runner's progress, history and results browser.

pub(super) mod axtb;
pub(super) mod bond_orders;
#[cfg(cuest)]
pub(super) mod cuest;
mod electronic;
pub(super) mod forms;
pub(super) mod hartree;
mod methods;
mod neb;
pub(super) mod orca;
pub(super) mod pocket;
mod qmmm;
pub(super) mod results;
#[cfg(feature = "rustiq")]
pub(super) mod rustiq;
pub(super) mod xtb;

use std::{
    cell::Cell,
    collections::HashMap,
    fs, io,
    ops::RangeInclusive,
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use bio_files::xyz::Xyz;
use egui::{
    Button, CollapsingHeader, Color32, ComboBox, DragValue, Grid, Id, RichText, TextBuffer,
    TextEdit, TextFormat, TextStyle, Ui, text::LayoutJob,
};
use graphics::{EngineUpdates, Scene};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{
    MolGenericRef, MolGenericRefMut, MolType, MoleculeGeneric,
    common::{MoleculeCommon, PartialChargeType},
    small::MoleculeSmall,
};
use na_seq::Element;
use serde_json::Value;

use self::forms::InputMode;
use super::{
    compute_selector,
    external_tools::{backend_ui, tool_links},
    flex_lists::PageLists,
    remote_token_ui,
    tool_runner::{JobAction, ToolWindow, ToolWindowKind, activity, remote_token, tool_window},
};
use crate::{
    edit_history::{self, EditorSnapshot},
    external_tools::{
        self, RunControl, Tool,
        remote::ComputeTarget,
        shared_adapter::AdapterResult,
        tool_form::{FieldKind, FieldOption, FormContract, FormField},
    },
    file_io::FileDialog,
    mol_editor::QmOptimization,
    mol_manip::ManipMode,
    project::qc,
    quantum_chem::{
        Choice, KCAL_PER_HARTREE,
        axtb_qc::{AxtbJob, AxtbMethod, AxtbParams, AxtbTask},
        hartree_qc::HartreeJob,
        input_geometry::{read_xyz_positions, xyz_rows},
        orca::{
            Execution, JobFile, JobFileSource, OrcaJob, irc, qmmm as orca_qmmm, referenced_files,
        },
        overridden,
        runs::MolTarget,
        xtb_qc::{XtbJob, XtbProgram},
    },
    selection::Selection,
    state::{OperatingMode, State},
    ui::{COL_SPACING, COLOR_ACTION, COLOR_AMBER, misc::resizable_text_edit},
    util::{RedrawFlags, handle_err, handle_success},
};

pub(super) const JOB_HEADING_SIZE: f32 = 16.;

pub(super) fn job_heading(ui: &mut Ui, results: bool) {
    let label = if results { "Job Results" } else { "Job setup" };
    ui.label(
        RichText::new(label)
            .color(Color32::WHITE)
            .size(JOB_HEADING_SIZE)
            .strong(),
    );
}

/// The backends this window offers.
pub(super) const BACKENDS: &[Tool] = &[
    Tool::Psi4,
    Tool::PyScf,
    Tool::Orca,
    Tool::Xtb,
    Tool::Gxtb,
    Tool::Axtb,
    #[cfg(feature = "rustiq")]
    Tool::RustIq,
    Tool::Hartree,
    #[cfg(cuest)]
    Tool::Cuest,
];

pub(super) fn supports_remote(tool: Tool) -> bool {
    matches!(tool, Tool::Psi4 | Tool::PyScf | Tool::Xtb | Tool::Gxtb)
}

const NO_MD_MOLS: &str = "No molecules are selected for MD. Select them with MD in the sidebar.";

/// Which molecules a form's geometry is taken from.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum GeometryFrom {
    Active,
    Protein(usize),
    Ligand(usize),
    ProteinLigand(usize, usize),
    /// Every molecule selected for MD, at their current positions.
    MdSelection,
}

/// Work the tool window asks of this window, which needs the rest of the program's state.
pub(super) enum QcRequest {
    /// Put these molecules' atoms in the selected form's geometry.
    FormGeometry(GeometryFrom),
    /// Put these molecules' atoms in the selected backend's entered input, in place of its own.
    TextGeometry(GeometryFrom),
    OrcaBuildForceField,
    /// Put these molecules' atoms in the ORCA NEB product, or a file its input refers to.
    OrcaAtoms(orca::GeometrySlot, GeometryFrom),
    /// Write the ORCA input text from its parameters.
    OrcaText,
    OrcaRun,
    OrcaIrc {
        directory: PathBuf,
        settings: irc::Settings,
        qm_override: Option<&'static str>,
        wsl: bool,
        run: bool,
    },
    XtbRun(XtbProgram),
    AxtbRun,
    #[cfg(feature = "rustiq")]
    RustiqRun,
    HartreeRun,
    #[cfg(cuest)]
    CuestRun,
    OpenOptimizedGeometry(PathBuf),
    PickQmmmProject(PathBuf),
    OpenQmmm {
        path: PathBuf,
        templates: orca_qmmm::Templates,
    },
    BrowseOrcaOutput(PathBuf),
    ViewVibrations(PathBuf),
    OpenGoatProducts(PathBuf),
    Apply(QcApply),
    ApplyBondOrders {
        destination: bond_orders::Destination,
        scheme: &'static str,
        source: bond_orders::Source,
        threshold: Option<f32>,
    },
}

/// A result to apply to the molecule a run was made from.
pub(super) enum QcApply {
    Geometry {
        target: MolTarget,
        path: PathBuf,
        energy_change: Option<String>,
    },
    Charges {
        target: MolTarget,
        scheme: String,
        values: Vec<f64>,
    },
}

pub(super) fn window(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    ui: &mut Ui,
) {
    if state
        .ui
        .tool_windows
        .quantum_chem()
        .load_threads(&mut state.to_save.quantum_threads)
    {
        state.to_save.save_flag = true;
    }

    let qc = state.ui.tool_windows.quantum_chem();
    let busy = qc.busy();

    ui.horizontal(|ui| {
        ui.add_enabled_ui(!busy, |ui| {
            ui.selectable_value(&mut qc.pocket.visible, false, "Single calculation");
            ui.selectable_value(&mut qc.pocket.visible, true, "Pocket or TS reaction");
        });

        if !qc.pocket.visible {
            ui.add_space(COL_SPACING);
            compute_selector(
                ui,
                &mut state.to_save.quantum_compute_target,
                "Run on this computer using the selected backend.",
            );
        }
    });

    if qc.pocket.visible {
        pocket::show(state, scene, updates, redraw, ui);
        return;
    }

    let browse = ui
        .horizontal(|ui| {
            recent_runs(qc, ui);
            qc.open_run_btn(ui);
            let browse = open_output_btn(ui);

            ui.add_space(COL_SPACING);
            qc.run_folder_btn(ui);

            browse
        })
        .inner;

    if browse {
        state.ui.browse_orca(None);
    }

    // Opening a run switches to its backend.
    let mut tool = state.ui.tool_windows.quantum_chem().tool();
    ui.horizontal(|ui| {
        ui.label("Backend");
        ui.add_enabled_ui(!busy, |ui| {
            ComboBox::from_id_salt("qc_backend")
                .selected_text(tool.spec().name())
                .show_ui(ui, |ui| {
                    for &backend in BACKENDS {
                        ui.selectable_value(&mut tool, backend, backend.spec().name())
                            .on_hover_text(backend.spec().summary());
                    }
                });
        });

        ui.add_space(COL_SPACING);
        tool_links(tool, ui);
    });
    state.ui.tool_windows.quantum_chem().set_tool(tool);
    if state.to_save.quantum_backend != Some(tool) {
        state.to_save.quantum_backend = Some(tool);
        state.to_save.save_flag = true;
    }

    if state.to_save.quantum_compute_target == ComputeTarget::Remote {
        if !supports_remote(tool) {
            ui.label(
                RichText::new(format!(
                    "{tool} isn't available remotely. Set Compute to Local to run it."
                ))
                .color(COLOR_AMBER),
            );
        } else {
            remote_token_ui(ui, &mut state.to_save.athanor_api_token);
        }
    } else {
        #[cfg(windows)]
        ui.add_enabled_ui(!busy, |ui| wsl_ui(state, tool, ui));

        if !state.ui.tool_windows.quantum_chem().uses_wsl() {
            backend_ui(state, tool, ui);

            if tool == Tool::Orca
                && let Some(helper) = state.ui.tool_windows.quantum_chem().orca.xtb_program()
            {
                backend_ui(state, helper, ui);
            }
        }
    }

    ui.separator();

    let sources = forms::GeometrySources {
        ligands: state
            .ligands
            .iter()
            .enumerate()
            .map(|(i, l)| summary(state, &[(MolType::Ligand, i, &l.common)]))
            .collect(),
        proteins: state
            .peptides
            .iter()
            .enumerate()
            .map(|(i, p)| mol_name(state, &(MolType::Peptide, i, &p.common)))
            .collect(),
        active: active_mol(state).map(|mol| summary(state, &[mol])),
        md: Some(md_mols(state))
            .filter(|mols| !mols.is_empty())
            .map(|mols| summary(state, &mols)),
    };
    state.ui.tool_windows.quantum_chem().sources = sources;
    tool_window(state, ToolWindowKind::QuantumChemistry, scene, updates, ui);

    if state
        .ui
        .tool_windows
        .quantum_chem()
        .save_threads(&mut state.to_save.quantum_threads)
    {
        state.to_save.save_flag = true;
    }

    if let Some(request) = state.ui.tool_windows.quantum_chem().take_request() {
        handle_request(state, request, redraw, scene, updates, ui);
    }
}

#[cfg(windows)]
fn wsl_ui(state: &mut State, tool: Tool, ui: &mut Ui) {
    let settings = &mut state.to_save.quantum_wsl;
    let saved = settings.clone();
    match tool {
        Tool::Orca => {
            ui.horizontal(|ui| {
                ui.label("Run ORCA in");
                ui.selectable_value(&mut settings.orca, false, "Windows");
                ui.selectable_value(&mut settings.orca, true, "WSL 2")
                    .on_hover_text(
                        "Use the Linux installation. Enable GPU RI-JK under SCF and numerics.",
                    );
            });
        }
        #[cfg(cuest)]
        Tool::Cuest => (),
        _ => return,
    }

    if tool != Tool::Orca || settings.orca {
        ui.collapsing("WSL settings", |ui| {
            let (path, hint) = if tool == Tool::Orca {
                (&mut settings.orca_path, "Auto · ~/orca/orca, /opt/orca/orca or PATH")
            } else {
                (&mut settings.pauli_path, "Auto · pauli_effect on PATH")
            };
            Grid::new("qc_wsl").num_columns(2).show(ui, |ui| {
                for (label, value, hint) in [
                    ("Distribution", &mut settings.distro, "Default WSL distribution"),
                    ("Linux executable", path, hint),
                    ("Linux library paths", &mut settings.libraries, "Optional · /opt/cuest/lib:/opt/cuda/lib64"),
                ] {
                    ui.label(label);
                    ui.add(TextEdit::singleline(value).hint_text(hint).desired_width(320.));
                    ui.end_row();
                }
            });
            ui.weak("Use absolute Linux paths. Both backends share the distribution and library paths.");
            if tool == Tool::Orca {
                ui.weak("Use the ORCA 7 CUDA build for GPU jobs. Parallel runs need Open MPI in WSL.");
            } else {
                ui.weak("Install the Pauli Effect CLI, CUDA 13 and cuEST 0.3 in WSL. D4 and gCP require libdftd4.so and libs-dftd3.so.");
            }
        });
    }

    state.to_save.save_flag |= *settings != saved;
    if tool == Tool::Orca {
        state.ui.tool_windows.quantum_chem().orca.params.execution = if settings.orca {
            Execution::Wsl(settings.clone())
        } else {
            Execution::Native
        };
    }
}

fn open_output_btn(ui: &mut Ui) -> bool {
    ui.button("Open output / Hessian / PES")
        .on_hover_text("ORCA .out, .hess, .carthess, xTB g98.out, *_trj.xyz, .relaxscanact.dat, .allxyz or pocket.json")
        .clicked()
}

/// A dropdown of recent runs from every backend, newest first. Picking one shows its results.
fn recent_runs(window: &mut ToolWindow, ui: &mut Ui) {
    let picked = ComboBox::from_id_salt("recent_qc_runs")
        .selected_text("Recent")
        .height(360.)
        .show_ui(ui, |ui| {
            // Read from disk as the list opens, and kept while it's open.
            let runs = window
                .recent_runs
                .get_or_insert_with(|| crate::quantum_chem::runs::recent(BACKENDS));

            if runs.is_empty() {
                ui.label("No saved runs");
            }

            runs.iter()
                .find(|run| {
                    ui.selectable_label(false, &run.label)
                        .on_hover_text(run.directory.display().to_string())
                        .clicked()
                })
                .map(|run| (run.directory.clone(), run.tool))
        })
        .inner;

    match picked {
        Some(Some((directory, tool))) => window.load_saved_run(directory, tool),
        Some(None) => {}
        // Closed; read afresh when it next opens.
        None => window.recent_runs = None,
    }
}

/// The form saved with a run from an input file, to choose it again.
fn upload_form(path: &Path) -> Value {
    serde_json::json!({ "input_mode": "upload", "input_file": path })
}

/// A molecule, and where to find it.
type MolRef<'a> = (MolType, usize, &'a MoleculeCommon);

fn common(state: &State, mol_type: MolType, index: usize) -> Option<&MoleculeCommon> {
    match mol_type {
        MolType::Peptide => state.peptides.get(index).map(|mol| &mol.common),
        MolType::Ligand => state.ligands.get(index).map(|mol| &mol.common),
        MolType::NucleicAcid => state.nucleic_acids.get(index).map(|mol| &mol.common),
        MolType::Lipid => state.lipids.get(index).map(|mol| &mol.common),
        MolType::Pocket => state.pockets.get(index).map(|mol| &mol.common),
        MolType::Water => None,
    }
}

fn active_mol(state: &State) -> Option<MolRef<'_>> {
    let (mol_type, index) = state.volatile.active_mol?;

    Some((mol_type, index, common(state, mol_type, index)?))
}

/// The molecules selected for MD. Pockets aren't simulated, so are left out.
fn md_mols(state: &State) -> Vec<MolRef<'_>> {
    let counts = [
        (MolType::Peptide, state.peptides.len()),
        (MolType::Ligand, state.ligands.len()),
        (MolType::NucleicAcid, state.nucleic_acids.len()),
        (MolType::Lipid, state.lipids.len()),
    ];

    counts
        .into_iter()
        .flat_map(|(mol_type, count)| (0..count).map(move |index| (mol_type, index)))
        .filter_map(|(mol_type, index)| Some((mol_type, index, common(state, mol_type, index)?)))
        .filter(|(_, _, mol)| mol.selected_for_md.is_some())
        .collect()
}

/// The molecule's name, as shown in the sidebar.
fn mol_name(state: &State, (mol_type, index, mol): &MolRef) -> String {
    state
        .get_mol(*mol_type, *index)
        .map_or_else(|| mol.ident.clone(), |m| m.name().into_owned())
}

/// A name for these molecules together, e.g. an input's title.
fn ensemble_name(state: &State, mols: &[MolRef]) -> String {
    if mols.len() > 3 {
        return format!("{} molecules", mols.len());
    }

    mols.iter()
        .map(|mol| mol_name(state, mol))
        .collect::<Vec<_>>()
        .join(" + ")
}

fn visible_indices<'a>(
    state: &'a State,
    (kind, index, mol): MolRef<'a>,
) -> impl Iterator<Item = usize> + 'a {
    let peptide = (kind == MolType::Peptide).then(|| &state.peptides[index]);

    orca_qmmm::visible_indices(mol, peptide)
}

fn summary(state: &State, mols: &[MolRef]) -> forms::MolSummary {
    forms::MolSummary {
        name: ensemble_name(state, mols),
        atom_count: mols
            .iter()
            .map(|&m| {
                if m.0 == MolType::Peptide && state.peptides[m.1].chains.iter().any(|c| !c.visible)
                {
                    visible_indices(state, m).count()
                } else {
                    m.2.atoms.len()
                }
            })
            .sum(),
    }
}

/// Atoms to put in a form's geometry, and where they came from.
struct Geometry {
    atoms: Vec<(Element, Vec3)>,
    inputs: qc::Inputs,
    /// The input's title.
    name: String,
    /// Where to apply results. Only for a single molecule.
    target: Option<MolTarget>,
    estimate: Option<electronic::Estimate>,
}

fn geometry_mols(state: &State, from: GeometryFrom) -> Vec<MolRef<'_>> {
    match from {
        GeometryFrom::Active => active_mol(state).into_iter().collect(),
        GeometryFrom::Ligand(i) => state
            .ligands
            .get(i)
            .map(|l| (MolType::Ligand, i, &l.common))
            .into_iter()
            .collect(),
        GeometryFrom::Protein(i) => state
            .peptides
            .get(i)
            .map(|p| (MolType::Peptide, i, &p.common))
            .into_iter()
            .collect(),
        GeometryFrom::ProteinLigand(pi, li) => {
            match (state.peptides.get(pi), state.ligands.get(li)) {
                (Some(p), Some(l)) => vec![
                    (MolType::Peptide, pi, &p.common),
                    (MolType::Ligand, li, &l.common),
                ],
                _ => Vec::new(),
            }
        }
        GeometryFrom::MdSelection => md_mols(state),
    }
}

fn geometry(state: &State, from: GeometryFrom) -> Result<Geometry, &'static str> {
    let mols = geometry_mols(state, from);

    if mols.is_empty() {
        return Err(match from {
            GeometryFrom::Active => "No active molecule. Select one first.",
            GeometryFrom::MdSelection => NO_MD_MOLS,
            GeometryFrom::Ligand(_)
            | GeometryFrom::Protein(_)
            | GeometryFrom::ProteinLigand(_, _) => "The selected molecule is no longer open.",
        });
    }

    capture_geometry(state, mols)
}

fn capture_geometry(state: &State, mols: Vec<MolRef<'_>>) -> Result<Geometry, &'static str> {
    let mut atoms = Vec::new();
    let mut inputs = Vec::new();
    for &entry @ (kind, index, common) in &mols {
        let ids: Vec<_> = visible_indices(state, entry).collect();
        if ids.is_empty() {
            continue;
        }

        let mol = state
            .get_mol(kind, index)
            .ok_or("Missing input molecule.")?;
        let params = state.mol_specific_params.get(&common.ident).cloned();
        let source = qc::Source::capture(mol, ids, params);
        let common = source.molecule.common();
        atoms.extend(
            source
                .indices
                .iter()
                .map(|&i| (common.atoms[i].element, common.atom_posits[i])),
        );
        inputs.push(source);
    }

    if atoms.is_empty() {
        return Err("The selection has no visible atoms.");
    }

    let target = match mols.as_slice() {
        [(mol_type, index, mol)] if atoms.len() == mol.atoms.len() => Some(MolTarget {
            mol_type: *mol_type,
            index: *index,
            ident: mol.ident.clone(),
            atom_count: mol.atoms.len(),
            atom_ids: atom_ids(mol).collect(),
        }),
        _ => None,
    };

    Ok(Geometry {
        atoms,
        inputs: inputs.into(),
        name: ensemble_name(state, &mols),
        target,
        estimate: if mols.iter().all(|m| m.0 == MolType::Ligand) {
            electronic::ligands(mols.iter().map(|m| m.2))
        } else {
            None
        },
    })
}

/// A quick g-xTB run with the built-in axtb.
#[derive(Clone, Copy)]
pub(in crate::ui) enum QuickRun {
    /// Single point, then open the wavefunction, density, HOMO and LUMO.
    Orbitals,
    /// Optimize, then apply the final geometry to the molecule.
    GeomOpt,
    EditorGeomOpt,
}

fn editor_geometry(state: &State) -> Result<Geometry, &'static str> {
    let mol = &state.mol_editor.mol.common;
    if mol.atoms.is_empty() || mol.atoms.len() != mol.atom_posits.len() {
        return Err("The editor has no valid geometry to optimize.");
    }

    Ok(Geometry {
        inputs: vec![qc::Source::capture(
            MolGenericRef::Small(&state.mol_editor.mol),
            (0..mol.atoms.len()).collect(),
            None,
        )]
        .into(),
        atoms: mol
            .atoms
            .iter()
            .zip(&mol.atom_posits)
            .map(|(atom, &position)| (atom.element, position))
            .collect(),
        name: mol.name.clone().unwrap_or_else(|| "Editor molecule".into()),
        target: None,
        estimate: electronic::ligand(mol),
    })
}

pub(in crate::ui) fn start_quick(state: &mut State, ui: &Ui, run: QuickRun) {
    let tool = Tool::Axtb;
    let editor = matches!(run, QuickRun::EditorGeomOpt);
    if editor && !state.mol_editor.can_optimize_qm() {
        return;
    }

    let geometry = if state.ui.tool_windows.quantum_chem().busy() {
        Err("A quantum chemistry job is already running.")
    } else if editor {
        editor_geometry(state)
    } else {
        geometry(state, GeometryFrom::Active)
    };

    let geometry = match geometry {
        Ok(geometry) => geometry,
        Err(error) => {
            handle_err(&mut state.ui, error.into());
            if editor {
                state.mol_editor.qm_optimization = QmOptimization::Finished(Err(error.into()));
            }

            return;
        }
    };

    // As the quantum chemistry window sets them.
    let threads = state
        .to_save
        .quantum_threads
        .get(&tool)
        .copied()
        .unwrap_or_else(|| crate::quantum_chem::default_threads().min(8));

    let (activity, action, task) = match run {
        QuickRun::Orbitals => (
            format!("Orbitals and electron density for {}", geometry.name),
            JobAction::QuickOrbitals,
            AxtbTask::SinglePoint,
        ),
        QuickRun::GeomOpt | QuickRun::EditorGeomOpt => (
            format!("Geometry optimization of {}", geometry.name),
            JobAction::QuickOpt { editor },
            AxtbTask::Optimize,
        ),
    };

    if matches!(run, QuickRun::GeomOpt)
        && let Some(target) = &geometry.target
        && target.mol_type == MolType::Ligand
    {
        state.ui.tool_windows.optimizing_ligand = Some(target.ident.clone());
    }

    let name = Some(geometry.name.clone());
    let window = state.ui.tool_windows.quantum_chem();
    window.set_tool(tool);
    window.start_qc(
        ui,
        &state.volatile.ongoing_computations,
        activity,
        name,
        action,
        move |control| run_quick(geometry, task, threads, control),
    );

    if editor {
        state.mol_editor.qm_optimization =
            QmOptimization::Running(EditorSnapshot::signature(state));
    }
}

/// g-xTB with axtb, at default settings.
fn run_quick(
    geometry: Geometry,
    task: AxtbTask,
    threads: u32,
    control: &RunControl,
) -> io::Result<AdapterResult> {
    let mut params = AxtbParams {
        task,
        threads,
        molden: true,
        geometry: xyz_rows(&geometry.atoms),
        ..Default::default()
    };
    params.set_method(AxtbMethod::Gxtb);
    if let Some(estimate) = geometry.estimate {
        (params.charge, params.multiplicity) = estimate.values();
    }

    let mut job = AxtbJob::new(&params, &geometry.name, geometry.target)?;
    job.inputs = geometry.inputs;

    crate::quantum_chem::axtb_qc::run(job, control)
}

pub(super) fn finish_editor_optimization(
    state: &mut State,
    redraw: &mut RedrawFlags,
    result: Result<(PathBuf, String), String>,
) {
    let QmOptimization::Running(input) = std::mem::take(&mut state.mol_editor.qm_optimization)
    else {
        return;
    };

    let result = result.and_then(|(path, energy_change)| {
        if state.volatile.operating_mode != OperatingMode::MolEditor
            || state.mol_editor.md.running
            || state.volatile.mol_manip.mode != ManipMode::None
            || EditorSnapshot::signature(state) != input
        {
            return Err(
                "The editor molecule changed during optimization. Run Geom opt (QM) again.".into(),
            );
        }

        let positions = read_xyz_positions(&path)
            .map_err(|error| format!("Couldn't read the optimized geometry: {error}"))?;
        if positions.len() != state.mol_editor.mol.common.atoms.len()
            || positions.iter().any(|p| !p.magnitude_squared().is_finite())
        {
            return Err(
                "The optimized geometry has invalid coordinates or the wrong atom count.".into(),
            );
        }

        let before = EditorSnapshot::capture(state);
        let revision = state.volatile.history.revision;
        state.mol_editor.apply_qm_geometry(positions);
        edit_history::record_editor(state, before, revision);
        redraw.ligand = true;

        Ok(energy_change)
    });

    state.mol_editor.qm_optimization = QmOptimization::Finished(result);
}

fn handle_request(
    state: &mut State,
    request: QcRequest,
    redraw: &mut RedrawFlags,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    ui: &Ui,
) {
    match request {
        QcRequest::FormGeometry(from) => {
            let geometry = match geometry(state, from) {
                Ok(geometry) => geometry,
                Err(error) => {
                    state
                        .ui
                        .tool_windows
                        .quantum_chem()
                        .set_error(error.to_owned());
                    return;
                }
            };

            let source = forms::GeometrySource::new(
                xyz_rows(&geometry.atoms),
                geometry.name,
                geometry.target,
                geometry.estimate,
                geometry.inputs,
            );
            let window = state.ui.tool_windows.quantum_chem();

            match window.tool() {
                Tool::Xtb => window.xtb.set_geometry(source),
                Tool::Gxtb => window.gxtb.set_geometry(source),
                Tool::Axtb => window.axtb.set_geometry(source),
                #[cfg(feature = "rustiq")]
                Tool::RustIq => window.rustiq.set_geometry(source),
                Tool::Hartree => window.hartree.set_geometry(source),
                Tool::Orca => {
                    let regions = qmmm::regions(state, from);
                    let params = &state.ui.tool_windows.quantum_chem().orca.params;
                    let prepare_mm = !regions.standalone_xyz
                        && params.task == crate::quantum_chem::orca::OrcaTask::Qmmm
                        && !params.qm_surff()
                        && (params.qmmm_ff.trim().is_empty()
                            || params.qmmm_ff == "system.ORCAFF.prms");
                    let mm = prepare_mm.then(|| qmmm::prepare(state, from));

                    let window = state.ui.tool_windows.quantum_chem();
                    window.orca.set_geometry(source);
                    window.orca.qmmm_regions = regions;
                    window.orca.geometry_from = Some(from);

                    match mm {
                        Some(Ok(force_field)) => {
                            window.orca.params.prepared_qmmm_ff = Some(force_field);
                            window.orca.params.qmmm_ff = "system.ORCAFF.prms".into();
                        }
                        Some(Err(error)) => window.set_error(error),
                        None => {}
                    }
                }
                _ => window.set_form_geometry(source),
            }
        }
        QcRequest::OrcaBuildForceField => {
            let form = &state.ui.tool_windows.quantum_chem().orca;
            let Some(from) = form.geometry_from else {
                return;
            };
            let expected = form.params.geometry.clone();
            let result = match geometry(state, from) {
                Ok(geometry) if xyz_rows(&geometry.atoms) == expected => qmmm::prepare(state, from),
                _ => Err("Select the molecules again to match the current geometry.".to_owned()),
            };
            let window = state.ui.tool_windows.quantum_chem();
            match result {
                Ok(force_field) => {
                    window.orca.params.prepared_qmmm_ff = Some(force_field);
                    window.orca.params.qmmm_ff = "system.ORCAFF.prms".into();
                }
                Err(error) => window.set_error(error),
            }
        }
        QcRequest::OrcaAtoms(slot, from) => {
            if let orca::GeometrySlot::File(name) = &slot
                && name.ends_with(".ORCAFF.prms")
            {
                let force_field = qmmm::prepare(state, from);
                let label = ensemble_name(state, &geometry_mols(state, from));
                let window = state.ui.tool_windows.quantum_chem();
                match force_field {
                    Ok(force_field) => window.orca.set_amber_file(name, &force_field, label),
                    Err(error) => window.set_error(error),
                }
                return;
            }
            let geometry = geometry(state, from);
            let window = state.ui.tool_windows.quantum_chem();

            match geometry {
                Ok(geometry) => window.orca.set_atoms(
                    slot,
                    xyz_rows(&geometry.atoms),
                    geometry.name,
                    geometry.inputs,
                ),
                Err(error) => window.set_error(error.to_owned()),
            }
        }
        QcRequest::TextGeometry(from) => {
            let geometry = geometry(state, from);
            let window = state.ui.tool_windows.quantum_chem();

            match geometry {
                Ok(geometry) => window.set_text_geometry(
                    xyz_rows(&geometry.atoms),
                    geometry.name,
                    geometry.inputs,
                ),
                Err(error) => window.set_error(error.to_owned()),
            }
        }
        QcRequest::OrcaText => {
            let window = state.ui.tool_windows.quantum_chem();
            window.orca.set_text_from_params();
        }
        QcRequest::OrcaRun | QcRequest::OrcaIrc { .. } => {
            if let QcRequest::OrcaIrc {
                directory,
                settings,
                qm_override,
                wsl,
                run,
            } = request
            {
                let remote = state.to_save.quantum_compute_target == ComputeTarget::Remote;
                let window = state.ui.tool_windows.quantum_chem();
                if window.busy() {
                    window.set_error("Wait for the running job to finish.".into());
                    return;
                }
                if run && remote {
                    window.set_error("Set Compute to Local to run ORCA.".into());
                    return;
                }

                // The files may have changed since the results page was opened.
                let mut setup = match irc::Setup::read(&directory, settings) {
                    Ok(setup) => setup,
                    Err(error) => {
                        window.set_error(error);
                        return;
                    }
                };
                if run && !setup.stationary {
                    window
                        .set_error("Review the stationary point with Configure IRC first.".into());
                    return;
                }

                #[cfg(windows)]
                if wsl {
                    let mut settings = state.to_save.quantum_wsl.clone();
                    settings.orca = true;
                    setup.params.execution = Execution::Wsl(settings);
                }
                #[cfg(not(windows))]
                if wsl && run {
                    window.set_error(
                        "This run used WSL. Use Configure IRC to select a local ORCA installation."
                            .into(),
                    );
                    return;
                }

                if let Some(method) = qm_override {
                    if run || setup.text.is_some() {
                        window.set_error("Review the QM method in job setup.".into());
                        return;
                    }

                    setup.params.method = method.to_owned();
                    setup.params.method_custom.clear();
                    setup.params.irc_hessian = None;
                }

                let form = orca::OrcaForm::for_irc(&directory, setup);
                if run && let Some(reason) = form.not_ready() {
                    window.set_error(reason.to_owned());
                    return;
                }
                if run
                    && form.params.execution == Execution::Native
                    && !external_tools::is_installed(Tool::Orca)
                {
                    window.set_error("Locate the ORCA executable before running IRC.".into());
                    return;
                }

                window.show_irc_setup(form);
                if qm_override.is_some() {
                    window.set_message(
                        "QM method changed. Check the basis and solvent. Reoptimize the TS and \
                         verify its frequencies at this level before following the IRC. \
                         This setup skips the original Hessian."
                            .into(),
                    );
                }
                if !run {
                    #[cfg(windows)]
                    if state.to_save.quantum_wsl.orca != wsl {
                        state.to_save.quantum_wsl.orca = wsl;
                        state.to_save.save_flag = true;
                    }

                    return;
                }
            }

            let computations = &state.volatile.ongoing_computations;
            let window = state.ui.tool_windows.quantum_chem();
            let form = &mut window.orca;
            form.refresh();

            let name = match form.mode {
                InputMode::Parameters => form.source_name().map(str::to_owned),
                _ => None,
            };
            let job = match form.mode {
                InputMode::Parameters => Ok(form.parameters_job()),
                InputMode::Text => Ok(form.text_job()),
                InputMode::Upload => {
                    let path = Path::new(form.input_file.trim());
                    fs::read_to_string(path)
                        .map(|text| {
                            let files = files_beside(&text, path.parent());
                            let mut job = OrcaJob::from_text(text, "upload", files);
                            job.execution = form.params.execution.clone();
                            job.form = Some(upload_form(path));

                            job
                        })
                        .map_err(|error| format!("Couldn't read the input file: {error}"))
                }
            };

            match job {
                Ok(job) => window.start_qc(
                    ui,
                    computations,
                    job.activity.clone(),
                    name,
                    JobAction::Run,
                    move |control| crate::quantum_chem::orca::run(job, control),
                ),
                Err(error) => window.set_error(error),
            }
        }
        QcRequest::XtbRun(program) => {
            let remote = state.to_save.quantum_compute_target == ComputeTarget::Remote;
            let token = remote_token(&state.to_save.athanor_api_token);
            let computations = &state.volatile.ongoing_computations;
            let window = state.ui.tool_windows.quantum_chem();
            let form = window.xtb_form(program);
            form.refresh();

            let name = form.source_name().map(str::to_owned);
            match XtbJob::new(&form.params, form.title(), form.target()) {
                Ok(mut job) => {
                    job.inputs = form.inputs();
                    window.start_qc(
                        ui,
                        computations,
                        activity(&job.activity, remote),
                        name,
                        JobAction::Run,
                        move |control| {
                            if remote {
                                job.run_remote(token, control)
                            } else {
                                crate::quantum_chem::xtb_qc::run(job, control)
                            }
                        },
                    )
                }
                Err(error) => window.set_error(error.to_string()),
            }
        }
        QcRequest::AxtbRun => {
            let computations = &state.volatile.ongoing_computations;
            let window = state.ui.tool_windows.quantum_chem();
            let form = &mut window.axtb;
            form.refresh();

            let name = form.source_name().map(str::to_owned);
            match AxtbJob::new(&form.params, form.title(), form.target()) {
                Ok(mut job) => {
                    job.inputs = form.inputs();
                    window.start_qc(
                        ui,
                        computations,
                        job.activity.clone(),
                        name,
                        JobAction::Run,
                        move |control| crate::quantum_chem::axtb_qc::run(job, control),
                    )
                }
                Err(error) => window.set_error(error.to_string()),
            }
        }
        #[cfg(feature = "rustiq")]
        QcRequest::RustiqRun => {
            use crate::quantum_chem::rustiq::RustiqJob;

            let computations = &state.volatile.ongoing_computations;
            let window = state.ui.tool_windows.quantum_chem();
            let form = &mut window.rustiq;
            form.refresh();

            let name = match form.mode {
                InputMode::Parameters => form.source_name().map(str::to_owned),
                _ => None,
            };
            let job = match form.mode {
                InputMode::Parameters => {
                    RustiqJob::from_params(&form.params, form.title(), form.target()).map(
                        |mut job| {
                            job.inputs = form.inputs();

                            job
                        },
                    )
                }
                InputMode::Text => {
                    RustiqJob::from_text(form.text.clone(), None, &form.params, "text").map(
                        |mut job| {
                            job.set_inputs(form.text_inputs.clone());

                            job
                        },
                    )
                }
                InputMode::Upload => {
                    let path = Path::new(form.input_file.trim());
                    fs::read_to_string(path)
                        .map_err(|error| {
                            io::Error::new(
                                error.kind(),
                                format!("Couldn't read the input file: {error}"),
                            )
                        })
                        .and_then(|text| {
                            let mut job =
                                RustiqJob::from_text(text, path.parent(), &form.params, "upload")?;
                            job.form = Some(upload_form(path));

                            Ok(job)
                        })
                }
            };

            match job {
                Ok(job) => window.start_qc(
                    ui,
                    computations,
                    job.activity.clone(),
                    name,
                    JobAction::Run,
                    move |control| crate::quantum_chem::rustiq::run(job, control),
                ),
                Err(error) => window.set_error(error.to_string()),
            }
        }
        #[cfg(cuest)]
        QcRequest::CuestRun => {
            #[cfg(windows)]
            let settings = state.to_save.quantum_wsl.clone();
            let computations = &state.volatile.ongoing_computations;
            let window = state.ui.tool_windows.quantum_chem();
            let form = &window.cuest;
            let params = form.params.clone();
            let source = form.source();
            let name = source.map(|s| s.name.clone());
            let title = name.clone().unwrap_or_else(|| "Molecule".into());
            let target = source.and_then(|s| s.target(&params.geometry));
            let inputs = source
                .filter(|s| s.unedited(&params.geometry))
                .map(|s| s.inputs.clone())
                .unwrap_or_default();

            window.start_qc(
                ui,
                computations,
                format!(
                    "cuEST {} · {} of {title}",
                    params.task.name(),
                    params.settings.method.name()
                ),
                name,
                JobAction::Run,
                move |control| {
                    crate::quantum_chem::cuest::run(
                        params,
                        &title,
                        target,
                        inputs,
                        control,
                        #[cfg(windows)]
                        &settings,
                    )
                },
            );
        }
        QcRequest::HartreeRun => {
            let computations = &state.volatile.ongoing_computations;
            let window = state.ui.tool_windows.quantum_chem();
            let form = &mut window.hartree;
            form.refresh();

            let name = form.source_name().map(str::to_owned);
            match HartreeJob::new(&form.params, form.title(), form.target()) {
                Ok(mut job) => {
                    job.inputs = form.inputs();
                    window.start_qc(
                        ui,
                        computations,
                        job.activity.clone(),
                        name,
                        JobAction::Run,
                        move |control| crate::quantum_chem::hartree_qc::run(job, control),
                    )
                }
                Err(error) => window.set_error(error.to_string()),
            }
        }
        QcRequest::ApplyBondOrders {
            destination,
            scheme,
            source,
            threshold,
        } => match assign_bond_orders(
            state,
            destination,
            source,
            threshold,
            redraw,
            scene,
            updates,
        ) {
            Ok((name, count)) => {
                let message = if threshold.is_some() {
                    format!("Rebuilt bonds in {name} from {scheme} orders ({count} bonds)")
                } else {
                    format!("Assigned {scheme} orders to {count} bonds in {name}")
                };
                handle_success(&mut state.ui, message);
            }
            Err(error) => handle_err(&mut state.ui, error.to_string()),
        },
        QcRequest::PickQmmmProject(path) => {
            state.ui.tool_windows.quantum_chem().pick_qmmm_project(path)
        }
        QcRequest::OpenQmmm { path, templates } => match orca_qmmm::load(state, &path, templates) {
            Ok(molecules) => {
                let count = molecules.len();
                for source in molecules {
                    if let Some(params) = source.parameters {
                        let ident = source.molecule.common().ident.clone();
                        state.mol_specific_params.entry(ident).or_insert(params);
                    }

                    state.load_qc_molecule(source.molecule, scene, updates);
                }

                let noun = if count == 1 { "molecule" } else { "molecules" };
                state.ui.tool_windows.quantum_chem().set_message(format!(
                    "Opened {count} new {noun} with the final ORCA geometry."
                ));
            }
            Err(error) => state
                .ui
                .tool_windows
                .quantum_chem()
                .set_error(format!("Couldn't restore the QM/MM molecules. {error}")),
        },
        QcRequest::OpenOptimizedGeometry(path) => {
            let molecule = Xyz::load(&path).and_then(|xyz| {
                if xyz.atoms.is_empty() {
                    return Err(io::Error::other("The optimized geometry has no atoms."));
                }

                MoleculeSmall::from_xyz(xyz, &path)
            });
            match molecule {
                Ok(mol) => state.load_qc_geometry_to_state(mol, scene, updates, &path),
                Err(error) => handle_err(
                    &mut state.ui,
                    format!("Couldn't open the optimized geometry: {error}"),
                ),
            }
        }
        QcRequest::BrowseOrcaOutput(path) => state.ui.browse_orca(Some(path)),
        QcRequest::ViewVibrations(path) => state.ui.view_vibrations(path),
        QcRequest::OpenGoatProducts(path) => match goat_products(&path) {
            Ok(products) => {
                let count = products.len();
                for (mol, path) in products {
                    state.load_qc_geometry_to_state(mol, scene, updates, &path);
                }
                handle_success(&mut state.ui, format!("Opened {count} GOAT-REACT products"));
            }
            Err(error) => handle_err(
                &mut state.ui,
                format!("Couldn't open the GOAT-REACT products: {error}"),
            ),
        },
        QcRequest::Apply(apply) => apply_result(state, apply, redraw),
    }
}

fn goat_products(path: &Path) -> io::Result<Vec<(MoleculeSmall, PathBuf)>> {
    let frames = bio_files::xyz::load_xyz_trajectory(path)?;
    if frames.len() <= 1 {
        return Err(io::Error::other(
            "The ensemble contains no products beyond the reference structure.",
        ));
    }

    let folder = path.with_extension("structures");
    fs::create_dir_all(&folder)?;

    frames
        .into_iter()
        .skip(1)
        .enumerate()
        .map(|(index, frame)| {
            let path = folder.join(format!("GOAT-REACT product {}.xyz", index + 1));
            frame.save(&path)?;
            let mol = MoleculeSmall::from_xyz(frame, &path)?;

            Ok((mol, path))
        })
        .collect()
}

/// The files an ORCA input refers to by name that are in `folder`, to copy to the run folder.
fn files_beside(input: &str, folder: Option<&Path>) -> Vec<JobFile> {
    let folder = folder.unwrap_or(Path::new("."));

    referenced_files(input)
        .into_iter()
        .filter_map(|name| {
            let source = folder.join(&name);

            source.is_file().then(|| JobFile {
                name,
                source: JobFileSource::Copy(source),
            })
        })
        .collect()
}

/// Apply a run's geometry or charges to the molecule it was made from.
pub(super) fn apply_result(state: &mut State, apply: QcApply, redraw: &mut RedrawFlags) {
    let target = match &apply {
        QcApply::Geometry { target, .. } | QcApply::Charges { target, .. } => target.clone(),
    };

    let posits = match &apply {
        QcApply::Geometry { path, .. } => match read_xyz_positions(path) {
            Ok(posits) => Some(posits),
            Err(error) => {
                handle_err(
                    &mut state.ui,
                    format!("Couldn't read the final geometry: {error}"),
                );
                return;
            }
        },
        QcApply::Charges { .. } => None,
    };

    let Some(mut mol) = state
        .get_mol_mut(target.mol_type, target.index)
        .filter(|mol| mol.common().ident == target.ident)
    else {
        handle_err(
            &mut state.ui,
            format!(
                "{} is no longer open; the result wasn't applied.",
                target.ident
            ),
        );
        return;
    };

    let count = mol.common().atoms.len();
    let charges = matches!(apply, QcApply::Charges { .. });
    let msg = match apply {
        QcApply::Geometry { energy_change, .. } => {
            let posits = posits.unwrap_or_default();
            if posits.len() != count {
                let msg = format!(
                    "The geometry has {} atoms, but {} has {count}; it wasn't applied.",
                    posits.len(),
                    target.ident
                );
                handle_err(&mut state.ui, msg);
                return;
            }
            if !target.atom_ids.is_empty() && !atom_ids(mol.common()).eq(target.atom_ids) {
                handle_err(
                    &mut state.ui,
                    format!("The atom list in {} changed since this run.", target.ident),
                );
                return;
            }

            mol.common_mut().atom_posits = posits;
            let mut message = format!("Applied the final geometry to {}", target.ident);
            if let Some(energy_change) = energy_change {
                message.push_str(&format!(" · {energy_change}"));
            }

            message
        }
        QcApply::Charges { scheme, values, .. } => {
            if values.len() != count {
                let msg = format!(
                    "{} charges for {} atoms in {}; they weren't assigned.",
                    values.len(),
                    count,
                    target.ident
                );
                handle_err(&mut state.ui, msg);
                return;
            }

            let common = mol.common_mut();
            for (atom, q) in common.atoms.iter_mut().zip(values) {
                atom.partial_charge = Some(q as f32);
            }
            common.partial_charge_type = Some(charge_type(&scheme));

            format!("Assigned {scheme} charges to {}", target.ident)
        }
    };

    if charges {
        state.keep_charges(target.mol_type, target.index);
    }

    redraw.set(target.mol_type);
    handle_success(&mut state.ui, msg);
}

pub(super) fn geometry_energy_change(details: &Value) -> String {
    let initial = details["initial_energy_hartree"].as_f64();
    let final_energy = details["energy_hartree"].as_f64();
    let display = |energy: Option<f64>| {
        energy.map_or_else(
            || "unavailable".to_owned(),
            |value| format!("{value:.10} E_h"),
        )
    };
    let mut text = format!(
        "Original {} · Optimized {}",
        display(initial),
        display(final_energy)
    );
    if let (Some(initial), Some(final_energy)) = (initial, final_energy) {
        let change = (final_energy - initial) * KCAL_PER_HARTREE;
        text.push_str(&format!(" · ΔE {change:+.3} kcal/mol"));
    }

    text
}

fn has_optimized_geometry(details: &Value) -> bool {
    details["final_geometry"].is_string()
        && (details["moves_atoms"].as_bool() != Some(false)
            || details["optimized_geometry"].as_bool() == Some(true))
}

fn optimization_ui(details: &Value, is_ts: bool, ui: &mut Ui) -> Option<QcRequest> {
    if !has_optimized_geometry(details) {
        return None;
    }

    let path = PathBuf::from(details["final_geometry"].as_str()?);
    let moves_atoms = details["moves_atoms"].as_bool() != Some(false);
    let target = MolTarget::from_json(&details["molecule"]);
    let count = details["input_molecules"].as_u64().map(|n| n as usize);
    let qmmm = moves_atoms
        && details["tool_slug"] == "orca"
        && (count.is_some()
            || details["summary"]["task"]
                .as_str()
                .is_some_and(|s| s.starts_with("QM/MM") || s.starts_with("QM/SURFF")));
    let mut request = None;

    ui.colored_label(Color32::WHITE, geometry_energy_change(details));
    ui.horizontal_wrapped(|ui| {
        if qmmm {
            let hover = if count.is_some() {
                "Add copies of the saved molecules with their original bonds, residues and chains."
            } else {
                "Use the saved structures or match open molecules by position and visible chains."
            };
            if ui
                .button(RichText::new("Load molecules with optimized geometry").color(COLOR_ACTION))
                .on_hover_text(hover)
                .clicked()
            {
                request = Some(QcRequest::OpenQmmm {
                    path: path.clone(),
                    templates: count.map_or(orca_qmmm::Templates::Open, orca_qmmm::Templates::Saved),
                });
            }

            if count.is_none()
                && ui
                    .button("From project…")
                    .on_hover_text("Copy matching molecules from the original project with optimized coordinates.")
                    .clicked()
            {
                request = Some(QcRequest::PickQmmmProject(path.clone()));
            }
        }

        let label = match details["goat_kind"].as_str() {
            Some(_) if path.ends_with("goat-lowest-energy.xyz") => {
                "Open lowest-energy conformer as new molecule"
            }
            Some(_) => "Open global minimum as new molecule",
            None if qmmm => "Open as one XYZ molecule",
            None if is_ts => "Open TS as a new mol",
            None => "Open optimized geometry as a new mol",
        };
        if ui
            .button(RichText::new(label).color(COLOR_ACTION))
            .clicked()
        {
            request = Some(QcRequest::OpenOptimizedGeometry(path.clone()));
        }
        if moves_atoms
            && let Some(target) = target
            && ui
                .button(
                    RichText::new(format!("Apply geometry to {}", target.ident))
                        .color(COLOR_ACTION),
                )
                .on_hover_text("Move the molecule's atoms to this run's final positions.")
                .clicked()
        {
            request = Some(QcRequest::Apply(QcApply::Geometry {
                target,
                path,
                energy_change: None,
            }));
        }
    });

    request
}

/// From a population analysis scheme's name in ORCA results.
fn charge_type(scheme: &str) -> PartialChargeType {
    match scheme {
        "Mulliken" => PartialChargeType::Mulliken,
        "Löwdin" => PartialChargeType::Lowdin,
        "GFN2-xTB" => PartialChargeType::Gfn2,
        _ => PartialChargeType::Other,
    }
}

fn atom_ids(mol: &MoleculeCommon) -> impl Iterator<Item = (u32, u8)> + '_ {
    mol.atoms
        .iter()
        .map(|atom| (atom.serial_number, atom.element.atomic_number()))
}

fn assign_bond_orders(
    state: &mut State,
    destination: bond_orders::Destination,
    source: bond_orders::Source,
    threshold: Option<f32>,
    redraw: &mut RedrawFlags,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
) -> io::Result<(String, usize)> {
    match destination {
        bond_orders::Destination::Molecule(target) => {
            let mut mol = state
                .get_mol_mut(target.mol_type, target.index)
                .filter(|mol| mol.common().ident == target.ident)
                .ok_or_else(|| io::Error::other(format!("{} is no longer open", target.ident)))?;
            if !atom_ids(mol.common()).eq(target.atom_ids) {
                return Err(io::Error::other(format!(
                    "The atom list in {} has changed",
                    target.ident
                )));
            }

            let count = source.assign(mol.common_mut(), threshold)?;
            if threshold.is_some() {
                if let MolGenericRefMut::Small(mol) = mol {
                    mol.characterization = None;
                    mol.components = None;
                    mol.conformer = None;
                }

                let selected_bond = match (&state.ui.selection, target.mol_type) {
                    (Selection::BondPeptide(_), MolType::Peptide) => {
                        state.volatile.active_peptide == Some(target.index)
                    }
                    (
                        Selection::BondLig((index, _)) | Selection::BondsLig((index, _)),
                        MolType::Ligand,
                    )
                    | (Selection::BondNucleicAcid((index, _)), MolType::NucleicAcid)
                    | (Selection::BondLipid((index, _)), MolType::Lipid)
                    | (Selection::BondPocket((index, _)), MolType::Pocket) => {
                        *index == target.index
                    }
                    _ => false,
                };
                if selected_bond {
                    state.ui.selection = Selection::None;
                }
            }
            redraw.set(target.mol_type);

            Ok((target.ident, count))
        }
        bond_orders::Destination::Geometry(path) => {
            let xyz = Xyz::load(&path)?;
            if xyz.atoms.is_empty() {
                return Err(io::Error::other("The calculated geometry has no atoms"));
            }

            let mut mol = if threshold.is_some() {
                let ident = path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or_default()
                    .to_owned();
                let common = MoleculeCommon::new(
                    ident,
                    xyz.atoms.iter().map(Into::into).collect(),
                    Vec::new(),
                    HashMap::from([("Comment".to_owned(), xyz.comment)]),
                    Some(path.clone()),
                );

                MoleculeSmall {
                    common,
                    ..Default::default()
                }
            } else {
                MoleculeSmall::from_xyz(xyz, &path)?
            };

            let count = source.assign(&mut mol.common, threshold)?;
            let name = mol.common.ident.clone();
            if threshold.is_some() {
                state.load_qc_geometry_to_state(mol, scene, updates, &path);
            } else {
                state.load_mol_to_state(MoleculeGeneric::Small(mol), scene, updates, Some(&path));
            }

            Ok((name, count))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Input preview
// ---------------------------------------------------------------------------------------------

/// The input a run would use, shown above "Set parameters here" and kept current as they change.
#[derive(Default)]
pub(super) struct InputPreview {
    text: String,
    /// Per line of `text`: whether the last update changed it.
    changed: Vec<bool>,
    error: Option<String>,
    /// A newer version is being made.
    pub pending: bool,
}

impl InputPreview {
    pub(super) fn set(&mut self, text: String) {
        self.error = None;
        if text == self.text {
            return;
        }

        let mut old: HashMap<&str, usize> = HashMap::new();
        for line in self.text.lines() {
            *old.entry(line).or_default() += 1;
        }
        let first = self.text.is_empty();

        self.changed = text
            .lines()
            .map(|line| match old.get_mut(line) {
                Some(count) if *count > 0 => {
                    *count -= 1;
                    false
                }
                _ => !first,
            })
            .collect();
        self.text = text;
    }

    pub(super) fn set_error(&mut self, error: String) {
        self.error = Some(error);
    }
}

/// How long the parameters must be unchanged before its preview is remade. Each conversion
/// starts Python.
const PYTHON_PREVIEW_DELAY: Duration = Duration::from_millis(400);

/// Keeps the quantum chemistry preview current: converts the parameters in the background, through the writer
/// Run uses, once they stop changing.
#[derive(Default)]
pub(super) struct PythonPreview {
    pub preview: InputPreview,
    /// The values last converted, or being converted.
    requested: Option<HashMap<String, String>>,
    /// Values changed since, and when.
    waiting: Option<(HashMap<String, String>, Instant)>,
    receiver: Option<mpsc::Receiver<io::Result<HashMap<String, String>>>>,
}

impl PythonPreview {
    /// Call each frame "Set parameters here" is shown, with its current values.
    pub(super) fn update(
        &mut self,
        tool: Tool,
        values: HashMap<String, String>,
        ctx: &egui::Context,
    ) {
        if let Some(receiver) = &self.receiver {
            match receiver.try_recv() {
                Ok(Ok(mut projected)) => {
                    self.receiver = None;
                    self.preview.set(
                        projected
                            .remove(&format!("{}_input", tool.spec().slug()))
                            .unwrap_or_default(),
                    );
                }
                Ok(Err(error)) => {
                    self.receiver = None;
                    self.preview.set_error(error.to_string());
                }
                Err(mpsc::TryRecvError::Disconnected) => self.receiver = None,
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }

        if self.requested.as_ref() == Some(&values) {
            self.waiting = None;
        } else if self
            .waiting
            .as_ref()
            .is_none_or(|(waiting, _)| *waiting != values)
        {
            self.waiting = Some((values, Instant::now()));
        }

        if self.receiver.is_none()
            && let Some((_, since)) = &self.waiting
        {
            // The first preview needn't wait.
            let delay = if self.requested.is_some() {
                PYTHON_PREVIEW_DELAY
            } else {
                Duration::ZERO
            };
            let elapsed = since.elapsed();

            if elapsed < delay {
                ctx.request_repaint_after(delay - elapsed);
            } else if let Some((values, _)) = self.waiting.take() {
                let (sender, receiver) = mpsc::channel();
                let ctx = ctx.clone();

                self.requested = Some(values.clone());
                self.receiver = Some(receiver);

                thread::spawn(move || {
                    let _ = sender.send(external_tools::quantum_python::project(
                        tool, values, "text",
                    ));
                    ctx.request_repaint();
                });
            }
        }

        self.preview.pending = self.waiting.is_some() || self.receiver.is_some();
    }
}

/// Dragging the preview taller leaves at least this much of the window to the form below it.
const FORM_MIN_HEIGHT: f32 = 120.;

/// The parameter forms use two columns from this width.
pub(super) const TWO_COLUMN_MIN_WIDTH: f32 = 620.;

/// The preview, read-only, with lines the last change made highlighted. Collapsible, and its
/// height drags from the bar beneath it. `space` is the height it shares with the form below.
/// For Set parameters here. Returns whether it was clicked.
pub(super) fn reset_btn(ui: &mut Ui) -> bool {
    ui.button("Reset input to defaults")
        .on_hover_text("Set every parameter to its default. CPU threads are kept.")
        .clicked()
}

/// Returns whether the input was cleared.
pub(super) fn text_input_btns(text: &mut String, ui: &mut Ui) -> bool {
    let empty = text.trim().is_empty();

    if ui
        .add_enabled(!empty, Button::new("Copy input"))
        .on_hover_text("Copy this input to the clipboard.")
        .clicked()
    {
        ui.ctx().copy_text(text.clone());
    }

    let cleared = ui.add_enabled(!empty, Button::new("Clear input")).clicked();
    if cleared {
        text.clear();
    }

    cleared
}

/// Buttons to replace an entered input's molecule with loaded molecules'. Returns which was clicked.
pub(super) fn text_geometry_btns(
    sources: &forms::GeometrySources,
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    ui.horizontal_wrapped(|ui| {
        ui.label("Molecule").on_hover_text(
            "Replace the input's atoms, keeping the rest. Charge and multiplicity are unchanged.",
        );
        forms::geometry_buttons(sources, ui)
    })
    .inner
}

pub(super) fn input_preview_ui(preview: &InputPreview, id: &'static str, space: f32, ui: &mut Ui) {
    let max_height = space - FORM_MIN_HEIGHT;
    let fit_height = (space * 0.35).clamp(60., 280.);

    CollapsingHeader::new("Input preview")
        .id_salt(id)
        .default_open(true)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("What Run uses. Highlights show your last change.").small());
                if preview.pending {
                    ui.spinner();
                }
                if ui.small_button("Copy").clicked() {
                    ui.ctx().copy_text(preview.text.clone());
                }
            });
            if let Some(error) = &preview.error {
                ui.colored_label(COLOR_AMBER, error);
            }

            let mut layouter = |ui: &Ui, text: &dyn TextBuffer, wrap_width: f32| {
                let font_id = TextStyle::Monospace.resolve(ui.style());
                let color = ui.visuals().text_color();
                let highlight = ui.visuals().selection.bg_fill.gamma_multiply(0.6);

                let mut job = LayoutJob::default();
                job.wrap.max_width = wrap_width;
                for (i, line) in text.as_str().split_inclusive('\n').enumerate() {
                    let mut format = TextFormat::simple(font_id.clone(), color);
                    if preview.changed.get(i) == Some(&true) {
                        format.background = highlight;
                    }
                    job.append(line, 0., format);
                }

                ui.fonts_mut(|fonts| fonts.layout_job(job))
            };

            // Read-only: edits go to this copy of the reference, not the text.
            let mut text = preview.text.as_str();
            let editor = TextEdit::multiline(&mut text)
                .code_editor()
                .desired_rows(4)
                .desired_width(f32::INFINITY)
                .layouter(&mut layouter);
            resizable_text_edit(
                ui,
                Id::unique((id, "height")),
                editor,
                fit_height,
                max_height,
            );
        });
}

// ---------------------------------------------------------------------------------------------
// Dropdowns with text overrides
// ---------------------------------------------------------------------------------------------

/// A text box whose contents, when not blank, replace the dropdown to its left. Narrower where the
/// row has less room, e.g. in a column.
pub(super) fn override_box(ui: &mut Ui, custom: &mut String) {
    ui.add(
        TextEdit::singleline(custom)
            .hint_text("Other…")
            .desired_width(ui.available_width().clamp(60., 150.)),
    )
    .on_hover_text("Anything typed here is used instead of the dropdown's choice.");
}

/// One entry in a grouped dropdown.
pub(super) trait ChoiceItem {
    fn value(&self) -> &str;
    fn label(&self) -> &str;
    fn group(&self) -> &str {
        ""
    }
    fn help(&self) -> &str {
        ""
    }
}

impl ChoiceItem for Choice {
    fn value(&self) -> &str {
        self.value
    }
    fn label(&self) -> &str {
        self.label
    }
    fn group(&self) -> &str {
        self.group
    }
    fn help(&self) -> &str {
        self.help
    }
}

impl ChoiceItem for FieldOption {
    fn value(&self) -> &str {
        &self.value
    }
    fn label(&self) -> &str {
        &self.label
    }
    fn group(&self) -> &str {
        match self.value.as_str() {
            "RHF" | "UHF" if self.group.is_empty() => "Hartree–Fock",
            "RKS" | "UKS" if self.group.is_empty() => "Kohn–Sham DFT",
            _ => &self.group,
        }
    }
    fn help(&self) -> &str {
        &self.help
    }
}

/// Chooses between the standard menu and a menu sorted by computational method.
#[derive(Clone, Copy)]
enum Dropdown {
    Standard,
    Method,
}

impl Dropdown {
    fn show<'a, C: ChoiceItem>(
        self,
        ui: &mut Ui,
        id_salt: &str,
        choices: &'a [C],
        chosen: &str,
        is_overridden: bool,
    ) -> Option<&'a C> {
        let current = choices
            .iter()
            .find(|choice| choice.value().eq_ignore_ascii_case(chosen));
        let label = match current {
            Some(choice) => choice.label(),
            None if chosen.is_empty() => "—",
            None => chosen,
        };

        let mut text = RichText::new(label);
        if is_overridden {
            text = text.strikethrough().weak();
        }

        let mut picked = None;
        let response = ComboBox::from_id_salt(id_salt)
            .height(450.)
            .selected_text(text)
            .show_ui(ui, |ui| {
                let mut entries: Vec<_> = choices.iter().collect();
                if let Self::Method = self {
                    methods::sort(&mut entries);
                }

                let mut group = None;
                for choice in entries {
                    if group != Some(choice.group()) {
                        if group.is_some() {
                            ui.separator();
                        }
                        if !choice.group().is_empty() {
                            ui.strong(choice.group());
                        }
                        group = Some(choice.group());
                    }

                    let selected = !is_overridden && choice.value().eq_ignore_ascii_case(chosen);
                    let mut response = ui.selectable_label(selected, choice.label());
                    if !choice.help().is_empty() {
                        response = response.on_hover_text(choice.help());
                    }
                    if response.clicked() {
                        picked = Some(choice);
                    }
                }
            })
            .response;
        if let Some(choice) = current.filter(|choice| !choice.help().is_empty()) {
            response.on_hover_text(choice.help());
        }

        if let Self::Method = self {
            let id = ui.make_persistent_id(("method_search", id_salt));
            if let Some(choice) = methods::search(ui, id, choices) {
                picked = Some(choice);
            }
        }

        picked
    }

    fn with_override<C: ChoiceItem>(
        self,
        ui: &mut Ui,
        id_salt: &str,
        choices: &[C],
        chosen: &mut String,
        custom: &mut String,
    ) {
        if let Some(choice) = self.show(ui, id_salt, choices, chosen, !custom.trim().is_empty()) {
            *chosen = choice.value().to_owned();
            custom.clear();
        }

        override_box(ui, custom);
    }
}

/// Bring a dropdown and its override in line with `value`, if it was changed elsewhere, e.g. by an
/// example. A value in the list selects it; any other is put in the override.
fn sync_override<C: ChoiceItem>(
    value: &str,
    choices: &[C],
    chosen: &mut String,
    custom: &mut String,
) {
    if overridden(chosen, custom) == value {
        return;
    }

    if choices
        .iter()
        .any(|choice| choice.value().eq_ignore_ascii_case(value))
    {
        *chosen = value.to_owned();
        custom.clear();
    } else {
        *custom = value.to_owned();
    }
}

/// Use the SCF menu's value so saved inputs and custom algorithms stay in sync.
pub(super) fn psi4_density_fitting_ui(
    contract: &FormContract,
    values: &mut HashMap<String, String>,
    ui: &mut Ui,
) {
    let method = values.get("method").map_or("", String::as_str);
    let algorithm = values.get("scf_type").map_or("default", String::as_str);
    let fitting = match algorithm {
        "default" => {
            // Psi4 defaults to DF for HF and DFT. Post-HF defaults vary.
            let group = contract.field("method").and_then(|field| {
                field
                    .options
                    .iter()
                    .find(|o| o.value.eq_ignore_ascii_case(method))
            });

            match group.map(|o| o.group.as_str()) {
                Some("Wavefunction" | "SAPT (two fragments)") | None => None,
                _ => Some(true),
            }
        }
        "df" | "mem_df" | "disk_df" => Some(true),
        other => Some(other.starts_with("dfdirj")),
    };

    let mut checked = fitting.unwrap_or(false);
    let hint = if fitting.is_none() {
        "Psi4 chooses the SCF algorithm for this method. Check to select DF."
    } else {
        "Switch between DF and DIRECT. Use SCF algorithm for other choices."
    };

    if ui
        .add(egui::Checkbox::new(&mut checked, "Density fitting").indeterminate(fitting.is_none()))
        .on_hover_text(hint)
        .changed()
    {
        let algorithm = if checked { "df" } else { "direct" };
        values.insert("scf_type".into(), algorithm.into());
    }
}

/// A dropdown with an optional text override.
pub(super) fn combobox_field(
    field: &FormField,
    label: &str,
    value: &mut String,
    ui: &mut Ui,
) -> egui::Response {
    let dropdown = match field.name.as_str() {
        "method" | "xc" => Dropdown::Method,
        _ => Dropdown::Standard,
    };

    if field.kind() == FieldKind::Select {
        return ui
            .horizontal(|ui| {
                ui.label(label);
                if let Some(choice) = dropdown.show(ui, &field.name, &field.options, value, false) {
                    *value = choice.value.clone();
                }
            })
            .response;
    }

    let id = ui.scope_id().with(("combobox", &field.name));
    let (mut chosen, mut custom) = ui
        .data_mut(|data| data.get_temp::<(String, String)>(id))
        .unwrap_or_default();
    sync_override(value, &field.options, &mut chosen, &mut custom);

    let response = ui
        .horizontal_wrapped(|ui| {
            ui.label(label);
            dropdown.with_override(ui, &field.name, &field.options, &mut chosen, &mut custom);
        })
        .response;

    *value = overridden(&chosen, &custom).to_owned();
    ui.data_mut(|data| data.insert_temp(id, (chosen, custom)));

    response
}

/// A `number` field as a drag value, as the other backends have. `None` for one left as a text
/// box: a tolerance such as 1e-8, or a value that isn't a number. A blank value, where allowed, is
/// the backend's default; entering nothing or "Default" restores it.
pub(super) fn number_field(
    field: &FormField,
    label: &str,
    value: &mut String,
    ui: &mut Ui,
) -> Option<egui::Response> {
    let step = field.step.as_f64();
    let default = field.default.as_f64();
    if step.is_none() && default.is_none() {
        return None;
    }

    // Psi4 chooses the charge and multiplicity when both are blank.
    let blank_ok = !field.required
        && (field.default_text().trim().is_empty()
            || matches!(field.name.as_str(), "charge" | "multiplicity"));
    let blank = value.trim().is_empty();

    let mut number = match value.trim().parse::<f64>() {
        Ok(number) => number,
        Err(_) if blank && blank_ok => default.or(field.minimum).unwrap_or(0.),
        Err(_) => return None,
    };

    let integer = step.is_some_and(|step| step.fract() == 0.);
    let min = field.minimum.unwrap_or(f64::NEG_INFINITY);
    let max = field.maximum.unwrap_or(f64::INFINITY);
    // Wide ranges, e.g. memory, drag faster.
    let speed = step.unwrap_or(1.).max((max - min) / 20_000.);
    // Typed: nothing or "Default", or a number. Either may leave the value as it was.
    let cleared = Cell::new(false);
    let entered = Cell::new(false);

    let mut drag = DragValue::new(&mut number)
        .range(min..=max)
        .speed(speed)
        // Each change remakes the input preview, so not on every keystroke.
        .update_while_editing(false);
    if integer {
        drag = drag.max_decimals(0);
    }
    if blank_ok {
        drag = drag.custom_parser(|text| {
            let text = text.trim();
            if text.is_empty() || text.eq_ignore_ascii_case("default") {
                cleared.set(true);
                return None;
            }

            let number = text.replace('−', "-").parse().ok();
            entered.set(number.is_some());
            number
        });
    }
    if blank {
        drag = drag.custom_formatter(|_, _| "Default".to_owned());
    }

    let row = ui.horizontal(|ui| {
        ui.label(label);
        ui.add(drag).changed()
    });

    if cleared.get() {
        value.clear();
    } else if row.inner || entered.get() {
        *value = if integer {
            (number.round() as i64).to_string()
        } else {
            number.to_string()
        };
    }

    Some(row.response)
}

/// Shows 0, where it means the backend's default, as "Default".
pub(super) fn zero_is_default(value: f64, decimals: RangeInclusive<usize>) -> String {
    if value == 0. {
        return "Default".to_owned();
    }

    egui::emath::format_with_decimals_in_range(value, decimals)
}

/// A memory limit in GiB, where 0 is the backend's choice, shown as "Auto".
pub(super) fn memory_gib(value: &mut f32) -> DragValue<'_> {
    DragValue::new(value)
        .range(0.0..=4096.0)
        .speed(0.5)
        .custom_formatter(|value, _| {
            if value == 0. {
                return "Auto".to_owned();
            }

            format!("{value:.1} GiB")
        })
}

/// Psi4's properties field: the comma-separated names, and a dropdown to add or remove them.
pub(super) fn psi4_properties_field(
    label: &str,
    value: &mut String,
    ui: &mut Ui,
) -> egui::Response {
    ui.horizontal(|ui| {
        ui.label(label);
        // Leave room for the dropdown.
        let width = ui.available_width() - ui.spacing().combo_width - 30.;
        ui.add(TextEdit::singleline(value).desired_width(width.clamp(80., 300.)));

        let mut names: Vec<String> = value
            .split(',')
            .map(|name| name.trim().to_owned())
            .filter(|name| !name.is_empty())
            .collect();
        let mut changed = false;

        ComboBox::from_id_salt("psi4_properties")
            .selected_text("Add / remove")
            .height(400.)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show_ui(ui, |ui| {
                for property in PSI4_PROPERTIES {
                    let present = names
                        .iter()
                        .position(|name| name.eq_ignore_ascii_case(property.value));
                    let mut checked = present.is_some();
                    if ui
                        .checkbox(&mut checked, property.label)
                        .on_hover_text(property.help)
                        .changed()
                    {
                        match present {
                            Some(i) => {
                                names.remove(i);
                            }
                            None => names.push(property.value.to_owned()),
                        }
                        changed = true;
                    }
                }
            });

        if changed {
            *value = names.join(", ");
        }
    })
    .response
}

const fn c(
    value: &'static str,
    label: &'static str,
    group: &'static str,
    help: &'static str,
) -> Choice {
    Choice {
        value,
        label,
        group,
        help,
    }
}

#[rustfmt::skip]
const PSI4_PROPERTIES: &[Choice] = &[
    c("dipole", "Dipole", "", ""),
    c("quadrupole", "Quadrupole", "", ""),
    c("mulliken_charges", "Mulliken charges", "", ""),
    c("lowdin_charges", "Löwdin charges", "", ""),
    c("mbis_charges", "MBIS charges", "", "Slow; accurate. Suitable for force fields."),
    c("mbis_volume_ratios", "MBIS volume ratios", "", ""),
    c("wiberg_lowdin_indices", "Wiberg–Löwdin bond indices", "", ""),
    c("mayer_indices", "Mayer bond indices", "", ""),
    c("no_occupations", "Natural orbital occupations", "", ""),
    c("esp_at_nuclei", "ESP at nuclei", "", ""),
    c("mo_extents", "MO extents", "", ""),
    c("grid_esp", "ESP on a grid", "", "Reads grid.dat from the run folder."),
    c("polarizability", "Polarizability", "", "Coupled-cluster and SCF response."),
    c("rotation", "Optical rotation", "", "Coupled-cluster response."),
    c("oscillator_strength", "Oscillator strengths", "", "Coupled-cluster excited states."),
];

pub(super) fn filter_input_files(dialog: &mut FileDialog, tool: Tool, field: &FormField) {
    dialog.set_extensions(&format!("{tool} inputs"), field.accepted_extensions());
}

pub(super) fn set_file_format(values: &mut HashMap<String, String>, path: &Path) {
    let Some(extension) = path.extension().and_then(|extension| extension.to_str()) else {
        return;
    };

    let format = match extension.to_ascii_lowercase().as_str() {
        "py" => "psiapi",
        "dat" | "in" | "inp" | "psi4" => "psithon",
        _ => return,
    };
    values.insert("input_format".into(), format.into());
}

fn output_path(path: &Path) -> Option<(&str, &str)> {
    let parent = path.parent()?.file_name()?.to_str()?;
    let folder = parent
        .split_once('-')
        .filter(|(prefix, _)| prefix.bytes().all(|byte| byte.is_ascii_digit()))
        .map_or(parent, |(_, folder)| folder);

    Some((folder, path.file_name()?.to_str()?))
}

pub(super) fn is_final_geometry(path: &Path) -> bool {
    matches!(
        output_path(path),
        Some(("summary" | "pyscf", "geometry.xyz") | (_, "optimized.xyz"))
    )
}

pub(super) fn output_name(path: &Path) -> Option<&'static str> {
    if is_final_geometry(path) {
        return Some("Final geometry (XYZ)");
    }

    match path.file_name()?.to_str()? {
        "Dt.cube" => return Some("Total electron density (Cube)"),
        "Ds.cube" => return Some("Spin density (Cube)"),
        "Da.cube" => return Some("Alpha electron density (Cube)"),
        "Db.cube" => return Some("Beta electron density (Cube)"),
        "ESP.cube" => return Some("Electrostatic potential (Cube)"),
        _ => {}
    }

    match output_path(path)? {
        ("pyscf", "gradient.csv") => Some("Nuclear gradient (CSV)"),
        ("summary" | "pyscf", "summary.json") => Some("Calculation summary (JSON)"),
        ("summary", "frequencies.csv") => Some("Vibrational modes (CSV)"),
        ("summary", "mayer-bond-orders.csv") => Some("Mayer bond-order matrix (CSV)"),
        ("summary", "mayer-bond-orders.xyz") => Some("Mayer calculation geometry (XYZ)"),
        ("summary", "wiberg-lowdin-bond-orders.csv") => {
            Some("Wiberg–Löwdin bond-index matrix (CSV)")
        }
        ("summary", "wiberg-lowdin-bond-orders.xyz") => {
            Some("Wiberg–Löwdin calculation geometry (XYZ)")
        }
        ("psi4", name) if name.starts_with("irc_traj.") && name.ends_with(".xyz") => {
            Some("IRC trajectory (XYZ)")
        }
        ("psi4", "output.dat") | (_, "psi4.out") => Some("Psi4 output"),
        _ => None,
    }
}

/// Show the highest-energy scan geometry and return its path when the user wants to save it.
pub(in crate::ui::popup) fn scan_peak_ui(
    peak: &Value,
    directory: &Path,
    lists: &mut PageLists,
    ui: &mut Ui,
) -> Option<PathBuf> {
    let step = peak["step"].as_u64()?;
    let points = peak["points"].as_u64()?;
    let energy = peak["energy_hartree"].as_f64()?;
    let relative = peak["relative_to_first_hartree"].as_f64()? * KCAL_PER_HARTREE;
    let filename = peak["filename"].as_str()?;

    ui.strong("Highest scan energy");
    ui.label(format!(
        "{energy:.10} E_h · {relative:+.2} kcal/mol from step 1 · Step {step} of {points}"
    ));
    if step == 1 || step == points {
        ui.colored_label(COLOR_AMBER, "The highest energy is at a scan endpoint.");
    }

    let mut save = None;
    if let Some(mut xyz) = peak["xyz"].as_str() {
        ui.horizontal_wrapped(|ui| {
            ui.monospace(filename);
            if ui.button("Save XYZ…").clicked() {
                save = Some(directory.join(filename));
            }
        });
        lists.show(ui, "scan_peak_xyz", 145.0, |ui| {
            ui.add(
                TextEdit::multiline(&mut xyz)
                    .font(TextStyle::Monospace)
                    .desired_width(f32::INFINITY),
            );
        });
    } else {
        ui.colored_label(
            COLOR_AMBER,
            format!("Geometry file unavailable ({filename})"),
        );
    }
    ui.separator();

    save
}

fn pyscf_summary_ui(details: &Value, lists: &mut PageLists, ui: &mut Ui) {
    ui.strong("PySCF calculation");
    if let Some(energy) = details["energy_hartree"].as_f64() {
        let device = details["device"].as_str().unwrap_or("").to_uppercase();
        ui.label(format!("Total energy  {energy:.12} E_h   {device}"));
    }
    if let Some(modes) = details["frequencies_cm1"].as_array() {
        CollapsingHeader::new("Harmonic frequencies (cm^-1)").show(ui, |ui| {
            lists.show(ui, "pyscf_frequencies", 150.0, |ui| {
                for (i, mode) in modes.iter().enumerate() {
                    ui.label(format!("{}    {}", i + 1, number(mode, 2)));
                }
            });
        });
    }
    if let Some(output) = details["stdout"].as_str().filter(|s| !s.is_empty()) {
        CollapsingHeader::new("Python output").show(ui, |ui| {
            lists.show(ui, "pyscf_stdout", 180.0, |ui| {
                ui.monospace(output);
            });
        });
    }
    ui.separator();
}

fn psi4_summary_ui(details: &Value, lists: &mut PageLists, ui: &mut Ui) {
    ui.strong("Psi4 calculation");
    ui.horizontal_wrapped(|ui| {
        match details["input_format"].as_str() {
            Some("psithon") => ui.label("Psithon input"),
            Some("psiapi") => ui.label("PsiAPI input"),
            _ => return,
        };
        if let Some(threads) = details["threads"].as_u64() {
            ui.label(format!(
                "{threads} CPU thread{}",
                if threads == 1 { "" } else { "s" }
            ));
        }
        if let Some(memory) = details["memory_mib"].as_f64() {
            ui.label(format!("{memory} MiB"));
        }
    });

    if let Some(energy) = details["energy_hartree"].as_f64() {
        ui.label(format!("Current energy"));
        ui.label(RichText::new(format!("{energy:.12} E_h")).color(Color32::WHITE));
    }

    if let Some(modes) = details["vibrational_modes"].as_array() {
        if modes.is_empty() {
            ui.label("Psi4 reported no vibrational modes.");
        } else {
            CollapsingHeader::new("Harmonic vibrational modes")
                .default_open(true)
                .show(ui, |ui| {
                    lists.show(ui, "psi4_modes", 150.0, |ui| {
                        Grid::new("psi4_modes_grid").striped(true).show(ui, |ui| {
                            for heading in [
                                "Mode",
                                "Symmetry",
                                "Frequency (cm^-1)",
                                "IR intensity (km/mol)",
                            ] {
                                ui.strong(heading);
                            }
                            ui.end_row();
                            for mode in modes {
                                let frequency = number(&mode["frequency_cm1"], 4);
                                let suffix = if mode["imaginary"].as_bool() == Some(true) {
                                    " (imaginary)"
                                } else {
                                    ""
                                };

                                ui.label(mode["mode"].to_string());
                                ui.label(mode["symmetry"].as_str().unwrap_or("—"));
                                ui.label(format!("{frequency}{suffix}"));
                                ui.label(number(&mode["ir_intensity_km_mol"], 4));
                                ui.end_row();
                            }
                        });
                    });
                });
        }
    }

    for (key, label, format_value) in [
        (
            "variables",
            "Psi4 variables",
            scalar_value as fn(&Value) -> String,
        ),
        ("array_variables", "Psi4 array variables", array_value),
    ] {
        if let Some(variables) = details[key]
            .as_object()
            .filter(|variables| !variables.is_empty())
        {
            CollapsingHeader::new(format!("{label} ({})", variables.len()))
                .id_salt(key)
                .show(ui, |ui| {
                    lists.show(ui, key, 150.0, |ui| {
                        Grid::new(key).striped(true).show(ui, |ui| {
                            for (name, value) in variables {
                                ui.label(name);
                                ui.monospace(
                                    RichText::new(format_value(value)).color(Color32::WHITE),
                                );
                                ui.end_row();
                            }
                        });
                    });
                });
        }
    }

    ui.separator();
}

fn number(value: &Value, precision: usize) -> String {
    value
        .as_f64()
        .map_or_else(|| "—".into(), |value| format!("{value:.precision$}"))
}

fn scalar_value(value: &Value) -> String {
    number(value, 10)
}

fn array_value(value: &Value) -> String {
    fn flatten<'a>(value: &'a Value, values: &mut Vec<&'a Value>) {
        if let Some(array) = value.as_array() {
            for item in array {
                flatten(item, values);
            }
        } else {
            values.push(value);
        }
    }

    let mut values = Vec::new();
    flatten(value, &mut values);
    if values.len() > 12 {
        return format!("{} values in the calculation summary", values.len());
    }

    values
        .into_iter()
        .map(|value| number(value, 8))
        .collect::<Vec<_>>()
        .join(", ")
}
