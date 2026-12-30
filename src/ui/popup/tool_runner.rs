//! The windows for every tool run through `bio_tools`' shared adapter: a form built from the tool's
//! contract, a runner, and a browser over each run's retained results.
//!
//! [`ToolWindowKind`] selects a group of tools. Each tool's fields and examples come from
//! `bio_tools`.

use std::{
    collections::{HashMap, hash_map::Entry},
    fs, io,
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, mpsc},
    thread,
    time::{Duration, Instant},
};

use bio_tools::tool_definitions::catalog::DataCategory;
use egui::{
    Button, CollapsingHeader, Color32, ComboBox, DragValue, RichText, ScrollArea, TextEdit, Ui,
    UiBuilder,
};
use graphics::{AdapterInfo, DeviceType, EngineUpdates, Scene};
use mol_defs::molecules::peptide::MoleculePeptide;
use na_seq::{AminoAcid, SeqType, Sequence, SequenceData};
use serde_json::{Map, Value, json};

use super::{
    external_tools::tool_links,
    flex_lists::{self, PageLists},
    quantum_chem::{
        self, GeometryFrom, PythonPreview, QcApply, QcRequest,
        axtb::AxtbForm,
        forms::{GeometrySource, GeometrySources},
        hartree::HartreeForm,
        orca::OrcaForm,
        xtb::XtbForm,
    },
};
use crate::{
    compute_caps,
    drug_design::binding,
    external_tools::{
        self, RunControl, Tool,
        pdb_write::{PdbWriteOptions, peptide_to_pdb},
        remote::{self, ComputeTarget},
        shared_adapter::{self, AdapterResult},
        tool_form::{FieldGroup, FieldKind, FormContract, FormField, Preset},
    },
    file_io::{
        FileDialog,
        sequence::{load_sequences, seq_exts_open},
    },
    project::{
        experiment::{Kind, Run},
        qc,
    },
    quantum_chem::{
        input_geometry, orca, pocket,
        runs::{self, MolTarget, RecentRun, SavedInput},
        vibrations,
        xtb_qc::XtbProgram,
    },
    state::{ComputationGuard, ComputationType, Computations, State},
    ui::{
        COL_SPACING, COLOR_ACTION, COLOR_AMBER, COLOR_HIGHLIGHT, ROW_SPACING,
        misc::{self, selector_box, selector_option},
        util::open_dir,
    },
    util::{RedrawFlags, handle_err, handle_success},
    wavefunction,
};

struct IrcSource {
    stationary: bool,
    final_geometry_is_ts: bool,
    qm_method: Option<String>,
}

/// Only the selected result needs checking. Large frequency files stay off the UI thread.
struct IrcCheck {
    directory: PathBuf,
    status: Arc<OnceLock<Result<IrcSource, String>>>,
    settings: orca::irc::Settings,
    qm_override: Option<&'static str>,
}

impl IrcCheck {
    fn start(result: &AdapterResult, ui: &Ui) -> Self {
        let directory = result.directory.clone();
        let geometry = result.details["final_geometry"].as_str().map(PathBuf::from);
        let status = Arc::new(OnceLock::new());
        let worker = status.clone();
        let source = directory.clone();
        let context = ui.ctx().clone();
        thread::spawn(move || {
            let check =
                orca::irc::Setup::read(&source, Default::default()).map(|setup| IrcSource {
                    stationary: setup.stationary,
                    final_geometry_is_ts: geometry
                        .as_deref()
                        .is_some_and(|path| setup.matches_ts(path)),
                    qm_method: setup
                        .text
                        .is_none()
                        .then(|| setup.params.method().to_owned()),
                });
            let _ = worker.set(check);
            context.request_repaint();
        });

        Self {
            directory,
            status,
            settings: Default::default(),
            qm_override: None,
        }
    }

    fn controls(
        &mut self,
        busy: bool,
        remote: bool,
        details: &Value,
        ui: &mut Ui,
    ) -> Option<QcRequest> {
        let blocker = match self.status.get() {
            None => Some("Checking the transition state and Hessian."),
            Some(Err(error)) => Some(error.as_str()),
            Some(Ok(source)) if !source.stationary => Some(
                "Stationarity could not be verified. Use Configure IRC to review the geometry.",
            ),
            Some(Ok(_)) if self.qm_override.is_some() => {
                Some("Review the new QM method in Configure IRC.")
            }
            Some(Ok(_)) if busy => Some("Wait for the current job to finish."),
            Some(Ok(_)) if remote => Some("Set Compute to Local to run ORCA."),
            Some(Ok(_)) => None,
        };

        let mut action = None;
        ui.horizontal_wrapped(|ui| {
            let button = Button::new(RichText::new("Run IRC").color(COLOR_ACTION));
            if ui
                .add_enabled(blocker.is_none(), button)
                .on_hover_text(
                    "Start from this TS with its Hessian and electronic structure settings.",
                )
                .on_disabled_hover_text(blocker.unwrap_or_default())
                .clicked()
            {
                action = Some(true);
            }

            if let Some(Ok(source)) = self.status.get() {
                quantum_chem::orca::irc_controls(&mut self.settings, ui);
                if let Some(method) = &source.qm_method {
                    quantum_chem::orca::irc_qm_method(method, &mut self.qm_override, ui);
                }

                if ui
                    .add_enabled(!busy, Button::new("Configure IRC"))
                    .on_hover_text(
                        "Review the TS geometry, Hessian and other settings in job setup.",
                    )
                    .clicked()
                {
                    action = Some(false);
                }
            }
        });

        if self.qm_override.is_some() {
            ui.colored_label(
                COLOR_AMBER,
                "Changing the QM method can move the TS. Use Configure IRC to review the model \
                 without the old Hessian.",
            );
        }

        action.map(|run| QcRequest::OrcaIrc {
            directory: self.directory.clone(),
            settings: self.settings,
            qm_override: self.qm_override,
            wsl: details["execution"] == "wsl",
            run,
        })
    }
}

/// Outputs larger than this are not previewed inline.
const MAX_PREVIEW_BYTES: u64 = 2_000_000;

const REMOTE_NOTE: &str = "Runs on athanortools.com. Raw outputs are downloaded and saved locally.";

/// Taller errors scroll, so a run's output can't crowd out the form.
const ERROR_MAX_HEIGHT: f32 = 160.;

/// PCI vendor ID, as `AdapterInfo::vendor` reports it.
const NVIDIA_VENDOR_ID: u32 = 0x10DE;

enum RunSource {
    Folders,
    Files,
}

fn run_source(ui: &mut Ui, label: &str) -> Option<RunSource> {
    let mut source = None;
    ui.menu_button(label, |ui| {
        if ui.button("Run folders…").clicked() {
            source = Some(RunSource::Folders);
            ui.close();
        }

        if ui
            .button("Files or archives…")
            .on_hover_text("Select files inside saved runs or raw-results.zip archives.")
            .clicked()
        {
            source = Some(RunSource::Files);
            ui.close();
        }
    });

    source
}

/// Whether `tool` is better run locally or remotely on this machine, and why. `None` while the GPU
/// check is still running.
fn recommended_compute(
    tool: Tool,
    adapter: Option<&AdapterInfo>,
) -> Option<(ComputeTarget, String)> {
    if let Some(message) = tool.spec().unavailable_message() {
        return Some((ComputeTarget::Remote, format!("{message}.")));
    }

    let caps = compute_caps::get();
    if cfg!(feature = "cuda") && caps.is_none() {
        return None;
    }

    let cuda_gpu = caps
        .filter(|caps| caps.cuda.is_some())
        .and_then(|caps| caps.gpus.first());
    if let Some(gpu) = cuda_gpu {
        return Some((ComputeTarget::Local, format!("{gpu} detected.")));
    }

    let unverified = (
        ComputeTarget::Local,
        "CUDA support is unverified.".to_owned(),
    );
    let Some(adapter) = adapter else {
        return Some(unverified);
    };

    Some(match adapter.device_type {
        DeviceType::IntegratedGpu => (
            ComputeTarget::Remote,
            "Integrated graphics only; local runs would be slow.".to_owned(),
        ),
        DeviceType::Cpu => (
            ComputeTarget::Remote,
            "No GPU in use; local runs would be slow.".to_owned(),
        ),
        DeviceType::DiscreteGpu if adapter.vendor != NVIDIA_VENDOR_ID => (
            ComputeTarget::Remote,
            format!(
                "{} is not an NVIDIA GPU; local runs would be slow.",
                adapter.name
            ),
        ),
        _ => unverified,
    })
}

/// Which compute target to use for `tool`; orange when it isn't the one selected.
fn compute_guidance(tool: Tool, target: ComputeTarget, adapter: Option<&AdapterInfo>, ui: &mut Ui) {
    let Some((recommended, reason)) = recommended_compute(tool, adapter) else {
        ui.label("Checking local GPU support…");
        ui.request_repaint_after(Duration::from_millis(100));

        return;
    };

    let text = format!("{} compute recommended · {reason}", recommended.label());
    if recommended == target {
        ui.label(text);
    } else {
        ui.colored_label(Color32::ORANGE, text);
    }
}

/// The API token setting, as `remote::run` takes it.
pub(super) fn remote_token(token: &str) -> Option<String> {
    let token = token.trim();

    (!token.is_empty()).then(|| token.to_owned())
}

// ---------------------------------------------------------------------------------------------
// Windows
// ---------------------------------------------------------------------------------------------

/// One of the shared-adapter tool windows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ToolWindowKind {
    StructurePrediction,
    SequenceDesign,
    BackboneDesign,
    QuantumChemistry,
}

impl ToolWindowKind {
    fn heading(self) -> &'static str {
        match self {
            Self::StructurePrediction => "Structure prediction and co-folding",
            Self::SequenceDesign => "Sequence design and scoring",
            Self::BackboneDesign => "RFdiffusion3 backbone generation",
            Self::QuantumChemistry => "Quantum chemistry",
        }
    }

    /// What a run does, for the computation status display.
    fn activity(self) -> &'static str {
        match self {
            Self::StructurePrediction => "structure prediction",
            Self::SequenceDesign => "sequence design",
            Self::BackboneDesign => "backbone generation",
            Self::QuantumChemistry => "quantum chemistry",
        }
    }

    /// The tools this window offers. The first is selected when the window is opened.
    fn tools(self) -> &'static [Tool] {
        match self {
            Self::StructurePrediction => &[
                Tool::OpenFold3,
                Tool::OpenDde,
                Tool::Boltz2,
                Tool::Chai1,
                Tool::Protenix,
                Tool::EsmFold2,
                Tool::AlphaFold3,
            ],
            Self::SequenceDesign => &[Tool::ProteinMpnn, Tool::LigandMpnn],
            Self::BackboneDesign => &[Tool::RfDiffusion3],
            Self::QuantumChemistry => quantum_chem::BACKENDS,
        }
    }
}

/// State for every shared-adapter tool window.
pub(crate) struct ToolWindows {
    structure_prediction: ToolWindow,
    sequence_design: ToolWindow,
    backbone_design: ToolWindow,
    quantum_chem: ToolWindow,
    /// Keep this identifier stable until Quick geom opt applies its result.
    pub(crate) optimizing_ligand: Option<String>,
}

impl Default for ToolWindows {
    fn default() -> Self {
        Self {
            structure_prediction: ToolWindow::new(ToolWindowKind::StructurePrediction),
            sequence_design: ToolWindow::new(ToolWindowKind::SequenceDesign),
            backbone_design: ToolWindow::new(ToolWindowKind::BackboneDesign),
            quantum_chem: ToolWindow::new(ToolWindowKind::QuantumChemistry),
            optimizing_ligand: None,
        }
    }
}

impl ToolWindows {
    fn windows(&mut self) -> [&mut ToolWindow; 4] {
        [
            &mut self.quantum_chem,
            &mut self.structure_prediction,
            &mut self.sequence_design,
            &mut self.backbone_design,
        ]
    }

    pub(crate) fn clear_project_runs(&mut self) {
        for window in self.windows() {
            window.clear_project_runs();
        }
    }

    pub(crate) fn collect_runs(&mut self, experiment: &mut crate::project::experiment::Experiment) {
        for window in self.windows() {
            window.collect_runs(experiment);
        }
    }

    /// Load a sequence into the structure prediction window's input, and set the job name, the
    /// next time it's drawn.
    pub(crate) fn load_structure_pred_seq(&mut self, sequence: Sequence, job_name: String) {
        self.structure_prediction.pending_sequence = Some((sequence, job_name));
    }

    pub(super) fn quantum_chem(&mut self) -> &mut ToolWindow {
        &mut self.quantum_chem
    }

    /// Restore the quantum chemistry backend saved in the prefs.
    pub(crate) fn restore_quantum_backend(&mut self, tool: Tool) {
        self.quantum_chem.set_tool(tool);
    }

    /// Open the saved quantum chemistry run `path` is part of in its window: results, and the
    /// inputs in the job setup. `Ok(None)` if it's another tool's run.
    pub(crate) fn open_quantum_chem_run(&mut self, path: &Path) -> io::Result<Option<Tool>> {
        let location = runs::locate(path)?;
        let Some(tool) = location
            .tool
            .filter(|tool| ToolWindowKind::QuantumChemistry.tools().contains(tool))
        else {
            return Ok(None);
        };

        self.quantum_chem.load_saved_run(location.directory, tool);
        self.quantum_chem.pocket.visible = false;

        Ok(Some(tool))
    }

    /// Put an ORCA input file in the quantum chemistry window, as entered input.
    pub(crate) fn open_orca_input(&mut self, path: &Path) -> io::Result<()> {
        let window = &mut self.quantum_chem;
        if window.busy() {
            return Err(io::Error::other(
                "A quantum chemistry run is going. Open the input once it finishes.",
            ));
        }

        window.orca.input_file = path.display().to_string();
        window.pocket.visible = false;
        window.orca.edit_input_file()?;
        window.set_tool(Tool::Orca);
        window.results_heading = None;
        window.error = None;
        window.message = None;

        Ok(())
    }
}

/// Finish quantum chemistry runs even when the window is closed.
pub(in crate::ui) fn poll_quantum_chem(
    state: &mut State,
    redraw: &mut RedrawFlags,
    ctx: &egui::Context,
) {
    let Some(quick) = state.ui.tool_windows.quantum_chem().poll() else {
        return;
    };

    state.ui.tool_windows.optimizing_ligand = None;

    match quick {
        QuickFinish::ExportedOrbitals(path) => {
            let name = state.ui.tool_windows.quantum_chem().run_name(&path);
            if let Err(error) = open_wavefunction(state, &path, name) {
                handle_err(&mut state.ui, error.to_string());
            }
        }
        QuickFinish::Orbitals(result) => match result.and_then(|path| {
            let name = state.ui.tool_windows.quantum_chem().run_name(&path);
            wavefunction::open(state, &path, name, false)
                .map_err(|e| format!("Couldn't load {}: {e}", path.display()))
        }) {
            Ok(i) => wavefunction::start_quick_orbitals(state, i, ctx),
            Err(error) => handle_err(&mut state.ui, error),
        },
        QuickFinish::Geometry(Ok(apply)) => quantum_chem::apply_result(state, apply, redraw),
        QuickFinish::Geometry(Err(error)) => handle_err(&mut state.ui, error),
        QuickFinish::EditorGeometry(result) => {
            quantum_chem::finish_editor_optimization(state, redraw, result);
        }
    }
}

fn open_wavefunction(state: &mut State, path: &Path, name: Option<String>) -> io::Result<()> {
    let i = wavefunction::open(state, path, name, true)?;
    let msg = format!("Loaded wavefunction: {}", state.wavefunctions[i].title());
    handle_success(&mut state.ui, msg);

    Ok(())
}

/// Draw the tool window and load the selected output.
pub(in crate::ui) fn tool_window(
    state: &mut State,
    kind: ToolWindowKind,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    ui: &mut Ui,
) {
    let windows = &mut state.ui.tool_windows;
    let window = match kind {
        ToolWindowKind::StructurePrediction => &mut windows.structure_prediction,
        ToolWindowKind::SequenceDesign => &mut windows.sequence_design,
        ToolWindowKind::BackboneDesign => &mut windows.backbone_design,
        ToolWindowKind::QuantumChemistry => &mut windows.quantum_chem,
    };

    if kind != ToolWindowKind::QuantumChemistry {
        ui.heading(kind.heading());
    }

    let computations = &state.volatile.ongoing_computations;
    let install_pending = kind == ToolWindowKind::QuantumChemistry
        && state.ui.external_tools.has_pending_job(window.tool);
    let compute = Compute {
        target: match kind {
            ToolWindowKind::QuantumChemistry => state.to_save.quantum_compute_target,
            _ => state.to_save.compute_target,
        },
        token: &state.to_save.athanor_api_token,
        adapter: scene.adapter_info.as_ref(),
    };

    let load = ui
        .push_id(kind.heading(), |ui| {
            window.draw(
                kind,
                &state.peptides,
                &state.sequences,
                computations,
                &compute,
                install_pending,
                ui,
            )
        })
        .inner;

    let Some(path) = load else {
        return;
    };

    if kind == ToolWindowKind::QuantumChemistry && path.ends_with(orca::GBW) {
        window.export_orbitals(&path, computations, ui);
        return;
    }

    let name = window.run_name(&path);
    let result = if bio_files::molden::is_molden(&path) {
        open_wavefunction(state, &path, name)
    } else if let Some(name) = name.filter(|_| crate::volume::is_cube(&path)) {
        let name = format!("{name} {}", cube_label(&path));
        crate::volume::open(state, &path, Some(name.clone()), scene, updates).map(|()| {
            handle_success(&mut state.ui, format!("Loaded volume map: {name}"));
        })
    } else {
        state.open_file(&path, scene, updates)
    };
    if let Err(error) = result {
        handle_err(&mut state.ui, error.to_string());
    }
}

/// Where a tool window's runs go, and what it needs to advise on that.
pub(super) struct Compute<'a> {
    pub target: ComputeTarget,
    /// athanortools.com API token, for remote runs. May be empty.
    pub token: &'a str,
    pub adapter: Option<&'a AdapterInfo>,
}

impl Compute<'_> {
    fn remote(&self) -> bool {
        self.target == ComputeTarget::Remote
    }
}

// ---------------------------------------------------------------------------------------------
// Form
// ---------------------------------------------------------------------------------------------

/// One tool's contract, presets, and the values currently entered.
struct Form {
    contract: FormContract,
    presets: Vec<Preset>,
    values: HashMap<String, String>,
    mode: String,
    authoritative_mode: String,
    projection_error: Option<String>,
    preset: Option<usize>,
    preset_search: String,
    upload_format: String,
    opened_protein: Option<usize>,
    /// The molecules the geometry was taken from, for naming results.
    molecule: Option<String>,
    geometry_source: Option<GeometrySource>,
    text_inputs: Option<(String, qc::Inputs)>,
}

impl Form {
    fn new(tool: Tool) -> Result<Self, String> {
        let slug = shared_adapter::slug(tool);
        let mut contract = FormContract::load(slug)?;
        if matches!(tool, Tool::Psi4 | Tool::PyScf) {
            external_tools::psi4::add_cube_fields(&mut contract, tool == Tool::PyScf)?;
        }

        let upload_format = contract
            .field("input_format")
            .map(FormField::default_text)
            .unwrap_or_default();

        Ok(Self {
            mode: contract.default_mode(),
            authoritative_mode: contract.default_mode(),
            projection_error: None,
            values: contract.defaults(),
            presets: Preset::load_all(slug)?,
            contract,
            preset: None,
            preset_search: String::new(),
            upload_format,
            opened_protein: None,
            molecule: None,
            geometry_source: None,
            text_inputs: None,
        })
    }

    fn apply_preset(&mut self, tool: Tool, index: usize) {
        let working = self.mode.clone();
        let threads = self.values.get("threads").cloned();
        self.projection_error = None;
        self.opened_protein = None;
        self.molecule = None;
        self.geometry_source = None;
        self.text_inputs = None;
        self.values = self.contract.defaults();
        self.values.extend(self.presets[index].form_values());
        self.keep_threads(tool, threads);
        self.authoritative_mode = self
            .values
            .get("input_mode")
            .cloned()
            .unwrap_or_else(|| self.contract.default_mode());
        self.preset = Some(index);
        self.preset_search.clear();
        self.upload_format = self
            .contract
            .field("input_format")
            .map(FormField::default_text)
            .unwrap_or_default();
        if working == "upload" || shared_adapter::slug(tool) != "rfd3" {
            self.mode = self.authoritative_mode.clone();
        } else {
            self.mode = working;
            self.project_mode();
        }
    }

    /// The form as a saved Psi4 or PySCF run had it, keeping the CPU threads. Runs saved
    /// without their form are read from the payload they submitted.
    fn restore(&mut self, tool: Tool, saved: &SavedInput) {
        let threads = self.values.get("threads").cloned();
        let text_field = if tool == Tool::Psi4 {
            "psi4_input"
        } else {
            "pyscf_input"
        };
        let upload_field = format!("{text_field}_file");

        let strings = |value: &Value| -> HashMap<String, String> {
            value
                .as_object()
                .into_iter()
                .flatten()
                .filter_map(|(key, value)| Some((key.clone(), value.as_str()?.to_owned())))
                .collect()
        };

        let (mut mode, mut values) = match saved.form.get("values") {
            Some(values) => (
                saved.input_mode().unwrap_or_default().to_owned(),
                strings(values),
            ),
            None => {
                let mut values = strings(&saved.submitted);
                let mut mode = values.remove("input_mode").unwrap_or_default();

                // File fields were sent as their contents, so can't be restored as paths. An
                // input file's contents become entered input.
                if let Some(contents) = values.remove(&upload_field) {
                    values.insert(text_field.into(), contents);
                    mode = "text".into();
                }
                for field in &self.contract.fields {
                    if field.kind() == FieldKind::File {
                        values.remove(&field.name);
                    }
                }
                // Runs exporting cubes are sent as scripts, with their parameters.
                if mode == "text" && values.contains_key("coordinates") {
                    mode = "parameters".into();
                }

                (mode, values)
            }
        };
        if mode.is_empty() {
            mode = self.contract.default_mode();
        }
        // A file chosen that's gone is the input it held, entered.
        if mode == "upload"
            && let Some(path) = values.get(&upload_field)
            && !Path::new(path.trim()).is_file()
        {
            values.remove(&upload_field);
            mode = "text".into();
        }

        self.values = self.contract.defaults();
        self.values.extend(values);
        self.keep_threads(tool, threads);
        self.mode = mode.clone();
        self.authoritative_mode = mode;
        self.projection_error = None;
        self.preset = None;
        self.opened_protein = None;
        self.molecule = saved.title();
        self.geometry_source = self.values.get("coordinates").map(|rows| {
            GeometrySource::saved(
                rows.clone(),
                self.molecule.clone().unwrap_or_default(),
                saved,
            )
        });
        self.text_inputs = None;
    }

    /// Psi4's and PySCF's CPU threads are a saved preference, which examples and resets keep.
    fn keep_threads(&mut self, tool: Tool, threads: Option<String>) {
        if matches!(tool, Tool::Psi4 | Tool::PyScf)
            && let Some(threads) = threads
        {
            self.values.insert("threads".into(), threads);
        }
    }

    fn project_mode(&mut self) {
        self.projection_error = None;
        if self.mode == self.authoritative_mode || self.mode == "upload" {
            return;
        }
        let result = match (self.authoritative_mode.as_str(), self.mode.as_str()) {
            ("parameters", "text") => {
                let preset = self.preset.and_then(|index| self.presets.get(index));
                rfd3_document(&self.contract, &mut self.values, preset).map(|document| {
                    self.values.insert("inputs".into(), document);
                })
            }
            ("text", "parameters") => rfd3_parameters(&self.contract, &mut self.values),
            _ => Ok(()),
        };
        if let Err(error) = result {
            self.projection_error = Some(error);
        }
    }

    fn insert_sequence(
        &mut self,
        tool: Tool,
        target: &SequenceTarget,
        sequence: &Sequence,
    ) -> Result<(), String> {
        let field = match target {
            SequenceTarget::Molecule(_) => "sequence_molecules",
            SequenceTarget::Document { field, .. } => field,
        };
        let current = self
            .values
            .get(field)
            .ok_or_else(|| format!("No {field} input is available"))?;
        let updated = replace_sequence_input(tool, target, current, sequence)?;
        self.values.insert(field.to_owned(), updated);
        self.authoritative_mode = self.mode.clone();
        Ok(())
    }

    /// Put a sequence in the input's first molecule: the first entity of a document entered as
    /// text, or the molecule builder's first protein. Switches to the builder if the current
    /// input mode has nowhere to put it, e.g. when uploading a file.
    fn load_sequence(&mut self, tool: Tool, sequence: &Sequence) -> Result<(), String> {
        let document_target = self
            .contract
            .fields
            .iter()
            .filter(|field| field.kind() == FieldKind::TextArea && field.applies_to(&self.mode))
            .find_map(|field| {
                let current = self.values.get(&field.name)?;
                let targets = document_sequence_targets(tool, &field.name, current).ok()?;
                targets.into_iter().next().map(|(_, target)| target)
            });

        if let Some(target) = document_target {
            return self.insert_sequence(tool, &target, sequence);
        }

        let field = self
            .contract
            .field("sequence_molecules")
            .ok_or_else(|| "This tool has no sequence input".to_owned())?;

        if !field.applies_to(&self.mode)
            && let Some(mode) = field.input_modes.split(',').next()
        {
            self.mode = mode.trim().to_owned();
        }

        let current = self
            .values
            .get("sequence_molecules")
            .map(String::as_str)
            .unwrap_or("[]");
        let mut boxes: Vec<Value> = serde_json::from_str(current)
            .map_err(|error| format!("Molecule input is invalid JSON: {error}"))?;

        let index = match boxes.iter().position(|b| b["type"] == "protein") {
            Some(i) => i,
            None => {
                boxes.insert(
                    0,
                    json!({"type": "protein", "sequence": "", "modifications": []}),
                );
                0
            }
        };

        self.values.insert(
            "sequence_molecules".into(),
            serde_json::to_string(&boxes).map_err(|error| error.to_string())?,
        );

        self.insert_sequence(tool, &SequenceTarget::Molecule(index), sequence)
    }

    /// Prepare the selected structure only when Run is clicked. The shared adapter accepts
    /// its contents directly, so an opened molecule never needs an intermediate file here.
    fn run_payload(&self, tool: Tool, proteins: &[MoleculePeptide]) -> io::Result<Value> {
        let mut file_contents = HashMap::new();
        if let Some(index) = self.opened_protein
            && let Some(field) = self.contract.structure_field(&self.mode)
        {
            let protein = proteins.get(index).ok_or_else(|| {
                io::Error::other("The selected opened protein is no longer available.")
            })?;
            let pdb = peptide_to_pdb(protein, &PdbWriteOptions::with_ligand_context())?;
            file_contents.insert(field.name.clone(), pdb);
        }

        shared_adapter::payload(tool, &self.values, &self.mode, &file_contents)
    }
}

fn sequence_type_label(sequence: &Sequence) -> &'static str {
    match sequence.seq_type() {
        SeqType::AminoAcid => "protein",
        SeqType::Dna => "dna",
        SeqType::Rna => "rna",
    }
}

fn replace_sequence_input(
    tool: Tool,
    target: &SequenceTarget,
    current: &str,
    sequence: &Sequence,
) -> Result<String, String> {
    let kind = sequence_type_label(sequence);
    let mut letters = sequence.data.to_letters();
    let mut cit = Vec::new();
    if let SequenceData::AminoAcid(residues) = &sequence.data {
        for (i, aa) in residues.iter().enumerate() {
            if *aa == AminoAcid::Cit {
                cit.push(i);
            }
        }
    }

    // Predictors take the parent sequence plus explicit CCD modifications.
    for &i in cit.iter().rev() {
        let inline =
            matches!(target, SequenceTarget::Document { field, .. } if field == "input_fasta");
        letters.replace_range(i..=i, if inline { "(CIR)" } else { "R" });
    }

    let modifications = |item: &mut Map<String, Value>, document: bool| {
        let base = usize::from(tool != Tool::EsmFold2);
        let mut entries = item
            .get("modifications")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let count = entries.len();
        entries.retain(|m| {
            let code = ["residue", "ccd", "ptmType"]
                .iter()
                .find_map(|&k| m.get(k)?.as_str());

            !matches!(code, Some("CIR" | "CCD_CIR"))
        });

        if cit.is_empty() && entries.len() == count {
            return;
        }

        entries.extend(cit.iter().map(|i| {
            let pos = i + base;
            if !document {
                return json!({"position": pos, "residue": "CIR"});
            }

            match tool {
                Tool::AlphaFold3 => json!({"ptmPosition": pos, "ptmType": "CIR"}),
                Tool::OpenDde | Tool::Protenix => json!({"ptmPosition": pos, "ptmType": "CCD_CIR"}),
                _ => json!({"position": pos, "ccd": "CIR"}),
            }
        }));
        item.insert("modifications".into(), Value::Array(entries));
    };

    match target {
        SequenceTarget::Molecule(index) => {
            let mut boxes: Vec<Value> = serde_json::from_str(current)
                .map_err(|error| format!("Molecule input is invalid JSON: {error}"))?;
            let molecule = boxes
                .get_mut(*index)
                .and_then(Value::as_object_mut)
                .ok_or_else(|| format!("Molecule {} is missing", index + 1))?;
            molecule.insert("type".into(), json!(kind));
            molecule.insert("sequence".into(), json!(letters));
            modifications(molecule, false);
            molecule.remove("ligand");
            molecule.remove("ion");
            serde_json::to_string(&boxes).map_err(|error| error.to_string())
        }
        SequenceTarget::Document {
            field,
            job: _,
            entity,
        } if field == "input_fasta" => replace_fasta_record(current, *entity, kind, &letters),
        SequenceTarget::Document {
            field,
            job: _,
            entity,
        } if field == "yaml_spec" => {
            let mut document: Value = serde_yaml::from_str(current)
                .map_err(|error| format!("YAML input is invalid: {error}"))?;
            let item = document
                .get_mut("sequences")
                .and_then(Value::as_array_mut)
                .and_then(|items| items.get_mut(*entity))
                .and_then(Value::as_object_mut)
                .ok_or_else(|| format!("Molecule {} is missing in the YAML", entity + 1))?;
            replace_keyed_entity(item, kind, &letters);
            if let Some(details) = item.get_mut(kind).and_then(Value::as_object_mut) {
                modifications(details, true);
            }

            serde_yaml::to_string(&document).map_err(|error| error.to_string())
        }
        SequenceTarget::Document { field, job, entity } if field == "input_json" => {
            let mut document: Value = serde_json::from_str(current)
                .map_err(|error| format!("JSON input is invalid: {error}"))?;
            let entries = if tool == Tool::OpenFold3 {
                let job_index = job.ok_or("Query is missing")?;
                document
                    .get_mut("queries")
                    .and_then(Value::as_object_mut)
                    .and_then(|queries| queries.values_mut().nth(job_index))
                    .and_then(|query| query.get_mut("chains"))
                    .and_then(Value::as_array_mut)
            } else if matches!(tool, Tool::OpenDde | Tool::Protenix) {
                let job_index = job.ok_or("Job is missing")?;
                document
                    .as_array_mut()
                    .and_then(|jobs| jobs.get_mut(job_index))
                    .and_then(|job| job.get_mut("sequences"))
                    .and_then(Value::as_array_mut)
            } else {
                document.get_mut("sequences").and_then(Value::as_array_mut)
            }
            .ok_or_else(|| "The JSON has no chain list".to_owned())?;
            let item = entries
                .get_mut(*entity)
                .and_then(Value::as_object_mut)
                .ok_or_else(|| format!("Molecule {} is missing in the JSON", entity + 1))?;

            if tool == Tool::OpenFold3 {
                let ids = item.remove("chain_ids").ok_or("Chain IDs are missing")?;
                item.clear();
                item.insert("chain_ids".into(), ids);
                item.insert("molecule_type".into(), json!(kind));
                item.insert("sequence".into(), json!(letters));
                if !cit.is_empty() {
                    let mods = cit
                        .iter()
                        .map(|i| ((i + 1).to_string(), json!("CIR")))
                        .collect();
                    item.insert("non_canonical_residues".into(), Value::Object(mods));
                }
            } else if matches!(tool, Tool::OpenDde | Tool::Protenix) {
                let chain_key = match kind {
                    "protein" => "proteinChain",
                    "dna" => "dnaSequence",
                    _ => "rnaSequence",
                };
                let old_key = [
                    "proteinChain",
                    "dnaSequence",
                    "rnaSequence",
                    "ligand",
                    "ion",
                ]
                .into_iter()
                .find(|old_key| item.contains_key(*old_key));
                let old = old_key.and_then(|old_key| item.remove(old_key));
                let mut details = if old_key == Some(chain_key) {
                    old.unwrap_or_else(|| json!({}))
                } else {
                    let mut details = json!({});
                    for key in ["id", "count"] {
                        if let Some(value) = old.as_ref().and_then(|old| old.get(key)) {
                            details[key] = value.clone();
                        }
                    }
                    details
                };
                details["sequence"] = json!(letters);
                if let Some(entry) = details.as_object_mut() {
                    modifications(entry, true);
                }
                item.insert(chain_key.into(), details);
            } else if tool == Tool::AlphaFold3 {
                replace_keyed_entity(item, kind, &letters);
                if let Some(details) = item.get_mut(kind).and_then(Value::as_object_mut) {
                    modifications(details, true);
                }
            } else {
                item.insert("type".into(), json!(kind));
                item.insert("sequence".into(), json!(letters));
                item.remove("smiles");
                item.remove("ccd");
                modifications(item, true);
            }
            serde_json::to_string_pretty(&document).map_err(|error| error.to_string())
        }
        SequenceTarget::Document { .. } => Err("Unsupported sequence input document".into()),
    }
}

/// Put `letters` in a sequence entry keyed by its entity type, as Boltz's YAML and AlphaFold 3's
/// JSON write them (`{"protein": {"id": "A", "sequence": ...}}`). An entry of the same type keeps
/// its other details; one of another type keeps only its ID.
fn replace_keyed_entity(item: &mut Map<String, Value>, kind: &str, letters: &str) {
    let old_kind = ["protein", "dna", "rna", "ligand"]
        .into_iter()
        .find(|old_kind| item.contains_key(*old_kind));
    let old = old_kind.and_then(|old_kind| item.remove(old_kind));
    let mut details = if old_kind == Some(kind) {
        old.unwrap_or_else(|| json!({}))
    } else {
        let id = old.as_ref().and_then(|old| old.get("id")).cloned();
        let mut details = json!({});
        if let Some(id) = id {
            details["id"] = id;
        }
        details
    };
    details["sequence"] = json!(letters);
    item.insert(kind.into(), details);
}

/// Byte offsets of each FASTA record's header and sequence body.
fn fasta_record_spans(text: &str) -> Vec<(usize, usize, usize)> {
    let mut headers = Vec::new();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        if line.starts_with('>') {
            headers.push((offset, offset + line.len()));
        }
        offset += line.len();
    }

    headers
        .iter()
        .enumerate()
        .map(|(i, &(start, body_start))| {
            let body_end = headers
                .get(i + 1)
                .map(|&(next, _)| next)
                .unwrap_or(text.len());
            (start, body_start, body_end)
        })
        .collect()
}

fn replace_fasta_record(
    current: &str,
    entity: usize,
    kind: &str,
    letters: &str,
) -> Result<String, String> {
    let spans = fasta_record_spans(current);
    let &(start, body_start, body_end) = spans
        .get(entity)
        .ok_or_else(|| format!("Molecule {} is missing in the FASTA", entity + 1))?;
    let header = current[start..body_start].trim_end_matches(['\r', '\n']);
    let suffix = header.split_once('|').map(|(_, suffix)| suffix);
    let line_ending = if current[start..body_start].ends_with("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let header = match suffix {
        Some(suffix) => format!(">{kind}|{suffix}"),
        None => format!(">{kind}"),
    };
    Ok(format!(
        "{}{}{}{}{}{}",
        &current[..start],
        header,
        line_ending,
        letters,
        line_ending,
        &current[body_end..]
    ))
}

fn document_sequence_targets(
    tool: Tool,
    field: &str,
    current: &str,
) -> Result<Vec<(String, SequenceTarget)>, String> {
    let target = |job, entity| SequenceTarget::Document {
        field: field.to_owned(),
        job,
        entity,
    };

    if field == "input_fasta" && tool == Tool::Chai1 {
        return Ok(fasta_record_spans(current)
            .into_iter()
            .enumerate()
            .map(|(entity, _)| (format!("Molecule {}", entity + 1), target(None, entity)))
            .collect());
    }

    let document: Value = if field == "yaml_spec" && tool == Tool::Boltz2 {
        serde_yaml::from_str(current).map_err(|error| format!("Invalid YAML: {error}"))?
    } else if field == "input_json"
        && matches!(
            tool,
            Tool::OpenDde | Tool::Protenix | Tool::EsmFold2 | Tool::AlphaFold3 | Tool::OpenFold3
        )
    {
        serde_json::from_str(current).map_err(|error| format!("Invalid JSON: {error}"))?
    } else {
        return Ok(Vec::new());
    };

    let mut targets = Vec::new();
    if tool == Tool::OpenFold3 {
        let queries = document
            .get("queries")
            .and_then(Value::as_object)
            .ok_or("Expected a queries object")?;
        for (job_index, (name, query)) in queries.iter().enumerate() {
            let Some(chains) = query.get("chains").and_then(Value::as_array) else {
                continue;
            };
            for entity in 0..chains.len() {
                targets.push((
                    format!("{name} · Chain {}", entity + 1),
                    target(Some(job_index), entity),
                ));
            }
        }
    } else if matches!(tool, Tool::OpenDde | Tool::Protenix) {
        let jobs = document
            .as_array()
            .ok_or("Expected a list of prediction jobs")?;
        for (job_index, job) in jobs.iter().enumerate() {
            let Some(entries) = job.get("sequences").and_then(Value::as_array) else {
                continue;
            };
            for entity in 0..entries.len() {
                targets.push((
                    format!("Job {} · Molecule {}", job_index + 1, entity + 1),
                    target(Some(job_index), entity),
                ));
            }
        }
    } else {
        let entries = document
            .get("sequences")
            .and_then(Value::as_array)
            .ok_or("Expected a sequences list")?;
        for entity in 0..entries.len() {
            targets.push((format!("Molecule {}", entity + 1), target(None, entity)));
        }
    }
    Ok(targets)
}

fn rfd3_document(
    contract: &FormContract,
    values: &mut HashMap<String, String>,
    preset: Option<&Preset>,
) -> Result<String, String> {
    let name = values
        .get("job_name")
        .filter(|name| !name.trim().is_empty())
        .cloned()
        .unwrap_or_else(|| "design".into());
    let previous =
        values
            .get("inputs")
            .and_then(|document| match serde_json::from_str::<Value>(document) {
                Ok(parsed) => Some(parsed),
                Err(_) => serde_yaml::from_str(document).ok(),
            });
    let explicit: Vec<String> = previous
        .as_ref()
        .and_then(|document| document.get(&name))
        .and_then(Value::as_object)
        .map(|design| design.keys().cloned().collect())
        .unwrap_or_else(|| {
            preset
                .map(|preset| preset.form_values().into_keys().collect())
                .unwrap_or_default()
        });
    let mut design = Map::new();
    for field in &contract.fields {
        if !field
            .input_modes
            .split(',')
            .any(|mode| mode == "parameters")
        {
            continue;
        }
        let owned = values.get(&field.name).cloned().unwrap_or_default();
        let value = owned.trim();
        if value.is_empty()
            || (value == field.default_text()
                && field.name != "length"
                && !explicit.contains(&field.name))
        {
            continue;
        }
        let parsed = if field.name == "input" {
            if let Some(asset) = value.strip_prefix("bio-tools://rfd3/") {
                Value::String(format!("../{asset}"))
            } else {
                values.insert("spec_input_file".into(), value.to_owned());
                Value::String("uploaded".into())
            }
        } else if field.name == "ori_token" && !value.starts_with('[') {
            let coordinates: Result<Vec<f64>, _> = value
                .split(',')
                .map(|part| part.trim().parse::<f64>())
                .collect();
            let coordinates =
                coordinates.map_err(|_| "ori_token needs three numbers".to_owned())?;
            if coordinates.len() != 3 || coordinates.iter().any(|number| !number.is_finite()) {
                return Err("ori_token needs three finite numbers".into());
            }
            json!(coordinates)
        } else if matches!(field.kind(), FieldKind::Checkbox)
            || matches!(field.name.as_str(), "is_non_loopy")
        {
            Value::Bool(matches!(value, "true" | "True" | "1" | "on"))
        } else if field.name == "length" && value == "null" {
            Value::Null
        } else if matches!(field.kind(), FieldKind::Number)
            || (field.name == "length" && value.parse::<u64>().is_ok())
            || field.name == "dialect"
        {
            serde_json::from_str(value)
                .map_err(|_| format!("{} is not a valid number", field.label))?
        } else if value.starts_with('{') || value.starts_with('[') {
            serde_json::from_str(value).map_err(|_| format!("{} is not valid JSON", field.label))?
        } else {
            Value::String(value.to_owned())
        };
        design.insert(field.name.clone(), parsed);
    }
    let document = json!({name: design});
    serde_json::to_string_pretty(&document).map_err(|error| error.to_string())
}

fn rfd3_parameters(
    contract: &FormContract,
    values: &mut HashMap<String, String>,
) -> Result<(), String> {
    let document = values.get("inputs").map(String::as_str).unwrap_or("");
    let parsed: Value = match serde_json::from_str(document) {
        Ok(parsed) => parsed,
        Err(_) => serde_yaml::from_str(document).map_err(|error| {
            format!("The RFDiffusion3 input is not valid JSON or YAML: {error}")
        })?,
    };
    let designs = parsed
        .as_object()
        .ok_or("The RFDiffusion3 input must be an object of named designs")?;
    if designs.len() != 1 {
        return Err(
            "Set parameters here describes one design. Keep multiple designs in the text mode."
                .into(),
        );
    }
    let (name, entry) = designs.iter().next().unwrap();
    let entry = entry
        .as_object()
        .ok_or("The named design must be an object")?;
    let fields: Vec<&FormField> = contract
        .fields
        .iter()
        .filter(|field| {
            field
                .input_modes
                .split(',')
                .any(|mode| mode == "parameters")
        })
        .collect();
    for key in entry.keys() {
        if !fields.iter().any(|field| &field.name == key) {
            return Err(format!("Set parameters here has no field for {key}"));
        }
    }
    let mut updated: HashMap<String, String> = fields
        .iter()
        .map(|field| (field.name.clone(), field.default_text()))
        .collect();
    for (key, value) in entry {
        let text = if key == "input" {
            let source = value.as_str().ok_or("input must be a structure path")?;
            if let Some(asset) = source.strip_prefix("../input_pdbs/") {
                let reference = format!("bio-tools://rfd3/input_pdbs/{asset}");
                bio_tools::tool_definitions::presets::input_text("rfd3", &reference)
                    .map_err(|error| error.to_string())?;
                reference
            } else if source == "uploaded" {
                values
                    .get("spec_input_file")
                    .filter(|path| !path.is_empty())
                    .cloned()
                    .ok_or("Choose the structure file before switching to parameters")?
            } else if source.starts_with("bio-tools://rfd3/") {
                bio_tools::tool_definitions::presets::input_text("rfd3", source)
                    .map_err(|error| error.to_string())?;
                source.to_owned()
            } else {
                return Err("Only a bundled example structure can be carried to parameters".into());
            }
        } else {
            match value {
                Value::Null if key == "length" => "null".into(),
                Value::Null => String::new(),
                Value::String(text) => text.clone(),
                Value::Array(_) | Value::Object(_) => {
                    serde_json::to_string_pretty(value).map_err(|error| error.to_string())?
                }
                _ => value.to_string(),
            }
        };
        updated.insert(key.clone(), text);
    }
    values.extend(updated);
    values.insert("job_name".into(), name.clone());
    Ok(())
}

enum FileAction {
    Input(Tool, String),
    OrcaInput,
    OrcaHessian,
    OrcaGoatEnsemble,
    OrcaForceField,
    QmmmProject(PathBuf),
    /// The ORCA NEB product, or a file its input refers to.
    OrcaFile(quantum_chem::orca::GeometrySlot),
    #[cfg(feature = "rustiq")]
    RustiqInput,
    Export(PathBuf),
}

#[derive(Clone)]
enum SequenceTarget {
    Molecule(usize),
    Document {
        field: String,
        job: Option<usize>,
        entity: usize,
    },
}

enum JobResult {
    Run(Result<AdapterResult, String>),
    Orbitals(usize, Result<PathBuf, String>),
    Pocket(io::Result<Box<crate::quantum_chem::pocket::Report>>),
    Install(Result<(), String>),
    ProjectInput(io::Result<HashMap<String, String>>),
}

#[derive(Clone, Copy)]
pub(super) enum JobAction {
    Run,
    ExportOrbitals,
    QuickOrbitals,
    /// Optimize, then apply the final geometry to the molecule.
    QuickOpt {
        editor: bool,
    },
    Install,
    ProjectInput,
}

/// What a quick run leaves to do once it finishes.
pub(super) enum QuickFinish {
    ExportedOrbitals(PathBuf),
    /// The Molden file to sample for density, HOMO and LUMO.
    Orbitals(Result<PathBuf, String>),
    /// The final geometry to apply.
    Geometry(Result<QcApply, String>),
    EditorGeometry(Result<(PathBuf, String), String>),
}

impl JobAction {
    fn label(self) -> &'static str {
        match self {
            Self::Run | Self::QuickOrbitals | Self::QuickOpt { .. } => "Running",
            Self::ExportOrbitals => "Loading wavefunction",
            Self::Install => "Installing",
            Self::ProjectInput => "Converting input",
        }
    }
}

/// A tool window: which tool is selected, each tool's form, the job running, and past results.
pub(crate) struct ToolWindow {
    kind: ToolWindowKind,
    tool: Tool,
    forms: HashMap<Tool, Form>,
    receiver: Option<mpsc::Receiver<(JobResult, Duration)>>,
    control: Option<RunControl>,
    started: Option<(Instant, JobAction)>,
    error: Option<String>,
    message: Option<String>,
    /// Each run's tool, result, and wall-clock time; `None` for saved runs loaded from disk.
    results: Vec<(Tool, AdapterResult, Option<Duration>)>,
    project_runs: Vec<Run>,
    /// The molecules the running job is for, for naming its results.
    job_name: Option<String>,
    /// Runs' output files, and the molecules the runs were for.
    run_names: Vec<(Vec<PathBuf>, String)>,
    selected_result: usize,
    result_label: String,
    selected_file: Option<PathBuf>,
    preview: Option<String>,
    dialog: FileDialog,
    file_action: Option<FileAction>,
    /// Saved run folders, files and archives.
    run_dialog: FileDialog,
    sequence_dialog: FileDialog,
    sequence_file_target: Option<(Tool, SequenceTarget)>,
    /// A sequence to load into the selected tool's input, and a job name.
    /// See [`ToolWindows::load_structure_pred_seq`].
    pending_sequence: Option<(Sequence, String)>,
    /// When set, the window shows results only (without the input form), under this heading.
    /// `None` shows the job setup form.
    results_heading: Option<&'static str>,
    irc_check: Option<IrcCheck>,
    boltz_outputs: HashMap<PathBuf, BoltzOutputs>,
    /// Height of the controls under the form, as of last frame.
    footer_height: f32,
    /// The ORCA backend's form, for the quantum chemistry window.
    pub(super) orca: OrcaForm,
    pub(super) pocket: quantum_chem::pocket::Window,
    pocket_run: Option<pocket::Progress>,
    /// The xTB backend's form, for the quantum chemistry window.
    pub(super) xtb: XtbForm,
    /// The g-xTB program's form; the same as xTB's.
    pub(super) gxtb: XtbForm,
    pub(super) axtb: AxtbForm,
    #[cfg(feature = "rustiq")]
    pub(super) rustiq: quantum_chem::rustiq::RustiqForm,
    pub(super) hartree: HartreeForm,
    #[cfg(cuest)]
    pub(super) cuest: quantum_chem::cuest::Form,
    /// For the quantum chemistry window, which sets it each frame.
    pub(super) sources: GeometrySources,
    /// Work for the quantum chemistry window, which has the rest of the program's state.
    request: Option<QcRequest>,
    /// The generated quantum chemistry input, shown above it.
    python_preview: PythonPreview,
    /// Each quantum chemistry backend's CPU threads, as the window first opened. Empty until then.
    /// See [`Self::load_threads`].
    threads: HashMap<Tool, u32>,
    /// The quantum chemistry window's recent runs, read from disk as their dropdown opens and
    /// kept while it's open. `None` while it's closed.
    pub(super) recent_runs: Option<Vec<RecentRun>>,
}

impl ToolWindow {
    pub(super) fn clear_project_runs(&mut self) {
        self.project_runs.clear();
        self.results.clear();
        self.run_names.clear();
        self.selected_result = 0;
        self.result_label.clear();
        self.results_heading = None;
        self.selected_file = None;
        self.preview = None;
        self.irc_check = None;
        self.boltz_outputs.clear();
    }

    pub(super) fn collect_runs(&mut self, experiment: &mut crate::project::experiment::Experiment) {
        for run in self.project_runs.drain(..) {
            experiment.add(run);
        }
    }

    fn new(kind: ToolWindowKind) -> Self {
        let tools = kind.tools();
        let tool = tools
            .iter()
            .copied()
            .find(|tool| tool.spec().is_supported())
            .unwrap_or(tools[0]);

        Self {
            kind,
            tool,
            forms: HashMap::new(),
            receiver: None,
            control: None,
            started: None,
            error: None,
            message: None,
            results: Vec::new(),
            project_runs: Vec::new(),
            job_name: None,
            run_names: Vec::new(),
            selected_result: 0,
            result_label: String::new(),
            selected_file: None,
            preview: None,
            dialog: FileDialog::new(),
            file_action: None,
            run_dialog: FileDialog::new(),
            sequence_dialog: FileDialog::new().add_file_filter("Sequence files", &seq_exts_open()),
            sequence_file_target: None,
            pending_sequence: None,
            results_heading: None,
            irc_check: None,
            boltz_outputs: HashMap::new(),
            footer_height: 0.,
            orca: OrcaForm::default(),
            pocket: Default::default(),
            pocket_run: None,
            xtb: XtbForm::new(XtbProgram::Xtb),
            gxtb: XtbForm::new(XtbProgram::Gxtb),
            axtb: AxtbForm::default(),
            #[cfg(feature = "rustiq")]
            rustiq: Default::default(),
            hartree: HartreeForm::default(),
            #[cfg(cuest)]
            cuest: Default::default(),
            sources: GeometrySources::default(),
            request: None,
            python_preview: PythonPreview::default(),
            threads: HashMap::new(),
            recent_runs: None,
        }
    }

    /// Set each backend's CPU threads from `saved`, the first time the quantum chemistry window
    /// opens. A backend without any gets a default, added to `saved`; only then are the cores
    /// counted. Psi4's and PySCF's are set as their forms are made. Returns whether any were added.
    pub(super) fn load_threads(&mut self, saved: &mut HashMap<Tool, u32>) -> bool {
        fn default(tool: Tool) -> u32 {
            match tool {
                // ORCA runs in parallel only through MPI.
                Tool::Orca if !crate::quantum_chem::orca::parallel_ready() => 1,
                // Small molecules run fastest on few threads.
                Tool::Xtb | Tool::Gxtb | Tool::Axtb => {
                    crate::quantum_chem::default_threads().min(8)
                }
                _ => crate::quantum_chem::default_threads(),
            }
        }

        if !self.threads.is_empty() {
            return false;
        }

        let mut added = false;
        for &tool in ToolWindowKind::QuantumChemistry.tools() {
            #[cfg(cuest)]
            if tool == Tool::Cuest {
                continue;
            }

            let threads = *saved.entry(tool).or_insert_with(|| {
                added = true;
                default(tool)
            });
            self.threads.insert(tool, threads);
        }

        self.orca.params.nprocs = self.threads[&Tool::Orca];
        self.xtb.params.threads = self.threads[&Tool::Xtb];
        self.gxtb.params.threads = self.threads[&Tool::Gxtb];
        self.axtb.params.threads = self.threads[&Tool::Axtb];
        #[cfg(feature = "rustiq")]
        {
            self.rustiq.params.threads = self.threads[&Tool::RustIq];
        }
        self.hartree.params.threads = self.threads[&Tool::Hartree];

        added
    }

    /// Put each backend's CPU threads, as its form has them, in `saved`. Returns whether any
    /// changed.
    pub(super) fn save_threads(&self, saved: &mut HashMap<Tool, u32>) -> bool {
        let mut current = vec![
            (Tool::Orca, self.orca.params.nprocs),
            (Tool::Xtb, self.xtb.params.threads),
            (Tool::Gxtb, self.gxtb.params.threads),
            (Tool::Axtb, self.axtb.params.threads),
            #[cfg(feature = "rustiq")]
            (Tool::RustIq, self.rustiq.params.threads),
            (Tool::Hartree, self.hartree.params.threads),
        ];
        for tool in [Tool::Psi4, Tool::PyScf] {
            let threads = self
                .forms
                .get(&tool)
                .and_then(|form| form.values.get("threads")?.trim().parse().ok());
            if let Some(threads) = threads {
                current.push((tool, threads));
            }
        }

        let mut changed = false;
        for (tool, threads) in current {
            changed |= saved.insert(tool, threads) != Some(threads);
        }

        changed
    }

    pub(super) fn tool(&self) -> Tool {
        self.tool
    }

    pub(super) fn set_tool(&mut self, tool: Tool) {
        if self.tool != tool {
            self.python_preview = PythonPreview::default();
            self.tool = tool;
        }
    }

    pub(super) fn take_request(&mut self) -> Option<QcRequest> {
        self.request.take()
    }

    pub(super) fn set_error(&mut self, error: String) {
        self.message = None;
        self.error = Some(error);
    }

    pub(super) fn set_message(&mut self, message: String) {
        self.error = None;
        self.message = Some(message);
    }

    pub(super) fn pick_qmmm_project(&mut self, geometry: PathBuf) {
        quantum_chem::orca::filter_extension(&mut self.dialog, "mcproj");
        self.file_action = Some(FileAction::QmmmProject(geometry));
        self.dialog.pick_file();
    }

    /// Replace the selected form's geometry, e.g. with the active molecule's.
    pub(super) fn set_form_geometry(&mut self, source: GeometrySource) {
        #[cfg(cuest)]
        if self.tool == Tool::Cuest {
            self.cuest.set_geometry(source);
            self.error = None;
            return;
        }

        let Some(form) = self.forms.get_mut(&self.tool) else {
            return;
        };

        form.molecule = Some(source.name.clone());

        // PySCF uses 2S. Preserve blank fields for Psi4 fragment inputs.
        let pyscf = self.tool == Tool::PyScf;
        let spin = if pyscf { "spin" } else { "multiplicity" };
        if let Some(mut charge) = form
            .values
            .get("charge")
            .and_then(|s| s.parse::<i32>().ok())
            && let Some(value) = form.values.get(spin).and_then(|s| s.parse::<u32>().ok())
        {
            let offset = u32::from(pyscf);
            let mut multiplicity = value.saturating_add(offset);
            let previous = (charge, multiplicity);
            source.suggest(
                form.geometry_source.as_ref(),
                &mut charge,
                &mut multiplicity,
            );
            if previous != (charge, multiplicity) {
                form.values.insert("charge".into(), charge.to_string());
                form.values
                    .insert(spin.into(), (multiplicity - offset).to_string());
            }
        }

        // Psi4 uses the name as an identifier.
        let mut name: String = source
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .take(60)
            .collect();
        if name.starts_with(|c: char| c.is_ascii_digit()) {
            name.insert(0, 'm');
        }

        form.values
            .insert("coordinates".into(), source.rows.clone());
        form.geometry_source = Some(source);
        if self.tool == Tool::PyScf {
            form.values.insert("unit".into(), "Angstrom".into());
        } else {
            form.values.insert("molecule_name".into(), name);
        }
        form.authoritative_mode = form.mode.clone();
        form.projection_error = None;
        self.error = None;
    }

    /// Replace the molecule in the selected backend's entered input with `* xyz` rows, keeping
    /// the rest.
    pub(super) fn set_text_geometry(&mut self, rows: String, name: String, inputs: qc::Inputs) {
        let result = match self.tool {
            Tool::Orca => self.orca.set_text_geometry(rows, name, inputs),
            #[cfg(feature = "rustiq")]
            Tool::RustIq => self.rustiq.set_text_geometry(&rows, &name, inputs),
            Tool::Psi4 | Tool::PyScf => match self.forms.get_mut(&self.tool) {
                Some(form) => {
                    let (key, replace): (_, fn(&str, &str) -> Result<String, String>) =
                        match self.tool {
                            Tool::Psi4 => ("psi4_input", input_geometry::psi4),
                            _ => ("pyscf_input", input_geometry::pyscf),
                        };
                    let text = form.values.entry(key.into()).or_default();

                    replace(text, &rows).map(|replaced| {
                        *text = replaced;
                        form.text_inputs = Some((text.clone(), inputs));
                        form.molecule = Some(name);
                        form.authoritative_mode = form.mode.clone();
                        form.projection_error = None;
                    })
                }
                None => Ok(()),
            },
            _ => Ok(()),
        };

        match result {
            Ok(()) => self.error = None,
            Err(error) => self.set_error(error),
        }
    }

    /// `name`: the molecules the run is for, for naming its results.
    pub(super) fn start_qc(
        &mut self,
        ui: &Ui,
        computations: &Computations,
        activity: String,
        name: Option<String>,
        action: JobAction,
        run: impl FnOnce(&RunControl) -> io::Result<AdapterResult> + Send + 'static,
    ) {
        let computation = computations.start(
            ComputationType::QuantumMechanics,
            self.tool.spec().name(),
            Some(activity),
        );
        let control = RunControl::default();

        self.control = Some(control.clone());
        self.start_job(ui, action, computation, move || {
            JobResult::Run(run(&control).map_err(|error| error.to_string()))
        });
        self.job_name = name;
    }

    fn export_orbitals(&mut self, gbw: &Path, computations: &Computations, ui: &Ui) {
        if self.busy() {
            self.set_error("Wait for the current job to finish before exporting orbitals.".into());
            return;
        }

        let index = self.selected_result;
        let directory = self.results[index].1.directory.clone();
        let guard = computations.start(
            ComputationType::QuantumMechanics,
            "ORCA",
            Some("Molden export".into()),
        );
        let control = RunControl::default();
        control.set_directory(&directory);
        self.control = Some(control.clone());
        let execution = self.orca.params.execution.clone();
        self.start_job(ui, JobAction::ExportOrbitals, guard, move || {
            let export = orca::export_molden(&execution, &directory, &control);

            JobResult::Orbitals(
                index,
                export.map_err(|error| format!("Orbital export: {error}")),
            )
        });
        self.job_name = self.run_name(gbw);
    }

    pub(super) fn start_pocket(
        &mut self,
        ui: &Ui,
        computations: &Computations,
        request: pocket::Request,
    ) {
        let guard = computations.start(
            ComputationType::QuantumMechanics,
            "ORCA",
            Some("Pocket or TS reaction".into()),
        );
        let control = RunControl::default();
        let progress = pocket::Progress::default();
        self.pocket_run = Some(progress.clone());
        self.control = Some(control.clone());
        self.start_job(ui, JobAction::Run, guard, move || {
            JobResult::Pocket(pocket::run(request, &control, &progress).map(Box::new))
        });
    }

    pub(super) fn pocket_progress(&mut self, ui: &mut Ui) {
        self.progress_ui(ui);
        if let Some(error) = &self.error {
            ui.colored_label(Color32::LIGHT_RED, error);
        }

        if let (Some(progress), Some(control)) = (&self.pocket_run, &self.control) {
            quantum_chem::pocket::progress::show(progress, control, ui);
        }
    }

    /// The molecules the run that made this file was for.
    pub(crate) fn run_name(&self, path: &Path) -> Option<String> {
        self.run_names
            .iter()
            .find(|(files, _)| files.iter().any(|file| file == path))
            .map(|(_, name)| name.clone())
    }

    /// Returns what's left to do when a quick run finishes.
    pub(super) fn poll(&mut self) -> Option<QuickFinish> {
        let receiver = self.receiver.as_ref()?;
        let (result, elapsed) = match receiver.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => {
                let message = "The worker stopped without returning a result.";
                let result = if matches!(self.started, Some((_, JobAction::ProjectInput))) {
                    JobResult::ProjectInput(Err(io::Error::other(message)))
                } else {
                    JobResult::Run(Err(message.into()))
                };

                (result, Duration::ZERO)
            }
        };

        let quick = match (&result, self.started) {
            (JobResult::Orbitals(_, Ok(path)), _) => {
                Some(QuickFinish::ExportedOrbitals(path.clone()))
            }
            (JobResult::Run(run), Some((_, JobAction::QuickOrbitals))) => Some(
                QuickFinish::Orbitals(run.as_ref().map_err(Clone::clone).and_then(require_molden)),
            ),
            (JobResult::Run(run), Some((_, JobAction::QuickOpt { editor }))) => {
                let run = run.as_ref().map_err(Clone::clone);
                Some(if editor {
                    QuickFinish::EditorGeometry(run.and_then(optimized_geometry))
                } else {
                    QuickFinish::Geometry(run.and_then(final_geometry))
                })
            }
            _ => None,
        };

        let job_name = self.job_name.take();
        match result {
            JobResult::Orbitals(index, Ok(path)) => {
                orca::include_molden(&mut self.results[index].1);
                if let Some(name) = job_name {
                    self.run_names.push((vec![path], name));
                }
            }
            JobResult::Pocket(Ok(report)) => {
                let mut run = Run::new(Kind::Pocket, &report.root, "orca", report.name.clone());
                run.version = report.version.map(|(a, b, c)| format!("{a}.{b}.{c}"));
                run.geometry = report
                    .points
                    .iter()
                    .flatten()
                    .next_back()
                    .and_then(|p| p.xyz.strip_prefix(&report.root).ok())
                    .map(Path::to_owned);
                self.project_runs.push(run);
                self.pocket.finished(report);
            }
            JobResult::Pocket(Err(error)) => self.error = Some(error.to_string()),
            JobResult::Run(Ok(result)) => {
                if let Some(name) = job_name {
                    self.run_names.push((result.files.clone(), name));
                }

                let message = if remote_results_url(&result).is_some() {
                    "Downloaded from athanortools.com. All raw results are retained on disk."
                } else {
                    "All raw results are retained on disk."
                };

                self.results_heading =
                    Some(if result.details["cancelled"].as_bool() == Some(true) {
                        "Run cancelled"
                    } else {
                        "Run complete"
                    });
                self.project_runs.push(Run::from_result(
                    self.tool,
                    &result,
                    self.kind == ToolWindowKind::QuantumChemistry,
                ));
                self.results.push((self.tool, result, Some(elapsed)));
                self.select_result(self.results.len() - 1);
                self.message = Some(message.into());
            }
            JobResult::Run(Err(error))
            | JobResult::Orbitals(_, Err(error))
            | JobResult::Install(Err(error)) => self.error = Some(error),
            JobResult::Install(Ok(())) => self.message = Some("Installation completed.".into()),
            JobResult::ProjectInput(result) => {
                if let Some(form) = self.forms.get_mut(&self.tool) {
                    match result {
                        Ok(values) => form.values.extend(values),
                        Err(error) => form.projection_error = Some(error.to_string()),
                    }
                }
            }
        }

        self.receiver = None;
        self.control = None;
        self.pocket_run = None;
        self.started = None;

        quick
    }

    pub(crate) fn for_binding() -> Self {
        let mut window = Self::new(ToolWindowKind::StructurePrediction);
        window.tool = Tool::Boltz2;

        window
    }

    pub(crate) fn busy(&self) -> bool {
        self.receiver.is_some()
    }

    /// Reuse installation, cancellation, retained run history, and structure import for a
    /// workflow that builds scientific inputs from loaded molecules instead of raw fields.
    pub(super) fn binding_controls(
        &mut self,
        computations: &Computations,
        compute: &Compute,
        lists: &mut PageLists,
        ui: &mut Ui,
        ready: bool,
        make_request: impl FnOnce() -> Result<binding::PredictionRequest, String>,
    ) -> Option<PathBuf> {
        self.poll();
        self.handle_picked_file(ui);
        self.progress_ui(ui);

        let tool = Tool::Boltz2;
        let spec = tool.spec();
        let busy = self.busy();
        let remote = compute.remote();
        let installed = external_tools::is_installed(tool);
        compute_guidance(tool, compute.target, compute.adapter, ui);

        let mut run = false;
        let mut install = false;
        ui.horizontal_wrapped(|ui| {
            run = ui
                .add_enabled(
                    ready && !busy && (remote || (installed && spec.is_supported())),
                    Button::new(RichText::new("Predict complex + affinity").color(COLOR_ACTION)),
                )
                .clicked();
            if !installed && !remote {
                install = ui
                    .add_enabled(
                        !busy && spec.can_install_here(),
                        Button::new("Install Boltz-2"),
                    )
                    .clicked();
            }
            if let Some(source) = run_source(ui, "Open saved run") {
                self.open_run_dialog(tool, source);
            }
        });
        if install {
            let computation = computations.start(
                ComputationType::Install,
                spec.name(),
                Some("installing".into()),
            );
            self.start_job(ui, JobAction::Install, computation, move || {
                JobResult::Install(external_tools::install(tool).map_err(|e| e.to_string()))
            });
        }
        if run {
            match make_request() {
                Err(error) => self.error = Some(error),
                Ok(request) => {
                    let computation = computations.start(
                        ComputationType::MachineLearning,
                        spec.name(),
                        Some(activity("complex and affinity prediction", remote)),
                    );
                    let control = RunControl::default();
                    let token = remote_token(compute.token);

                    self.control = Some(control.clone());
                    self.start_job(ui, JobAction::Run, computation, move || {
                        let result = if remote {
                            request.run_remote(token, &control)
                        } else {
                            request.run(&control)
                        };

                        JobResult::Run(result.map_err(|e| e.to_string()))
                    });
                }
            }
        }
        self.status_ui(ui);
        if !self.results.is_empty() {
            ui.small("Results below belong to their saved inputs, which may differ from the current controls.");
        }

        self.results_ui(lists, ui)
    }

    /// Start a job on a worker thread, reporting through [`Self::poll`]. `computation` is released
    /// when the job finishes.
    fn start_job(
        &mut self,
        ui: &Ui,
        action: JobAction,
        computation: ComputationGuard,
        job: impl FnOnce() -> JobResult + Send + 'static,
    ) {
        let (sender, receiver) = mpsc::channel();
        let context = ui.ctx().clone();

        self.receiver = Some(receiver);
        self.started = Some((Instant::now(), action));
        self.job_name = None;
        self.error = None;
        self.message = None;

        thread::spawn(move || {
            let start = Instant::now();
            let result = job();
            let elapsed = start.elapsed();
            drop(computation);

            let _ = sender.send((result, elapsed));
            context.request_repaint();
        });
    }

    /// Returns the output to load.
    fn draw(
        &mut self,
        kind: ToolWindowKind,
        proteins: &[MoleculePeptide],
        sequences: &[Sequence],
        computations: &Computations,
        compute: &Compute,
        install_pending: bool,
        ui: &mut Ui,
    ) -> Option<PathBuf> {
        let tools = kind.tools();
        let remote = compute.remote();

        if kind != ToolWindowKind::QuantumChemistry {
            self.poll();
        }
        self.handle_picked_file(ui);
        self.handle_picked_sequence_file(ui);

        // A sequence sent here from elsewhere goes into the form, so show it.
        if self.pending_sequence.is_some() {
            self.results_heading = None;
        }

        if let Some(heading) = self.results_heading {
            return self.results_page(heading, remote, ui);
        }

        let busy = self.receiver.is_some();

        // The quantum chemistry window draws its own backend picker.
        if kind != ToolWindowKind::QuantumChemistry {
            ui.horizontal(|ui| {
                ui.add_enabled_ui(!busy, |ui| {
                    ComboBox::from_id_salt("scientific_tool")
                        .selected_text(self.tool.spec().name())
                        .show_ui(ui, |ui| {
                            for tool in tools {
                                ui.selectable_value(&mut self.tool, *tool, tool.spec().name());
                            }
                        });
                });

                ui.add_space(COL_SPACING);
                tool_links(self.tool, ui);
            });

            compute_guidance(self.tool, compute.target, compute.adapter, ui);
        }

        let show_results = !self.results.is_empty() && !busy;
        if kind == ToolWindowKind::QuantumChemistry {
            ui.horizontal_wrapped(|ui| {
                if show_results {
                    self.view_results_btn(ui);
                }

                quantum_chem::job_heading(ui, false);
            });
            ui.add_space(ROW_SPACING);
        } else if show_results {
            self.view_results_btn(ui);
            ui.add_space(ROW_SPACING);
        }

        if self.tool == Tool::Orca {
            self.draw_orca(remote, ui);
            return None;
        }
        if self.tool == Tool::Xtb {
            self.draw_xtb(XtbProgram::Xtb, remote, ui);
            return None;
        }
        if self.tool == Tool::Gxtb {
            self.draw_xtb(XtbProgram::Gxtb, remote, ui);
            return None;
        }
        if self.tool == Tool::Axtb {
            self.draw_axtb(remote, ui);
            return None;
        }
        #[cfg(feature = "rustiq")]
        if self.tool == Tool::RustIq {
            self.draw_rustiq(remote, ui);
            return None;
        }
        if self.tool == Tool::Hartree {
            self.draw_hartree(remote, ui);
            return None;
        }
        #[cfg(cuest)]
        if self.tool == Tool::Cuest {
            self.draw_cuest(remote, ui);
            return None;
        }

        let spec = self.tool.spec();

        if let Entry::Vacant(entry) = self.forms.entry(self.tool) {
            match Form::new(self.tool) {
                Ok(mut form) => {
                    if let Some(threads) = self.threads.get(&self.tool) {
                        form.values.insert("threads".into(), threads.to_string());
                    }
                    entry.insert(form);
                }
                Err(error) => {
                    ui.colored_label(Color32::LIGHT_RED, error);
                    return None;
                }
            }
        }

        if let Some((sequence, job_name)) = self.pending_sequence.take() {
            let form = self.forms.get_mut(&self.tool).unwrap();

            match form.load_sequence(self.tool, &sequence) {
                Ok(()) => {
                    if form.contract.field("job_name").is_some() {
                        form.values.insert("job_name".into(), job_name);
                    }

                    self.error = None;
                    self.message = Some(format!(
                        "Loaded {} into the input.",
                        sequence.display_name()
                    ));
                }
                Err(error) => self.error = Some(error),
            }
        }

        self.progress_ui(ui);

        let mut pick = None;
        let mut pick_sequence = None;
        let mut use_sequence = None;
        let mut use_protein = None;
        let mut use_geometry = None;
        let mut project_input = false;
        let form = self.forms.get_mut(&self.tool).unwrap();

        ui.add_enabled_ui(!busy, |ui| {
            preset_ui(self.tool, form, ui);
            project_input = mode_and_task_ui(self.tool, form, ui);
            ui.add_space(ROW_SPACING);

            if form.contract.structure_field(&form.mode).is_some() && !proteins.is_empty() {
                ui.label("Choose an opened protein");
                ui.horizontal_wrapped(|ui| {
                    for (index, protein) in proteins.iter().enumerate() {
                        let name = protein
                            .common
                            .name
                            .as_deref()
                            .unwrap_or(&protein.common.ident);
                        let mut text = RichText::new(name);
                        if form.opened_protein == Some(index) {
                            text = text.color(COLOR_HIGHLIGHT);
                        }

                        if ui.button(text).clicked() {
                            use_protein = Some(index);
                        }
                    }
                });
                ui.add_space(ROW_SPACING);
            }

            if let Some(index) = use_protein
                && let Some(field) = form.contract.structure_field(&form.mode)
            {
                form.values.insert(field.name.clone(), String::new());
                form.authoritative_mode = form.mode.clone();
                form.opened_protein = Some(index);
            }

            if matches!(self.tool, Tool::Psi4 | Tool::PyScf) && form.mode == "parameters" {
                let mut values = form.contract.defaults();
                for field in &form.contract.fields {
                    if field.applies_to("parameters")
                        && let Some(value) = form.values.get(&field.name)
                    {
                        values.insert(field.name.clone(), value.clone());
                    }
                }
                self.python_preview.update(self.tool, values, ui.ctx());

                // Shared with the form below; see `fields_ui`.
                let space =
                    ui.available_height() - self.footer_height - ui.spacing().item_spacing.y;
                quantum_chem::input_preview_ui(
                    &self.python_preview.preview,
                    "quantum_input_preview",
                    space,
                    ui,
                );
            }

            fields_ui(
                self.tool,
                kind,
                form,
                proteins,
                sequences,
                &mut pick,
                &mut pick_sequence,
                &mut use_sequence,
                &mut use_geometry,
                &self.sources,
                self.footer_height,
                ui,
            );
        });

        if let Some(from) = use_geometry {
            self.request = Some(match form.mode.as_str() {
                "text" => QcRequest::TextGeometry(from),
                _ => QcRequest::FormGeometry(from),
            });
        }

        if let Some((target, index)) = use_sequence
            && let Some(sequence) = sequences.get(index)
        {
            match form.insert_sequence(self.tool, &target, sequence) {
                Ok(()) => self.error = None,
                Err(error) => self.error = Some(error),
            }
        }

        if let Some(target) = pick_sequence {
            self.sequence_file_target = Some((self.tool, target));
            self.sequence_dialog.pick_file();
        }

        if let Some(field) = pick {
            if matches!(self.tool, Tool::Psi4 | Tool::PyScf)
                && let Some(field) = form.contract.field(&field)
            {
                quantum_chem::filter_input_files(&mut self.dialog, self.tool, field);
            } else {
                self.dialog.clear_filters();
            }

            self.file_action = Some(FileAction::Input(self.tool, field));
            self.dialog.pick_file();
        }

        if use_protein.is_some() {
            self.error = None;
        }

        // Not allocated in `ui`, as a frame of overflow would grow the window for good. Its space
        // is reserved below, from last frame's height.
        let mut footer = ui.new_child(UiBuilder::new().max_rect(ui.available_rect_before_wrap()));

        let mut install = false;
        let mut run = false;
        let mut open_runs = None;
        let installed = !install_pending && external_tools::is_installed(self.tool);
        let busy = busy || project_input;

        footer.horizontal(|ui| {
            if remote || installed {
                run = ui
                    .add_enabled(
                        !busy && (remote || spec.is_supported()) && form.projection_error.is_none(),
                        Button::new(RichText::new("Run").color(COLOR_ACTION)),
                    )
                    .clicked();
            } else if kind != ToolWindowKind::QuantumChemistry {
                install = ui
                    .add_enabled(
                        !busy && spec.can_install_here(),
                        Button::new(RichText::new("Install / repair tool").color(COLOR_ACTION)),
                    )
                    .clicked();
            }

            let note = if remote {
                REMOTE_NOTE
            } else if self.tool == Tool::Psi4 {
                "Runs locally on the CPU."
            } else {
                "Raw outputs are saved locally."
            };
            ui.label(RichText::new(note).small());

            // Quantum chemistry has its own run controls.
            if kind != ToolWindowKind::QuantumChemistry {
                open_runs = run_source(ui, "Open saved run");
            }
        });

        let tool = self.tool;
        let payload = run.then(|| form.run_payload(tool, proteins));
        let job_name = form.molecule.clone();
        let source = form.geometry_source.as_ref().filter(|s| {
            run && form.mode == "parameters"
                && form
                    .values
                    .get("coordinates")
                    .is_some_and(|rows| s.unedited(rows))
        });
        let geometry_target = source
            .filter(|_| tool == Tool::Psi4)
            .and_then(|s| s.target.clone());
        let inputs = if run && form.mode == "text" {
            let key = if tool == Tool::Psi4 {
                "psi4_input"
            } else {
                "pyscf_input"
            };
            form.text_inputs
                .as_ref()
                .filter(|(text, _)| form.values.get(key) == Some(text))
                .map(|(_, inputs)| inputs.clone())
        } else {
            source.map(|s| s.inputs.clone())
        };
        let export_values = (run
            && matches!(tool, Tool::Psi4 | Tool::PyScf)
            && form.mode == "parameters"
            && external_tools::psi4::wants_cubes(&form.values))
        .then(|| form.values.clone());
        // Saved with the run, to restore the form.
        let saved_form = (run && kind == ToolWindowKind::QuantumChemistry).then(|| {
            json!({
                "input_mode": form.mode,
                "title": form.molecule,
                "values": form.values,
            })
        });

        if project_input {
            let target = form.mode.clone();
            let mut values = form.contract.defaults();
            let mut target_values = HashMap::new();
            for field in &form.contract.fields {
                if field.applies_to(&form.authoritative_mode)
                    && let Some(value) = form.values.get(&field.name)
                {
                    values.insert(field.name.clone(), value.clone());
                }
                if field.input_modes == target {
                    target_values.insert(field.name.clone(), field.default_text());
                }
            }
            let computation = computations.start(
                ComputationType::QuantumMechanics,
                spec.name(),
                Some("converting input".into()),
            );
            self.start_job(ui, JobAction::ProjectInput, computation, move || {
                let result = external_tools::quantum_python::project(tool, values, &target).map(
                    |projected| {
                        target_values.extend(projected);

                        target_values
                    },
                );
                JobResult::ProjectInput(result)
            });
        }

        if install {
            let computation = computations.start(
                ComputationType::Install,
                spec.name(),
                Some("installing".to_owned()),
            );

            self.start_job(ui, JobAction::Install, computation, move || {
                JobResult::Install(external_tools::install(tool).map_err(|error| error.to_string()))
            });
        }

        if let Some(payload) = payload {
            match payload {
                Err(error) => self.error = Some(error.to_string()),
                Ok(mut payload) => {
                    let comp_type = match kind {
                        ToolWindowKind::QuantumChemistry => ComputationType::QuantumMechanics,
                        _ => ComputationType::MachineLearning,
                    };
                    let computation = computations.start(
                        comp_type,
                        spec.name(),
                        Some(activity(kind.activity(), remote)),
                    );

                    let control = RunControl::default();
                    let token = remote_token(compute.token);

                    self.control = Some(control.clone());
                    self.start_job(ui, JobAction::Run, computation, move || {
                        let result = (|| {
                            if let Some(values) = export_values {
                                let mut projected =
                                    external_tools::quantum_python::project(tool, values, "text")?;
                                let key = if tool == Tool::Psi4 {
                                    "psi4_input"
                                } else {
                                    "pyscf_input"
                                };
                                let input = projected.remove(key).ok_or_else(|| {
                                    io::Error::other("The input converter returned no script")
                                })?;
                                payload["input_mode"] = json!("text");
                                payload[key] = json!(input);
                            }

                            let prepare = |directory: &Path| {
                                runs::save_form(directory, saved_form.as_ref());
                                if let Some(inputs) = inputs {
                                    qc::save(directory, "submitted-form.json", &inputs)?;
                                }

                                Ok(payload)
                            };
                            let mut result = if remote {
                                remote::run_prepared(tool, token, &control, prepare)
                            } else {
                                shared_adapter::run_prepared(tool, &control, prepare)
                            }?;
                            if let Some(target) = geometry_target
                                && let Err(error) = result.record_molecule(target.to_json())
                            {
                                result.details["molecule_warning"] =
                                    json!(format!("Could not save the source molecule: {error}"));
                            }

                            Ok::<_, io::Error>(result)
                        })();

                        JobResult::Run(result.map_err(|error| error.to_string()))
                    });
                    self.job_name = job_name;
                }
            }
        }

        if let Some(source) = open_runs {
            self.open_run_dialog(tool, source);
        }

        self.footer_end(footer, busy, ui);

        None
    }

    /// The ORCA backend's form and controls.
    fn draw_orca(&mut self, remote: bool, ui: &mut Ui) {
        let busy = self.busy();
        self.progress_ui(ui);

        let mut event = Default::default();
        ui.add_enabled_ui(!busy, |ui| {
            event =
                quantum_chem::orca::form_ui(&mut self.orca, &self.sources, self.footer_height, ui);
        });
        let quantum_chem::orca::FormEvent {
            pick_file,
            pick_hessian,
            pick_goat_ensemble,
            pick_qmmm_ff,
            build_qmmm_ff,
            edit_input,
            make_text,
            use_geometry,
            text_geometry,
            use_atoms,
            pick_from_disk,
        } = event;

        if pick_file {
            quantum_chem::orca::filter_input_files(&mut self.dialog);
            self.file_action = Some(FileAction::OrcaInput);
            self.dialog.pick_file();
        }
        if edit_input && let Err(error) = self.orca.edit_input_file() {
            self.error = Some(error.to_string());
        }
        if pick_qmmm_ff {
            quantum_chem::orca::filter_extension(&mut self.dialog, "prms");
            self.file_action = Some(FileAction::OrcaForceField);
            self.dialog.pick_file();
        }
        if pick_hessian {
            quantum_chem::orca::filter_hessian_files(&mut self.dialog);
            self.file_action = Some(FileAction::OrcaHessian);
            self.dialog.pick_file();
        }
        if pick_goat_ensemble {
            quantum_chem::orca::filter_extension(&mut self.dialog, "xyz");
            self.file_action = Some(FileAction::OrcaGoatEnsemble);
            self.dialog.pick_file();
        }
        if let Some(slot) = pick_from_disk {
            quantum_chem::orca::filter_slot_files(&mut self.dialog, &slot);
            self.file_action = Some(FileAction::OrcaFile(slot));
            self.dialog.pick_file();
        }
        if make_text {
            self.request = Some(QcRequest::OrcaText);
        }
        if let Some(from) = use_geometry {
            self.request = Some(QcRequest::FormGeometry(from));
        } else if build_qmmm_ff {
            self.request = Some(QcRequest::OrcaBuildForceField);
        }
        if let Some((slot, from)) = use_atoms {
            self.request = Some(QcRequest::OrcaAtoms(slot, from));
        }
        if let Some(from) = text_geometry {
            self.request = Some(QcRequest::TextGeometry(from));
        }

        let not_ready = self.orca.not_ready().map(str::to_owned);
        if self.qc_footer(remote, busy, not_ready, ui) {
            self.request = Some(QcRequest::OrcaRun);
        }
    }

    /// The form for `program`: xTB's or g-xTB's.
    pub(super) fn xtb_form(&mut self, program: XtbProgram) -> &mut XtbForm {
        match program {
            XtbProgram::Xtb => &mut self.xtb,
            XtbProgram::Gxtb => &mut self.gxtb,
        }
    }

    /// The xTB or g-xTB backend's form and controls.
    fn draw_xtb(&mut self, program: XtbProgram, remote: bool, ui: &mut Ui) {
        let busy = self.busy();
        self.progress_ui(ui);

        let footer_height = self.footer_height;
        ui.add_enabled_ui(!busy, |ui| {
            let form = match program {
                XtbProgram::Xtb => &mut self.xtb,
                XtbProgram::Gxtb => &mut self.gxtb,
            };
            let use_geometry = quantum_chem::xtb::form_ui(form, &self.sources, footer_height, ui);
            if let Some(from) = use_geometry {
                self.request = Some(QcRequest::FormGeometry(from));
            }
        });

        let not_ready = self.xtb_form(program).not_ready();
        if self.qc_footer(remote, busy, not_ready, ui) {
            self.request = Some(QcRequest::XtbRun(program));
        }
    }

    /// The axtb backend's form and controls.
    fn draw_axtb(&mut self, remote: bool, ui: &mut Ui) {
        let busy = self.busy();
        self.progress_ui(ui);

        ui.add_enabled_ui(!busy, |ui| {
            let use_geometry =
                quantum_chem::axtb::form_ui(&mut self.axtb, &self.sources, self.footer_height, ui);
            if let Some(from) = use_geometry {
                self.request = Some(QcRequest::FormGeometry(from));
            }
        });

        let not_ready = self.axtb.not_ready();
        if self.qc_footer(remote, busy, not_ready, ui) {
            self.request = Some(QcRequest::AxtbRun);
        }
    }

    #[cfg(cuest)]
    fn draw_cuest(&mut self, remote: bool, ui: &mut Ui) {
        let busy = self.busy();
        self.progress_ui(ui);

        let (from, blocker) = ui
            .add_enabled_ui(!busy, |ui| {
                self.cuest.draw(&self.sources, self.footer_height, ui)
            })
            .inner;
        if let Some(from) = from {
            self.request = Some(QcRequest::FormGeometry(from));
        }

        if self.qc_footer(remote, busy, blocker, ui) {
            self.request = Some(QcRequest::CuestRun);
        }
    }

    /// The Hartree backend's form and controls.
    fn draw_hartree(&mut self, remote: bool, ui: &mut Ui) {
        let busy = self.busy();
        self.progress_ui(ui);

        ui.add_enabled_ui(!busy, |ui| {
            let use_geometry = quantum_chem::hartree::form_ui(
                &mut self.hartree,
                &self.sources,
                self.footer_height,
                ui,
            );
            if let Some(from) = use_geometry {
                self.request = Some(QcRequest::FormGeometry(from));
            }
        });

        let not_ready = self.hartree.not_ready();
        if self.qc_footer(remote, busy, not_ready, ui) {
            self.request = Some(QcRequest::HartreeRun);
        }
    }

    #[cfg(feature = "rustiq")]
    /// The RustiQ backend's form and controls.
    fn draw_rustiq(&mut self, remote: bool, ui: &mut Ui) {
        let busy = self.busy();
        self.progress_ui(ui);

        let mut event = Default::default();
        ui.add_enabled_ui(!busy, |ui| {
            event = quantum_chem::rustiq::form_ui(
                &mut self.rustiq,
                &self.sources,
                self.footer_height,
                ui,
            );
        });
        let quantum_chem::rustiq::FormEvent {
            pick_file,
            use_geometry,
            text_geometry,
        } = event;

        if pick_file {
            quantum_chem::rustiq::filter_input_files(&mut self.dialog);
            self.file_action = Some(FileAction::RustiqInput);
            self.dialog.pick_file();
        }
        if let Some(from) = use_geometry {
            self.request = Some(QcRequest::FormGeometry(from));
        }
        if let Some(from) = text_geometry {
            self.request = Some(QcRequest::TextGeometry(from));
        }

        let not_ready = self.rustiq.not_ready();
        if self.qc_footer(remote, busy, not_ready, ui) {
            self.request = Some(QcRequest::RustiqRun);
        }
    }

    pub(super) fn uses_wsl(&self) -> bool {
        match self.tool {
            Tool::Orca => self.orca.params.execution != orca::Execution::Native,
            #[cfg(all(windows, cuest))]
            Tool::Cuest => true,
            _ => false,
        }
    }

    /// Run button for the native QC forms. `not_ready` is the form's validation error.
    fn qc_footer(
        &mut self,
        remote: bool,
        busy: bool,
        not_ready: Option<String>,
        ui: &mut Ui,
    ) -> bool {
        let tool = self.tool;

        // See `draw`.
        let mut footer = ui.new_child(UiBuilder::new().max_rect(ui.available_rect_before_wrap()));
        let local_only = remote && !quantum_chem::supports_remote(tool);
        let mut run = false;

        footer.horizontal(|ui| {
            let blocker = if local_only {
                Some(format!(
                    "{tool} isn't available remotely. Set Compute to Local."
                ))
            } else if !remote && !self.uses_wsl() && !external_tools::is_installed(tool) {
                Some(if tool.can_locate_executable() {
                    format!("{tool} could not be found. Use Locate executable above.")
                } else {
                    format!("{tool} isn't installed, or isn't on the PATH.")
                })
            } else {
                not_ready
            };

            run = ui
                .add_enabled(
                    !busy && blocker.is_none(),
                    Button::new(RichText::new("Run").color(COLOR_ACTION)),
                )
                .on_hover_text(format!(
                    "Run {tool}. Its files are kept, and listed when it finishes."
                ))
                .on_disabled_hover_text(blocker.as_deref().unwrap_or("Running…"))
                .clicked();

            if local_only {
                ui.label(RichText::new("Local only").small().color(COLOR_AMBER));
            } else if remote {
                ui.label(RichText::new(REMOTE_NOTE).small());
            } else {
                let note = match tool {
                    Tool::Orca if self.uses_wsl() => "Runs locally in WSL 2.",
                    Tool::Orca if self.orca.params.gpu_aux().is_some() => {
                        "Runs locally with GPU RI-JK."
                    }
                    #[cfg(all(windows, cuest))]
                    Tool::Cuest => "Runs on NVIDIA GPU 0 in WSL 2.",
                    #[cfg(all(not(windows), cuest))]
                    Tool::Cuest => "Runs locally on NVIDIA GPU 0.",
                    _ => "Runs locally on the CPU.",
                };
                ui.label(RichText::new(note).small());
            }
        });

        self.footer_end(footer, busy, ui);

        run
    }

    /// Show status and reserve the footer height.
    fn footer_end(&mut self, mut footer: Ui, busy: bool, ui: &mut Ui) {
        self.status_ui(&mut footer);

        if self.kind != ToolWindowKind::QuantumChemistry && !self.results.is_empty() && !busy {
            footer.add_space(ROW_SPACING);
            self.view_results_btn(&mut footer);
        }

        ui.add_space(self.footer_height);

        // Whole pixels, so `add_space`'s rounding can't creep the window taller.
        let footer_height = footer.min_rect().height().ceil();
        if footer_height != self.footer_height {
            self.footer_height = footer_height;
            ui.ctx().request_repaint();
        }
    }

    /// The error and status message, if any. A multi-line error, e.g. a failed run's output, scrolls
    /// within a capped height, starting at its end, where the cause usually is.
    fn status_ui(&self, ui: &mut Ui) {
        if let Some(error) = &self.error {
            match error.split_once('\n') {
                Some((first, rest)) => {
                    ui.horizontal(|ui| {
                        ui.colored_label(Color32::LIGHT_RED, first);
                        if ui.small_button("Copy").clicked() {
                            ui.ctx().copy_text(error.clone());
                        }
                    });

                    // Salted with the length, so a new error starts scrolled to its end.
                    ScrollArea::vertical()
                        .id_salt(("tool_error", error.len()))
                        .max_height(ERROR_MAX_HEIGHT)
                        .auto_shrink([false, true])
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            ui.label(RichText::new(rest).monospace().color(Color32::LIGHT_RED));
                        });
                }
                None => {
                    ui.colored_label(Color32::LIGHT_RED, error);
                }
            }
        }
        if let Some(message) = &self.message {
            ui.label(message);
        }
    }

    fn navigation_text(&self, label: &'static str) -> RichText {
        let text = RichText::new(label);
        if self.kind == ToolWindowKind::QuantumChemistry {
            text.color(COLOR_HIGHLIGHT)
        } else {
            text
        }
    }

    fn view_results_btn(&mut self, ui: &mut Ui) {
        if ui
            .button(self.navigation_text("View results ▶"))
            .on_hover_text("Show the results of this window's previous runs.")
            .clicked()
        {
            self.error = None;
            self.message = None;
            self.irc_check = None;
            self.results_heading = Some("Previous results");
        }
    }

    fn back_to_setup_btn(&mut self, ui: &mut Ui) {
        if ui
            .button(self.navigation_text("◀ Back to job setup"))
            .clicked()
        {
            self.results_heading = None;
            self.error = None;
            self.message = None;
        }
    }

    pub(super) fn show_irc_setup(&mut self, form: OrcaForm) {
        self.set_tool(Tool::Orca);
        self.orca = form;
        self.results_heading = None;
        self.error = None;
        self.message = None;
    }

    fn select_result(&mut self, index: usize) {
        let (tool, result, _) = &self.results[index];
        self.selected_result = index;
        self.selected_file = primary_file(*tool, result);
        self.preview = self.selected_file.as_ref().map(|path| preview_text(path));
        self.irc_check = None;
        if self.kind == ToolWindowKind::QuantumChemistry {
            self.result_label = runs::result_label(result);
        }
    }

    fn check_irc(&mut self, ui: &Ui) {
        let candidate = self
            .results
            .get(self.selected_result)
            .filter(|(tool, result, _)| {
                *tool == Tool::Orca
                    && result.details["vibrational_modes"]
                        .as_array()
                        .is_some_and(|modes| {
                            modes.iter().filter(|m| m["imaginary"] == true).count() == 1
                        })
                    && result.files.iter().any(|p| p.ends_with("input.hess"))
            });

        let Some((_, result, _)) = candidate else {
            self.irc_check = None;
            return;
        };

        if self
            .irc_check
            .as_ref()
            .is_none_or(|check| check.directory != result.directory)
        {
            self.irc_check = Some(IrcCheck::start(result, ui));
        }
    }

    fn results_page(&mut self, heading: &str, remote: bool, ui: &mut Ui) -> Option<PathBuf> {
        self.check_irc(ui);

        ui.horizontal_wrapped(|ui| {
            self.back_to_setup_btn(ui);
            if self.kind == ToolWindowKind::QuantumChemistry {
                quantum_chem::job_heading(ui, true);
                if !self.result_label.is_empty() {
                    let width = (ui.max_rect().width() * 0.32).min(400.);
                    ui.allocate_ui(egui::vec2(width, ui.spacing().interact_size.y), |ui| {
                        ui.add(egui::Label::new(&self.result_label).truncate())
                            .on_hover_text(&self.result_label);
                    });
                }
            }
            ui.add_space(COL_SPACING);

            ui.label(
                RichText::new(heading)
                    .color(Color32::LIGHT_GREEN)
                    .size(quantum_chem::JOB_HEADING_SIZE)
                    .strong(),
            );

            if let Some((Tool::Orca, result, _)) = self.results.get(self.selected_result)
                && ui
                    .button(RichText::new("View this run's .out").color(COLOR_ACTION))
                    .on_hover_text("Open the selected run in the ORCA output viewer.")
                    .clicked()
            {
                let path = result
                    .files
                    .iter()
                    .find(|path| path.ends_with("input.out"))
                    .cloned()
                    .unwrap_or_else(|| result.directory.join("input.out"));

                self.request = Some(QcRequest::BrowseOrcaOutput(path));
            }

            if let Some((tool, result, _)) = self.results.get(self.selected_result)
                && match tool {
                    Tool::Orca | Tool::Xtb | Tool::Gxtb => true,
                    #[cfg(cuest)]
                    Tool::Cuest => true,
                    _ => false,
                }
            {
                let standalone = result
                    .files
                    .iter()
                    .find(|p| p.ends_with("input.hess"))
                    .or_else(|| {
                        result.files.iter().rev().find(|p| {
                            !p.ends_with(orca::irc::START_HESSIAN)
                                && vibrations::standalone(p)
                                && !vibrations::is_carthess(p)
                        })
                    })
                    .or_else(|| result.files.iter().find(|p| vibrations::is_carthess(p)));
                let log = result
                    .files
                    .iter()
                    .find(|p| p.ends_with("input.out"))
                    .filter(|_| {
                        result.details["vibrational_modes"].is_array()
                            || result.files.iter().any(|p| p.ends_with("input.001.hess"))
                    });
                if let Some(path) = log.or(standalone)
                    && ui
                        .button(RichText::new("Vibrations").color(COLOR_ACTION))
                        .on_hover_text(
                            "Animate modes, inspect the Hessian and export displaced geometries.",
                        )
                        .clicked()
                {
                    self.request = Some(QcRequest::ViewVibrations(path.clone()));
                }

                if *tool == Tool::Orca {
                    let file = |suffix: &str| {
                        result
                            .files
                            .iter()
                            .find(|p| p.to_string_lossy().ends_with(suffix))
                    };
                    if let Some(path) = file("_IRC_Full_trj.xyz")
                        .or_else(|| file("_IRC_F_trj.xyz"))
                        .or_else(|| file("_IRC_B_trj.xyz"))
                        && ui
                            .button(RichText::new("IRC profile").color(COLOR_ACTION))
                            .clicked()
                    {
                        self.request = Some(QcRequest::BrowseOrcaOutput(path.clone()));
                    }
                    if let Some(path) = file(".relaxscanact.dat").or_else(|| file(".allxyz"))
                        && ui
                            .button(RichText::new("Relaxed scan / PES").color(COLOR_ACTION))
                            .clicked()
                    {
                        self.request = Some(QcRequest::BrowseOrcaOutput(path.clone()));
                    }
                }
            }
        });

        if self.results_heading.is_none() {
            return None;
        }

        let busy = self.busy();
        if let Some(check) = &mut self.irc_check
            && let Some((Tool::Orca, result, _)) = self.results.get(self.selected_result)
            && let Some(request) = check.controls(busy, remote, &result.details, ui)
        {
            self.request = Some(request);
        }
        ui.add_space(ROW_SPACING);

        // E.g. a saved run loaded while another is still going.
        self.progress_ui(ui);
        self.status_ui(ui);
        ui.add_space(ROW_SPACING);

        flex_lists::page(ui, "tool_results_page", |ui, lists| {
            let load = self.results_ui(lists, ui);

            if self.kind != ToolWindowKind::QuantumChemistry {
                ui.add_space(ROW_SPACING);
                self.back_to_setup_btn(ui);
            }

            load
        })
    }

    /// Show a saved run's results, loading them from its folder unless this window has them
    /// already. The quantum chemistry window also switches to its backend, and sets the form as
    /// the run had it; that's done even if the run has no results, so it can be run again.
    pub(super) fn load_saved_run(&mut self, directory: PathBuf, tool: Tool) {
        let mut notes = Vec::new();
        if self.kind == ToolWindowKind::QuantumChemistry {
            if self.busy() {
                notes.push("The job setup is unchanged while a run is going.");
            } else {
                self.set_tool(tool);
                notes.extend(self.restore_input(tool, &directory));
            }
        }

        let loaded = self
            .results
            .iter()
            .position(|(_, result, _)| result.directory == directory);

        let index = match loaded {
            Some(index) => index,
            None => match runs::load_result(&directory) {
                Ok(mut result) => {
                    if tool == Tool::Orca {
                        orca::include_molden(&mut result);
                        if result.details["scan_peak"].is_null() {
                            orca::read_scan_results(&result.directory, "", &mut result.details);
                        }
                    }

                    self.results.push((tool, result, None));
                    self.results.len() - 1
                }
                Err(error) => {
                    let mut error = error.to_string();
                    if self.kind == ToolWindowKind::QuantumChemistry && notes.is_empty() {
                        error.push_str(" Its inputs are in the job setup.");
                    }

                    self.error = Some(error);
                    self.message = None;
                    self.results_heading = None;
                    return;
                }
            },
        };

        let (tool, result, _) = &self.results[index];
        self.project_runs.push(Run::from_result(
            *tool,
            result,
            self.kind == ToolWindowKind::QuantumChemistry,
        ));
        self.select_result(index);
        self.error = None;
        self.message = (!notes.is_empty()).then(|| notes.join(" "));
        self.results_heading = Some("Saved run loaded");
    }

    pub(super) fn prepare_grid(&mut self, report: &pocket::Report) -> Result<(), String> {
        if self.busy() {
            return Err("Finish the current calculation before setting up a grid.".into());
        }

        let dir = report.scan_dir.as_ref().ok_or("Missing scan directory.")?;
        let saved = SavedInput::read(dir);
        let mut form = OrcaForm::default();
        form.params.nprocs = self.orca.params.nprocs;
        form.restore(&saved);
        let p = &mut form.params;
        if p.scan.len() != 2
            || p.calculation() != crate::quantum_chem::orca::OrcaTask::Scan
            || p.geometry.is_empty()
        {
            return Err(
                "Could not restore both scan coordinates and the starting geometry.".into(),
            );
        }

        p.scan_simultaneous = false;
        for (i, c) in p.scan.iter_mut().enumerate() {
            c.steps = 11;
            if let Some((a, b)) = report.ends() {
                let min = c.start.min(c.end).min(a.distances[i]).min(b.distances[i]) - 0.1;
                let max = c.start.max(c.end).max(a.distances[i]).max(b.distances[i]) + 0.1;
                (c.start, c.end) = if c.start < c.end {
                    (min, max)
                } else {
                    (max, min)
                };
            }
        }

        form.refresh();
        if let Some(reason) = form.not_ready() {
            return Err(reason.to_owned());
        }

        form.set_text_from_params();
        self.set_tool(Tool::Orca);
        self.orca = form;
        self.results_heading = None;
        self.error = None;
        self.message = Some(
            "New 11 × 11 pocket scan. Review the settings and bond ranges before running 121 optimizations.".into(),
        );

        Ok(())
    }

    /// Set `tool`'s form as the run in `directory` had it. Returns a note on what couldn't be.
    fn restore_input(&mut self, tool: Tool, directory: &Path) -> Option<&'static str> {
        let saved = SavedInput::read(directory);

        match tool {
            Tool::Orca => return self.orca.restore(&saved),
            Tool::Xtb => self.xtb.restore(&saved),
            Tool::Gxtb => self.gxtb.restore(&saved),
            Tool::Axtb => self.axtb.restore(&saved),
            #[cfg(feature = "rustiq")]
            Tool::RustIq => self.rustiq.restore(&saved),
            Tool::Hartree => self.hartree.restore(&saved),
            #[cfg(cuest)]
            Tool::Cuest => self.cuest.restore(&saved),
            Tool::Psi4 | Tool::PyScf => {
                if let Entry::Vacant(entry) = self.forms.entry(tool) {
                    let mut form = Form::new(tool).ok()?;
                    if let Some(threads) = self.threads.get(&tool) {
                        form.values.insert("threads".into(), threads.to_string());
                    }
                    entry.insert(form);
                }

                self.forms.get_mut(&tool)?.restore(tool, &saved);
            }
            _ => {}
        }

        None
    }

    /// Open the saved run `path` is part of: its folder, a file or folder in it, or its results
    /// archive. Returns its backend.
    pub(crate) fn open_saved_run(&mut self, path: &Path) -> Result<Tool, String> {
        let location = runs::locate(path).map_err(|error| error.to_string())?;

        let tool = match location.tool {
            Some(tool) if self.kind.tools().contains(&tool) => tool,
            Some(tool) => {
                return Err(format!(
                    "{} is a {} run, which this window doesn't run.",
                    path.display(),
                    tool.spec().name()
                ));
            }
            None => {
                return Err(format!(
                    "Couldn't tell which program made the run in {}.",
                    location.directory.display()
                ));
            }
        };

        self.load_saved_run(location.directory, tool);

        Ok(tool)
    }

    /// Choose saved runs to open, starting in `tool`'s runs folder.
    fn open_run_dialog(&mut self, tool: Tool, source: RunSource) {
        if let Some(folder) = runs::folder(tool) {
            self.run_dialog.always_initial_dir = true;
            self.run_dialog.initial_directory = Some(folder);
        }

        match source {
            RunSource::Files => self.run_dialog.pick_multiple(),
            RunSource::Folders => self.run_dialog.pick_directories(),
        }
    }

    pub(super) fn open_run_btn(&mut self, ui: &mut Ui) {
        if let Some(source) = run_source(ui, "Open run from disk") {
            self.open_run_dialog(self.tool, source);
        }
    }

    /// Open the selected run's folder or the backend's runs folder.
    pub(super) fn run_folder_btn(&mut self, ui: &mut Ui) {
        let (label, folder) = match self.results.get(self.selected_result) {
            Some((_, result, _)) => ("This run, OS file browser", Some(result.directory.clone())),
            None => ("Runs, OS file browser", runs::folder(self.tool)),
        };
        let open = ui
            .add_enabled(folder.is_some(), Button::new(label))
            .on_hover_text(
                folder
                    .as_ref()
                    .map_or_else(String::new, |f| f.display().to_string()),
            )
            .on_disabled_hover_text("No saved runs yet.")
            .clicked();

        if open
            && let Some(folder) = folder
            && let Err(error) = open_run_folder(&folder)
        {
            self.error = Some(error);
        }
    }

    /// Route a file the dialog returned: into a form field, or as the destination of an export.
    fn handle_picked_file(&mut self, ui: &Ui) {
        self.handle_picked_runs(ui);

        self.dialog.update(ui.ctx());
        let Some(path) = self.dialog.take_picked() else {
            return;
        };

        match self.file_action.take() {
            Some(FileAction::Input(tool, field)) => {
                if let Some(form) = self.forms.get_mut(&tool) {
                    if form
                        .contract
                        .structure_field(&form.mode)
                        .is_some_and(|structure| structure.name == field)
                    {
                        form.opened_protein = None;
                    }
                    if tool == Tool::Psi4 {
                        quantum_chem::set_file_format(&mut form.values, &path);
                    } else if tool != Tool::PyScf {
                        form.authoritative_mode = form.mode.clone();
                    }
                    form.values.insert(field, path.display().to_string());
                }
            }
            Some(FileAction::OrcaInput) => self.orca.input_file = path.display().to_string(),
            Some(FileAction::QmmmProject(geometry)) => {
                self.request = Some(QcRequest::OpenQmmm {
                    path: geometry,
                    templates: crate::quantum_chem::orca::qmmm::Templates::Project(path),
                });
            }
            Some(FileAction::OrcaForceField) => {
                self.orca.params.qmmm_ff = path.display().to_string()
            }
            Some(FileAction::OrcaHessian) => self.orca.params.irc_hessian = Some(path),
            Some(FileAction::OrcaGoatEnsemble) => self.orca.params.goat.read_ensemble = Some(path),
            Some(FileAction::OrcaFile(slot)) => {
                if let Err(error) = self.orca.set_from_disk(slot, path) {
                    self.error = Some(error.to_string());
                }
            }
            #[cfg(feature = "rustiq")]
            Some(FileAction::RustiqInput) => self.rustiq.input_file = path.display().to_string(),
            Some(FileAction::Export(source)) => {
                let same_path = source.canonicalize().is_ok_and(|source| {
                    path.canonicalize()
                        .is_ok_and(|destination| destination == source)
                });
                let saved = if same_path {
                    Ok(())
                } else {
                    fs::copy(&source, &path).map(|_| ())
                };

                match saved {
                    Ok(()) => self.message = Some(format!("Saved {}", path.display())),
                    Err(error) => self.error = Some(error.to_string()),
                }
            }
            None => {}
        }
    }

    /// Open each run picked in [`Self::run_dialog`].
    fn handle_picked_runs(&mut self, ui: &Ui) {
        self.run_dialog.update(ui.ctx());
        let Some(paths) = self.run_dialog.take_picked_multiple() else {
            return;
        };

        let errors: Vec<String> = paths
            .iter()
            .filter_map(|path| self.open_saved_run(path).err())
            .collect();
        if !errors.is_empty() {
            self.error = Some(errors.join(
                "
",
            ));
        }
    }

    fn handle_picked_sequence_file(&mut self, ui: &Ui) {
        self.sequence_dialog.update(ui.ctx());
        let Some(path) = self.sequence_dialog.take_picked() else {
            return;
        };
        let Some((tool, target)) = self.sequence_file_target.take() else {
            return;
        };

        let loaded = match load_sequences(&path) {
            Ok(loaded) => loaded,
            Err(error) => {
                self.error = Some(format!("Could not open sequence file: {error}"));
                return;
            }
        };
        let Some(sequence) = loaded.records.first() else {
            return;
        };
        let Some(form) = self.forms.get_mut(&tool) else {
            return;
        };

        match form.insert_sequence(tool, &target, sequence) {
            Ok(()) => {
                self.error = None;
                let mut message = format!("Loaded {} into the input.", sequence.display_name());
                if loaded.records.len() > 1 {
                    message.push_str(" Used the first record in the file.");
                }
                if loaded.skipped_residues > 0 {
                    message.push_str(&format!(
                        " {} unsupported residue letter(s) were omitted.",
                        loaded.skipped_residues
                    ));
                }
                self.message = Some(message);
            }
            Err(error) => self.error = Some(error),
        }
    }

    /// The spinner, elapsed time, run folder, and cancel button for a running job.
    fn progress_ui(&mut self, ui: &mut Ui) {
        let Some((started, action)) = self.started else {
            return;
        };

        let mut open_error = None;
        ui.horizontal(|ui| {
            ui.spinner();
            let elapsed = started.elapsed().as_secs();
            ui.label(format!(
                "{} · {}m {:02}s",
                action.label(),
                elapsed / 60,
                elapsed % 60
            ));

            if let Some(control) = &self.control {
                if self.pocket_run.is_none()
                    && let Some(note) = control.note()
                {
                    ui.label(RichText::new(note).color(Color32::LIGHT_GREEN));
                }

                if let Some(folder) = control.directory()
                    && ui
                        .button("Open run folder")
                        .on_hover_text(folder.display().to_string())
                        .clicked()
                {
                    open_error = open_run_folder(&folder).err();
                }
                ui.add_space(COL_SPACING);

                let abort = Button::new(RichText::new("Abort run").color(Color32::LIGHT_RED));
                if ui
                    .add_enabled(!control.is_abort_requested(), abort)
                    .clicked()
                {
                    control.cancel();
                }
                if control.is_abort_requested() {
                    ui.label("Stopping…");
                }
            }
        });
        if let Some(error) = open_error {
            self.error = Some(error);
        }

        ui.ctx().request_repaint_after(Duration::from_millis(500));
    }

    /// Past runs: their files, a preview, and the adapter's diagnostics.
    fn results_ui(&mut self, lists: &mut PageLists, ui: &mut Ui) -> Option<PathBuf> {
        if self.results.is_empty() {
            return None;
        }

        let quantum = self.kind == ToolWindowKind::QuantumChemistry;
        let mut load = None;
        let previous = self.selected_result;
        ui.horizontal_wrapped(|ui| {
            ComboBox::from_id_salt("tool_result_history")
                .selected_text(format!(
                    "Result {} · {}",
                    self.selected_result + 1,
                    self.results[self.selected_result].0.spec().name()
                ))
                .show_ui(ui, |ui| {
                    for (index, (tool, _, _)) in self.results.iter().enumerate() {
                        ui.selectable_value(
                            &mut self.selected_result,
                            index,
                            format!("Run {} · {}", index + 1, tool.spec().name()),
                        );
                    }
                });

            let (tool, result, elapsed) = &self.results[self.selected_result];
            if let Some(elapsed) = *elapsed {
                ui.label(format!("Run time {}", duration_label(elapsed)));
            }

            if quantum && let Some(path) = wavefunction_file(*tool, result) {
                let gbw = path.ends_with(orca::GBW);
                let help = if gbw {
                    "Export the GBW file with orca_2mkl and open the orbital viewer."
                } else {
                    "Open this run's Molden file in the orbital viewer."
                };
                let button = Button::new(RichText::new("Load wavefunction").color(COLOR_ACTION));
                if ui
                    .add_enabled(!gbw || !self.busy(), button)
                    .on_hover_text(help)
                    .on_disabled_hover_text("Wait for the current job to finish.")
                    .clicked()
                {
                    load = Some(path.clone());
                }
            }
        });
        if previous != self.selected_result {
            self.select_result(self.selected_result);
        }

        let (tool, result, _) = &self.results[self.selected_result];
        let mut export =
            quantum_chem::scan_peak_ui(&result.details["scan_peak"], &result.directory, lists, ui);

        let is_ts = self
            .irc_check
            .as_ref()
            .and_then(|check| check.status.get())
            .is_some_and(|status| matches!(status, Ok(source) if source.final_geometry_is_ts));
        if let Some(request) =
            quantum_chem::results::summary_ui(&result.details, *tool, is_ts, lists, ui)
        {
            self.request = Some(request);
        }

        if *tool == Tool::Orca
            && let Some(request) = quantum_chem::orca::details_ui(&result.details, lists, ui)
        {
            self.request = Some(request);
        }

        let bond_orders = match tool {
            Tool::Psi4 => quantum_chem::bond_orders::psi4_ui(result, ui),
            Tool::Orca | Tool::Hartree => quantum_chem::bond_orders::mayer_ui(result, ui),
            Tool::Xtb | Tool::Gxtb | Tool::Axtb => quantum_chem::bond_orders::wiberg_ui(result, ui),
            _ => None,
        };
        if let Some(request) = bond_orders {
            self.request = Some(request);
        }

        match tool {
            Tool::Axtb => quantum_chem::axtb::details_ui(&result.details, lists, ui),
            Tool::Hartree => quantum_chem::hartree::details_ui(&result.details, lists, ui),
            #[cfg(feature = "rustiq")]
            Tool::RustIq => quantum_chem::rustiq::details_ui(&result.details, lists, ui),
            #[cfg(cuest)]
            Tool::Cuest => quantum_chem::cuest::details_ui(&result.details, lists, ui),
            _ => {}
        }

        if *tool == Tool::Boltz2 {
            let outputs = self
                .boltz_outputs
                .entry(result.directory.clone())
                .or_insert_with(|| BoltzOutputs::load(result));
            boltz_summary_ui(outputs, ui);
            outputs.predicted_contacts(result, ui);
        }

        // Keep predicted structures at the top. Quantum chemistry lists each output once below.
        let mut structures = result
            .files
            .iter()
            .filter(|path| can_load_structure(*tool, path))
            .peekable();
        if !quantum && structures.peek().is_some() {
            ui.label(RichText::new("Structures").strong());
            lists.show(ui, "tool_result_structures", 160.0, |ui| {
                for path in structures {
                    ui.horizontal(|ui| {
                        if ui
                            .button(RichText::new("Load structure").color(COLOR_ACTION))
                            .clicked()
                        {
                            match structure_for_loading(path, &result.directory) {
                                Ok(path) => load = Some(path),
                                Err(error) => self.error = Some(error.to_string()),
                            }
                        }
                        ui.label(output_label(*tool, result, path))
                            .on_hover_text(path.display().to_string());
                    });
                }
            });
            ui.add_space(4.0);
        }

        ui.horizontal(|ui| {
            if let Some(path) = &self.selected_file
                && ui.button("Save selected output…").clicked()
            {
                export = Some(path.clone());
            }
            if result.archive.is_file() && ui.button("Save raw results (.zip)…").clicked() {
                export = Some(result.archive.clone());
            }
            // Quantum chemistry has its own run controls.
            if !quantum
                && ui.button("Open run folder").clicked()
                && let Err(error) = open_run_folder(&result.directory)
            {
                self.error = Some(error);
            }
            if let Some(url) = remote_results_url(result) {
                ui.hyperlink_to("View on athanortools.com", url);
            }
        });

        lists.show(ui, "tool_result_files", 180.0, |ui| {
            let mut show_file = |ui: &mut Ui, path: &PathBuf| {
                let selected = self.selected_file.as_ref() == Some(path);
                let clicked = ui
                    .horizontal(|ui| output_buttons(ui, *tool, result, path, selected, quantum))
                    .inner;

                match clicked {
                    Some(OutputClick::Save) => export = Some(path.clone()),
                    Some(OutputClick::Preview) => {
                        self.selected_file = Some(path.clone());
                        self.preview = Some(preview_text(path));
                    }
                    Some(OutputClick::Structure) => {
                        match structure_for_loading(path, &result.directory) {
                            Ok(path) => load = Some(path),
                            Err(error) => self.error = Some(error.to_string()),
                        }
                    }
                    Some(OutputClick::Vibrations) => {
                        self.request = Some(QcRequest::ViewVibrations(path.clone()));
                    }
                    Some(OutputClick::Open) => load = Some(path.clone()),
                    Some(OutputClick::Gbw) => load = wavefunction_file(*tool, result).cloned(),
                    None => {}
                }
            };

            if quantum {
                for row in result.files.chunks(2) {
                    ui.columns(2, |columns| {
                        for (column, path) in columns.iter_mut().zip(row) {
                            show_file(column, path);
                        }
                    });
                }
            } else {
                for path in &result.files {
                    show_file(ui, path);
                }
            }
        });

        if quantum {
            ui.add_space(ROW_SPACING);
        }

        if let Some(text) = &self.preview {
            if self
                .selected_file
                .as_ref()
                .is_some_and(|path| output_category(path) == Some(DataCategory::Sequence))
            {
                sequence_results_ui(text, lists, ui);
            }
            ui.horizontal(|ui| {
                ui.label("Selected output");
                if ui.button("Copy text").clicked() {
                    ui.ctx().copy_text(text.clone());
                }
            });
            lists.show(ui, "tool_output_preview", 220.0, |ui| {
                ui.add(
                    TextEdit::multiline(&mut text.as_str())
                        .font(egui::TextStyle::Monospace)
                        .desired_width(f32::INFINITY),
                );
            });
        }

        CollapsingHeader::new("Run details and diagnostics").show(ui, |ui| {
            let text = serde_json::to_string_pretty(&result.details).unwrap_or_default();
            if ui.button("Copy details").clicked() {
                ui.ctx().copy_text(text.clone());
            }
            lists.show(ui, "tool_run_details", 180.0, |ui| {
                ui.label(RichText::new(text).monospace());
            });
        });

        if let Some(path) = export {
            self.dialog.clear_filters();
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            self.dialog.save_file(&name);
            self.file_action = Some(FileAction::Export(path));
        }

        load
    }
}

struct BoltzOutputs {
    scores: Vec<(String, Result<Value, String>)>,
    input: Option<Result<binding::SavedBinding, String>>,
    contacts: HashMap<PathBuf, Result<Vec<binding::ResidueContact>, String>>,
}

impl BoltzOutputs {
    fn load(result: &AdapterResult) -> Self {
        let provenance = result.directory.join("binding-input.json");
        let input = provenance.is_file().then(|| {
            let file = fs::File::open(provenance).map_err(|e| e.to_string())?;

            serde_json::from_reader(io::BufReader::new(file)).map_err(|e| e.to_string())
        });

        let scores = result
            .files
            .iter()
            .filter_map(|path| {
                let name = path.file_name()?.to_str()?;
                if !(name.starts_with("affinity_") || name.starts_with("confidence_"))
                    || !name.ends_with(".json")
                {
                    return None;
                }

                let value = read_output_text(path, MAX_PREVIEW_BYTES)
                    .map_err(|e| e.to_string())
                    .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()));

                Some((name.to_owned(), value))
            })
            .collect();

        Self {
            scores,
            input,
            contacts: HashMap::new(),
        }
    }

    fn predicted_contacts(&mut self, result: &AdapterResult, ui: &mut Ui) {
        let Some(Ok(input)) = &self.input else {
            return;
        };

        for path in &result.files {
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if !name.contains("_model_") || !name.ends_with(".cif") {
                continue;
            }

            CollapsingHeader::new(format!("Predicted contacts · {name}")).id_salt(path).show(ui, |ui| {
                ui.small("Heavy atoms within 4 Å in this prediction. Labels use the original protein numbering.");
                let contacts = self.contacts.entry(path.clone()).or_insert_with(|| input.contacts(path));
                match contacts {
                    Ok(rows) if rows.is_empty() => { ui.label("No contacts within 4 Å."); }
                    Ok(rows) => {
                        ScrollArea::vertical().max_height(150.).show(ui, |ui| {
                            for row in rows {
                                ui.label(format!("{} · {:.2} Å closest · {} atom pairs", row.label, row.closest_distance_a, row.atom_pairs));
                            }
                        });
                    }
                    Err(error) => { ui.colored_label(Color32::ORANGE, error.as_str()); }
                }
            });
        }
    }
}

fn boltz_summary_ui(outputs: &BoltzOutputs, ui: &mut Ui) {
    let has_affinity = outputs
        .scores
        .iter()
        .any(|(name, _)| name.starts_with("affinity_"));
    if let Some(input) = &outputs.input {
        match input {
            Ok(input) => {
                ui.label(format!(
                    "Saved job · {} · {}",
                    input.job_name,
                    input.protein_name()
                ));
                if let Some(code) = &input.ligand_ccd {
                    ui.label(format!("Ligand CCD · {code}"));
                } else if let Some(smiles) = &input.ligand_smiles {
                    ui.label(format!("Ligand SMILES · {smiles}"));
                }
            }
            Err(error) => {
                ui.colored_label(
                    Color32::ORANGE,
                    format!("Could not read the saved inputs. {error}"),
                );
            }
        }
    }

    if has_affinity {
        ui.strong("Predicted affinity · highest-ranked structure (model 0)");
    } else if outputs.input.is_some() {
        ui.colored_label(
            Color32::ORANGE,
            "No affinity output in this run. Check the run log.",
        );
    }

    for (name, value) in outputs
        .scores
        .iter()
        .filter(|(name, _)| name.starts_with("affinity_"))
    {
        ui.label(name);
        let prediction = value
            .as_ref()
            .map_err(Clone::clone)
            .and_then(binding::AffinityPrediction::parse);
        match prediction {
            Err(error) => {
                ui.colored_label(Color32::ORANGE, error);
            }
            Ok(prediction) => {
                match prediction.binder_probability {
                    Some(p) => {
                        ui.label(format!("Binder probability · {p:.3}"));
                    }
                    None => {
                        ui.label("Binder probability: not reported");
                    }
                }
                match prediction.log_ic50_um {
                    Some(y) => {
                        ui.label(format!(
                            "Affinity · {y:.3} log10(IC50 / µM) · lower is stronger"
                        ));
                        let micromolar = 10_f64.powf(y);
                        if micromolar.is_finite() && micromolar > 0. {
                            ui.label(format!(
                                "IC50 equivalent: {micromolar:.3e} µM · pIC50: {:.3}",
                                6. - y
                            ));
                        }
                    }
                    None => {
                        ui.label("Continuous affinity: not reported");
                    }
                }

                if let Ok(value) = value
                    && (value.get("affinity_pred_value1").is_some()
                        || value.get("affinity_probability_binary1").is_some())
                {
                    CollapsingHeader::new("Individual ensemble predictions").id_salt(name).show(ui, |ui| {
                        for suffix in ["1", "2"] {
                            match binding::AffinityPrediction::parse_head(value, suffix) {
                                Ok(head) => {
                                    let format = |v: Option<f64>| v.map(|x| format!("{x:.3}")).unwrap_or_else(|| "—".into());
                                    ui.label(format!("Model {suffix} · binder probability {} · {} log10(IC50 / µM)",
                                        format(head.binder_probability), format(head.log_ic50_um)));
                                }
                                Err(error) => { ui.colored_label(Color32::ORANGE, error); }
                            }
                        }
                    });
                }
            }
        }
    }

    if has_affinity {
        ui.small("Use probability to distinguish binders from decoys. Compare continuous affinity among active compounds. Both values are predictions.");
    }

    CollapsingHeader::new("Structural confidence · separate from affinity").show(ui, |ui| {
        for (name, value) in outputs
            .scores
            .iter()
            .filter(|(name, _)| name.starts_with("confidence_"))
        {
            ui.label(name);
            match value {
                Ok(value) => {
                    for (key, label) in [
                        ("confidence_score", "Complex confidence"),
                        ("ligand_iptm", "Ligand interface ipTM"),
                        ("ptm", "pTM"),
                        ("iptm", "Interface ipTM"),
                        ("protein_iptm", "Protein interface ipTM"),
                        ("complex_plddt", "Mean pLDDT"),
                        ("complex_iplddt", "Interface-weighted pLDDT"),
                        ("complex_pde", "Mean PDE (Å)"),
                        ("complex_ipde", "Interface-weighted PDE (Å)"),
                    ] {
                        if let Some(v) = value
                            .get(key)
                            .and_then(Value::as_f64)
                            .filter(|v| v.is_finite())
                        {
                            ui.label(format!("{label}: {v:.3}"));
                        }
                    }
                }
                Err(error) => {
                    ui.colored_label(Color32::ORANGE, error);
                }
            }
        }
    });
    ui.hyperlink_to(
        "Boltz output definitions",
        "https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md#output",
    );
    ui.separator();
}

/// The athanortools.com page of a run made there.
/// Wall time of the worker job.
fn duration_label(duration: Duration) -> String {
    let secs = duration.as_secs();
    if secs < 2 {
        return format!("{} ms", duration.as_millis());
    }

    if secs < 60 {
        return format!("{secs}.{:03} s", duration.subsec_millis());
    }
    if secs < 3_600 {
        return format!("{}m {:02}s", secs / 60, secs % 60);
    }

    format!("{}h {:02}m", secs / 3_600, secs % 3_600 / 60)
}

fn remote_results_url(result: &AdapterResult) -> Option<&str> {
    result.details["remote"]["results_url"].as_str()
}

/// What a run does, for the computation status display.
pub(super) fn activity(what: &str, remote: bool) -> String {
    if remote {
        format!("{what} on athanortools.com")
    } else {
        what.to_owned()
    }
}

/// The text shown when an output file is selected.
fn preview_text(path: &Path) -> String {
    read_output_text(path, MAX_PREVIEW_BYTES).unwrap_or_else(|error| error.to_string())
}

fn read_output_text(path: &Path, maximum: u64) -> io::Result<String> {
    let file = fs::File::open(path)?;
    let reader: Box<dyn Read> = if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"))
    {
        Box::new(flate2::read::GzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut bytes = Vec::new();
    reader.take(maximum + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > maximum {
        return Err(io::Error::other(
            "This output is too large for inline preview. Save the original file to inspect it.",
        ));
    }
    String::from_utf8(bytes)
        .map_err(|_| io::Error::other("Binary output. Save the original file to inspect it."))
}

/// An output's path relative to the run's `outputs` folder, when it is under it.
/// What a quantum chemistry Cube output holds, e.g. "total electron density".
fn cube_label(path: &Path) -> String {
    let label = quantum_chem::output_name(path)
        .or_else(|| quantum_chem::orca::output_name(path))
        .or_else(|| quantum_chem::xtb::output_name(path));
    match label {
        Some(label) => label.trim_end_matches(" (Cube)").to_lowercase(),
        None => path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
    }
}

fn can_load_structure(tool: Tool, path: &Path) -> bool {
    output_category(path) == Some(DataCategory::Structure)
        && (tool != Tool::Orca || !quantum_chem::orca::is_goat_ensemble(path))
}

#[derive(Clone, Copy)]
enum OutputClick {
    Save,
    Preview,
    Structure,
    Vibrations,
    Gbw,
    Open,
}

fn output_buttons(
    ui: &mut Ui,
    tool: Tool,
    result: &AdapterResult,
    path: &Path,
    selected: bool,
    quantum: bool,
) -> Option<OutputClick> {
    let action = if can_load_structure(tool, path) {
        Some(("Load structure", OutputClick::Structure))
    } else if vibrations::standalone(path) {
        Some(("Vibrations", OutputClick::Vibrations))
    } else if tool == Tool::Orca && is_run_file(result, path, orca::GBW) {
        Some(("Load wavefunction", OutputClick::Gbw))
    } else if bio_files::molden::is_molden(path) {
        Some(("Load wavefunction / coefficients", OutputClick::Open))
    } else if matches!(
        tool,
        Tool::Psi4 | Tool::PyScf | Tool::Orca | Tool::Xtb | Tool::Gxtb
    ) && crate::volume::is_cube(path)
    {
        Some(("Open in viewer", OutputClick::Open))
    } else {
        None
    };

    let mut clicked = None;
    if !quantum && let Some((text, open)) = action {
        let text = RichText::new(text).color(COLOR_ACTION);
        if ui.button(text).clicked() {
            clicked = Some(open);
        }
    }

    if ui.button("Save…").clicked() {
        clicked = Some(OutputClick::Save);
    }

    let label = output_label(tool, result, path);
    let preview = if quantum {
        let label = RichText::new(label).color(Color32::WHITE);
        if let Some((help, open)) = action {
            let preview = ui.selectable_label(selected, "Preview");
            if ui
                .add(Button::new(label).wrap())
                .on_hover_text(format!("{help}\n{}", path.display()))
                .clicked()
            {
                clicked = Some(open);
            }

            preview
        } else {
            ui.add(Button::selectable(selected, label).wrap())
        }
    } else {
        ui.selectable_label(selected, label)
    };

    if preview.on_hover_text(path.display().to_string()).clicked() {
        clicked = Some(OutputClick::Preview);
    }

    clicked
}

fn output_label(tool: Tool, result: &AdapterResult, path: &Path) -> String {
    if matches!(tool, Tool::Psi4 | Tool::PyScf)
        && let Some(label) = quantum_chem::output_name(path)
    {
        return label.into();
    }
    let native_label = match tool {
        Tool::Orca => Some(quantum_chem::orca::output_name(path)),
        Tool::Xtb | Tool::Gxtb => Some(quantum_chem::xtb::output_name(path)),
        Tool::Axtb => Some(quantum_chem::axtb::output_name(path)),
        #[cfg(feature = "rustiq")]
        Tool::RustIq => Some(quantum_chem::rustiq::output_name(path)),
        Tool::Hartree => Some(quantum_chem::hartree::output_name(path)),
        #[cfg(cuest)]
        Tool::Cuest => Some(quantum_chem::cuest::output_name(path)),
        _ => None,
    };
    if let Some(label) = native_label {
        return match label {
            Some(label) => label.into(),
            None => path.file_name().map_or_else(
                || path.display().to_string(),
                |name| name.to_string_lossy().into(),
            ),
        };
    }

    let log_root = result
        .details
        .get("run_log_dir")
        .and_then(Value::as_str)
        .map(Path::new);

    log_root
        .and_then(|root| path.strip_prefix(root.join("outputs")).ok())
        .unwrap_or(path)
        .display()
        .to_string()
}

fn output_category(path: &Path) -> Option<DataCategory> {
    let name = path.to_string_lossy().to_lowercase();
    let name = name.strip_suffix(".gz").unwrap_or(&name);
    if name.ends_with(".xyz") {
        return Some(DataCategory::Structure);
    }

    [
        DataCategory::Structure,
        DataCategory::Sequence,
        DataCategory::Table,
    ]
    .into_iter()
    .find(|kind| kind.suffixes().iter().any(|suffix| name.ends_with(suffix)))
}

fn molden_file(result: &AdapterResult) -> Option<&PathBuf> {
    result
        .files
        .iter()
        .find(|p| bio_files::molden::is_molden(p))
}

fn is_run_file(result: &AdapterResult, path: &Path, name: &str) -> bool {
    path.ends_with(name) && path.parent() == Some(result.directory.as_path())
}

fn wavefunction_file(tool: Tool, result: &AdapterResult) -> Option<&PathBuf> {
    if tool == Tool::Orca {
        let file = |name| result.files.iter().find(|p| is_run_file(result, p, name));
        if let Some(path) = file(orca::MOLDEN).or_else(|| file(orca::GBW)) {
            return Some(path);
        }
    }

    molden_file(result)
}

fn require_molden(result: &AdapterResult) -> Result<PathBuf, String> {
    if let Some(path) = molden_file(result) {
        return Ok(path.clone());
    }

    let reason = result.details["orbital_warning"]
        .as_str()
        .unwrap_or("No Molden file was produced.");

    Err(format!(
        "{reason}\nRun files: {}",
        result.directory.display()
    ))
}

/// The run's final geometry, and the molecule to apply it to: as "Apply geometry to" does.
fn final_geometry(result: &AdapterResult) -> Result<QcApply, String> {
    let (path, energy_change) = optimized_geometry(result)?;
    let target = MolTarget::from_json(&result.details["molecule"]).ok_or_else(|| {
        format!(
            "The run has no target molecule.\nRun files: {}",
            result.directory.display()
        )
    })?;

    Ok(QcApply::Geometry {
        target,
        path,
        energy_change: Some(energy_change),
    })
}

fn optimized_geometry(result: &AdapterResult) -> Result<(PathBuf, String), String> {
    let details = &result.details;
    let path = details["final_geometry"].as_str().ok_or_else(|| {
        format!(
            "The run has no final geometry to apply.\nRun files: {}",
            result.directory.display()
        )
    })?;

    Ok((
        PathBuf::from(path),
        quantum_chem::geometry_energy_change(details),
    ))
}

fn open_run_folder(folder: &Path) -> Result<(), String> {
    open_dir(folder).map_err(|error| {
        format!(
            "Could not open the run folder.\n{}\n{error}",
            folder.display()
        )
    })
}

fn primary_file(tool: Tool, result: &AdapterResult) -> Option<PathBuf> {
    if tool == Tool::Orca {
        return quantum_chem::orca::primary_file(&result.details, &result.files);
    }
    if matches!(tool, Tool::Xtb | Tool::Gxtb) {
        return quantum_chem::xtb::primary_file(&result.details, &result.files);
    }
    if tool == Tool::Axtb {
        return quantum_chem::axtb::primary_file(&result.details, &result.files);
    }
    #[cfg(feature = "rustiq")]
    if tool == Tool::RustIq {
        return quantum_chem::rustiq::primary_file(&result.files);
    }
    if tool == Tool::Hartree {
        return quantum_chem::hartree::primary_file(&result.files);
    }
    #[cfg(cuest)]
    if tool == Tool::Cuest {
        return result
            .files
            .iter()
            .find(|path| path.ends_with(crate::quantum_chem::cuest::OUTPUT))
            .cloned();
    }

    if matches!(tool, Tool::Psi4 | Tool::PyScf)
        && let Some(geometry) = result
            .files
            .iter()
            .find(|path| quantum_chem::is_final_geometry(path))
    {
        return Some(geometry.clone());
    }

    let category = tool
        .spec()
        .catalog()
        .and_then(|entry| entry.primary_output)
        .map(|kind| kind.category());
    result
        .files
        .iter()
        .find(|path| category.is_some() && output_category(path) == category)
        .or_else(|| result.files.first())
        .cloned()
}

fn structure_for_loading(path: &Path, directory: &Path) -> io::Result<PathBuf> {
    use std::hash::{Hash, Hasher};
    let gzip = path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"));
    let ent = path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("ent"));
    if !gzip && !ent {
        return Ok(path.to_owned());
    }
    let name = if gzip {
        path.file_stem()
    } else {
        path.file_name()
    }
    .unwrap_or_default();
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut hash);
    let folder = directory
        .join("viewer")
        .join(format!("{:x}", hash.finish()));
    fs::create_dir_all(&folder)?;
    let mut destination = folder.join(name);
    if destination
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("ent"))
    {
        destination.set_extension("pdb");
    }
    fs::write(&destination, read_output_text(path, 200_000_000)?)?;
    Ok(destination)
}

fn sequence_results_ui(fasta: &str, lists: &mut PageLists, ui: &mut Ui) {
    let mut records: Vec<(String, String)> = Vec::new();
    for line in fasta.lines() {
        if let Some(header) = line.strip_prefix('>') {
            records.push((header.to_owned(), String::new()));
        } else if let Some((_, sequence)) = records.last_mut() {
            sequence.extend(line.chars().filter(|character| !character.is_whitespace()));
        }
    }
    if records.is_empty() {
        return;
    }
    ui.label(RichText::new(format!("{} sequence records", records.len())).strong());
    lists.show(ui, "designed_sequences", 240.0, |ui| {
        for (index, (header, sequence)) in records.iter().take(500).enumerate() {
            ui.push_id(index, |ui| {
                ui.group(|ui| {
                    ui.label(header);
                    ui.horizontal(|ui| {
                        ui.label(format!(
                            "{} residues",
                            sequence.chars().filter(char::is_ascii_alphabetic).count()
                        ));
                        if ui.button("Copy sequence").clicked() {
                            ui.ctx().copy_text(sequence.clone());
                        }
                        if ui.button("Copy FASTA").clicked() {
                            ui.ctx().copy_text(format!(">{header}\n{sequence}\n"));
                        }
                    });
                    ui.label(RichText::new(sequence).monospace());
                })
            });
        }
    });
    if records.len() > 500 {
        ui.label("Showing the first 500 records. Save the FASTA file for every sequence.");
    }
}

// ---------------------------------------------------------------------------------------------
// Form widgets
// ---------------------------------------------------------------------------------------------

/// The example picker, and the selected example's description.
fn preset_ui(tool: Tool, form: &mut Form, ui: &mut Ui) {
    ui.horizontal(|ui| {
        let mut chosen = form.preset;
        let mut picker = ComboBox::from_id_salt("tool_preset");
        if tool == Tool::Psi4 {
            picker = picker
                .height(390.0)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        }
        picker
            .selected_text(
                chosen
                    .map(|index| form.presets[index].label.as_str())
                    .unwrap_or("Choose an example…"),
            )
            .show_ui(ui, |ui| {
                if tool == Tool::Psi4 {
                    ui.add(
                        TextEdit::singleline(&mut form.preset_search).hint_text("Search examples"),
                    );
                }

                let search = form.preset_search.trim().to_lowercase();
                let mut group = "";
                for (index, preset) in form.presets.iter().enumerate() {
                    if !search.is_empty()
                        && ![&preset.label, &preset.id, &preset.group]
                            .iter()
                            .any(|text| text.to_lowercase().contains(&search))
                    {
                        continue;
                    }
                    if preset.group != group {
                        group = &preset.group;
                        ui.separator();
                        if !group.is_empty() {
                            ui.strong(group);
                        }
                    }

                    if ui
                        .selectable_value(&mut chosen, Some(index), &preset.label)
                        .on_hover_text(&preset.description)
                        .clicked()
                        && tool == Tool::Psi4
                    {
                        ui.close();
                    }
                }
            });

        let reload = ui
            .add_enabled(chosen.is_some(), Button::new("Load example"))
            .clicked();
        if (chosen != form.preset || reload)
            && let Some(index) = chosen
        {
            form.apply_preset(tool, index);
        }

        let reset = if matches!(tool, Tool::Psi4 | Tool::PyScf) {
            "Reset input to defaults"
        } else {
            "Reset fields"
        };
        if ui.button(reset).clicked()
            && let Ok(mut fresh) = Form::new(tool)
        {
            fresh.keep_threads(tool, form.values.get("threads").cloned());
            *form = fresh;
        }
    });

    if let Some(index) = form.preset {
        let preset = &form.presets[index];
        ui.label(&preset.description);
        if let Some(url) = &preset.source_url {
            ui.hyperlink_to("Example source", url);
        }
    }
    if let Some(error) = &form.projection_error {
        ui.colored_label(Color32::ORANGE, error);
    }
}

/// The input-mode radio buttons and the task picker, for the tools that have them.
fn mode_and_task_ui(tool: Tool, form: &mut Form, ui: &mut Ui) -> bool {
    let mut project_input = false;
    if let Some(modes) = &form.contract.input_modes {
        let previous = form.mode.clone();
        ui.horizontal_wrapped(|ui| {
            ui.label(&modes.label);
            selector_box().show(ui, |ui| {
                for option in &modes.options {
                    let label = if tool == Tool::Psi4 && option.value == "upload" {
                        "Choose a Psithon or Python file".to_owned()
                    } else {
                        option.label.replace("Upload", "Choose file:")
                    };
                    if selector_option(ui, form.mode == option.value, label).clicked() {
                        form.mode = option.value.clone();
                    }
                }
            });
        });
        if form.mode != previous {
            match tool {
                Tool::RfDiffusion3 => form.project_mode(),
                Tool::Psi4 | Tool::PyScf => {
                    form.projection_error = None;
                    if tool == Tool::Psi4 && (previous == "upload" || form.mode == "upload") {
                        let format = form.values.entry("input_format".into()).or_default();
                        std::mem::swap(format, &mut form.upload_format);
                    }
                    project_input = form.mode != "upload" && form.mode != form.authoritative_mode;
                }
                _ => {}
            }
        }
    }

    if !form.contract.tasks.is_empty() {
        let task = form.values.entry("task".into()).or_default();
        ui.horizontal(|ui| {
            ui.label("Task: ");
            ComboBox::from_id_salt("tool_task")
                .selected_text(
                    form.contract
                        .tasks
                        .iter()
                        .find(|option| &option.value == task)
                        .map(|option| option.label.as_str())
                        .unwrap_or(task),
                )
                .show_ui(ui, |ui| {
                    for option in &form.contract.tasks {
                        ui.selectable_value(task, option.value.clone(), &option.label);
                    }
                });
        });
    }

    project_input
}

/// Every field visible in the current mode and task, under its group's heading.
fn fields_ui(
    tool: Tool,
    window_kind: ToolWindowKind,
    form: &mut Form,
    proteins: &[MoleculePeptide],
    sequences: &[Sequence],
    pick: &mut Option<String>,
    pick_sequence: &mut Option<SequenceTarget>,
    use_sequence: &mut Option<(SequenceTarget, usize)>,
    use_geometry: &mut Option<GeometryFrom>,
    sources: &GeometrySources,
    footer_height: f32,
    ui: &mut Ui,
) {
    let before = form.values.clone();
    let opened_protein = form.opened_protein.and_then(|index| proteins.get(index));
    let structure_field = form
        .contract
        .structure_field(&form.mode)
        .map(|field| field.name.as_str());

    // Fill the window, less the footer. An egui window can't be dragged taller than its contents.
    let height = ui.available_height() - footer_height - ui.spacing().item_spacing.y;

    // Psi4's parameters, in two columns where there's room. Decided outside the scroll area, so
    // its scroll bar coming and going can't flip it.
    let two_columns = matches!(tool, Tool::Psi4 | Tool::PyScf)
        && form.mode == "parameters"
        && ui.available_width() >= quantum_chem::TWO_COLUMN_MIN_WIDTH;

    ScrollArea::vertical()
        .id_salt("tool_form_scroll")
        .max_height(height)
        .auto_shrink([true, false])
        .show(ui, |ui| {
            let groups = form.contract.groups_in_mode(&form.mode);
            let task = form.values.get("task").cloned().unwrap_or_default();
            let split = two_columns.then(|| column_split(&groups, &task)).flatten();

            let mut group_ui = |ui: &mut Ui,
                                index: usize,
                                label: &str,
                                group: Option<&FieldGroup>,
                                fields: Vec<&FormField>| {
                // Every group the contract names gets its own heading. The salt is the group name
                // rather than the heading text so that the sections keep distinct ids: the one
                // group a tool may leave unnamed is the only one drawn as "Parameters".
                let title = if label.is_empty() {
                    "Parameters"
                } else {
                    label
                };

                CollapsingHeader::new(title)
                    .id_salt((shared_adapter::slug(tool), label))
                    .default_open(index == 0 || matches!(tool, Tool::Psi4 | Tool::PyScf))
                    .show(ui, |ui| {
                        if let Some(url) = group.and_then(|group| group.docs_url.as_deref()) {
                            // As the other quantum chemistry backends' sections.
                            let text = if window_kind == ToolWindowKind::QuantumChemistry {
                                "Documentation"
                            } else {
                                "Parameter documentation"
                            };
                            ui.hyperlink_to(text, url);
                        }

                        let task = form.values.get("task").cloned().unwrap_or_default();
                        for field in fields {
                            if !field.applies_to_task(&task) {
                                continue;
                            }
                            ui.push_id(&field.name, |ui| {
                                draw_field(
                                    tool,
                                    window_kind,
                                    field,
                                    &mut form.values,
                                    opened_protein
                                        .filter(|_| structure_field == Some(field.name.as_str())),
                                    sequences,
                                    pick,
                                    pick_sequence,
                                    use_sequence,
                                    use_geometry,
                                    sources,
                                    height,
                                    ui,
                                );

                                if tool == Tool::Psi4 && field.name == "basis" {
                                    quantum_chem::psi4_density_fitting_ui(
                                        &form.contract,
                                        &mut form.values,
                                        ui,
                                    );
                                }
                            });
                        }
                    });
            };

            let mut groups = groups.into_iter().enumerate();
            match split {
                Some(split) => {
                    // `vertical`, as columns are justified, which would widen links and
                    // checkboxes' click areas to the column.
                    ui.columns_const(|[left, right]| {
                        left.vertical(|ui| {
                            for (index, (label, group, fields)) in groups.by_ref().take(split) {
                                group_ui(ui, index, label, group, fields);
                            }
                        });
                        right.vertical(|ui| {
                            for (index, (label, group, fields)) in groups {
                                group_ui(ui, index, label, group, fields);
                            }
                        });
                    });
                }
                None => {
                    for (index, (label, group, fields)) in groups {
                        group_ui(ui, index, label, group, fields);
                    }
                }
            }
        });
    if let Some(field) = form.contract.structure_field(&form.mode)
        && form.values.get(&field.name) != before.get(&field.name)
    {
        form.opened_protein = None;
    }
    let edited_input = form.contract.fields.iter().any(|field| {
        field.input_modes == form.mode && form.values.get(&field.name) != before.get(&field.name)
    });
    let changed_format = form.values.get("input_format") != before.get("input_format");
    if tool == Tool::Psi4
        && form.mode == "upload"
        && edited_input
        && let Some(path) = form.values.get("psi4_input_file").cloned()
    {
        quantum_chem::set_file_format(&mut form.values, Path::new(path.trim()));
    }
    if edited_input && tool == Tool::RfDiffusion3
        || matches!(tool, Tool::Psi4 | Tool::PyScf)
            && form.mode != "upload"
            && (edited_input || (changed_format && form.projection_error.is_none()))
    {
        form.authoritative_mode = form.mode.clone();
        form.projection_error = None;
    }
}

/// How many of `groups`, in order, go in the left column so the two come out about as tall.
/// Estimate one row per heading and field, plus text box rows. Keep Calculation and Solvation
/// under the molecule. Return `None` if no group would go on the right.
fn column_split(
    groups: &[(&str, Option<&FieldGroup>, Vec<&FormField>)],
    task: &str,
) -> Option<usize> {
    let min_left = groups
        .iter()
        .rposition(|(label, _, _)| matches!(*label, "Calculation" | "Solvation"))
        .map_or(1, |index| index + 1);
    if groups.len() <= min_left {
        return None;
    }

    let rows: Vec<usize> = groups
        .iter()
        .map(|(_, _, fields)| {
            1 + fields
                .iter()
                .filter(|field| field.applies_to_task(task))
                .map(|field| match field.kind() {
                    FieldKind::TextArea => 1 + field.rows.unwrap_or(3),
                    _ => 1,
                })
                .sum::<usize>()
        })
        .collect();
    let total: usize = rows.iter().sum();

    // The rows left of each split, from `min_left` groups on the left to all but one.
    rows.iter()
        .scan(0, |left, rows| {
            *left += rows;
            Some(*left)
        })
        .take(groups.len() - 1)
        .enumerate()
        .skip(min_left - 1)
        .min_by_key(|(_, left)| left.abs_diff(total - left))
        .map(|(index, _)| index + 1)
}

fn draw_field(
    tool: Tool,
    window_kind: ToolWindowKind,
    field: &FormField,
    values: &mut HashMap<String, String>,
    opened_protein: Option<&MoleculePeptide>,
    sequences: &[Sequence],
    pick: &mut Option<String>,
    pick_sequence: &mut Option<SequenceTarget>,
    use_sequence: &mut Option<(SequenceTarget, usize)>,
    use_geometry: &mut Option<GeometryFrom>,
    sources: &GeometrySources,
    // The height of the form's scroll area.
    form_height: f32,
    ui: &mut Ui,
) {
    if field.managed_by_runner {
        ui.label(RichText::new(format!("{}: {}", field.label, field.help_note)).weak());
        return;
    }

    if let Some(rule) = field.hidden_by(values) {
        if !rule.note.is_empty() {
            ui.label(RichText::new(&rule.note).small());
        }
        return;
    }

    let value = values.entry(field.name.clone()).or_default();
    let label = format!("{}{}", field.label, if field.required { " *" } else { "" });

    let custom_widget = if tool == Tool::Psi4 && field.name == "properties" {
        Some(quantum_chem::psi4_properties_field(&label, value, ui))
    } else if field.kind() == FieldKind::Combobox || (tool == Tool::PyScf && field.name == "method")
    {
        Some(quantum_chem::combobox_field(field, &label, value, ui))
    } else if window_kind == ToolWindowKind::QuantumChemistry && field.kind() == FieldKind::Number {
        quantum_chem::number_field(field, &label, value, ui)
    } else {
        None
    };
    if let Some(response) = custom_widget {
        response.on_hover_text(format!("{}\n{}", field.help, field.help_note));
        return;
    }

    let response = match field.kind() {
        FieldKind::Checkbox => {
            let mut checked = matches!(value.as_str(), "true" | "1" | "yes" | "on");
            let response = ui.checkbox(&mut checked, &label);
            if response.changed() {
                *value = checked.to_string();
            }
            response
        }
        FieldKind::Select => {
            ui.horizontal(|ui| {
                ui.label(&label);

                let current = field.options.iter().find(|option| &option.value == value);
                let response = ComboBox::from_id_salt("choice")
                    .selected_text(current.map_or(value.as_str(), |option| option.label.as_str()))
                    .show_ui(ui, |ui| {
                        // Grouped as in `quantum_chem::Dropdown`.
                        let mut group = None;
                        for option in &field.options {
                            if group != Some(&option.group) {
                                if group.is_some() {
                                    ui.separator();
                                }
                                if !option.group.is_empty() {
                                    ui.strong(&option.group);
                                }
                                group = Some(&option.group);
                            }

                            let response =
                                ui.selectable_value(value, option.value.clone(), &option.label);
                            if !option.help.is_empty() {
                                response.on_hover_text(&option.help);
                            }
                        }
                    })
                    .response;
                if let Some(option) = current.filter(|option| !option.help.is_empty()) {
                    response.on_hover_text(&option.help);
                }
            })
            .response
        }
        FieldKind::TextArea => {
            if matches!(tool, Tool::Psi4 | Tool::PyScf) && field.name == "coordinates" {
                ui.horizontal(|ui| {
                    ui.label(&label);
                    if let Some(from) = quantum_chem::forms::geometry_buttons(sources, ui) {
                        *use_geometry = Some(from);
                    }
                });
            } else if field.input_modes == "text" {
                ui.horizontal(|ui| {
                    ui.label(&label);
                    quantum_chem::text_input_btns(value, ui);
                });
                if matches!(tool, Tool::Psi4 | Tool::PyScf)
                    && let Some(from) = quantum_chem::text_geometry_btns(sources, ui)
                {
                    *use_geometry = Some(from);
                }
            } else {
                ui.label(&label);
            }
            if window_kind == ToolWindowKind::StructurePrediction {
                match document_sequence_targets(tool, &field.name, value) {
                    Ok(targets) => {
                        for (name, target) in targets {
                            ui.push_id(&name, |ui| {
                                ui.label(&name);
                                sequence_input_controls(
                                    sequences,
                                    &target,
                                    pick_sequence,
                                    use_sequence,
                                    ui,
                                );
                            });
                        }
                    }
                    Err(error) => {
                        ui.colored_label(Color32::LIGHT_RED, error);
                    }
                }
            }
            let rows = field.rows.unwrap_or(3);
            let editor = TextEdit::multiline(value).desired_width(f32::INFINITY);
            let editor = if matches!(tool, Tool::Psi4 | Tool::PyScf) {
                editor.code_editor().desired_rows(rows.max(2))
            } else {
                editor.desired_rows(rows.clamp(2, 12))
            };

            // A text mode's input, e.g. Enter JSON: the form's main box, so it resizes. It grows
            // with its text up to the form's height, less room for its label and drag bar.
            if field.input_modes == "text" {
                // Less the molecule buttons, where shown.
                let reserved = match tool {
                    Tool::Psi4 | Tool::PyScf => 76.,
                    _ => 52.,
                };
                let max_height = (form_height - reserved).max(100.);
                let id = ui.make_persistent_id("text_input_height");
                misc::resizable_text_edit(ui, id, editor, max_height, max_height)
            } else {
                ui.add(editor)
            }
        }
        FieldKind::Molecules => {
            ui.label(&label);
            molecules(
                field,
                value,
                sequences,
                window_kind == ToolWindowKind::StructurePrediction,
                pick_sequence,
                use_sequence,
                ui,
            );
            ui.label(&field.help)
        }
        FieldKind::File => {
            let structure = field
                .accepted_extensions()
                .iter()
                .any(|extension| extension.eq_ignore_ascii_case("pdb"));

            if structure {
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.label(&label);
                        if ui.button("Choose…").on_hover_text(&field.accept).clicked() {
                            *pick = Some(field.name.clone());
                        }
                    });
                    if let Some(protein) = opened_protein {
                        let name = protein
                            .common
                            .name
                            .as_deref()
                            .unwrap_or(&protein.common.ident);
                        ui.colored_label(Color32::WHITE, format!("Opened protein: {name}"));
                    } else {
                        if let Some(name) = Path::new(value.trim()).file_name() {
                            ui.colored_label(Color32::WHITE, name.to_string_lossy());
                        }
                        ui.add(
                            TextEdit::multiline(value)
                                .desired_rows(2)
                                .desired_width(f32::INFINITY)
                                .return_key(None),
                        );
                    }
                })
                .response
            } else {
                ui.horizontal(|ui| {
                    ui.label(&label);
                    ui.add(TextEdit::singleline(value).desired_width(300.0));
                    if ui.button("Choose…").on_hover_text(&field.accept).clicked() {
                        *pick = Some(field.name.clone());
                    }
                })
                .response
            }
        }
        FieldKind::Number | FieldKind::Text | FieldKind::Combobox | FieldKind::Other => {
            let width: f32 = if field.kind() == FieldKind::Number {
                100.0
            } else {
                300.0
            };
            ui.horizontal(|ui| {
                ui.label(&label);
                // Narrower where the row has less room, e.g. in a column.
                ui.add(TextEdit::singleline(value).desired_width(width.min(ui.available_width())));
            })
            .response
        }
    };

    let mut help = format!("{}\n{}", field.help, field.help_note);
    if field.kind() == FieldKind::Number {
        if let Some(minimum) = field.minimum {
            help.push_str(&format!("\nMinimum: {minimum}"));
        }
        if let Some(maximum) = field.maximum {
            help.push_str(&format!("\nMaximum: {maximum}"));
        }
        if !field.step.is_null() {
            help.push_str(&format!("\nStep: {}", value_to_hint(&field.step)));
        }
    }
    response.on_hover_text(help);
}

fn value_to_hint(value: &Value) -> String {
    value
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| value.to_string())
}

fn sequence_input_controls(
    sequences: &[Sequence],
    target: &SequenceTarget,
    pick_sequence: &mut Option<SequenceTarget>,
    use_sequence: &mut Option<(SequenceTarget, usize)>,
    ui: &mut Ui,
) {
    ui.horizontal_wrapped(|ui| {
        if !sequences.is_empty() {
            ui.label("Load an opened seq:");
            for (index, sequence) in sequences.iter().enumerate() {
                if ui
                    .button(sequence.display_name())
                    .on_hover_text(format!("Use this {} sequence", sequence.seq_type()))
                    .clicked()
                {
                    *use_sequence = Some((target.clone(), index));
                }
            }
        }
        if ui.button("Upload sequence file…").clicked() {
            *pick_sequence = Some(target.clone());
        }
    });
}

/// The molecule builder: one box per entity, over the JSON list the field holds.
fn molecules(
    field: &FormField,
    text: &mut String,
    sequences: &[Sequence],
    enable_sequence_input: bool,
    pick_sequence: &mut Option<SequenceTarget>,
    use_sequence: &mut Option<(SequenceTarget, usize)>,
    ui: &mut Ui,
) {
    let editor_id = ui.scope_id().with("molecule_json_editor");
    let mut raw = ui.data_mut(|data| data.get_temp::<bool>(editor_id).unwrap_or(false));
    ui.checkbox(&mut raw, "Edit molecules as JSON");
    ui.data_mut(|data| data.insert_temp(editor_id, raw));
    if raw {
        if enable_sequence_input && let Ok(boxes) = serde_json::from_str::<Vec<Value>>(text) {
            for index in 0..boxes.len() {
                ui.push_id(index, |ui| {
                    ui.label(format!("Molecule {}", index + 1));
                    sequence_input_controls(
                        sequences,
                        &SequenceTarget::Molecule(index),
                        pick_sequence,
                        use_sequence,
                        ui,
                    );
                });
            }
        }
        ui.add(
            TextEdit::multiline(text)
                .desired_rows(10)
                .desired_width(f32::INFINITY),
        );
        if let Err(error) = serde_json::from_str::<Vec<serde_json::Map<String, Value>>>(text) {
            ui.colored_label(Color32::LIGHT_RED, error.to_string());
        }
        return;
    }
    let Ok(mut boxes) = serde_json::from_str::<Vec<Value>>(text) else {
        ui.colored_label(
            Color32::LIGHT_RED,
            "Molecules must be a JSON list. Edit the document below to repair it.",
        );
        ui.add(TextEdit::multiline(text).desired_rows(5));
        return;
    };
    if boxes.iter().any(|value| !value.is_object()) {
        ui.colored_label(
            Color32::LIGHT_RED,
            "Each molecule must be a JSON object. Enable the JSON editor to repair it.",
        );
        return;
    }

    let features: Vec<_> = field.molecule_features.split(',').collect();
    let mut remove = None;

    for (index, molecule) in boxes.iter_mut().enumerate() {
        ui.push_id(index, |ui| {
            ui.group(|ui| {
                molecule_ui(
                    field,
                    &features,
                    index,
                    molecule,
                    &mut remove,
                    sequences,
                    enable_sequence_input,
                    pick_sequence,
                    use_sequence,
                    ui,
                );
            });
        });
    }

    if let Some(index) = remove {
        boxes.remove(index);
    }
    if ui.button("Add molecule").clicked() {
        boxes.push(json!({"type": "protein", "sequence": "", "modifications": []}));
    }

    *text = serde_json::to_string(&boxes).unwrap_or_default();
}

/// One molecule's box in the builder.
fn molecule_ui(
    field: &FormField,
    features: &[&str],
    index: usize,
    molecule: &mut Value,
    remove: &mut Option<usize>,
    sequences: &[Sequence],
    enable_sequence_input: bool,
    pick_sequence: &mut Option<SequenceTarget>,
    use_sequence: &mut Option<(SequenceTarget, usize)>,
    ui: &mut Ui,
) {
    ui.horizontal(|ui| {
        ui.label(format!("Molecule {}", index + 1));

        let mut kind = molecule["type"].as_str().unwrap_or("protein").to_owned();
        ComboBox::from_id_salt("molecule_kind")
            .selected_text(&kind)
            .show_ui(ui, |ui| {
                for option in &field.options {
                    ui.selectable_value(&mut kind, option.value.clone(), &option.label);
                }
            });
        molecule["type"] = json!(kind);

        if ui.small_button("Remove").clicked() {
            *remove = Some(index);
        }
    });

    let kind = molecule["type"].as_str().unwrap_or("protein").to_owned();
    let key = match kind.as_str() {
        "ligand" => "ligand",
        "ion" => "ion",
        _ => "sequence",
    };
    let hint = if key == "sequence" {
        "Sequence"
    } else {
        "SMILES or CCD code"
    };

    let mut sequence = molecule[key].as_str().unwrap_or_default().to_owned();
    let edited = ui
        .add(
            TextEdit::multiline(&mut sequence)
                .desired_rows(2)
                .desired_width(f32::INFINITY)
                .hint_text(hint),
        )
        .changed();
    if edited {
        molecule[key] = json!(sequence);
    }
    if enable_sequence_input {
        sequence_input_controls(
            sequences,
            &SequenceTarget::Molecule(index),
            pick_sequence,
            use_sequence,
            ui,
        );
    }

    if features.contains(&"id") {
        let mut id = match &molecule["id"] {
            Value::String(id) => id.clone(),
            Value::Array(ids) => ids
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(","),
            _ => ((b'A' + (index % 26) as u8) as char).to_string(),
        };
        ui.horizontal(|ui| {
            ui.label("Entity ID(s)");
            if ui.text_edit_singleline(&mut id).changed() {
                molecule["id"] = json!(id);
            }
        });
        if molecule.get("id").is_none() {
            molecule["id"] = json!(id);
        }
    }

    if features.contains(&"count") {
        let mut count = molecule["count"].as_u64().unwrap_or(1);
        ui.horizontal(|ui| {
            ui.label("Copies");
            if ui.add(DragValue::new(&mut count).range(1..=64)).changed() {
                molecule["count"] = json!(count);
            }
        });
    }

    if features.contains(&"cyclic") {
        let mut cyclic = molecule["cyclic"].as_bool().unwrap_or(false);
        if ui.checkbox(&mut cyclic, "Cyclic").changed() {
            molecule["cyclic"] = json!(cyclic);
        }
    }

    if !matches!(kind.as_str(), "ligand" | "ion") {
        if features.contains(&"modifications") || features.contains(&"zero_indexed_modifications") {
            modifications_ui(
                molecule,
                features.contains(&"zero_indexed_modifications"),
                ui,
            );
        }
        for (feature, key, label) in [
            (
                "protein_paired_msa",
                "paired_msa_path",
                "Paired protein MSA path",
            ),
            (
                "protein_unpaired_msa",
                "unpaired_msa_path",
                "Unpaired protein MSA path",
            ),
            (
                "protein_templates",
                "templates_path",
                "Protein templates path",
            ),
            ("rna_unpaired_msa", "unpaired_msa_path", "RNA MSA path"),
            ("protein_msa", "msa", "Protein MSA"),
            ("rna_msa", "msa", "RNA MSA"),
        ] {
            if features.contains(&feature) && feature.starts_with(&kind) {
                ui.horizontal(|ui| {
                    ui.label(label);
                    let mut value = match &molecule[key] {
                        Value::Null => String::new(),
                        Value::String(value) => value.clone(),
                        value => value.to_string(),
                    };
                    if ui.text_edit_singleline(&mut value).changed() {
                        // Preserve ordinary paths; the whole-document editor also accepts structured MSAs.
                        molecule[key] = json!(value);
                    }
                });
            }
        }
    }
}

fn modifications_ui(molecule: &mut Value, zero_based: bool, ui: &mut Ui) {
    CollapsingHeader::new("Modified residues").show(ui, |ui| {
        let base = if zero_based { 0 } else { 1 };
        ui.label(format!(
            "Positions start at {base}. Residue codes use the CCD, e.g. MSE."
        ));
        let modifications = molecule
            .as_object_mut()
            .unwrap()
            .entry("modifications")
            .or_insert_with(|| json!([]));
        let Some(modifications) = modifications.as_array_mut() else {
            ui.colored_label(
                Color32::LIGHT_RED,
                "Modifications must be a list; repair them in the JSON editor.",
            );
            return;
        };
        let mut remove = None;
        for (index, modification) in modifications.iter_mut().enumerate() {
            if !modification.is_object() {
                continue;
            }
            ui.push_id(index, |ui| {
                ui.horizontal(|ui| {
                    let mut position = modification["position"].as_i64().unwrap_or(base);
                    ui.label("Position");
                    if ui
                        .add(DragValue::new(&mut position).range(base..=i64::MAX))
                        .changed()
                    {
                        modification["position"] = json!(position);
                    }
                    let mut residue = modification["residue"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned();
                    ui.label("CCD");
                    if ui
                        .add(TextEdit::singleline(&mut residue).desired_width(80.0))
                        .changed()
                    {
                        modification["residue"] = json!(residue);
                    }
                    if ui.small_button("Remove").clicked() {
                        remove = Some(index);
                    }
                })
            });
        }
        if let Some(index) = remove {
            modifications.remove(index);
        }
        if ui.button("Add modification").clicked() {
            modifications.push(json!({"position": base, "residue": ""}));
        }
    });
}
