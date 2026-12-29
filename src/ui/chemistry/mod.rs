//! Shared input and result handling for the Reactions window and ligand sidebar.

use std::{
    mem,
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
};

use egui::{Color32, Context, ScrollArea, TextEdit, Ui};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{MolType, small::MoleculeSmall};

use crate::{
    chemistry::{
        self, Report, Request, Tool,
        bridge::{Graph, Source},
        reaction::RULES,
        similarity::METHODS,
    },
    selection::Selection,
    state::{OperatingMode, State},
    util::RedrawFlags,
};

mod diagram;
mod results;

enum Job<T> {
    Running(Receiver<Result<T, String>>),
    Complete(Result<T, String>),
}

impl<T: Send + 'static> Job<T> {
    fn start(ctx: &Context, task: impl FnOnce() -> Result<T, String> + Send + 'static) -> Self {
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        let worker = thread::Builder::new()
            .name("Molecule analysis".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task))
                    .unwrap_or_else(|_| {
                        Err(
                            "Unable to analyze this structure. Check the input and bond orders."
                                .into(),
                        )
                    });
                let _ = tx.send(result);
                ctx.request_repaint();
            });

        match worker {
            Ok(_) => Self::Running(rx),
            Err(e) => Self::Complete(Err(e.to_string())),
        }
    }

    fn poll(&mut self, ui: &mut Ui) -> Option<&T> {
        if let Self::Running(rx) = self {
            match rx.try_recv() {
                Ok(out) => *self = Self::Complete(out),
                Err(TryRecvError::Empty) => {
                    ui.spinner();
                    return None;
                }
                Err(TryRecvError::Disconnected) => {
                    *self = Self::Complete(Err("Analysis interrupted.".into()))
                }
            }
        }

        match self {
            Self::Complete(Ok(out)) => Some(out),
            Self::Complete(Err(e)) => {
                ui.colored_label(Color32::LIGHT_RED, e.as_str());
                None
            }
            _ => None,
        }
    }
}

#[derive(Clone, PartialEq)]
struct Ligand {
    // The editor has its own molecule, independent of the scene selection.
    slot: Option<usize>,
    ident: String,
    graph: Graph,
}

impl Ligand {
    fn snapshot(slot: Option<usize>, mol: &MoleculeSmall) -> Result<Self, String> {
        Ok(Self {
            slot,
            ident: mol.common.ident.clone(),
            graph: Graph::snapshot(mol)?,
        })
    }

    fn current(state: &State) -> Result<Self, String> {
        let Some((i, mol)) = active(state) else {
            return Err(
                "Activate a small molecule in the sidebar or draw one in the editor.".into(),
            );
        };
        let editor = state.volatile.operating_mode == OperatingMode::MolEditor;
        if editor && mol.common.atoms.is_empty() {
            return Err("Draw a molecule in the editor to begin.".into());
        }

        Self::snapshot((!editor).then_some(i), mol)
    }
}

#[derive(Clone)]
enum Partner {
    Loaded(Ligand),
    Result { name: String, smiles: String },
}

impl Partner {
    fn available(&self, state: &State) -> bool {
        let Self::Loaded(ligand) = self else {
            return true;
        };

        ligand
            .slot
            .and_then(|i| state.ligands.get(i))
            .is_some_and(|m| {
                m.common.ident == ligand.ident && Graph::snapshot(m).as_ref() == Ok(&ligand.graph)
            })
    }
}

type Analysis = (Source, Report);

struct Previous {
    request: Request,
    partners: Vec<Partner>,
    mapped: Option<String>,
}

#[derive(Default)]
pub struct Workspace {
    pub request: Request,
    target: Option<Ligand>,
    partners: Vec<Partner>,
    mapped: Option<String>,
    previous: Option<Previous>,
    properties: Option<Job<Analysis>>,
    output: Option<Job<Analysis>>,
    selected: Option<(usize, Vec<usize>)>,
    selected_bit: Option<usize>,
    numbers: bool,
    error: Option<String>,
    auto_run: bool,
}

fn active(state: &State) -> Option<(usize, &MoleculeSmall)> {
    if state.volatile.operating_mode == OperatingMode::MolEditor {
        return Some((0, &state.mol_editor.mol));
    }

    let (MolType::Ligand, i) = state.volatile.active_mol? else {
        return None;
    };

    Some((i, state.ligands.get(i)?))
}

fn select(state: &mut State, redraw: &mut RedrawFlags, source: &Source, indices: &[usize]) -> bool {
    let Some((i, mol)) = active(state) else {
        return false;
    };
    if Graph::snapshot(mol).as_ref() != Ok(&source.graph) {
        return false;
    }

    let atoms: Vec<_> = indices
        .iter()
        .filter_map(|&j| source.indices.get(j).copied())
        .collect();
    if atoms.is_empty() {
        return false;
    }

    redraw.set_from_sel(&state.ui.selection);
    state.ui.selection = if atoms.len() == 1 {
        Selection::AtomLig((i, atoms[0]))
    } else {
        Selection::AtomsLig((i, atoms))
    };
    redraw.ligand = true;

    true
}

impl Workspace {
    fn invalidate(&mut self) {
        self.output = None;
        self.selected = None;
        self.selected_bit = None;
        self.error = None;
        self.auto_run = false;
    }

    fn sync(&mut self, state: &State) -> Result<(), String> {
        let next = Ligand::current(state);
        if next.as_ref().ok() != self.target.as_ref() {
            self.invalidate();
            self.target = next.as_ref().ok().cloned();
            self.properties = None;
            self.partners.clear();
            self.mapped = None;
            self.previous = None;
            self.auto_run = matches!(
                self.request.tool,
                Tool::Inspect | Tool::Reagent | Tool::Standardize | Tool::Fragments
            );
        }
        next?;

        let count = self.partners.len();
        self.partners.retain(|p| p.available(state));
        if self.partners.len() != count {
            self.invalidate();
            self.mapped = None;
            self.error = Some(
                "A selected molecule changed or was removed. Review the remaining molecules."
                    .into(),
            );
        }

        Ok(())
    }

    fn switch(&mut self, tool: Tool) {
        use Tool::*;

        let previous = self.request.tool;
        if !matches!(
            (previous, tool),
            (Apply | Predict, Apply | Predict) | (Similarity | Fragments, Similarity | Fragments)
        ) {
            self.partners.clear();
        }

        self.invalidate();
        self.mapped = None;
        self.previous = None;
        self.request.tool = tool;
        self.auto_run = matches!(tool, Inspect | Reagent | Standardize | Fragments);
    }

    fn follow_result(&mut self, tool: Tool) {
        let previous = Previous {
            request: self.request.clone(),
            partners: mem::take(&mut self.partners),
            mapped: self.mapped.take(),
        };
        self.switch(tool);
        self.previous = Some(previous);
    }

    fn back(&mut self, state: &State) {
        let Some(previous) = self.previous.take() else {
            return;
        };

        self.invalidate();
        self.request = previous.request;
        self.partners = previous.partners;
        self.mapped = previous.mapped;
        self.auto_run = true;
        if let Err(e) = self.sync(state) {
            self.error = Some(e);
        }
    }

    fn ensure_properties(&mut self, ctx: &Context) {
        if self.properties.is_some() {
            return;
        }

        let Some(target) = &self.target else { return };
        let graph = target.graph.clone();

        self.properties = Some(Job::start(ctx, move || {
            let source = graph.source()?;
            let req = Request {
                tool: Tool::Inspect,
                ..Default::default()
            };
            let report = chemistry::run(&req, std::slice::from_ref(&source.smiles))?;

            Ok((source, report))
        }));
    }

    fn analyze(&mut self, ctx: &Context) {
        self.invalidate();

        let Some(target) = &self.target else { return };
        let graph = target.graph.clone();
        let request = self.request.clone();
        let partners = self.partners.clone();
        let mapped = self.mapped.clone();

        self.output = Some(Job::start(ctx, move || {
            let source = graph.source()?;
            let report = if let Some(mapped) = mapped {
                chemistry::reaction::query(&mapped, request.transform.trim())?
            } else {
                let mut inputs = vec![source.smiles.clone()];
                for partner in partners {
                    inputs.push(match partner {
                        Partner::Loaded(m) => m.graph.source()?.smiles,
                        Partner::Result { smiles, .. } => smiles,
                    });
                }

                chemistry::run(&request, &inputs)?
            };

            Ok((source, report))
        }));
    }
}

pub fn open(state: &mut State) {
    let w = &mut state.ui.reactions.chemistry;
    w.switch(Tool::Inspect);
    w.request.query.clear();
    state.ui.popup.reactions = true;
}

pub fn sidebar(state: &mut State, redraw: &mut RedrawFlags, ui: &mut Ui) {
    if active(state).is_none() {
        return;
    }

    ui.horizontal_wrapped(|ui| {
        if ui
            .button("Full properties")
            .on_hover_text("Open Reactions and molecular analysis to explore the structure and inspect individual atoms.")
            .clicked()
        {
            open(state);
        }
        if ui.button("Reactive sites").clicked() {
            state.ui.reactions.chemistry.switch(Tool::Reagent);
            state.ui.popup.reactions = true;
        }
    });

    let mut w = mem::take(&mut state.ui.reactions.chemistry);
    if w.sync(state).is_ok() {
        w.ensure_properties(ui.ctx());
        if let Some((source, report)) = w.properties.as_mut().and_then(|job| job.poll(ui)) {
            for line in &report.summary {
                ui.label(line).on_hover_text(
                    "Chematic calculates these values from the structure. Crippen logP uses a different method from the quantum chemistry calculation.",
                );
            }
            ui.collapsing("Select chemical sites", |ui| {
                ui.horizontal_wrapped(|ui| {
                    for mark in &report.structures[0].marks {
                        if ui.small_button(&mark.label).clicked() {
                            select(state, redraw, source, &mark.atoms);
                        }
                    }
                });
            });
        }
    }
    state.ui.reactions.chemistry = w;
}

const TABS: [(Tool, &str, &str); 9] = [
    (
        Tool::Rhea,
        "Rhea",
        "Look up recorded enzyme reactions involving the active molecule or protein. Select a reaction to see its participants and any known catalytic sites.",
    ),
    (
        Tool::Inspect,
        "Properties",
        "Explore the active molecule’s composition, rings and chemical groups. Click a group or atom to locate it in the structure, or search for a pattern using SMARTS.",
    ),
    (
        Tool::Standardize,
        "Standardize",
        "Preview how removing salts, adjusting charges and moving hydrogens changes the active molecule. The original stays intact.",
    ),
    (
        Tool::Reagent,
        "Reagent",
        "Find likely reaction sites and atoms that can gain or lose a proton. Adjust the pH to estimate how often each site carries a proton.",
    ),
    (
        Tool::Fragments,
        "Fragments",
        "See the active molecule’s central framework and the pieces formed by cutting selected bonds. Add related molecules to compare the groups attached to a shared core.",
    ),
    (
        Tool::Similarity,
        "Similarity",
        "Compare the active molecule with another structure by the chemical features they share. Add more molecules to rank them and group similar ones.",
    ),
    (
        Tool::Apply,
        "Apply transform",
        "Choose a rule for changing bonds in the active molecule. If the rule needs more reactants, add them in the order shown in the pattern.",
    ),
    (
        Tool::Predict,
        "Predict products",
        "Try common reaction rules on the active molecule, alone or with each added reactant. The results show possible products. Actual outcomes depend on the reaction conditions.",
    ),
    (
        Tool::Route,
        "Find a route",
        "Choose starting materials and work backward from the active molecule to look for a sequence of reactions that could make it. Each proposed step is checked in the forward direction.",
    ),
];

fn settings(ui: &mut Ui, req: &mut Request) {
    ui.horizontal_wrapped(|ui| match req.tool {
        Tool::Inspect => {
            ui.label("SMARTS");
            ui.add(
                TextEdit::singleline(&mut req.query)
                    .hint_text("Optional substructure")
                    .desired_width(260.),
            );
            for (name, q) in [
                ("Carbonyl", "C=O"),
                ("Aromatic", "a"),
                ("Amine", "[N;H1,H2;!$(N-C=O)]"),
                ("Clear", ""),
            ] {
                if ui.small_button(name).clicked() {
                    req.query = q.into();
                }
            }
        }
        Tool::Reagent => {
            ui.add(
                egui::Slider::new(&mut req.ph, 0.0..=14.)
                    .text("pH")
                    .fixed_decimals(1),
            );
        }
        Tool::Fragments => {
            ui.label("Shared core SMARTS");
            ui.add(
                TextEdit::singleline(&mut req.core)
                    .desired_width(360.)
                    .hint_text("Default is the active scaffold"),
            );
        }
        Tool::Similarity => {
            egui::ComboBox::from_label("Library fingerprint")
                .selected_text(METHODS[req.fingerprint].0)
                .show_ui(ui, |ui| {
                    for (i, (name, _)) in METHODS.iter().enumerate() {
                        ui.selectable_value(&mut req.fingerprint, i, *name);
                    }
                });
            ui.add(egui::Slider::new(&mut req.threshold, 0.0..=1.).text("Hit / cluster cutoff"));
            ui.add(egui::Slider::new(&mut req.picks, 1..=20).text("Diverse picks"));
        }
        Tool::Apply => {
            ui.menu_button("Presets", |ui| {
                for rule in RULES {
                    if ui
                        .button(rule.name)
                        .on_hover_text(rule.assumption)
                        .clicked()
                    {
                        req.transform = rule.forward.into();
                        ui.close();
                    }
                }
            });
            ui.label("Reaction SMARTS");
            ui.add(
                TextEdit::singleline(&mut req.transform)
                    .desired_width(565.)
                    .font(egui::TextStyle::Monospace),
            );
        }
        Tool::Predict => {
            use chemistry::reaction::Family::*;
            ui.label("Reaction family");
            ui.selectable_value(&mut req.family, None, "All");
            for family in [Coupling, Substitution, Hydrolysis, Oxidation, Reduction] {
                ui.selectable_value(&mut req.family, Some(family), format!("{family:?}"));
            }
        }
        Tool::Route => {
            ui.add(egui::Slider::new(&mut req.steps, 1..=6).text("Maximum steps"));
        }
        _ => (),
    });
}

fn partners(ui: &mut Ui, w: &mut Workspace, state: &State) {
    let tool = w.request.tool;
    let (add, required) = match tool {
        Tool::Similarity => ("Add comparison", true),
        Tool::Fragments => ("Add analogue", false),
        Tool::Apply | Tool::Predict => ("Add reactant", false),
        Tool::Route => ("Add starting material", true),
        _ => return,
    };
    let Some(target) = &w.target else { return };
    let available = |i| {
        target.slot != Some(i)
            && !w
                .partners
                .iter()
                .any(|p| matches!(p, Partner::Loaded(m) if m.slot == Some(i)))
    };
    let remaining = tool.input_limit() - 1 - w.partners.len();
    let mut add_indices = Vec::new();
    let mut remove = None;
    let mut clear = false;

    ui.horizontal_wrapped(|ui| {
        let count = (0..state.ligands.len()).filter(|&i| available(i)).count();
        if count > 0 && remaining > 0 {
            ui.menu_button(add, |ui| {
                ScrollArea::vertical().max_height(255.).show(ui, |ui| {
                    for (i, mol) in state
                        .ligands
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| available(*i))
                    {
                        if ui
                            .button(format!(
                                "{} · {}",
                                i + 1,
                                mol.common.name(Some(&mol.idents))
                            ))
                            .clicked()
                        {
                            add_indices.push(i);
                            ui.close();
                        }
                    }
                });
            });
            if count > 1
                && count <= remaining
                && matches!(tool, Tool::Similarity | Tool::Fragments | Tool::Route)
                && ui.small_button("Add all others").clicked()
            {
                add_indices.extend((0..state.ligands.len()).filter(|&i| available(i)));
            }
        } else if w.partners.is_empty() {
            ui.weak(if required {
                "Load another small molecule to continue."
            } else {
                "Load another small molecule to include it here."
            });
        }

        if !w.partners.is_empty() {
            if w.partners.len() > 1 {
                clear = ui.small_button("Remove all").clicked();
            }
            ui.weak("Click a molecule to remove it.");
        }
    });

    if !w.partners.is_empty() {
        ScrollArea::vertical()
            .id_salt("partners")
            .max_height(92.)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for (i, partner) in w.partners.iter().enumerate() {
                        let name = match partner {
                            Partner::Loaded(m) => m.ident.as_str(),
                            Partner::Result { name, .. } => name,
                        };
                        if ui
                            .small_button(format!("{} · {}  ×", i + 2, name))
                            .clicked()
                        {
                            remove = Some(i);
                        }
                    }
                });
            });
    }

    if clear || remove.is_some() || !add_indices.is_empty() {
        w.invalidate();
        if clear {
            w.partners.clear();
        } else if let Some(i) = remove {
            w.partners.remove(i);
        }
        for i in add_indices {
            let mol = &state.ligands[i];
            match Ligand::snapshot(Some(i), mol) {
                Ok(ligand) => w.partners.push(Partner::Loaded(ligand)),
                Err(e) => w.error = Some(format!("{} — {e}", mol.common.ident)),
            }
        }
    }
}

fn inputs(ui: &mut Ui, w: &mut Workspace, state: &State) {
    let Some((_, mol)) = active(state) else {
        return;
    };

    let role = match w.request.tool {
        Tool::Similarity => "Reference A",
        Tool::Apply | Tool::Predict => "Reactant 1",
        Tool::Route => "Target",
        _ => "Active molecule",
    };
    ui.horizontal_wrapped(|ui| {
        if w.previous.is_some() && ui.button("← Back").clicked() {
            w.back(state);
            ui.ctx().request_repaint();
        }
        ui.weak(role);
        ui.strong(mol.common.name(Some(&mol.idents)).as_ref());
        if state.volatile.operating_mode == OperatingMode::MolEditor {
            ui.weak("in editor");
        }
        ui.checkbox(&mut w.numbers, "Atom numbers");
    });

    if w.mapped.is_some() {
        ui.horizontal_wrapped(|ui| {
            ui.label("Checking a reaction generated for this molecule against the pattern below.");
            if ui.button("Return to transform").clicked() {
                w.mapped = None;
                w.invalidate();
            }
        });
    } else {
        partners(ui, w, state);
    }

    let prev = w.request.clone();
    settings(ui, &mut w.request);
    if w.request != prev {
        w.invalidate();
    }

    if w.request.tool == Tool::Inspect && w.request.query.trim().is_empty() {
        w.ensure_properties(ui.ctx());
        return;
    }

    let action = match w.request.tool {
        Tool::Inspect => "Find sites",
        Tool::Reagent => "Identify sites",
        Tool::Similarity => "Compare",
        Tool::Fragments => "Fragment",
        Tool::Apply if w.mapped.is_some() => "Check reaction",
        Tool::Apply => "Apply transform",
        Tool::Predict => "Predict products",
        Tool::Standardize => "Standardize",
        Tool::Route => "Find a route",
        Tool::Rhea => return,
    };
    let ready = !matches!(w.request.tool, Tool::Similarity | Tool::Route) || !w.partners.is_empty();
    if ui
        .add_enabled(
            ready,
            egui::Button::new(egui::RichText::new(action).color(super::COLOR_HIGHLIGHT)),
        )
        .clicked()
        || (ready && w.auto_run)
    {
        w.analyze(ui.ctx());
    }
}

pub fn window(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    ui: &mut Ui,
) -> bool {
    let mut w = mem::take(&mut state.ui.reactions.chemistry);
    let previous = w.request.tool;
    ui.horizontal_wrapped(|ui| {
        for (tool, name, _) in TABS {
            if ui.selectable_label(w.request.tool == tool, name).clicked() && tool != w.request.tool
            {
                w.switch(tool);
            }
        }
    });
    if let Some((_, _, summary)) = TABS.iter().find(|(tool, _, _)| *tool == w.request.tool) {
        ui.label(*summary);
    }
    ui.separator();

    if w.request.tool == Tool::Rhea {
        state.ui.reactions.chemistry = w;
        if state.volatile.operating_mode == OperatingMode::MolEditor
            || !matches!(
                state.volatile.active_mol,
                Some((MolType::Peptide | MolType::Ligand, _))
            )
            || state.active_mol().is_none()
        {
            ui.label("Select a ligand or protein in the main scene to query Rhea.");
            return true;
        }

        if previous != Tool::Rhea || !crate::reactions::showing_active(state) {
            crate::reactions::open_for_active(state);
        }

        return false;
    }

    if let Err(e) = w.sync(state) {
        ui.label(e);
        state.ui.reactions.chemistry = w;
        return true;
    }

    inputs(ui, &mut w, state);
    if let Some(e) = &w.error {
        ui.colored_label(Color32::LIGHT_RED, e);
    }
    ui.separator();

    let properties = w.request.tool == Tool::Inspect && w.request.query.trim().is_empty();
    let slot = if properties {
        &mut w.properties
    } else {
        &mut w.output
    };
    if let Some(mut job) = slot.take() {
        if let Some((source, report)) = job.poll(ui) {
            let editing = state.volatile.operating_mode != OperatingMode::Primary;
            if let Some(action) = results::show(ui, &mut w, report, editing) {
                if let results::Action::Select(i, atoms, _) = &action
                    && report.structures[*i].input == Some(0)
                {
                    select(state, redraw, source, atoms);
                }
                let keep = matches!(action, results::Action::Select(..));
                results::apply(action, &mut w, report, state, scene, redraw, updates);
                if !keep && !properties && w.error.is_none() {
                    state.ui.reactions.chemistry = w;
                    return true;
                }
            }
        }
        if properties {
            w.properties = Some(job);
        } else {
            w.output = Some(job);
        }
    }
    state.ui.reactions.chemistry = w;

    true
}
