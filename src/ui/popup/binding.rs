//! Practical binding workflows over loaded structures, with a prepared Boltz-2 runner.

use std::{
    collections::{BTreeSet, HashMap},
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
    time::Duration,
};

use egui::{Color32, ComboBox, DragValue, TextEdit, Ui};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{MolGenericRef, MolType};

use super::{
    flex_lists::PageLists,
    protein_res_management::{ChainAction, chain_buttons},
    tool_runner::{Compute, ToolWindow},
};
use crate::{
    drug_design::binding::{self, PoseReport, PredictionOptions, PredictionRequest},
    external_tools::remote::ComputeTarget,
    selection::{MoleculeAtoms, Selection},
    state::State,
    superposition,
    util::{RedrawFlags, handle_err},
};

// Only a new picker may default to the first object.
#[derive(Clone, Copy, Default, PartialEq)]
enum Choice {
    #[default]
    Initial,
    Selected(usize),
    Closed,
}

impl Choice {
    fn index(self, count: usize) -> Option<usize> {
        match self {
            Self::Initial if count > 0 => Some(0),
            Self::Selected(i) if i < count => Some(i),
            _ => None,
        }
    }
}

pub struct BindingUi {
    protein: Choice,
    ligand: Choice,
    chains: BTreeSet<Option<usize>>,
    ligand_input: String,
    residue_filter: String,
    pocket: Vec<usize>,
    pocket_source: Option<u64>,
    options: PredictionOptions,
    pending: Option<Receiver<Result<PoseReport, String>>>,
    report: Option<PoseReport>,
    message: String,
    runner: ToolWindow,
}

impl Default for BindingUi {
    fn default() -> Self {
        Self {
            protein: Choice::Initial,
            ligand: Choice::Initial,
            chains: BTreeSet::new(),
            ligand_input: String::new(),
            residue_filter: String::new(),
            pocket: Vec::new(),
            pocket_source: None,
            options: PredictionOptions::default(),
            pending: None,
            report: None,
            message: String::new(),
            runner: ToolWindow::for_binding(),
        }
    }
}

impl BindingUi {
    pub(super) fn pair(&self, state: &State) -> Option<(usize, usize)> {
        Some((
            self.protein.index(state.peptides.len())?,
            self.ligand.index(state.ligands.len())?,
        ))
    }

    fn clear_site(&mut self) {
        self.pocket.clear();
        self.pocket_source = None;
        self.message.clear();
        self.pending = None;
        self.report = None;
    }

    pub(crate) fn on_close(&mut self, kind: MolType, i: usize) {
        let choice = match kind {
            MolType::Peptide => &mut self.protein,
            MolType::Ligand => &mut self.ligand,
            _ => return,
        };

        if let Choice::Selected(selected) = choice {
            if *selected == i {
                *choice = Choice::Closed;
                self.clear_site();
            } else if *selected > i {
                *selected -= 1;
            }
        }
    }

    pub(crate) fn reset_inputs(&mut self) {
        self.runner.clear_project_runs();
        self.protein = Choice::Initial;
        self.ligand = Choice::Initial;
        self.chains.clear();
        self.ligand_input.clear();
        self.clear_site();
    }
}

/// Poll while closed too, so completed jobs release their receiver and retain their results.
pub fn poll(state: &mut State, ui: &Ui) {
    let editor = &mut state.ui.binding;
    editor.runner.poll();
    editor.runner.collect_runs(&mut state.experiment);
    if let Some(receiver) = &editor.pending {
        match receiver.try_recv() {
            Ok(result) => {
                editor.pending = None;
                match result {
                    Ok(report) => {
                        editor.report = Some(report);
                        editor.message.clear();
                    }
                    Err(error) => editor.message = error,
                }
            }
            Err(TryRecvError::Empty) => ui.ctx().request_repaint_after(Duration::from_millis(100)),
            Err(TryRecvError::Disconnected) => {
                editor.pending = None;
                editor.message = "Pose assessment worker stopped without a result.".into();
            }
        }
    }
}

pub(super) fn open_for_complex(
    state: &mut State,
    protein: usize,
    ligand: usize,
) -> Result<(), String> {
    let p = state.peptides.get(protein).ok_or("Choose a protein.")?;
    let l = state.ligands.get(ligand).ok_or("Choose a ligand.")?;
    let editor = &mut state.ui.binding;
    if editor.runner.busy() {
        return Err("Wait for the current Binding job to finish.".into());
    }

    let visible: BTreeSet<_> = superposition::protein::chains(p)
        .into_iter()
        .map(|(i, _)| i)
        .filter(|i| i.is_none_or(|i| p.chains.get(i).is_some_and(|c| c.visible)))
        .collect();
    if visible.is_empty() {
        return Err("Show a protein chain with Cα atoms before opening Binding.".into());
    }

    if editor.protein != Choice::Selected(protein)
        || editor.chains != visible
        || editor.ligand != Choice::Selected(ligand)
    {
        editor.clear_site();
    }

    if editor.ligand != Choice::Selected(ligand) {
        editor.ligand_input = l.get_smiles().unwrap_or("").into();
    }

    editor.protein = Choice::Selected(protein);
    editor.ligand = Choice::Selected(ligand);
    editor.chains = visible;
    state.ui.popup.protein_tools_tab = super::ProteinToolsTab::Binding;
    state.ui.popup.protein_tools = true;
    state.ui.popup.focus_window = Some(egui::Id::unique("protein_tools"));

    Ok(())
}

fn object_picker<'a>(
    ui: &mut Ui,
    label: &str,
    choice: &mut Choice,
    objects: impl Iterator<Item = MolGenericRef<'a>>,
) -> Option<usize> {
    let names: Vec<_> = objects.map(|mol| mol.name().into_owned()).collect();
    let mut counts = HashMap::new();
    for name in &names {
        *counts.entry(name).or_insert(0) += 1;
    }

    let name = |i: usize| {
        if counts[&names[i]] > 1 || names[i].is_empty() {
            format!("{} (#{})", names[i], i + 1)
        } else {
            names[i].clone()
        }
    };

    let mut current = choice.index(names.len());
    let selected = current
        .map(name)
        .unwrap_or_else(|| format!("Choose {label}…"));

    ui.horizontal(|ui| {
        ui.label(label);
        ComboBox::from_id_salt(label)
            .selected_text(selected)
            .show_ui(ui, |ui| {
                for i in 0..names.len() {
                    ui.selectable_value(&mut current, Some(i), name(i));
                }
            });
    });

    if let Some(i) = current {
        *choice = Choice::Selected(i);
    }

    current
}

fn inputs(editor: &mut BindingUi, state: &State, ui: &mut Ui) -> Option<(usize, usize)> {
    let old_protein = editor.protein;
    let old_ligand = editor.ligand;
    let old_chains = editor.chains.clone();

    let protein = object_picker(
        ui,
        "Protein",
        &mut editor.protein,
        state.peptides.iter().map(MolGenericRef::Peptide),
    );
    let ligand = object_picker(
        ui,
        "Ligand",
        &mut editor.ligand,
        state.ligands.iter().map(MolGenericRef::Small),
    );

    if old_ligand != editor.ligand {
        editor.ligand_input = ligand
            .and_then(|i| state.ligands[i].get_smiles())
            .unwrap_or("")
            .into();
    }

    if let Some(i) = protein {
        let p = &state.peptides[i];
        let chains = superposition::protein::chains(p);
        let selected = &mut editor.chains;
        if old_protein != editor.protein {
            selected.clear();
            if let Some((chain, _)) = chains
                .iter()
                .find(|(i, _)| i.is_none_or(|i| p.chains.get(i).is_some_and(|c| c.visible)))
                .or_else(|| chains.first())
            {
                selected.insert(*chain);
            }
        }

        selected.retain(|i| chains.iter().any(|(id, _)| id == i));
        let buttons = chains
            .iter()
            .map(|(id, name)| (name.as_str(), selected.contains(id)));
        match chain_buttons(ui, "Protein chains", buttons) {
            Some(ChainAction::SetAll(true)) => selected.extend(chains.iter().map(|c| c.0)),
            Some(ChainAction::SetAll(false)) => selected.clear(),
            Some(ChainAction::Toggle(i)) => {
                let id = chains[i].0;
                if !selected.remove(&id) {
                    selected.insert(id);
                }
            }
            None => (),
        }
    }

    if old_protein != editor.protein || old_ligand != editor.ligand || old_chains != editor.chains {
        editor.clear_site();
    }

    protein.zip(ligand)
}

fn select_atoms(
    state: &mut State,
    protein: usize,
    ligand: usize,
    residues: &[usize],
    clashes: bool,
    report: &PoseReport,
) {
    let receptor = &state.peptides[protein];
    let mut protein_atoms = Vec::new();
    let mut ligand_atoms = Vec::new();
    if clashes {
        for pair in &report.clashes {
            protein_atoms.extend(
                receptor
                    .common
                    .atoms
                    .iter()
                    .enumerate()
                    .filter_map(|(i, a)| (a.serial_number == pair.protein_atom_sn).then_some(i)),
            );
            ligand_atoms.extend(
                state.ligands[ligand]
                    .common
                    .atoms
                    .iter()
                    .enumerate()
                    .filter_map(|(i, a)| (a.serial_number == pair.ligand_atom_sn).then_some(i)),
            );
        }
    } else {
        for &r in residues {
            if let Some(residue) = receptor.residues.get(r) {
                protein_atoms.extend_from_slice(&residue.atoms);
            }
        }
    }

    protein_atoms.sort_unstable();
    protein_atoms.dedup();
    ligand_atoms.sort_unstable();
    ligand_atoms.dedup();
    let mut selected = vec![MoleculeAtoms {
        mol_type: MolType::Peptide,
        mol_i: protein,
        atoms: protein_atoms,
    }];
    if !ligand_atoms.is_empty() {
        selected.push(MoleculeAtoms {
            mol_type: MolType::Ligand,
            mol_i: ligand,
            atoms: ligand_atoms,
        });
    }
    state.ui.selection = Selection::Atoms(selected);
}

pub(super) fn editor(
    state: &mut State,
    scene: &mut Scene,
    lists: &mut PageLists,
    ui: &mut Ui,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
) {
    let mut editor = std::mem::take(&mut state.ui.binding);

    ui.heading("Protein–ligand binding");
    ui.label("Assess a displayed pose, or predict a new complex and its affinity.");
    let pair = ui
        .add_enabled_ui(!editor.runner.busy(), |ui| inputs(&mut editor, state, ui))
        .inner;

    let selected = pair.filter(|_| !editor.chains.is_empty());
    let mut report_current = false;
    let mut ready = false;
    if let Some((protein_i, ligand_i)) = selected {
        let protein = &state.peptides[protein_i];
        let ligand = &state.ligands[ligand_i];
        let current = binding::fingerprint(protein, &ligand.common, &editor.chains);
        report_current = editor
            .report
            .as_ref()
            .is_some_and(|r| r.fingerprint == current);

        ui.separator();
        ui.strong("1. Is the displayed pose geometrically plausible?");
        ui.small("Selected chains only. Heavy-atom contacts ≤4 Å. Clashes have >0.8 Å van der Waals overlap. Waters and cofactors are excluded.");
        if ui
            .add_enabled(
                editor.pending.is_none(),
                egui::Button::new("Assess current pose"),
            )
            .clicked()
        {
            let protein = protein.clone();
            let ligand = ligand.common.clone();
            let chains = editor.chains.clone();
            let context = ui.ctx().clone();
            let (tx, rx) = mpsc::channel();
            editor.pending = Some(rx);
            editor.report = None;
            editor.message.clear();
            thread::spawn(move || {
                let _ = tx.send(binding::assess_pose(&protein, &ligand, &chains));
                context.request_repaint();
            });
        }
        if editor.pending.is_some() {
            ui.spinner();
        }
        let mut select_residues = None;
        let mut select_clashes = false;
        if let Some(report) = &editor.report {
            if !report_current {
                ui.colored_label(Color32::ORANGE, "Stale pose report: the selected structure or coordinates changed. Assess again.");
            }
            ui.label(format!(
                "{} / {} ligand heavy atoms contact {} residues; {} clashing atom pairs.",
                report.contacting_ligand_atoms,
                report.ligand_heavy_atoms,
                report.contacts.len(),
                report.clash_count
            ));
            if !report.bond_length_outliers.is_empty() {
                ui.colored_label(
                    Color32::ORANGE,
                    format!(
                        "{} gross ligand bond-length outliers.",
                        report.bond_length_outliers.len()
                    ),
                );
            }
            if report.contacts.is_empty() {
                ui.colored_label(Color32::ORANGE, "No protein contacts in this pose. Predict a complex to explore a binding site.");
            }
            if report.clash_count > 0 {
                ui.colored_label(Color32::ORANGE, "Steric overlaps need inspection. Covalent attachments can also create overlaps in this noncovalent screen.");
            }
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        report_current,
                        egui::Button::new("Select contacting residues"),
                    )
                    .clicked()
                {
                    select_residues = Some(
                        report
                            .contacts
                            .iter()
                            .map(|c| c.residue)
                            .collect::<Vec<_>>(),
                    );
                }
                select_clashes = ui
                    .add_enabled(
                        report_current && report.clash_count > 0,
                        egui::Button::new("Select clash atoms"),
                    )
                    .clicked();
                if ui.button("Copy pose report (JSON)").clicked() {
                    ui.ctx()
                        .copy_text(serde_json::to_string_pretty(report).unwrap_or_default());
                }
            });
            egui::CollapsingHeader::new("Contact and clash details").show(ui, |ui| {
                lists.show(ui, "binding_pose_details", 180., |ui| {
                    for contact in &report.contacts {
                        ui.label(format!(
                            "{}: {:.2} Å closest, {} atom pairs",
                            contact.label, contact.closest_distance_a, contact.atom_pairs
                        ));
                    }
                    for clash in &report.clashes {
                        ui.label(format!(
                            "Protein atom {} / ligand atom {}: {:.2} Å, overlap {:.2} Å",
                            clash.protein_atom_sn,
                            clash.ligand_atom_sn,
                            clash.distance_a,
                            clash.overlap_a
                        ));
                    }
                    for outlier in &report.bond_length_outliers {
                        ui.colored_label(Color32::ORANGE, outlier);
                    }
                });
            });
            ui.small("A geometric screen only: heavy-atom bond lengths outside 0.7–2.5 Å are flagged. Protonation, stereochemistry, intraligand strain, and directional interactions are not validated. Passing does not establish binding.");
        }

        ui.separator();
        ui.strong("2. Where could it bind, and how strongly?");
        ui.label("Boltz-2 predicts a new complex and estimates affinity for its highest-ranked structure.");
        ui.add_enabled_ui(!editor.runner.busy(), |ui| {
            ui.label("Ligand SMILES or CCD code");
            ui.add(TextEdit::singleline(&mut editor.ligand_input).desired_width(f32::INFINITY)
                .hint_text("Enter SMILES or a code such as CCD_ATP"));
            ui.small("Check stereochemistry and protonation. Only the pose check uses the displayed ligand coordinates.");
            ui.small("Boltz allows up to 128 atoms after RDKit RemoveHs. Ligands over 56 atoms exceed its training range.");
            ui.horizontal_wrapped(|ui| {
                if ui.add_enabled(ligand.get_smiles().is_some(), egui::Button::new("Use ligand's stored SMILES"))
                    .on_disabled_hover_text("This ligand has no stored SMILES.").clicked() {
                    editor.ligand_input = ligand.get_smiles().unwrap_or("").into();
                }

                ui.label("Job name");
                ui.text_edit_singleline(&mut editor.options.job_name);
            });

            let remote = state.to_save.compute_target == ComputeTarget::Remote;
            if remote {
                ui.small("Remote runs use sequences only. The displayed protein coordinates stay local.");
            } else {
                ui.checkbox(&mut editor.options.use_template, "Use displayed protein coordinates as a template");
            }
            ui.small("Only observed amino acids in the selected chains are included. Missing residues and cofactors are omitted.");

            egui::CollapsingHeader::new("Review protein sequences and residue mapping").show(ui, |ui| {
                let chains = binding::receptor_chains(protein, &editor.chains);
                ui.label(format!("Ligand → Boltz chain {}", binding::chain_id(chains.len())));
                for chain in &chains {
                    ui.label(format!("{} → Boltz chain {} · {} residues",
                        binding::chain_label(protein, chain.source), chain.id, chain.residues.len()));
                    ui.add(TextEdit::multiline(&mut chain.sequence.as_str()).desired_rows(3).desired_width(f32::INFINITY));
                }

                lists.show(ui, "binding_residue_mapping", 120., |ui| {
                    for chain in &chains {
                        for (position, &r) in chain.residues.iter().enumerate() {
                            ui.label(format!("{} → {}:{}", binding::residue_label(protein, r), chain.id, position + 1));
                        }
                    }
                });
            });

            ui.checkbox(&mut editor.options.use_msa_server, "Generate an MSA using the public ColabFold server (sends protein sequences)");
            if !editor.options.use_msa_server {
                ui.small("Single-sequence mode: no sequence is sent to an MSA server; prediction accuracy may be lower.");
            }
            ui.checkbox(&mut editor.options.use_potentials, "Use Boltz inference-time potentials");
            ui.horizontal_wrapped(|ui| {
                ui.label("Structure samples");
                ui.add(DragValue::new(&mut editor.options.structure_samples).range(1..=50));
                ui.label("Affinity samples");
                ui.add(DragValue::new(&mut editor.options.affinity_samples).range(1..=50));
                ui.label("Seed");
                ui.add(DragValue::new(&mut editor.options.seed));
            });

            egui::CollapsingHeader::new("Affinity options").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Sampling steps");
                    ui.add(DragValue::new(&mut editor.options.affinity_steps).range(1..=1000));
                });
                ui.checkbox(&mut editor.options.affinity_mw_correction, "Apply molecular-weight correction to affinity");
            });

            egui::CollapsingHeader::new(format!("Optional binding-site guidance · {} residues", editor.pocket.len())).id_salt("binding_site").show(ui, |ui| {
                ui.label("Leave empty to predict without a specified site, or choose residues to guide the ligand toward a site.");
                ui.horizontal_wrapped(|ui| {
                    if ui.add_enabled(report_current, egui::Button::new("Use current-pose contacts")).clicked() {
                        editor.pocket = editor.report.as_ref().unwrap().contacts.iter().map(|c| c.residue).collect();
                        editor.pocket_source = Some(current);
                    }
                    if ui.button("Clear site").clicked() {
                        editor.pocket.clear();
                        editor.pocket_source = None;
                    }
                    ui.label("Pocket distance (Å)");
                    ui.add(DragValue::new(&mut editor.options.pocket_distance).range(4.0..=20.0));
                });

                ui.checkbox(&mut editor.options.force_pocket, "Enforce pocket distances with a potential");
                ui.add(TextEdit::singleline(&mut editor.residue_filter).hint_text("Filter chain, residue name or number"));
                let filter = editor.residue_filter.to_ascii_lowercase();
                lists.show(ui, "binding_residues", 150., |ui| {
                    let chains = binding::receptor_chains(protein, &editor.chains);
                    for r in chains.into_iter().flat_map(|chain| chain.residues) {
                        let label = binding::residue_label(protein, r);
                        if !label.to_ascii_lowercase().contains(&filter) {
                            continue;
                        }

                        let mut selected = editor.pocket.contains(&r);
                        if ui.checkbox(&mut selected, label).changed() {
                            if selected { editor.pocket.push(r); } else { editor.pocket.retain(|&i| i != r); }
                            editor.pocket_source = Some(current);
                        }
                    }
                });
            });
        });

        let stale_site = !editor.pocket.is_empty() && editor.pocket_source != Some(current);
        if stale_site {
            ui.colored_label(Color32::ORANGE, "Site guidance is stale. Clear it or choose residues again after changing the inputs.");
        }

        ui.hyperlink_to(
            "Boltz-2 input and output definitions",
            "https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md",
        );

        if editor.ligand_input.trim().is_empty() {
            ui.label("Enter ligand SMILES or a CCD code to enable prediction.");
        }

        ready = !editor.ligand_input.trim().is_empty() && !stale_site;

        if let Some(report) = &editor.report {
            if let Some(residues) = select_residues {
                let previous_selection = state.ui.selection.clone();
                select_atoms(state, protein_i, ligand_i, &residues, false, report);
                redraw.set_from_sel(&previous_selection);
                redraw.peptide = true;
            }
            if select_clashes {
                let previous_selection = state.ui.selection.clone();
                select_atoms(state, protein_i, ligand_i, &[], true, report);
                redraw.set_from_sel(&previous_selection);
                redraw.peptide = true;
                redraw.ligand = true;
            }
        }
    } else if pair.is_some() {
        ui.label("Select at least one protein chain with Cα atoms.");
    } else if state.peptides.is_empty() || state.ligands.is_empty() {
        ui.label("Open a protein and a small molecule to start a binding workflow.");
    } else {
        ui.label("Choose a protein and a ligand.");
    }

    // Saved runs remain accessible when their inputs are closed.
    let compute = Compute {
        target: state.to_save.compute_target,
        token: &state.to_save.athanor_api_token,
        adapter: scene.adapter_info.as_ref(),
    };
    let load = editor.runner.binding_controls(
        &state.volatile.ongoing_computations,
        &compute,
        lists,
        ui,
        ready,
        || {
            let (protein, ligand) = selected.ok_or("Choose a protein, chain and ligand.")?;
            let mut request = PredictionRequest::new(
                &state.peptides[protein],
                &state.ligands[ligand].common,
                &editor.chains,
                &editor.ligand_input,
                &editor.pocket,
                &editor.options,
                compute.target,
            )?;
            if report_current {
                request.provenance["pose_report"] =
                    serde_json::to_value(&editor.report).map_err(|e| e.to_string())?;
            }

            Ok(request)
        },
    );

    if !editor.message.is_empty() {
        ui.colored_label(Color32::ORANGE, &editor.message);
    }

    state.ui.binding = editor;
    if let Some(path) = load
        && let Err(error) = state.open_file(&path, scene, updates)
    {
        handle_err(&mut state.ui, error.to_string());
    }
}
