use egui::{Button, Grid, ScrollArea, Ui};
use graphics::{EngineUpdates, Scene};

use super::{Partner, Workspace, diagram};
use crate::{
    chemistry::{Report, Structure, Tool, bridge},
    state::State,
    util::RedrawFlags,
};

pub(super) enum Action {
    Select(usize, Vec<usize>, Option<usize>),
    Compare(usize),
    Check(usize),
    Open(usize, Destination),
}

#[derive(Clone, Copy)]
pub(super) enum Destination {
    Analyze(Tool),
    Edit,
    Quantum,
}

fn table(ui: &mut Ui, rows: &[Vec<String>]) {
    if rows.is_empty() {
        return;
    }

    if ui.small_button("Copy table").clicked() {
        ui.ctx().copy_text(
            rows.iter()
                .map(|r| r.join("\t"))
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }
    ScrollArea::both()
        .id_salt("results table")
        .max_height(220.)
        .show(ui, |ui| {
            Grid::new("chemistry table").striped(true).show(ui, |ui| {
                for (i, row) in rows.iter().enumerate() {
                    for cell in row {
                        if i == 0 || row.first().is_some_and(|s| s == "Rank") {
                            ui.strong(cell);
                        } else {
                            ui.label(cell);
                        }
                    }
                    ui.end_row();
                }
            });
        });
}

fn actions(
    ui: &mut Ui,
    index: usize,
    item: &Structure,
    editing: bool,
    w: &Workspace,
) -> Option<Action> {
    let mut action = None;
    let active = item.input == Some(0);
    let loaded = loaded_slot(w, item).is_some();

    ui.horizontal_wrapped(|ui| {
        if ui.small_button("Copy SMILES").clicked() {
            ui.ctx().copy_text(item.smiles.clone());
        }
        if let Some(r) = &item.reaction {
            if ui.small_button("Copy mapped reaction").clicked() {
                ui.ctx().copy_text(r.clone());
            }
            if ui
                .small_button("Check reaction")
                .on_hover_text("Search this reaction with a SMARTS pattern.")
                .clicked()
            {
                action = Some(Action::Check(index));
            }
        }
        if !active
            && w.request.tool != Tool::Similarity
            && ui.small_button("Compare with active").clicked()
        {
            action = Some(Action::Compare(index));
        }

        if !active {
            ui.add_enabled_ui(!editing, |ui| {
                let label = if loaded { "Make active" } else { "Open" };
                if ui
                    .button(label)
                    .on_hover_text("Make this molecule active and show its properties.")
                    .clicked()
                {
                    action = Some(Action::Open(index, Destination::Analyze(Tool::Inspect)));
                }
                ui.menu_button("Open in…", |ui| {
                    ui.weak("Make this molecule active.");
                    for (next, label, _) in super::TABS.into_iter().skip(2) {
                        if ui.button(label).clicked() {
                            action = Some(Action::Open(index, Destination::Analyze(next)));
                            ui.close();
                        }
                    }
                });
            });
        }

        let qc = if active { "QC" } else { "Open + QC" };
        let help = if active {
            "Use the active ligand."
        } else if loaded {
            "Activate this ligand in the scene."
        } else {
            "Add as a new 2D ligand. Check geometry, protonation and charge before calculations."
        };
        for (label, destination) in [("Edit", Destination::Edit), (qc, Destination::Quantum)] {
            if ui
                .add_enabled(!editing, Button::new(label))
                .on_disabled_hover_text("Finish editing before switching molecules.")
                .on_hover_text(help)
                .clicked()
            {
                action = Some(Action::Open(index, destination));
            }
        }
    });

    action
}

fn loaded_slot(w: &Workspace, item: &Structure) -> Option<usize> {
    let partner = item.input?.checked_sub(1)?;

    match w.partners.get(partner)? {
        Partner::Loaded(m) => m.slot,
        Partner::Result { .. } => None,
    }
}

pub(super) fn show(
    ui: &mut Ui,
    w: &mut Workspace,
    report: &Report,
    editing: bool,
) -> Option<Action> {
    let mut action = None;
    ScrollArea::vertical()
        .id_salt(("chemical report", w.request.tool as u8))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for note in &report.notes {
                ui.label(note);
            }
            table(ui, &report.table);
            for (i, item) in report.structures.iter().enumerate() {
                ui.push_id(i, |ui| {
                    ui.separator();
                    ui.strong(&item.title);
                    ui.monospace(&item.smiles);
                    if let Some(a) = actions(ui, i, item, editing, w) {
                        action = Some(a);
                    }

                    let linked = w
                        .selected_bit
                        .and_then(|b| item.marks.iter().find(|m| m.bit == Some(b)));
                    let selected = linked
                        .map(|mark| mark.atoms.as_slice())
                        .or_else(|| {
                            w.selected
                                .as_ref()
                                .filter(|(n, _)| *n == i)
                                .map(|(_, v)| v.as_slice())
                        })
                        .unwrap_or(&item.focus);
                    let mut highlight = selected;
                    ui.columns(2, |col| {
                        let ui = &mut col[1];
                        for note in &item.notes {
                            ui.label(note);
                        }
                        if let Some(s) = &item.attachment {
                            ui.monospace(s);
                            if ui.small_button("Copy with attachments").clicked() {
                                ui.ctx().copy_text(s.to_string());
                            }
                        }
                        if !item.marks.is_empty() {
                            ui.weak("Hover to highlight. Click to select.");
                            ScrollArea::vertical()
                                .id_salt("sites")
                                .max_height(152.)
                                .show(ui, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        for mark in &item.marks {
                                            let active = mark.bit.map_or_else(
                                                || selected == mark.atoms,
                                                |b| Some(b) == w.selected_bit,
                                            );
                                            let r = ui.selectable_label(active, &mark.label);
                                            if r.hovered() {
                                                highlight = &mark.atoms;
                                            }
                                            if r.clicked() {
                                                action = Some(Action::Select(
                                                    i,
                                                    mark.atoms.clone(),
                                                    mark.bit,
                                                ));
                                            }
                                        }
                                    });
                                });
                        }
                        if !item.atom_info.is_empty() {
                            ui.collapsing("Atom details", |ui| {
                                for (j, label) in item.atom_info.iter().enumerate() {
                                    if ui.selectable_label(selected == [j], label).clicked() {
                                        action = Some(Action::Select(i, vec![j], None));
                                    }
                                }
                            });
                        }
                        if let Some(j) = diagram::draw(&mut col[0], item, highlight, w.numbers) {
                            action = Some(Action::Select(i, vec![j], None));
                        }
                    });
                });
            }
        });

    action
}

pub(super) fn apply(
    action: Action,
    w: &mut Workspace,
    report: &Report,
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
) {
    w.error = None;
    match action {
        Action::Select(i, atoms, bit) => {
            w.selected_bit = bit;
            w.selected = Some((i, atoms));
        }
        Action::Compare(i) => {
            let item = &report.structures[i];
            w.follow_result(Tool::Similarity);
            w.partners = vec![Partner::Result {
                name: item.title.clone(),
                smiles: item.smiles.clone(),
            }];
            w.auto_run = true;
        }
        Action::Check(i) => {
            w.follow_result(Tool::Apply);
            w.mapped = report.structures[i].reaction.clone();
        }
        Action::Open(i, destination) => {
            if let Some(slot) = loaded_slot(w, &report.structures[i]) {
                let active = Some((mol_defs::molecules::MolType::Ligand, slot));
                state.volatile.active_mol = active;
                state.volatile.orbit_center = active;
                state.volatile.active_seq = None;
                state.ui.seq_selection.clear();
                if let Some(center) = scene.input_settings.control_scheme.orbit_center_mut() {
                    *center = crate::util::orbit_center(state);
                }
                redraw.ligand = true;
            } else if report.structures[i].input != Some(0) {
                let mut mol = match bridge::ligand(&report.structures[i]) {
                    Ok(m) => m,
                    Err(e) => {
                        w.error = Some(e);
                        return;
                    }
                };

                let formula =
                    chematic::chem::calc_mol_formula_with_isotopes(&report.structures[i].mol);
                mol.common.ident = format!(
                    "{} · {formula} · {}",
                    mol.common.ident,
                    state.ligands.len() + 1
                );
                crate::ui::util::open_lig_from_input(state, mol, None, scene, updates);
                redraw.ligand = true;
            }
            match destination {
                Destination::Analyze(tool) => {
                    w.switch(tool);
                    w.request.query.clear();
                    w.request.core.clear();
                }
                Destination::Edit => {
                    state.ui.popup.reactions = false;
                    crate::mol_editor::enter_edit_mode(state, scene, updates);
                }
                Destination::Quantum => {
                    state.ui.popup.reactions = false;
                    state.ui.popup.quantum_chem = true;
                }
            }
        }
    }
}
