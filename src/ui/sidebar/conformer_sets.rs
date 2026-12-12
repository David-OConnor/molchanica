use std::collections::BTreeMap;

use egui::{Color32, Id, Response, TextFormat, TextStyle, Ui, text::LayoutJob, vec2};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{MolType, common::MolVisibility, small::MoleculeSmallTopology};

use super::mol_picker::{
    DraggedMol, RowInfo, RowPart, capture_menu, name_button, picker_row, scene_buttons,
};

use crate::{
    cam::move_cam_to_mol_front,
    state::{PickerKind, State},
    ui::util::element_text_color,
    util::{RedrawFlags, handle_err, handle_success, orbit_center},
};

pub(super) fn capture(state: &mut State, ligand: usize, set: Option<usize>) {
    let mol = &state.ligands[ligand];
    let result = match set {
        Some(i) => state.small_mol_topologies[i].add_conformer(mol).map(|_| ()),
        None => MoleculeSmallTopology::from_molecule(mol)
            .map(|set| state.small_mol_topologies.push(set)),
    };

    match result {
        Ok(()) => handle_success(&mut state.ui, "Captured conformation".into()),
        Err(error) => handle_err(&mut state.ui, error.to_string()),
    }
}

pub(super) enum Action {
    SelectSet(usize),
    SelectPose(usize, usize),
    Cam(usize, usize),
    Scene(usize, usize, MolVisibility, Option<usize>),
    Copy(usize, usize),
    Capture(usize, Option<usize>),
    RemovePose(usize, usize),
    Import(usize),
    Close(usize),
    Save(usize),
}

fn summary(ui: &Ui, topology: &MoleculeSmallTopology) -> LayoutJob {
    let mut elements = BTreeMap::new();
    for &el in topology.heavy_atoms() {
        let (_, count) = elements.entry(el.to_letter()).or_insert((el, 0usize));
        *count += 1;
    }

    let normal = TextFormat {
        font_id: TextStyle::Body.resolve(ui.style()),
        color: ui.visuals().text_color(),
        valign: ui.text_valign(),
        ..Default::default()
    };
    let mut job = LayoutJob::default();
    job.append(
        &format!("Hvy: {} · ", topology.heavy_atoms().len()),
        0.,
        normal.clone(),
    );
    for (i, (symbol, (element, n))) in elements.into_iter().enumerate() {
        let separator = if i == 0 { "" } else { ", " };
        job.append(&format!("{separator}{n} "), 0., normal.clone());
        job.append(
            &symbol,
            0.,
            TextFormat {
                color: element_text_color(element),
                ..normal.clone()
            },
        );
    }

    let count = topology.conformers().len();
    let unit = if count == 1 {
        "conformer"
    } else {
        "conformers"
    };

    job.append(&format!(" · {count} {unit}"), 0., normal);

    job
}

pub(super) fn row(
    state: &mut State,
    i: usize,
    ui: &mut Ui,
    query: &str,
    action: &mut Option<Action>,
) -> Response {
    let set = &mut state.small_mol_topologies[i];
    let name = set.name.as_deref().unwrap_or("Unnamed set").to_owned();
    let active = state.ui.mol_picker.topologies.active == Some(i)
        && state.volatile.active_mol.is_none()
        && state.volatile.active_seq.is_none();
    let info = RowInfo {
        active,
        type_letter: 'T',
        type_color: Color32::from_rgb(80, 210, 175),
        type_name: "Small molecule topology",
        name: &name,
        help: "Select this topology. Middle click to close.",
        close_help: "Close this topology. Open poses become standalone ligands.",
    };

    let collapsed = &mut state.ui.mol_picker.topologies.collapsed;
    let (response, clicks) = picker_row(
        ui,
        info,
        (
            Id::unique(("topology_drag", i)),
            DraggedMol(PickerKind::Topology, i),
            "Drag to rearrange molecules.",
        ),
        |ui, part| match part {
            RowPart::Buttons => {
                let (_, toggle) = ui.allocate_exact_size(
                    vec2(16., ui.spacing().interact_size.y),
                    egui::Sense::click(),
                );
                egui::collapsing_header::paint_default_icon(
                    ui,
                    if collapsed.contains(&i) { 0. } else { 1. },
                    &toggle,
                );
                if toggle
                    .on_hover_text("Expand or collapse conformers")
                    .clicked()
                    && !collapsed.remove(&i)
                {
                    collapsed.insert(i);
                }
            }
            RowPart::Body => {
                if state.ui.ui_vis.mol_picker_details {
                    ui.label(summary(ui, set));
                }
                if active {
                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button("Import pose…").clicked() {
                            *action = Some(Action::Import(i));
                        }
                        if ui.small_button("Save set…").clicked() {
                            *action = Some(Action::Save(i));
                        }
                        ui.menu_button("Manage set", |ui| {
                            ui.label("Set name");
                            ui.text_edit_singleline(set.name.get_or_insert_with(String::new));
                            ui.label("Notes");
                            ui.text_edit_multiline(&mut set.notes);
                        });
                    });
                }
            }
        },
    );
    if clicks.close {
        *action = Some(Action::Close(i));
    } else if clicks.select {
        *action = Some(Action::SelectSet(i));
    }

    if !collapsed.contains(&i) {
        let all = name.to_lowercase().contains(query);
        let count = set.conformers().len();
        ui.indent(("poses", i), |ui| {
            for j in 0..count {
                if all
                    || state.small_mol_topologies[i].conformers()[j]
                        .name
                        .to_lowercase()
                        .contains(query)
                {
                    ui.push_id(j, |ui| pose_row(state, i, j, ui, action));
                }
            }
        });
    }

    response
}

fn pose_row(state: &mut State, i: usize, j: usize, ui: &mut Ui, action: &mut Option<Action>) {
    let ligand = state.ui.mol_picker.topologies.ligands.get(&(i, j)).copied();
    let selected = ligand.is_some_and(|k| state.volatile.active_mol == Some((MolType::Ligand, k)));
    let (vis, md) = ligand.map_or((MolVisibility::Hidden, None), |k| {
        let common = &state.ligands[k].common;
        (common.visibility, common.selected_for_md)
    });

    crate::ui::highlighted_box(selected, Color32::from_rgb(55, 40, 40)).show(ui, |ui| {
        let set = &mut state.small_mol_topologies[i];
        ui.horizontal(|ui| {
            ui.menu_button("Edit", |ui| {
                ui.label("Conformer name");
                if let Some(name) = set.conformer_name_mut(j)
                    && ui.text_edit_singleline(name).changed()
                    && let Some(k) = ligand
                {
                    state.ligands[k].common.name = Some(name.clone());
                }
                if ui.button("Open independent copy").clicked() {
                    *action = Some(Action::Copy(i, j));
                    ui.close();
                }
                if ui
                    .button("Remove conformer")
                    .on_hover_text("Keep any open scene ligand.")
                    .clicked()
                {
                    *action = Some(Action::RemovePose(i, j));
                    ui.close();
                }
            });

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut visibility = vis;
                let mut copies = md;
                if scene_buttons(ui, &mut visibility, Some(&mut copies)) {
                    *action = Some(Action::Cam(i, j));
                }
                if (visibility, copies) != (vis, md) {
                    *action = Some(Action::Scene(i, j, visibility, copies));
                }

                let label = format!("{}. {}", j + 1, set.conformers()[j].name);
                if name_button(
                    ui,
                    &label,
                    "Select this pose as the active ligand.",
                    selected,
                )
                .clicked()
                {
                    *action = Some(Action::SelectPose(i, j));
                }
            });
        });

        if selected
            && let Some(k) = ligand
            && let Some((k, target)) = capture_menu(ui, k, &state.small_mol_topologies)
        {
            *action = Some(Action::Capture(k, target));
        }
    });
}

pub(super) fn apply(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    action: Action,
) {
    if let Err(e) = apply_action(state, scene, updates, redraw, action) {
        handle_err(&mut state.ui, e.to_string());
    }
}

fn apply_action(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    action: Action,
) -> std::io::Result<()> {
    match action {
        Action::SelectSet(i) => {
            if let Some((kind, _)) = state.volatile.active_mol.take() {
                redraw.set(kind);
            }
            redraw.set_from_sel(&state.ui.selection);
            state.ui.selection = crate::selection::Selection::None;
            state.select_sequence(None);
            state.ui.mol_picker.topologies.active =
                (state.ui.mol_picker.topologies.active != Some(i)).then_some(i);
        }
        Action::SelectPose(i, j) => {
            let k = state.conformer_ligand(i, j, MolVisibility::Visible, scene, updates)?;
            let id = (MolType::Ligand, k);
            let previous = state.volatile.active_mol;
            state.select_sequence(None);
            state.ui.mol_picker.topologies.active = None;
            state.volatile.active_mol = (previous != Some(id)).then_some(id);
            if let Some((kind, _)) = previous {
                redraw.set(kind);
            }
            if state.volatile.active_mol.is_some() {
                state.volatile.orbit_center = Some(id);
                if let Some(center) = scene.input_settings.control_scheme.orbit_center_mut() {
                    *center = orbit_center(state);
                }
            }
            redraw.ligand = true;
        }
        Action::Cam(i, j) => {
            let k = state.conformer_ligand(i, j, MolVisibility::Visible, scene, updates)?;
            move_cam_to_mol_front(state, scene, (MolType::Ligand, k), updates);
        }
        Action::Scene(i, j, visibility, copies) => {
            let k = state.conformer_ligand(i, j, visibility, scene, updates)?;
            let common = &mut state.ligands[k].common;
            redraw.ligand |= common.visibility != visibility;
            common.visibility = visibility;
            common.selected_for_md = copies;
        }
        Action::Copy(i, j) => {
            let mol = state.small_mol_topologies[i].to_molecule(j)?;
            state.load_exact_ligand(mol, scene, updates);
        }
        Action::Capture(k, target) => capture(state, k, target),
        Action::Save(i) => {
            let source = state.small_mol_topologies[i].to_mol2_set()?;
            let dialogs = &mut state.volatile.dialogs;
            dialogs.conformer_save.config_mut().default_file_name = "conformers.mol2c".into();
            dialogs.conformer_save_source = Some(source);
            dialogs.conformer_save.save_file();
        }
        Action::Import(i) => {
            let mut dialog = egui_file_dialog::FileDialog::new()
                .title("Import conformer")
                .add_file_filter_extensions("Small molecule", vec!["sdf", "mol", "mol2", "xyz"])
                .default_file_filter("Small molecule");
            dialog.pick_file();
            state.volatile.dialogs.conformer_import = Some((i, dialog));
        }
        Action::RemovePose(i, j) => {
            state.small_mol_topologies[i].remove_conformer(j)?;
            state.ui.mol_picker.unlink_conformers(i, Some(j));
        }
        Action::Close(i) => {
            state.volatile.dialogs.conformer_import = None;
            state.small_mol_topologies.remove(i);
            state.ui.mol_picker.remove_row(PickerKind::Topology, i);
            state.ui.mol_picker.unlink_conformers(i, None);
        }
    }

    Ok(())
}
