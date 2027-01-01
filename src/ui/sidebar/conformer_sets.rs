use std::collections::BTreeMap;

use egui::{
    Color32, Id, Label, Response, RichText, Sense, TextFormat, TextStyle, Ui, containers::Sides,
    text::LayoutJob, vec2,
};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{MolType, common::MolVisibility, small::MoleculeSmallTopology};

use super::{
    mol_menu,
    mol_picker::{
        DraggedMol, activate, close_button, drag_handle, name_button, row_drop, scene_buttons,
    },
};
use crate::{
    cam::move_cam_to_mol_front,
    state::{PickerKind, State},
    ui::{COL_SPACING, highlighted_box, util::element_text_color},
    util::{RedrawFlags, handle_err, handle_success},
};

const COLOR_SET: Color32 = Color32::from_rgb(80, 210, 175);

struct DraggedPose {
    set: usize,
    pose: usize,
}

pub(super) fn move_into_topology(
    state: &mut State,
    ligand: usize,
    target: Option<usize>,
) -> std::io::Result<()> {
    let mol = &state.ligands[ligand];
    let (set, pose) = if let Some(i) = target {
        (i, state.small_mol_topologies[i].add_conformer(mol)?)
    } else {
        let i = state.small_mol_topologies.len();
        state
            .small_mol_topologies
            .push(MoleculeSmallTopology::from_molecule(mol)?);

        (i, 0)
    };

    let picker = &mut state.ui.mol_picker.topologies;
    picker.ligands.insert((set, pose), ligand);
    picker.collapsed.remove(&set);

    handle_success(&mut state.ui, "Moved molecule into topology".into());

    Ok(())
}

pub(super) enum Action {
    SelectPose(usize, usize),
    Cam(usize, usize),
    Scene(usize, usize, MolVisibility, Option<usize>),
    Tool(usize, usize, mol_menu::Tool),
    Move { set: usize, from: usize, to: usize },
    Detach(usize, usize),
    Close(usize),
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

pub(super) fn set_name(set: &MoleculeSmallTopology) -> &str {
    set.name
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Unnamed")
}

pub(super) fn topology_text(text: impl Into<String>) -> RichText {
    RichText::new(text).color(COLOR_SET)
}

fn set_label(ui: &mut Ui, set: &mut MoleculeSmallTopology) -> Response {
    let title = topology_text(format!("Topo - {}", set_name(set))).strong();
    let label = Label::new(title)
        .truncate()
        .selectable(false)
        .sense(Sense::click());

    // Leave room for Edit when the name is long.
    let size = ui.spacing().interact_size;
    let width = (ui.available_width() - size.x - ui.spacing().item_spacing.x).max(0.);
    let response = ui
        .allocate_ui(vec2(width, size.y), |ui| ui.add(label))
        .inner;

    ui.menu_button("Edit", |ui| {
        ui.label("Topology name");
        ui.text_edit_singleline(set.name.get_or_insert_with(String::new));
        ui.label("Notes");
        ui.text_edit_multiline(&mut set.notes);
    });

    response.on_hover_text("Expand or collapse conformers. Middle click to close the topology.")
}

pub(super) fn row(
    state: &mut State,
    i: usize,
    ui: &mut Ui,
    query: &str,
    action: &mut Option<Action>,
) -> Response {
    let set = &mut state.small_mol_topologies[i];
    let collapsed = &mut state.ui.mol_picker.topologies.collapsed;

    let header = ui.vertical(|ui| {
        let (label, (close, toggle)) = Sides::new().shrink_left().show(
            ui,
            |ui| {
                drag_handle(
                    ui,
                    Id::unique(("topology_drag", i)),
                    DraggedMol(PickerKind::Topology, i),
                    "Drag to rearrange molecules.",
                );

                set_label(ui, set)
            },
            |ui| {
                ui.add_space(COL_SPACING / 2.);
                let close = close_button(
                    ui,
                    "Close this topology. Open conformers become independent molecules.",
                );

                let (_, toggle) =
                    ui.allocate_exact_size(vec2(16., ui.spacing().interact_size.y), Sense::click());
                egui::collapsing_header::paint_default_icon(
                    ui,
                    if collapsed.contains(&i) { 0. } else { 1. },
                    &toggle,
                );

                (close, toggle.on_hover_text("Expand or collapse conformers"))
            },
        );

        if close || label.middle_clicked() {
            *action = Some(Action::Close(i));
        } else if (label.clicked() || toggle.clicked()) && !collapsed.remove(&i) {
            collapsed.insert(i);
        }

        if state.ui.ui_vis.mol_picker_details {
            ui.label(summary(ui, set));
        }

        ui.separator();
    });

    if !collapsed.contains(&i) {
        let set = &state.small_mol_topologies[i];
        let all = query.is_empty() || set_name(set).to_lowercase().contains(query);

        ui.spacing_mut().indent *= 2.;
        ui.indent(("poses", i), |ui| {
            for (j, pose) in set.conformers().iter().enumerate() {
                if all || pose.name.to_lowercase().contains(query) {
                    ui.push_id(j, |ui| pose_row(state, i, j, ui, action));
                }
            }
        });
    }

    header.response
}

fn pose_row(state: &State, i: usize, j: usize, ui: &mut Ui, action: &mut Option<Action>) {
    let ligand = state.ui.mol_picker.topologies.ligands.get(&(i, j)).copied();
    let selected = ligand.is_some_and(|k| state.volatile.active_mol == Some((MolType::Ligand, k)));
    let (vis, md) = ligand.map_or((MolVisibility::Hidden, None), |k| {
        let common = &state.ligands[k].common;
        (common.visibility, common.selected_for_md)
    });

    let row = highlighted_box(selected, Color32::from_rgb(55, 40, 40)).show(ui, |ui| {
        ui.horizontal(|ui| {
            drag_handle(
                ui,
                Id::unique(("conformer_drag", i, j)),
                DraggedPose { set: i, pose: j },
                "Drag to rearrange molecules within this topology.",
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut visibility = vis;
                let mut copies = md;
                if scene_buttons(ui, &mut visibility, Some(&mut copies)) {
                    *action = Some(Action::Cam(i, j));
                }

                if (visibility, copies) != (vis, md) {
                    *action = Some(Action::Scene(i, j, visibility, copies));
                }

                let name = &state.small_mol_topologies[i].conformers()[j].name;
                let label = format!("{}. {name}", j + 1);
                let button = name_button(
                    ui,
                    &label,
                    "Click to select. Right-click for actions.",
                    selected,
                );
                if button.clicked() {
                    *action = Some(Action::SelectPose(i, j));
                }

                button.context_menu(|ui| {
                    if ui
                        .button(topology_text("Remove from topology"))
                        .on_hover_text("Keep this conformer as an independent molecule.")
                        .clicked()
                    {
                        *action = Some(Action::Detach(i, j));
                        ui.close();
                    }

                    ui.separator();
                    let can_align = state.ligands.len() > usize::from(ligand.is_some());
                    if let Some(tool) = mol_menu::tools(ui, state, MolType::Ligand, can_align) {
                        *action = Some(Action::Tool(i, j, tool));
                        ui.close();
                    }
                });
            });
        });
    });

    if row
        .response
        .dnd_hover_payload::<DraggedPose>()
        .is_some_and(|p| p.set == i && p.pose != j)
        && let Some((dragged, after)) = row_drop::<DraggedPose>(ui, &row.response)
    {
        let from = dragged.pose;
        let to = j - usize::from(from < j) + usize::from(after);
        if from != to {
            *action = Some(Action::Move { set: i, from, to });
        }
    }
}

pub(super) fn apply(
    state: &mut State,
    scene: &mut Scene,
    ui: &Ui,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    action: Action,
) {
    if let Err(e) = apply_action(state, scene, ui, updates, redraw, action) {
        handle_err(&mut state.ui, e.to_string());
    }
}

fn apply_action(
    state: &mut State,
    scene: &mut Scene,
    ui: &Ui,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    action: Action,
) -> std::io::Result<()> {
    match action {
        Action::SelectPose(i, j) => {
            let k = state.conformer_ligand(i, j, MolVisibility::Visible, scene, updates)?;
            let id = (MolType::Ligand, k);
            if state.volatile.active_mol == Some(id) {
                state.volatile.active_mol = None;
                redraw.ligand = true;
            } else {
                activate(state, scene, redraw, id);
            }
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
        Action::Tool(i, j, tool) => {
            let k = state.conformer_ligand(i, j, MolVisibility::Visible, scene, updates)?;
            mol_menu::open(
                state,
                scene,
                ui,
                redraw,
                updates,
                (MolType::Ligand, k),
                tool,
            );
        }
        Action::Move { set, from, to } => state.move_conformer(set, from, to)?,
        Action::Detach(i, j) => {
            state.conformer_ligand(i, j, MolVisibility::Visible, scene, updates)?;
            state.small_mol_topologies[i].remove_conformer(j)?;
            state.ui.mol_picker.unlink_conformers(i, Some(j));
        }
        Action::Close(i) => {
            state.small_mol_topologies.remove(i);
            state.ui.mol_picker.remove_row(PickerKind::Topology, i);
            state.ui.mol_picker.unlink_conformers(i, None);
        }
    }

    Ok(())
}
