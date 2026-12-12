use std::path::PathBuf;

use bio_apis::pubchem;
use bio_files::md_params::ForceFieldParams;
use dynamics::{FfMolType, merge_params};
use egui::{CollapsingHeader, Color32, Label, RichText, TextEdit, Ui};
use graphics::{EngineUpdates, Scene};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{
    MolGenericRef, MolGenericRefMut, MolIdent, MolType, small::MoleculeSmall,
};

use crate::{
    button,
    cam::{VIEW_DIR_FRONT, in_front_of_cam, move_mol_to_cam, reset_camera},
    compute_caps,
    file_io::{managed_mols, save_mol, sequence::save_seq_dialog},
    label,
    md::{
        trajectory::{
            MAX_FRAMES_TO_ATTEMPT_LOADING, Trajectory, TrajectorySource, close_traj, format_bytes,
            set_viewed, unload_traj, view_traj,
        },
        viewer,
        viewer::ViewerMolSet,
    },
    mol_editor,
    mol_manip::{self, ManipMode, ManipTarget, active_target, set_manip},
    pocket_render::PocketRender,
    properties::{crystal, logp, sol_shrinking_box, water_sol, water_sol_mix},
    state::{MetadataTarget, OperatingMode, State},
    threads::start_safety_data_lookup,
    ui::{
        COL_SPACING, COLOR_ACTION, COLOR_ACTIVE, COLOR_HIGHLIGHT, COLOR_INACTIVE, COLOR_REMOVE,
        ROW_SPACING, highlighted_box, load_all_idents_button,
        misc::section_box,
        num_field,
        panels::md_viewer,
        safety,
        util::{IdentEdits, Idents, list_idents},
    },
    util::{RedrawFlags, handle_err, handle_success},
};

mod char_adme;
mod conformer_sets;
mod mol_editor_sidebar;
pub(crate) mod mol_picker;

/// Width of the strip left in place of the sidebar when it's hidden; fits the show button.
const SIDEBAR_HIDDEN_WIDTH: f32 = 40.;

/// Compound hazards appear below identifiers whenever molecule properties are visible.
/// Returns whether the user requested a background PubChem lookup.
fn mol_safety_section(mol: &MoleculeSmall, loading: bool, ui: &mut Ui) -> bool {
    let mut load = false;
    ui.add_space(ROW_SPACING);
    section_box().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.strong("Safety (GHS)");
            if mol.safety_data.is_none() {
                load = ui
                    .add_enabled(!loading, egui::Button::new("Load safety data"))
                    .on_hover_text(
                        "Load reported GHS hazards from PubChem using the molecule's identifiers.",
                    )
                    .clicked();

                if loading {
                    ui.spinner();
                    ui.weak("Loading…");
                }
            }
        });

        if let Some(data) = &mol.safety_data {
            if let Some(signal) = &data.signal_word {
                ui.label(RichText::new(signal).strong().color(COLOR_ACTION));
            }
            safety::pictograms(data, 32.0, false, ui);

            CollapsingHeader::new("Hazard statements and sources")
                .id_salt(("mol_safety_details", &mol.common.ident))
                .show(ui, |ui| safety::safety_details(data, ui));
        }
    });
    load
}

#[cfg(feature = "sonification")]
#[derive(Clone, Copy)]
enum AudioAction {
    Toggle(MolType, usize),
}

fn md_copies_field(copies: &mut usize, ui: &mut Ui) {
    let mut copies_str = copies.to_string();
    if ui
        .add_sized(
            [36., ui.spacing().interact_size.y],
            TextEdit::singleline(&mut copies_str),
        )
        .on_hover_text("Number of molecule copies to include in MD.")
        .changed()
        && let Ok(parsed) = copies_str.parse::<usize>()
    {
        *copies = parsed.max(1);
    }
}

fn mol_specific_params<'a>(
    params: &'a std::collections::HashMap<String, ForceFieldParams>,
    ident: &str,
) -> Option<&'a ForceFieldParams> {
    params.get(ident).or_else(|| {
        params
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(ident))
            .map(|(_, params)| params)
    })
}

fn merge_mol_specific_params(
    general: &ForceFieldParams,
    specific: Option<&ForceFieldParams>,
) -> ForceFieldParams {
    match specific {
        Some(specific) => merge_params(general, specific),
        None => general.clone(),
    }
}

fn active_sequence(state: &State) -> Option<usize> {
    state
        .volatile
        .active_seq
        .filter(|&i| i < state.sequences.len())
}

pub(super) fn can_save_active(state: &State) -> bool {
    active_sequence(state).is_some() || state.active_mol().is_some()
}

pub(super) fn save_active(state: &mut State) {
    if let Some(i) = active_sequence(state) {
        save_seq_dialog(state, i);
    } else if let Some(mol) = state.active_mol() {
        let common = mol.common().clone();
        let mol_type = mol.mol_type();
        if let Err(error) = save_mol(&common, mol_type, &mut state.volatile.dialogs.save) {
            handle_err(&mut state.ui, format!("Problem saving this file: {error}"));
        }
    }
}

/// The active molecule's source file, if it can be overwritten in its own format. Excludes
/// downloaded (managed) files.
fn in_place_save_path(state: &State) -> Option<PathBuf> {
    if active_sequence(state).is_some() {
        return None;
    }

    let edit_mode = state.volatile.operating_mode == OperatingMode::MolEditor;
    let (path, peptide) = if edit_mode {
        (state.mol_editor.mol.common.path.clone()?, false)
    } else {
        let mol = state.active_mol()?;
        (
            mol.common().path.clone()?,
            matches!(mol, MolGenericRef::Peptide(_)),
        )
    };

    if managed_mols::is_managed_path(&state.volatile.prefs_dir, &path) {
        return None;
    }

    // Formats `State::save` and `mol_editor::save` write. Peptides save their source mmCIF.
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    let supported = match (edit_mode, peptide) {
        (true, _) => matches!(ext.as_str(), "sdf" | "mol2" | "xyz" | "pdbqt"),
        (false, true) => ext == "cif",
        (false, false) => matches!(ext.as_str(), "sdf" | "mol" | "mol2" | "xyz" | "pdbqt"),
    };

    supported.then_some(path)
}

pub(super) fn can_save_in_place(state: &State) -> bool {
    in_place_save_path(state).is_some()
}

/// Overwrite the active molecule's source file.
pub(super) fn save_in_place(state: &mut State) {
    let Some(path) = in_place_save_path(state) else {
        return;
    };

    let result = if state.volatile.operating_mode == OperatingMode::MolEditor {
        mol_editor::save(state, &path)
    } else {
        state.save(&path)
    };

    match result {
        Ok(()) => handle_success(&mut state.ui, format!("Saved {}", path.display())),
        Err(e) => handle_err(&mut state.ui, format!("Problem saving this file: {e}")),
    }
}

/// Truncated to the row's remaining width, so it never widens the sidebar. Details on hover.
fn compute_caps_label(ui: &mut Ui) {
    let Some(caps) = compute_caps::get() else {
        return;
    };

    let color = if caps.gpus.is_empty() {
        Color32::GRAY
    } else {
        Color32::LIGHT_GREEN
    };

    ui.add(
        Label::new(RichText::new(caps.summary()).color(color))
            .truncate()
            .show_tooltip_when_elided(false),
    )
    .on_hover_text(caps.details());
}

fn manip_toolbar(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    ui: &mut Ui,
    engine_updates: &mut EngineUpdates,
) {
    ui.horizontal(|ui| {
        let Some(target) = active_target(state) else {
            return;
        };

        {
            let mut color_move = COLOR_INACTIVE;
            let mut color_rotate = COLOR_INACTIVE;

            match state.volatile.mol_manip.mode {
                ManipMode::Move(t) if t == target => color_move = COLOR_ACTIVE,
                ManipMode::Rotate(t) if t == target => color_rotate = COLOR_ACTIVE,
                _ => (),
            }

            // ✥ doesn't work in EGUI.
            let move_mode = ManipMode::Move(target);
            let atom_pull = mol_manip::atom_pull_mode(state, move_mode);
            let can_move = !atom_pull || mol_manip::pull_atom(state, move_mode).is_some();
            if ui.add_enabled(can_move, egui::Button::new(RichText::new("↔").color(color_move)))
                .on_hover_text("M: move. Drag an axis or plane. X/Y/Z and a number: Å. Shift: fine. Ctrl: snap. Enter: accept. Esc: cancel.")
                .on_disabled_hover_text("Right-click an unpinned atom of the active molecule to pull it.")
                .clicked() {
                set_manip(state, scene, redraw, &mut false,
                          ManipMode::Move(target), engine_updates);
            }

            if button!(
                ui,
                "⟳",
                color_rotate,
                "R: rotate. Drag a ring. X/Y/Z and a number: degrees. Shift: fine. Ctrl: snap. Enter: accept. Esc: cancel."
            ).clicked() {
                set_manip(state,
                          scene, redraw, &mut false,
                          ManipMode::Rotate(target), engine_updates, );
            }
        }

        if mol_manip::imd_supported(target) {
            let enabled = state.ui.imd_enabled;
            let color = if enabled { COLOR_ACTIVE } else { COLOR_INACTIVE };
            if button!(ui, "IMD", color, "Right-click an unpinned atom and press M to pull it. R rotates the molecule. Both use Amber forces.").clicked() {
                crate::mol_manip::finish_drag(state, redraw);
                state.volatile.mol_manip.numeric.clear();
                state.ui.imd_enabled = !enabled;
                if let ManipTarget::Mol(kind, _) = target { redraw.set(kind); }
                let mode = state.volatile.mol_manip.mode;
                if mol_manip::atom_pull_mode(state, mode) && mol_manip::pull_atom(state, mode).is_none() {
                    mol_manip::end_transform(state, scene, false, redraw, engine_updates);
                }
            }
        }

        // The rest are for molecules only.
        let (active_mol_type, active_mol_i) = match target {
            ManipTarget::Mol(mol_type, i) => (mol_type, i),
            ManipTarget::Volume(i) => {
                if button!(
                    ui,
                    "Move to cam",
                    COLOR_HIGHLIGHT,
                    "Move the volume map to be a short distance in front of the camera."
                ).clicked() {
                    state.volumes.move_to(i, in_front_of_cam(&scene.camera));
                }

                return;
            }
        };

        let mut pocket_mesh_stale = false;
        let mut add_copy = false;
        if let Some(mol) = &mut state.active_mol_mut() {
            if ui
                .button(RichText::new("Move to cam").color(COLOR_HIGHLIGHT))
                .on_hover_text("Move the molecule to be a short distance in front of the camera.")
                .clicked()
            {
                move_mol_to_cam(mol.common_mut(), &scene.camera);
                if active_mol_type == MolType::Pocket {
                    pocket_mesh_stale = true;
                }
                redraw.set(active_mol_type);
            }

            if button!(
                ui,
                "Add copy",
                COLOR_HIGHLIGHT,
                "Load an additional copy of this molecule"
            ).clicked() {
                // Defer the push until the `mol` borrow of `state` is released below.
                add_copy = true;
            }

            if button!(
                ui,
                "Reset pos",
                COLOR_HIGHLIGHT,
                "Move the molecule to its absolute coordinates, e.g. as defined in /
                        its source mmCIF, Mol2 or SDF file."
            ).clicked() {
                mol.common_mut().reset_posits();
                if active_mol_type == MolType::Pocket {
                    pocket_mesh_stale = true;
                }
                // todo: Use the inplace move.
                redraw.set(active_mol_type);
            }

            {
                let color = if state.ui.ui_vis.mol_picker_details {
                    COLOR_ACTIVE
                } else {
                    COLOR_INACTIVE
                };
                if button!(
                    ui,
                    "Details",
                    color,
                    "Toggle details and controls under each molecule. If you have many molecules open at \
                    once, you may wish to deselect this to declutter the display."
                ).clicked() {
                    state.ui.ui_vis.mol_picker_details = !state.ui.ui_vis.mol_picker_details;
                }
            }

            {
                let color = if state.ui.ui_vis.sidebar_mol_properties {
                    COLOR_ACTIVE
                } else {
                    COLOR_INACTIVE
                };
                if button!(
                    ui,
                    "Properties",
                    color,
                    "Toggle the properties display of the active molecule. This includes detailed numerical data \
                    about the molecule, and ADME properties."
                ).clicked() {
                    state.ui.ui_vis.sidebar_mol_properties = !state.ui.ui_vis.sidebar_mol_properties;
                }
            }
        }

        if add_copy {
            match state.active_mol_mut() {
                Some(MolGenericRefMut::Peptide(m)) => {
                    let shift_amt = 40.;
                    let mut copy = m.clone();
                    copy.common.shift(Vec3::new(shift_amt, 0., 0.));

                    redraw.set(MolType::Peptide);
                    state.peptides.push(copy);
                }
                Some(MolGenericRefMut::Small(m)) => {
                    let shift_amt = 10.;
                    let mut copy = m.clone();
                    copy.common.shift(Vec3::new(shift_amt, 0., 0.));

                    redraw.set(MolType::Ligand);
                    state.ligands.push(copy);
                }
                Some(MolGenericRefMut::NucleicAcid(m)) => {
                    let shift_amt = 20.;
                    let mut copy = m.clone();
                    copy.common.shift(Vec3::new(shift_amt, 0., 0.));

                    redraw.set(MolType::NucleicAcid);
                    state.nucleic_acids.push(copy);
                }
                Some(MolGenericRefMut::Lipid(m)) => {
                    let shift_amt = 20.;
                    let mut copy = m.clone();
                    copy.common.shift(Vec3::new(shift_amt, 0., 0.));

                    state.lipids.push(copy);
                    redraw.set(MolType::Lipid);
                }
                Some(MolGenericRefMut::Pocket(m)) => {
                    let shift_amt = 40.;
                    let mut copy = m.clone();
                    copy.common.shift(Vec3::new(shift_amt, 0., 0.));
                    state.pockets.push(copy);

                    redraw.set(MolType::Pocket);
                }
                None => {}
            }

            engine_updates.meshes = true;
        }

        // Pocket meshes are stored in world space, so a position change requires
        // regenerating the mesh; a simple entity redraw is not sufficient.
        if pocket_mesh_stale {
            let pocket = &mut state.pockets[active_mol_i];
            pocket.regen_mesh_vol(&mut scene.meshes, engine_updates);
        }
    });

    if state.ui.imd_enabled
        && let Some(target @ ManipTarget::Mol(kind, i)) = active_target(state)
        && mol_manip::imd_supported(target)
    {
        if let Some(mol) = state.get_mol(kind, i) {
            let selected = state.ui.selection.selected_atoms(kind, i);
            let pinned = mol_manip::pinned_atoms(state, (kind, i));
            let action = ui
                .horizontal(|ui| {
                    crate::ui::util::pin_controls(ui, selected, pinned, &mol.common().atoms)
                })
                .inner;
            if let Some((atoms, pin)) = action {
                mol_manip::set_pins(state, (kind, i), &atoms, pin, redraw);
            }
        }
    }
}

/// Per-molecule functionality, lookups, popups etc. `mol_type` is `None` for sequences, which
/// only get the metadata button.
fn mol_specific_aux_btns(
    mol_type: Option<MolType>,
    load_all_idents: &mut bool,
    toggle_metadata_popup: &mut bool,
    show_reactions: &mut bool,
    find_assoc_structs: &mut Option<u32>,
    pubchem_cid: Option<u32>,
    loading_idents: bool,
    ui: &mut Ui,
) {
    ui.horizontal(|ui| {
        // The online identifier lookup is for small molecules only.
        if mol_type == Some(MolType::Ligand) && load_all_idents_button(ui, loading_idents) {
            *load_all_idents = true;
        }

        let metadata_help = if mol_type.is_some() {
            "Display metadata for this molecule"
        } else {
            "Display and edit this sequence's metadata"
        };

        if button!(ui, "Metadata", Color32::GRAY, metadata_help).clicked() {
            *toggle_metadata_popup = true;
        }

        let Some(mol_type) = mol_type else {
            return;
        };

        let reactions_help = if mol_type == MolType::Peptide {
            "Display Rhea reactions annotated to this protein through its UniProt mapping."
        } else {
            "Display Rhea (enzyme-catalogued) reactions involving this molecule; queries the Rhea API."
        };

        if button!(ui, "Reactions", Color32::GRAY, reactions_help).clicked() {
            *show_reactions = true;
        }

        if let Some(cid) = pubchem_cid
            && button!(
                ui,
                "Associated",
                Color32::GRAY,
                "Find proteins associated with this molecule, e.g. if it's a ligand which                 proteins it can bind to. This notably includes PDB urls"
            )
            .clicked()
        {
            *find_assoc_structs = Some(cid);
        }
    });
}

pub(in crate::ui) fn sidebar(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    ui: &mut Ui,
) {
    let edit_mode = state.volatile.operating_mode == OperatingMode::MolEditor;

    // When hidden, all that remains of the sidebar is a narrow strip with a button to show it again.
    if !state.ui.ui_vis.sidebar {
        let out = egui::Panel::left("sidebar_hidden")
            .resizable(false)
            .exact_size(SIDEBAR_HIDDEN_WIDTH)
            .show(ui, |ui| {
                if button!(ui, "▶", COLOR_ACTION, "Show the sidebar").clicked() {
                    state.ui.ui_vis.sidebar = true;
                }
            });

        updates.ui_reserved_px.0 = out.response.rect.width();
        return;
    }

    let out = egui::Panel::left("sidebar")
        .resizable(true) // let user drag the width
        .default_size(140.0)
        .size_range(60.0..=800.0)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if button!(ui, "◀", COLOR_ACTION, "Hide the sidebar").clicked() {
                    state.ui.ui_vis.sidebar = false;
                }
                ui.add_space(COL_SPACING);

                let color_open_tools = if state.peptides.is_empty() && state.ligands.is_empty() {
                    COLOR_ACTION
                } else {
                    COLOR_INACTIVE
                };

                ui.menu_button(RichText::new("File").color(color_open_tools), |ui| {
                    if ui
                        .button("Open")
                        .on_hover_text("Open a molecule, sequence electron density, trajectory, parameters file, saved quantum chemistry run, or other file from disk.")
                        .clicked()
                    {
                        state.volatile.dialogs.load.pick_multiple();
                        ui.close();
                    }

                    let in_place = in_place_save_path(state);
                    let mut save = ui
                        .add_enabled(in_place.is_some(), egui::Button::new("Save mol"))
                        .on_disabled_hover_text(
                            "The active molecule has no file to overwrite. Use Save mol as.",
                        );
                    if let Some(path) = &in_place {
                        save = save.on_hover_text(format!("Overwrite {}", path.display()));
                    }
                    if save.clicked() {
                        save_in_place(state);
                        ui.close();
                    }

                    if ui
                        .add_enabled(can_save_active(state), egui::Button::new("Save mol as"))
                        .on_hover_text("Save the active molecule or sequence to a file.")
                        .clicked()
                    {
                        save_active(state);
                        ui.close();
                    }

                    ui.separator();

                    if ui.button("Open project").clicked() {
                        state.volatile.dialogs.project_load.pick_file();
                        ui.close();
                    }

                    if ui.button("Save project").clicked() {
                        state.volatile.dialogs.project_save.save_file();
                        ui.close();
                    }
                });

                if ui
                    .button(RichText::new("Recent").color(color_open_tools))
                    .on_hover_text("Select a recently-opened file to open")
                    .clicked()
                {
                    state.ui.popup.recent_files = !state.ui.popup.recent_files;
                }
            });

            compute_caps_label(ui);

            ui.add_space(ROW_SPACING / 2.);

            if !edit_mode {
                manip_toolbar(state, scene, redraw, ui, updates);
            }

            crate::edit_history::show(state, scene, ui, redraw, updates);
            crate::region_select::show(state, scene, ui, redraw);

            ui.add_space(ROW_SPACING / 2.);
            ui.separator();
            ui.add_space(ROW_SPACING / 2.);

            // todo: Function or macro to reduce this DRY.

            if edit_mode {
                mol_editor_sidebar::db_info(state, ui);
                mol_editor_sidebar::pocket_list(state, scene, updates, ui);
            } else {
                mol_picker::mol_picker(state, scene, ui, redraw, updates);
                traj_items(state, scene, updates, ui, redraw);
                md_viewer::viewer_mol_set(state, scene, updates, ui, redraw);
            }

            ui.add_space(ROW_SPACING);

            if state.ui.ui_vis.pharmacophore_list && edit_mode {
                mol_editor_sidebar::pharmacophore_list(state, scene, updates, ui);
            }

            if edit_mode {
                mol_editor_sidebar::component_list(state, ui, &mut redraw.ligand);
            }

            // These are set by the aux buttons, which always display (regardless of the
            // Details toggle). Vars are to avoid a double borrow.
            let mut load_all_idents = false;
            let mut toggle_metadata_popup = false;
            let mut show_reactions = false;
            let mut find_assoc_structs = None; // PubChem CID to look up.

            let loading_idents = state.volatile.thread_receivers.all_idents_avail.is_some();

            let pubchem_cid = match state.active_mol() {
                Some(MolGenericRef::Small(m)) => m.idents.iter().find_map(|ident| match ident {
                    MolIdent::PubChem(cid) => Some(*cid),
                    _ => None,
                }),
                _ => None,
            };

            let active_seq = state
                .volatile
                .active_seq
                .filter(|&i| i < state.sequences.len());

            let aux_btns_type = match state.volatile.active_mol {
                Some((mol_type, _)) => Some(Some(mol_type)),
                None if active_seq.is_some() => Some(None),
                None => None,
            };

            if let Some(mol_type) = aux_btns_type {
                mol_specific_aux_btns(
                    mol_type,
                    &mut load_all_idents,
                    &mut toggle_metadata_popup,
                    &mut show_reactions,
                    &mut find_assoc_structs,
                    pubchem_cid,
                    loading_idents,
                    ui,
                );
            }

            if !edit_mode {
                // (Common, description, identifiers)
                let shown = match state.active_mol() {
                    Some(MolGenericRef::Small(m)) => {
                        Some((&m.common, None, Some(Idents::Small(&m.idents))))
                    }
                    // The same description the main panel shows, but untruncated.
                    Some(MolGenericRef::Peptide(m)) => Some((
                        &m.common,
                        m.common.metadata.get("_struct.title").map(String::as_str),
                        Some(Idents::Peptide(&m.idents)),
                    )),
                    Some(MolGenericRef::NucleicAcid(m)) => Some((&m.common, None, None)),
                    Some(MolGenericRef::Lipid(m)) => Some((&m.common, None, None)),
                    _ => None,
                };

                let edits = match shown {
                    Some((common, description, idents)) => {
                        ui.add_space(ROW_SPACING);
                        list_idents(
                            Some(&common.name),
                            Some(&common.notes),
                            description,
                            idents,
                            &common.path,
                            &state.volatile.prefs_dir,
                            ui,
                        )
                    }
                    None => IdentEdits::default(),
                };

                if (edits.name.is_some() || edits.notes.is_some())
                    && let Some(active) = state.volatile.active_mol
                {
                    crate::file_io::queue_name_notes(state, active);
                }

                if let Some(name) = edits.name
                    && let Some(mut mol) = state.active_mol_mut()
                {
                    mol.common_mut().name = name;
                    redraw.set(mol.mol_type());
                }
                if let Some(notes) = edits.notes
                    && let Some(mut mol) = state.active_mol_mut()
                {
                    mol.common_mut().notes = notes;
                }
            }

            if state.ui.ui_vis.sidebar_mol_properties && !edit_mode {
                let mut load_safety_data = false;
                if let Some(MolGenericRef::Small(mol)) = state.active_mol() {
                    let loading = state
                        .volatile
                        .thread_receivers
                        .safety_data_avail
                        .iter()
                        .any(|lookup| lookup.matches_molecule(mol));
                    load_safety_data = mol_safety_section(mol, loading, ui);
                }
                if load_safety_data
                    && let Some((MolType::Ligand, i)) = state.volatile.active_mol
                    && let Some(mol) = state.ligands.get(i)
                {
                    start_safety_data_lookup(&mut state.volatile.thread_receivers, i, mol);
                    ui.ctx().request_repaint();
                }

                // These vars are all to avoid a double borrow.
                let mut run_logp_sim = false;
                let mut run_crystal_sim = false;
                let mut run_water_sol_sim_mix = false;
                let mut run_water_sol_sim_layers = false;
                let mut run_shrinking_box = false;
                let mut new_crystal_mol = None;

                if let Some(MolGenericRef::Small(mol)) = state.active_mol() {
                    char_adme::mol_char_disp(
                        mol,
                        ui,
                        &mut run_logp_sim,
                        &mut run_crystal_sim,
                        &mut run_water_sol_sim_mix,
                        &mut run_water_sol_sim_layers,
                        &mut run_shrinking_box,
                        &mut new_crystal_mol,
                    );
                }

                if let Some(mol) = new_crystal_mol {
                    let new_i = state.ligands.len();
                    state.ligands.push(mol);

                    state.volatile.active_mol = Some((MolType::Ligand, new_i));
                    state.volatile.orbit_center = Some((MolType::Ligand, new_i));
                    redraw.ligand = true;
                }

                // Run triggers for experimental MD-based algorithms. Most of these will be changed
                // or removed.
                // ------
                // todo: RM A/RE
                md_property_runners(
                    state,
                    scene,
                    updates,
                    redraw,
                    run_logp_sim,
                    run_crystal_sim,
                    run_water_sol_sim_mix,
                    run_water_sol_sim_layers,
                    run_shrinking_box,
                    // run_water_sol_sim_layers_middle,
                );
            }

            if show_reactions {
                crate::reactions::open_for_active(state);
            }

            if let Some(cid) = find_assoc_structs {
                let already_loaded = match state.active_mol() {
                    Some(MolGenericRef::Small(m)) => !m.associated_structures.is_empty(),
                    _ => false,
                };

                if !already_loaded {
                    // todo: Don't block.
                    match pubchem::load_associated_structures(cid) {
                        Ok(data) => {
                            if let Some(MolGenericRefMut::Small(m)) = state.active_mol_mut() {
                                m.associated_structures = data;
                            }
                        }
                        Err(_) => handle_err(
                            &mut state.ui,
                            "Unable to find structures for this ligand".to_owned(),
                        ),
                    }
                }

                state.ui.popup.show_associated_structures = true;
            }

            if toggle_metadata_popup {
                state.ui.popup.metadata = match state.ui.popup.metadata {
                    Some(_) => None,
                    None => match state.volatile.active_mol {
                        Some((mol_type, i)) => Some(MetadataTarget::Mol(mol_type, i)),
                        None => active_seq.map(MetadataTarget::Seq),
                    },
                };
            }

            if load_all_idents
                && let Some((MolType::Ligand, ligand_i)) = state.volatile.active_mol
                && let Some(mol) = state.ligands.get(ligand_i)
            {
                crate::threads::start_all_idents_lookup(
                    &mut state.volatile.thread_receivers,
                    ligand_i,
                    mol.common.ident.clone(),
                    mol.idents.clone(),
                );
                handle_success(
                    &mut state.ui,
                    "Loading molecule identifiers from PubChem and ChEBI...".to_owned(),
                );
            }

            if !edit_mode
                && let Some(MolGenericRef::Peptide(mol)) = state.active_mol()
                && let Some(sifts) = &mol.sifts_mapping
            {
                label!(ui, "SIFTS Mappings", Color32::WHITE);

                for sift in sifts {
                    label!(
                        ui,
                        &format!("Accession: {}, Ident: {}", sift.accession, sift.identifier),
                        Color32::GRAY
                    );
                    for mapping in &sift.mappings {
                        // todo: Format as you wish
                        ui.horizontal(|ui| {
                            //     pub entity_id: u32,
                            //     /// PDB chain identifier (author label), e.g. `"A"`.
                            //     pub chain_id: String,
                            //     /// Internal asymmetric-unit chain ID used in mmCIF files.
                            //     pub struct_asym_id: String,
                            //     /// First residue of this segment in the **UniProt** sequence (1-based).
                            //     pub unp_start: u32,
                            //     /// Last residue of this segment in the **UniProt** sequence (1-based).
                            //     pub unp_end: u32,
                            //     /// First residue of this segment in the **PDB** structure.
                            //     pub start: SiftsResiduePosition,
                            //     /// Last residue of this segment in the **PDB** structure.
                            //     pub end: SiftsResiduePosition,
                            //     /// Sequence identity between the PDB chain and the UniProt sequence (0–1).
                            //     pub identity: f32,
                            //     /// Fraction of the UniProt sequence covered by this structure (0–1).
                            //     pub coverage: f32,

                            let summary = format!(
                                "ID: {}, Chain: {} Asym: {} Cov: {:.2}%",
                                mapping.entity_id,
                                mapping.chain_id,
                                mapping.struct_asym_id,
                                mapping.coverage
                            );

                            label!(ui, summary, Color32::GRAY);

                            ui.add_space(COL_SPACING);

                            if button!(ui, "Select", Color32::GREEN, "Select all atoms in this")
                                .clicked()
                            {
                                // todo
                            }
                        });
                    }
                    ui.add_space(ROW_SPACING);
                }
            }
        });

    updates.ui_reserved_px.0 = out.response.rect.width();
}

/// Estimated memory for loading `n_frames` frames. Colored by size.
fn traj_load_size(n_frames: usize, frame_bytes: usize, ui: &mut Ui) {
    const GB: f64 = 1e9;

    let bytes = (n_frames * frame_bytes) as f64;

    let color = if bytes >= 8. * GB {
        Color32::LIGHT_RED
    } else if bytes >= GB {
        Color32::YELLOW
    } else {
        Color32::GRAY
    };

    let hover = format!(
        "Estimated memory: {n_frames} frames × {} per frame.",
        format_bytes(frame_bytes as f64)
    );

    ui.label(RichText::new(format_bytes(bytes)).color(color))
        .on_hover_text(hover);
}

/// E.g. "20 frames", "1.5k frames", "250k frames".
fn frames_text(n: usize) -> String {
    let k = n as f32 / 1_000.;

    match n {
        1 => "1 frame".to_owned(),
        ..1_000 => format!("{n} frames"),
        ..10_000 => format!("{k:.1}k frames"),
        _ => format!("{k:.0}k frames"),
    }
}

/// Let the user view open trajectories, and possibly change frames etc from them.
fn traj_items(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    ui: &mut Ui,
    redraw: &mut RedrawFlags,
) {
    if state.trajectories.is_empty() {
        return;
    }

    ui.add_space(ROW_SPACING);

    ui.label("MD Trajectories");
    ui.separator();

    let mut close = None;
    let mut unload = None;
    // Load from disk.
    let mut load = None;
    // Set when viewing an in-memory trajectory.
    let mut snaps_loaded = false;
    let mut traj_active = None;
    let mut create_set = false;
    let active_mol_name = md_viewer::set_candidate_name(state);

    let md = &mut state.volatile.md_local;
    for (i, traj) in state.trajectories.iter_mut().enumerate() {
        highlighted_box(traj.ui_active, Color32::from_rgb(40, 55, 40)).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&traj.display_name).color(Color32::WHITE));

                // Load memory-only trajectories by replacing viewer snaps with theirs, but without
                // loading anything from disk.
                if let TrajectorySource::Memory(snaps) = &traj.source
                    && button!(
                        ui,
                        "View frames",
                        COLOR_ACTION,
                        "View all frames from this in-memory trajectory."
                    )
                    .clicked()
                {
                    if let Some(path) = &traj.run_mol_set_path {
                        md.viewer.mol_set_active = md
                            .viewer
                            .mol_sets
                            .iter()
                            .position(|set| set.path.as_ref() == Some(path));
                    }
                    md.replace_snaps(snaps.clone());
                    snaps_loaded = true;
                    traj_active = Some(i);
                }

                // todo: Allow end and start to be unbounded in UI, setting their val to None.
                num_field(&mut traj.ui_start_i, "", 60, ui);
                ui.label("-");
                num_field(&mut traj.ui_end_i, "", 60, ui);

                // Line break to keep the sidebar width under control
            });

            ui.horizontal(|ui| {
                num_field(&mut traj.ui_step, "Step", 40, ui);

                let n_load = traj.ui_frames_selected();

                if matches!(traj.source, TrajectorySource::File(_)) {
                    ui.label(frames_text(n_load));
                    traj_load_size(n_load, traj.frame_bytes, ui);
                }

                // todo: ALso check on time if that's the bounds. For now, we have index only, as a start.
                let load_clicked = matches!(traj.source, TrajectorySource::File(_)) && {
                    let disabled_reason = if n_load == 0 {
                        "No frames selected. Check the range.".to_owned()
                    } else {
                        format!(
                            "{n_load} frames selected; the max is \
                            {MAX_FRAMES_TO_ATTEMPT_LOADING}. Increase step, or narrow the range."
                        )
                    };

                    ui.add_enabled(
                        n_load > 0 && n_load <= MAX_FRAMES_TO_ATTEMPT_LOADING,
                        egui::Button::new(RichText::new("Load").color(COLOR_ACTION)),
                    )
                    .on_hover_text(
                        "Load frames from the selected indices into memory, and view them. \
                        Frees frames loaded from other trajectories.",
                    )
                    .on_disabled_hover_text(disabled_reason)
                    .clicked()
                };

                if load_clicked {
                    load = Some(i);
                }

                if traj.frames_open.is_some()
                    && matches!(traj.source, TrajectorySource::File(_))
                    && button!(
                        ui,
                        "Unload",
                        COLOR_ACTION,
                        "Free the loaded frames from memory. Keeps the trajectory open."
                    )
                    .clicked()
                {
                    unload = Some(i);
                }

                if ui
                    .button(RichText::new("❌").color(COLOR_REMOVE))
                    .on_hover_text("Close this trajectory.")
                    .clicked()
                {
                    close = Some(i);
                }
            });

            let times = if traj.has_times() {
                format!("dt: {:.3}ps, end: {:.1}ps", traj.dt, traj.end_time)
            } else {
                "no frame times".to_owned()
            };
            let txt = format!(
                "At: {}, Fr: {}, step: {:.3}, inter: {}, {times}",
                traj.num_atoms, traj.num_frames, traj.start_step, traj.save_interval_steps,
            );
            ui.label(RichText::new(txt).color(Color32::WHITE));

            // Only the viewed trajectory has frames open, and the viewer holds them.
            if let Some(slice) = &traj.frames_open {
                let n = frames_text(md.viewer.snapshots.len());
                label!(ui, format!("Loaded: {slice}, {n}"), COLOR_ACTIVE);
            }

            let set = match &traj.run_mol_set_path {
                Some(path) => md
                    .viewer
                    .mol_sets
                    .iter()
                    .find(|set| set.path.as_ref() == Some(path)),
                None => md.viewer.get_active_mol_set(),
            };
            match set {
                Some(set) => {
                    if set.atom_count == traj.num_atoms {
                        label!(
                            ui,
                            format!(
                                "Set loaded with correct atom count. {} mols",
                                set.mols.len()
                            ),
                            COLOR_ACTIVE
                        );
                    } else {
                        label!(
                            ui,
                            format!(
                                "Mol set mismatch. Set: {} atoms, traj: {}",
                                set.atom_count, traj.num_atoms
                            ),
                            Color32::YELLOW
                        );
                    }
                }
                None => {
                    ui.horizontal(|ui| {
                        label!(ui, "No mol set loaded", Color32::LIGHT_RED);

                        if let Some(name) = &active_mol_name
                            && button!(
                                ui,
                                format!("Create set from {name}"),
                                COLOR_ACTION,
                                "Create a mol set containing the active molecule, and make it \
                                the active set."
                            )
                            .clicked()
                        {
                            create_set = true;
                        }
                    });
                }
            }
        });
    }

    ui.separator();

    if let Some(i) = load {
        match view_traj(state, i, scene, updates, redraw) {
            Ok(msg) => handle_success(&mut state.ui, msg),
            Err(e) => handle_err(
                &mut state.ui,
                format!("Error loading snapshots from trajectory: {e:?}"),
            ),
        }
    }

    if let Some(i) = unload {
        unload_traj(state, i, scene, redraw, updates);
    }

    if let Some(i) = close {
        close_traj(state, i, scene, redraw, updates);
    }

    // We have this as the function calls in this branch which call state have a borrow
    // error otherwise; the flag setting is convenience.
    if snaps_loaded {
        reset_camera(state, scene, updates, VIEW_DIR_FRONT);
        viewer::draw_mols(state, scene, updates);

        redraw.set_all();

        let msg = format!(
            "Loaded {} frames into the viewer",
            state.volatile.md_local.viewer.snapshots.len()
        );
        handle_success(&mut state.ui, msg);
    }

    if let Some(i) = traj_active {
        set_viewed(&mut state.trajectories, Some(i));
    }

    if create_set {
        md_viewer::create_set_from_active_mol(state, scene, updates, redraw);
    }
}

/// todo: These are WIP; most or all will change or be removed.
fn md_property_runners(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    run_logp_sim: bool,
    run_crystal_sim: bool,
    run_water_sol_sim_mix: bool,
    run_water_sol_sim_layers: bool,
    run_shrinking_box: bool,
    // run_water_sol_sim_layers_middle: bool,
) {
    let Some(active_mol) = state.volatile.active_mol.as_ref() else {
        return;
    };
    let Some(mut mol) = state.get_small(active_mol.1).cloned() else {
        return;
    };
    mol.common = state.force_fields.amber_copy(&mol.common);

    if run_logp_sim {
        match logp::run(&mol, state, scene, updates) {
            Ok(v) => println!("LogP: sim result: {v}"),
            Err(e) => handle_err(
                &mut state.ui,
                format!("Error running the LogP simulation: {e:?}"),
            ),
        }
    }

    if run_crystal_sim {
        // todo: for testing, let the UI control this.
        match crystal::run_crystal_sim(
            &mol,
            state.to_save.md.backend,
            &state.computation_device(),
            &state.ff_param_set,
        ) {
            Ok((data, snaps)) => {
                let snaps: Vec<_> = snaps.into_iter().map(std::sync::Arc::new).collect();
                set_viewed(&mut state.trajectories, None);
                state.trajectories.push(Trajectory::new_in_memory(
                    snaps,
                    "Crystal sim".to_string(),
                    0.002, // todo?
                ));

                let mol_set = ViewerMolSet::from_mols(
                    "Crystal sim".to_string(),
                    &vec![(
                        MolType::Ligand,
                        mol.common.clone(),
                        data.md_properties.as_ref().unwrap().copy_count,
                    )],
                );
                state.volatile.md_local.viewer.mol_sets.push(mol_set);
                state.volatile.md_local.viewer.mol_set_active =
                    Some(state.volatile.md_local.viewer.mol_sets.len() - 1);

                println!("Crystal sim result: {data:?}");
            }
            Err(e) => handle_err(
                &mut state.ui,
                format!("Error running the crystal simulation: {e:?}"),
            ),
        }
    }

    if run_water_sol_sim_mix {
        match water_sol::run_sol_sim(
            &mol,
            state.to_save.md.backend, // todo: for testing, let the UI control this.
            &state.computation_device(),
            &state.ff_param_set,
        ) {
            Ok((data, snaps)) => {
                let water_count = if data.water_molecule_count > 0 {
                    data.water_molecule_count
                } else {
                    snaps
                        .last()
                        .map(|snap| snap.water_o_posits.len())
                        .unwrap_or_default()
                };

                let snaps: Vec<_> = snaps.into_iter().map(std::sync::Arc::new).collect();
                set_viewed(&mut state.trajectories, None);
                state.trajectories.push(Trajectory::new_in_memory(
                    snaps.clone(),
                    "Water sol sim".to_string(),
                    0.002, // todo?
                ));

                let viewer_mols = vec![(FfMolType::SmallOrganic, &mol.common, 1)];
                state
                    .volatile
                    .md_local
                    .viewer
                    .add_mol_set(&viewer_mols, water_count);

                let set_i = state
                    .volatile
                    .md_local
                    .viewer
                    .mol_sets
                    .len()
                    .saturating_sub(1);
                if let Some(set) = state.volatile.md_local.viewer.mol_sets.get_mut(set_i) {
                    set.name = "Water sol sim".to_string();
                }
                state.volatile.md_local.viewer.mol_set_active = Some(set_i);
                state.volatile.md_local.replace_snaps(snaps);
                state.trajectories.last_mut().unwrap().ui_active = true;
                viewer::draw_mols(state, scene, updates);
                redraw.set_all();

                let hydration_text = format!("{:.3} kcal/mol", data.hyd_free_energy);

                handle_success(
                    &mut state.ui,
                    format!(
                        "Water solvation complete. Hydration dG: {hydration_text}; affinity score: {:.3}",
                        data.md_water_affinity_score
                    ),
                );

                println!("\n\nWater sol sim result: {data:?}\n---\n");
                println!(
                    "Free en: alch en: {:?}, al sem: {:?}, hyd free en: {:?}, hyd sem: {:?}",
                    data.alch_decoupling_free_energy,
                    data.alch_decoupling_free_energy_sem,
                    data.hyd_free_energy,
                    data.hyd_free_energy_sem
                );
            }
            Err(e) => handle_err(
                &mut state.ui,
                format!("Error running the water solubility simulation: {e:?}"),
            ),
        }
    }

    if run_water_sol_sim_layers {
        match water_sol_mix::run_boundary_layer_sol_sim(
            &mol,
            state.to_save.md.backend,
            &state.computation_device(),
            &state.ff_param_set,
        ) {
            Ok((data, snaps)) => {
                let water_count = snaps
                    .last()
                    .map(|snap| snap.water_o_posits.len())
                    .unwrap_or_default();

                let snaps: Vec<_> = snaps.into_iter().map(std::sync::Arc::new).collect();
                set_viewed(&mut state.trajectories, None);
                state.trajectories.push(Trajectory::new_in_memory(
                    snaps.clone(),
                    "Water/solute layer sim".to_string(),
                    0.002,
                ));

                let viewer_mols =
                    vec![(FfMolType::SmallOrganic, &mol.common, data.solute_copy_count)];
                state
                    .volatile
                    .md_local
                    .viewer
                    .add_mol_set(&viewer_mols, water_count);

                let set_i = state
                    .volatile
                    .md_local
                    .viewer
                    .mol_sets
                    .len()
                    .saturating_sub(1);
                if let Some(set) = state.volatile.md_local.viewer.mol_sets.get_mut(set_i) {
                    set.name = "Water/solute layer sim".to_string();
                }
                state.volatile.md_local.viewer.mol_set_active = Some(set_i);
                state.volatile.md_local.replace_snaps(snaps);
                state.trajectories.last_mut().unwrap().ui_active = true;
                viewer::draw_mols(state, scene, updates);
                redraw.set_all();

                handle_success(
                    &mut state.ui,
                    format!(
                        "Boundary-layer simulation complete. {} solute copies, {} waters loaded, box {:.1} x {:.1} x {:.1} A, slabs {:.1}/{:.1} A over {:.0} A2.",
                        data.solute_copy_count,
                        water_count,
                        data.box_extent_a.x,
                        data.box_extent_a.y,
                        data.box_extent_a.z,
                        data.solute_layer_depth_a,
                        data.water_layer_depth_a,
                        data.interface_area_a2,
                    ),
                );

                println!("\n\nWater/solute layer sim result: {data:?}\n---\n");
            }
            Err(e) => handle_err(
                &mut state.ui,
                format!("Error running the water/solute layer simulation: {e:?}"),
            ),
        }
    }

    if run_shrinking_box {
        // sol_shrinking_box::runner::run_on_select_mols(&state.computation_device(), &state.ff_param_set);

        match sol_shrinking_box::run_shrinking_box_sim(
            &mol,
            // sol_shrinking_box::ShrinkingBoxMode::HomogeneousMix,
            sol_shrinking_box::ShrinkingBoxMode::WaterSoluteLayers,
            state.to_save.md.backend,
            &state.computation_device(),
            &state.ff_param_set,
        ) {
            Ok((data, snaps, playback_mols)) => {
                let water_count = snaps
                    .last()
                    .map(|snap| snap.water_o_posits.len())
                    .unwrap_or(data.water_molecule_count);

                let snaps: Vec<_> = snaps.into_iter().map(std::sync::Arc::new).collect();
                set_viewed(&mut state.trajectories, None);
                state.trajectories.push(Trajectory::new_in_memory(
                    snaps.clone(),
                    "Shrinking box sim".to_string(),
                    0.002,
                ));

                let viewer_mols = playback_mols
                    .iter()
                    .map(|mol| (mol.mol_type, &mol.mol, mol.count))
                    .collect::<Vec<_>>();

                state
                    .volatile
                    .md_local
                    .viewer
                    .add_mol_set(&viewer_mols, water_count);

                let set_i = state
                    .volatile
                    .md_local
                    .viewer
                    .mol_sets
                    .len()
                    .saturating_sub(1);

                if let Some(set) = state.volatile.md_local.viewer.mol_sets.get_mut(set_i) {
                    set.name = "Shrinking box sim".to_string();
                }

                state.volatile.md_local.viewer.mol_set_active = Some(set_i);
                state.volatile.md_local.replace_snaps(snaps);
                state.trajectories.last_mut().unwrap().ui_active = true;

                viewer::draw_mols(state, scene, updates);
                redraw.set_all();

                handle_success(
                    &mut state.ui,
                    format!(
                        "Shrinking-box simulation complete. | Sol est: {:.4} BH: {:.4} |, {} solute copies, {} waters, density {:.3} g/cm3, solubility {:.3}, box {:.1} -> {:.1} A.",
                        data.solubility_estimate,
                        data.solubility_estimate_barnes_hut,
                        data.solute_copy_count,
                        water_count,
                        data.density_g_cm3,
                        data.solubility_estimate,
                        data.initial_box_extent_a.x,
                        data.final_box_extent_a.x,
                    ),
                );

                println!("\n\nShrinking box sim result: {data:?}\n---\n");
            }
            Err(e) => handle_err(
                &mut state.ui,
                format!("Error running the shrinking-box simulation: {e:?}"),
            ),
        }
    }
}
