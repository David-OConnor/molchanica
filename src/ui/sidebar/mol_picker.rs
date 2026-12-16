use std::{any::Any, sync::Arc};

use bio_files::md_params::ForceFieldParams;
use egui::{Color32, ComboBox, Id, Response, RichText, Sense, Slider, Stroke, TextEdit, Ui, vec2};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{
    MolGenericRef, MolType,
    common::{MolVisibility, MoleculeCommon},
    lipid::MoleculeLipid,
    nucleic_acid::{MoleculeNucleicAcid, NucleicAcidType},
    small::{MoleculeSmall, idents_from_metadata},
};
use na_seq::SeqType;

use crate::{
    button,
    cam::move_cam_to_mol_front,
    file_io::managed_mols::reset_mol2_type_metadata,
    label, mol_manip,
    reflection::frame_map,
    selection::Selection,
    state::{MolPickerState, MolSort, PickerKind, State},
    ui::{
        COL_SPACING, COLOR_ACTIVE, COLOR_ACTIVE_RADIO, COLOR_INACTIVE, COLOR_REMOVE,
        highlighted_box,
        misc::{active_color, opacity_slider},
        popup::pharmacophore,
        sidebar,
    },
    util::{RedrawFlags, close_mol, handle_err, handle_success, orbit_center},
};

/// Molecule types shown in the picker, in their default order.
const PICKER_KINDS: [PickerKind; 6] = [
    PickerKind::Molecule(MolType::Peptide),
    PickerKind::Molecule(MolType::Ligand),
    PickerKind::Topology,
    PickerKind::Molecule(MolType::Lipid),
    PickerKind::Molecule(MolType::NucleicAcid),
    PickerKind::Molecule(MolType::Pocket),
];

const SORTS: [(MolSort, &str); 10] = [
    (MolSort::Manual, "Manual"),
    (MolSort::Name, "Name"),
    (MolSort::Type, "Type"),
    (MolSort::AtomCount, "Atom count"),
    (MolSort::Weight, "Weight"),
    // (MolSort::LogP, "LogP"),
    (MolSort::Tpsa, "TPSA"),
    (MolSort::Rings, "Rings"),
    (MolSort::RotatableBonds, "Rot. bonds"),
    (MolSort::HBondDonors, "H donors"),
    (MolSort::HBondAcceptors, "H acceptors"),
];

/// Width of a row's drag handle. Sequence rows, which have none, pad by this to stay aligned.
const DRAG_HANDLE_WIDTH: f32 = 8.;

/// The eye button's color when its molecule is dimmed.
const COLOR_DIMMED: Color32 = Color32::from_rgb(70, 130, 70);

/// The active row's background, for rows other than molecules.
const COLOR_ROW_OTHER: Color32 = Color32::from_rgb(40, 45, 60);

/// Width of the type-indicator letter at the start of each row; fixed, so names line up.
const TYPE_INDICATOR_WIDTH: f32 = 12.;

// Colors identifying molecule (or other file) types in the UI. Also used by the
// recent-files popup.
const COLOR_TYPE_PEPTIDE: Color32 = Color32::from_rgb(110, 170, 255);
const COLOR_TYPE_LIGAND: Color32 = Color32::from_rgb(110, 220, 120);
const COLOR_TYPE_LIPID: Color32 = Color32::from_rgb(240, 200, 80);
const COLOR_TYPE_NUCLEIC_ACID: Color32 = Color32::from_rgb(235, 110, 215);
const COLOR_TYPE_POCKET: Color32 = Color32::from_rgb(245, 140, 80);
const COLOR_TYPE_WATER: Color32 = Color32::from_rgb(100, 210, 230);
pub(crate) const COLOR_TYPE_SEQ: Color32 = Color32::from_rgb(180, 150, 255);
pub(crate) const COLOR_TYPE_DENSITY_MAP: Color32 = Color32::from_rgb(65, 220, 220);

/// The color of a row's type indicator, by molecule type.
pub(crate) fn mol_type_color(mol_type: MolType) -> Color32 {
    match mol_type {
        MolType::Peptide => COLOR_TYPE_PEPTIDE,
        MolType::Ligand => COLOR_TYPE_LIGAND,
        MolType::Lipid => COLOR_TYPE_LIPID,
        MolType::NucleicAcid => COLOR_TYPE_NUCLEIC_ACID,
        MolType::Pocket => COLOR_TYPE_POCKET,
        MolType::Water => COLOR_TYPE_WATER,
    }
}

/// An indicator so users can quickly tell what type of molecule (or non-molecule file like
/// sequence) a row is: A bold, colored letter in a fixed-width slot.
fn type_indicator(
    ui: &mut Ui,
    letter: char,
    color: Color32,
    hover_text: &str,
    clickable: bool,
) -> Response {
    let size = vec2(TYPE_INDICATOR_WIDTH, ui.spacing().interact_size.y);
    let mut label = egui::Label::new(RichText::new(letter).color(color).strong());
    if clickable {
        label = label.selectable(false).sense(Sense::click());
    }

    ui.add_sized(size, label).on_hover_text(hover_text)
}

/// The drag-and-drop payload of a molecule row being rearranged.
pub(super) struct DraggedMol(pub PickerKind, pub usize);

/// For a molecule or sequence row's select button: the name, truncated if long, and its hover
/// text. When truncated, the hover text starts with the full name.
fn picker_name(name: &str, help: &str) -> (String, String) {
    const MAX_NAME_LEN: usize = 30;

    if name.chars().count() > MAX_NAME_LEN {
        let truncated: String = name.chars().take(MAX_NAME_LEN - 1).collect();
        (format!("{truncated}…"), format!("{name}\n\n{help}"))
    } else {
        (name.to_owned(), help.to_owned())
    }
}

/// Actions requested by picker rows. Applied after all rows are drawn; avoids borrow errors.
#[derive(Default)]
struct PickerActions {
    capture: Option<(usize, Option<usize>)>,
    recenter_orbit: bool,
    close: Option<(MolType, usize)>,
    convert: Option<(MolType, usize, ConversionTarget)>,
    cam_to: Option<(MolType, usize)>,
    #[cfg(feature = "sonification")]
    audio_action: Option<AudioAction>,
}

#[derive(Clone, Copy)]
enum ConversionTarget {
    Small,
    Lipid,
    NucleicAcid(NucleicAcidType),
}

fn conversion_menu(
    ui: &mut Ui,
    mol_type: MolType,
    na_type: Option<NucleicAcidType>,
) -> Option<ConversionTarget> {
    if mol_type != MolType::Ligand && ui.button("Convert to Small Molecule").clicked() {
        return Some(ConversionTarget::Small);
    }
    if mol_type != MolType::Lipid && ui.button("Convert to Lipid").clicked() {
        return Some(ConversionTarget::Lipid);
    }

    ui.menu_button("Convert to Nucleic Acid", |ui| {
        for (subtype, label) in [
            (NucleicAcidType::Dna, "Convert to DNA"),
            (NucleicAcidType::Rna, "Convert to RNA"),
        ] {
            if ui
                .add_enabled(na_type != Some(subtype), egui::Button::new(label))
                .clicked()
            {
                return Some(ConversionTarget::NucleicAcid(subtype));
            }
        }

        None
    })
    .inner
    .flatten()
}

/// A grip to drag a row by, to rearrange the rows. `payload` identifies the row when dropped.
pub(crate) fn drag_handle<P: Any + Send + Sync>(ui: &mut Ui, id: Id, payload: P, hover_text: &str) {
    ui.dnd_drag_source(id, payload, |ui| {
        let size = vec2(DRAG_HANDLE_WIDTH, ui.spacing().interact_size.y);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());

        // A 2x3 grid of dots.
        for x in [-2., 2.] {
            for y in [-4., 0., 4.] {
                ui.painter()
                    .circle_filled(rect.center() + vec2(x, y), 1., Color32::GRAY);
            }
        }
    })
    .response
    .on_hover_text(hover_text);
}

/// Marks where a row dragged onto `row` will go. On release, returns the dragged row's payload,
/// and whether to place it after `row`.
pub(crate) fn row_drop<P: Any + Send + Sync>(ui: &Ui, row: &Response) -> Option<(Arc<P>, bool)> {
    row.dnd_hover_payload::<P>()?;
    let pointer = ui.ctx().pointer_interact_pos()?;

    let after = pointer.y > row.rect.center().y;
    let y = if after {
        row.rect.bottom()
    } else {
        row.rect.top()
    };
    ui.painter()
        .hline(row.rect.x_range(), y, Stroke::new(2., COLOR_ACTIVE));

    row.dnd_release_payload::<P>()
        .map(|payload| (payload, after))
}

/// A row's state and labels, for `picker_row`.
pub(crate) struct RowInfo<'a> {
    pub active: bool,
    pub type_letter: char,
    pub type_color: Color32,
    /// The type indicator's hover text.
    pub type_name: &'a str,
    pub name: &'a str,
    /// The name button's hover text.
    pub help: &'a str,
    pub close_help: &'a str,
}

/// Where `picker_row` asks for content.
pub(crate) enum RowPart {
    /// Buttons between the name and the close button, placed right to left.
    Buttons,
    /// Below the name, e.g. details and settings.
    Body,
}

/// Name button clicks in a row.
pub(crate) struct RowClicks {
    pub select: bool,
    pub close: bool,
}

/// A row styled like the molecule rows: drag handle, type indicator, name button to select, and
/// close button. Returns the row's response, for dropping dragged rows onto.
pub(crate) fn picker_row<P: Any + Send + Sync>(
    ui: &mut Ui,
    info: RowInfo,
    (drag_id, payload, drag_help): (Id, P, &str),
    mut content: impl FnMut(&mut Ui, RowPart),
) -> (Response, RowClicks) {
    let mut clicks = RowClicks {
        select: false,
        close: false,
    };

    let row = highlighted_box(info.active, COLOR_ROW_OTHER).show(ui, |ui| {
        ui.horizontal(|ui| {
            drag_handle(ui, drag_id, payload, drag_help);
            type_indicator(ui, info.type_letter, info.type_color, info.type_name, false);

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(COL_SPACING / 2.);
                clicks.close = close_button(ui, info.close_help);

                content(ui, RowPart::Buttons);

                let name_btn = name_button(ui, info.name, info.help, info.active);
                clicks.select = name_btn.clicked();
                clicks.close |= name_btn.middle_clicked();
            });
        });

        content(ui, RowPart::Body);

        ui.separator();
    });

    (row.response, clicks)
}

fn close_button(ui: &mut Ui, hover_text: &str) -> bool {
    ui.button(RichText::new("❌").color(COLOR_REMOVE))
        .on_hover_text(hover_text)
        .clicked()
}

/// Fills the row's remaining width. Truncates long names.
pub(super) fn name_button(ui: &mut Ui, name: &str, help: &str, active: bool) -> Response {
    let color = if active {
        COLOR_ACTIVE_RADIO
    } else {
        COLOR_INACTIVE
    };

    let row_h = ui.spacing().interact_size.y;
    let (name_disp, help_text) = picker_name(name, help);

    ui.add_sized(
        vec2(ui.available_width(), row_h),
        egui::Button::new(RichText::new(name_disp).color(color)).truncate(),
    )
    .on_hover_text(help_text)
}

pub(super) fn capture_menu(
    ui: &mut Ui,
    ligand: usize,
    sets: &[mol_defs::molecules::small::MoleculeSmallTopology],
) -> Option<(usize, Option<usize>)> {
    let mut target = None;
    ui.menu_button("Capture conformation", |ui| {
        if ui.button("New conformer set").clicked() {
            target = Some((ligand, None));
            ui.close();
        }
        for (i, set) in sets.iter().enumerate() {
            let name = set.name.as_deref().unwrap_or("Unnamed set");
            if ui.button(format!("Add to {name}")).clicked() {
                target = Some((ligand, Some(i)));
                ui.close();
            }
        }
    })
    .response
    .on_hover_text("Store the current pose, hydrogens, and bonds.");

    target
}

/// Right-to-left scene controls. Returns whether to frame the molecule.
pub(super) fn scene_buttons(
    ui: &mut Ui,
    visibility: &mut MolVisibility,
    md: Option<&mut Option<usize>>,
) -> bool {
    if let Some(md) = md {
        if let Some(copies) = md {
            sidebar::md_copies_field(copies, ui);
        }

        let color = if md.is_some() {
            COLOR_ACTIVE
        } else {
            COLOR_INACTIVE
        };
        if ui
            .button(RichText::new("MD").color(color))
            .on_hover_text("Include this molecule in molecular dynamics or quantum chemistry.")
            .clicked()
        {
            *md = if md.is_some() { None } else { Some(1) };
        }
    }

    let (color, label) = match visibility {
        MolVisibility::Visible => (COLOR_ACTIVE, "Visible"),
        MolVisibility::Dimmed => (COLOR_DIMMED, "Dimmed"),
        MolVisibility::Hidden => (COLOR_INACTIVE, "Hidden"),
    };
    if ui
        .button(RichText::new("👁").color(color))
        .on_hover_text(format!("{label}. Cycle visibility."))
        .clicked()
    {
        *visibility = visibility.next();
    }

    ui.button("Cam")
        .on_hover_text("Frame this molecule.")
        .clicked()
}

/// This displays a single molecule, for selection as the active molecule, and
/// a limited set of information and functionality. A list of these is displayed for
/// open molecules. Returns the row's response, for dropping dragged rows onto.
fn mol_picker_one(
    state: &mut State,
    ui: &mut Ui,
    redraw: &mut RedrawFlags,
    mol_type: MolType,
    i_mol: usize,
    actions: &mut PickerActions,
) -> Option<Response> {
    let na_type = (mol_type == MolType::NucleicAcid).then(|| state.nucleic_acids[i_mol].na_type);

    // Idents, characterization, and pharmacophore are for small mols only.
    let (mol, idents, mol_char, pharmacophore) = match mol_type {
        MolType::Peptide => (&mut state.peptides[i_mol].common, None, None, None),
        MolType::Ligand => {
            let m = &mut state.ligands[i_mol];
            let char = m.characterization.as_ref();
            (&mut m.common, Some(&m.idents), char, Some(&m.pharmacophore))
        }
        MolType::Lipid => (&mut state.lipids[i_mol].common, None, None, None),
        MolType::NucleicAcid => (&mut state.nucleic_acids[i_mol].common, None, None, None),
        MolType::Pocket => (&mut state.pockets[i_mol].common, None, None, None),
        MolType::Water => return None,
    };

    let active = state.volatile.active_mol == Some((mol_type, i_mol));

    let row = highlighted_box(active, Color32::from_rgb(55, 40, 40)).show(ui, |ui| {
        ui.horizontal(|ui| {
            drag_handle(
                ui,
                Id::unique(("mol_picker_drag", mol_type as u8, i_mol)),
                DraggedMol(PickerKind::Molecule(mol_type), i_mol),
                "Drag up or down to rearrange molecules.",
            );

            // Placed left-to-right, before the right-to-left controls; the name button
            // fills the remaining width, so anything after it overflows onto the handle.
            let type_name = mol_type.to_string();
            let letter = type_name.chars().next().unwrap();
            let can_convert = matches!(
                mol_type,
                MolType::Ligand | MolType::Lipid | MolType::NucleicAcid
            );
            let mut hover_text = match na_type {
                Some(na_type) => format!("{type_name} ({na_type})"),
                None => type_name,
            };
            if can_convert {
                hover_text.push_str(". Right-click to change the molecule type.");
            }

            let indicator = type_indicator(
                ui,
                letter,
                mol_type_color(mol_type),
                &hover_text,
                can_convert,
            );
            if can_convert {
                indicator.context_menu(|ui| {
                    if let Some(target) = conversion_menu(ui, mol_type, na_type) {
                        actions.convert = Some((mol_type, i_mol, target));
                        ui.close();
                    }
                });
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(COL_SPACING / 2.);
                if close_button(ui, "(Hotkey: Delete) Close this molecule.") {
                    actions.close = Some((mol_type, i_mol));
                }

                let previous = mol.visibility;
                if scene_buttons(
                    ui,
                    &mut mol.visibility,
                    (mol_type != MolType::Pocket).then_some(&mut mol.selected_for_md),
                ) {
                    actions.cam_to = Some((mol_type, i_mol));
                }
                if previous != mol.visibility {
                    redraw.set(mol_type);
                }

                {
                    let sel_btn = name_button(
                        ui,
                        &mol.name(idents),
                        "Make this molecule the active / selected one. Middle click to close it.",
                        active,
                    );

                    if sel_btn.clicked() {
                        if active && state.volatile.active_mol.is_some() {
                            state.volatile.active_mol = None;
                        } else {
                            state.volatile.active_mol = Some((mol_type, i_mol));
                            state.volatile.orbit_center = state.volatile.active_mol;

                            actions.recenter_orbit = true;
                        }

                        redraw.set(mol_type); // To reflect the change in thickness, color etc.
                    }

                    if sel_btn.middle_clicked() {
                        actions.close = Some((mol_type, i_mol));
                    }
                }
            });
        });

        if active
            && mol_type == MolType::Ligand
            && let Some(capture) = capture_menu(ui, i_mol, &state.small_mol_topologies)
        {
            actions.capture = Some(capture);
        }

        if state.ui.ui_vis.mol_picker_details {
            if let Some(char) = mol_char {
                let color_details = if active {
                    Color32::WHITE
                } else {
                    Color32::GRAY
                };

                label!(ui, char.to_string().trim(), color_details);
            }

            if let Some(pm) = pharmacophore
                && !pm.features.is_empty()
            {
                let (popup, ph_state) = (&mut state.ui.popup, &mut state.pharmacophore);
                pharmacophore::pharmacophore_summary(pm, i_mol, popup, ph_state, ui);
            }

            #[cfg(feature = "sonification")]
            {
                let playing_this_mol = state
                    .volatile
                    .playing_audio
                    .as_ref()
                    .is_some_and(|audio| audio.is_for(mol_type, i_mol));

                let (text, color, hover_text) = if playing_this_mol {
                    ("Pause", COLOR_ACTIVE, "Stop sonifying this molecule.")
                } else {
                    (
                        "Play",
                        crate::ui::COLOR_ACTION,
                        "Sonify this molecule using its force-field bond-stretching parameters.",
                    )
                };

                if mol_type != MolType::Pocket
                    && ui
                        .button(RichText::new(text).color(color))
                        .on_hover_text(hover_text)
                        .clicked()
                {
                    actions.audio_action = Some(AudioAction::Toggle(mol_type, i_mol));
                }
            }
        }

        ui.separator();
    });

    Some(row.response)
}

fn convert_molecule(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    (old_type, old_i, target): (MolType, usize, ConversionTarget),
) {
    if let (MolType::NucleicAcid, ConversionTarget::NucleicAcid(na_type)) = (old_type, target) {
        state.nucleic_acids[old_i].na_type = na_type;
        #[cfg(feature = "sonification")]
        if state.volatile.is_playing_audio_for(old_type, old_i) {
            state.volatile.playing_audio = None;
        }
        redraw.na = true;

        return;
    }

    mol_manip::end_transform(state, scene, false, redraw, updates);

    let (mut common, residues) = match old_type {
        MolType::Ligand => {
            let mol = state.ligands.remove(old_i);
            (mol.common, Vec::new())
        }
        MolType::Lipid => {
            let mol = state.lipids.remove(old_i);
            (mol.common, mol.residues)
        }
        MolType::NucleicAcid => {
            let mol = state.nucleic_acids.remove(old_i);
            (mol.common, mol.residues)
        }
        _ => return,
    };
    state.volatile.mol_manip.removed_molecule(old_type, old_i);
    common.copy_for_md = None;
    common.entity_i_range = None;

    let new_id = match target {
        ConversionTarget::Small => {
            reset_mol2_type_metadata(&mut common, MolType::Ligand);
            let idents = idents_from_metadata(&common.ident, &common.metadata);
            state.ligands.push(MoleculeSmall {
                common,
                idents,
                ..Default::default()
            });
            (MolType::Ligand, state.ligands.len() - 1)
        }
        ConversionTarget::Lipid => {
            reset_mol2_type_metadata(&mut common, MolType::Lipid);
            let mut mol = MoleculeLipid {
                common,
                residues,
                ..Default::default()
            };
            mol.populate_db_ids();
            state.lipids.push(mol);
            (MolType::Lipid, state.lipids.len() - 1)
        }
        ConversionTarget::NucleicAcid(na_type) => {
            reset_mol2_type_metadata(&mut common, MolType::NucleicAcid);
            state.nucleic_acids.push(MoleculeNucleicAcid {
                common,
                na_type,
                residues,
                ..Default::default()
            });
            (MolType::NucleicAcid, state.nucleic_acids.len() - 1)
        }
    };

    let reindex = |(mol_type, i)| {
        if mol_type != old_type {
            (mol_type, i)
        } else if i == old_i {
            new_id
        } else {
            (mol_type, i - usize::from(i > old_i))
        }
    };
    for id in &mut state.ui.mol_picker.order {
        if let (PickerKind::Molecule(kind), i) = *id {
            let (kind, i) = reindex((kind, i));
            *id = (PickerKind::Molecule(kind), i);
        }
    }
    state.volatile.active_mol = state.volatile.active_mol.map(reindex);
    state.volatile.orbit_center = state.volatile.orbit_center.map(reindex);

    if old_type == MolType::Ligand {
        state.ui.mol_picker.remove_ligand_link(old_i);
        state.ui.binding.on_close(old_type, old_i);
        for mol in &mut state.ligands {
            mol.common.copy_for_md = mol
                .common
                .copy_for_md
                .filter(|&parent| parent != old_i)
                .map(|parent| reindex((old_type, parent)).1);
        }

        state.ui.join_ligand = None;
        let pending = &mut state.volatile.thread_receivers;
        pending.all_idents_avail = pending.all_idents_avail.take().and_then(|(i, ident, rx)| {
            (i != old_i).then_some((reindex((old_type, i)).1, ident, rx))
        });
        pending.therapeutic_properties_avail = None;
        pending.amber_geostd_data_avail = None;
        redraw.pocket = true;
    }

    #[cfg(feature = "sonification")]
    state
        .volatile
        .update_playing_audio_after_close(old_type, old_i);

    redraw.set_from_sel(&state.ui.selection);
    state.ui.selection = Selection::None;
    redraw.set(old_type);
    redraw.set(new_id.0);

    if let Some(center) = scene.input_settings.control_scheme.orbit_center_mut() {
        *center = orbit_center(state);
    }
}

/// The open project's name and file, with save and close buttons. Above the molecule rows.
fn project_row(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    ui: &mut Ui,
) {
    let Some(project) = &mut state.project else {
        return;
    };

    let mut save = false;
    let mut close = false;

    egui::Frame::new()
        .fill(COLOR_ROW_OTHER)
        .corner_radius(2)
        .inner_margin(2)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(COL_SPACING / 2.);
                    close = close_button(ui, "Close this project, and everything open.");

                    save = ui
                        .button(RichText::new("Save").color(crate::ui::COLOR_ACTION))
                        .on_hover_text("Save the project to its file.")
                        .clicked();

                    let hint = project.file_stem();
                    ui.add(
                        TextEdit::singleline(&mut project.name)
                            .hint_text(hint)
                            .desired_width(ui.available_width()),
                    )
                    .on_hover_text("Project name. Saved with the project.");
                });
            });

            let file = project
                .path
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_default();

            ui.add(
                egui::Label::new(RichText::new(format!("Project · {file}")).color(Color32::GRAY))
                    .truncate(),
            )
            .on_hover_text(project.path.display().to_string());
        });

    ui.add_space(COL_SPACING / 4.);

    if save {
        let path = project.path.clone();
        match crate::project::save(state, scene, &path) {
            Ok(()) => handle_success(&mut state.ui, format!("Saved project: {}", path.display())),
            Err(e) => handle_err(&mut state.ui, format!("Error saving project: {e}")),
        }
    }

    if close && let Err(e) = crate::project::close(state, scene, redraw, updates) {
        handle_err(&mut state.ui, format!("Error closing project: {e}"));
    }
}

/// Search, molecule type filters, and sorting, above the molecule rows.
fn mol_picker_toolbar(p: &mut MolPickerState, present: &[PickerKind], ui: &mut Ui) {
    // Left-to-right, so the sort stays on the search row when there's room, and wraps otherwise.
    // (A nested right-to-left layout here claims the full row width.)
    ui.horizontal_wrapped(|ui| {
        ui.add(
            TextEdit::singleline(&mut p.search)
                .hint_text("Search names, idents, files")
                .desired_width(ui.available_width().min(200.)),
        );

        if !p.search.is_empty()
            && button!(ui, "❌", Color32::LIGHT_RED, "Clear the search.").clicked()
        {
            p.search.clear();
        }

        ui.add_space(COL_SPACING / 2.);

        // Type filters are only useful with several types open, but stay up while any type is
        // hidden, so it can be shown again.
        if present.len() >= 2 || present.iter().any(|t| p.hidden_types.contains(t)) {
            for &t in present {
                let hidden = p.hidden_types.contains(&t);
                let color = if hidden { COLOR_INACTIVE } else { COLOR_ACTIVE };

                if button!(
                    ui,
                    t.to_string(),
                    color,
                    "Show or hide molecules of this type."
                )
                .clicked()
                {
                    if hidden {
                        p.hidden_types.retain(|&h| h != t);
                    } else {
                        p.hidden_types.push(t);
                    }
                }
            }

            ui.add_space(COL_SPACING / 2.);
        }

        let sort_label = SORTS
            .iter()
            .find(|(s, _)| *s == p.sort)
            .map_or("", |(_, l)| *l);

        ComboBox::from_id_salt("mol_picker_sort")
            .selected_text(format!("Sort: {sort_label}"))
            .show_ui(ui, |ui| {
                for (sort, label) in SORTS {
                    ui.selectable_value(&mut p.sort, sort, label);
                }
            })
            .response
            .on_hover_text(
                "Sort molecules. Characterization-based sorts (LogP etc) apply to small \
                molecules; others are placed last. Drag a molecule to rearrange manually.",
            );

        if p.sort != MolSort::Manual {
            let (text, help) = if p.sort_descending {
                ("⬇", "Sorted descending. Click to sort ascending.")
            } else {
                ("⬆", "Sorted ascending. Click to sort descending.")
            };

            if button!(ui, text, COLOR_INACTIVE, help).clicked() {
                p.sort_descending = !p.sort_descending;
            }
        }
    });
}

/// Updates the manual order for molecules opened or closed since the last frame. New molecules
/// go after the last one of their type (or an earlier type), as they would in the default order.
fn sync_order(order: &mut Vec<(PickerKind, usize)>, counts: &[(PickerKind, usize)]) {
    let count = |t: PickerKind| counts.iter().find(|c| c.0 == t).map_or(0, |c| c.1);
    order.retain(|&(t, i)| i < count(t));

    if order.len() == counts.iter().map(|c| c.1).sum::<usize>() {
        return;
    }

    let rank = |t: PickerKind| PICKER_KINDS.iter().position(|&t2| t2 == t);

    for &(mol_type, count) in counts {
        for i in 0..count {
            if order.contains(&(mol_type, i)) {
                continue;
            }

            let pos = order
                .iter()
                .rposition(|&(t, _)| rank(t) <= rank(mol_type))
                .map_or(0, |p| p + 1);

            order.insert(pos, (mol_type, i));
        }
    }
}

/// Whether the molecule's name, filename, or any of its identifiers contain the query.
/// `query` must be lowercase.
fn matches_search(state: &State, (kind, i): (PickerKind, usize), query: &str) -> bool {
    let PickerKind::Molecule(mol_type) = kind else {
        let set = &state.small_mol_topologies[i];
        return set
            .name
            .as_deref()
            .unwrap_or("Unnamed set")
            .to_lowercase()
            .contains(query)
            || set
                .conformers()
                .iter()
                .any(|c| c.name.to_lowercase().contains(query));
    };

    let Some(mol) = state.get_mol(mol_type, i) else {
        return false;
    };

    let c = mol.common();
    let mut fields = vec![c.ident.clone(), c.filename.clone()];
    fields.extend(c.name.clone());

    match mol {
        MolGenericRef::Small(m) => fields.extend(m.idents.iter().map(|id| id.ident_inner())),
        MolGenericRef::Peptide(m) => fields.extend(m.idents.iter().map(|id| id.ident_inner())),
        MolGenericRef::Lipid(m) => {
            fields.extend([&m.common_name, &m.lmsd_id, &m.hmdb_id, &m.kegg_id].map(String::clone))
        }
        _ => (),
    }

    fields.iter().any(|f| f.to_lowercase().contains(query))
}

/// A molecule's value for numerical sorts. `None` if it has none, e.g. for characterization-based
/// sorts on molecules other than small ones.
fn sort_val(state: &State, (kind, i): (PickerKind, usize), sort: MolSort) -> Option<f32> {
    if sort == MolSort::Type {
        return PICKER_KINDS
            .iter()
            .position(|&k| k == kind)
            .map(|n| n as f32);
    }
    let PickerKind::Molecule(mol_type) = kind else {
        return (sort == MolSort::AtomCount)
            .then(|| state.small_mol_topologies[i].heavy_atoms().len() as f32);
    };

    let mol = state.get_mol(mol_type, i)?;
    let c = mol.common();

    let char = match &mol {
        MolGenericRef::Small(m) => m.characterization.as_ref(),
        _ => None,
    };

    Some(match sort {
        MolSort::AtomCount => c.atoms.len() as f32,
        MolSort::Weight => c.atomic_weight(),
        // MolSort::LogP => char?.log_p,
        MolSort::Tpsa => char?.tpsa_ertl,
        MolSort::Rings => char?.rings.len() as f32,
        MolSort::RotatableBonds => char?.rotatable_bonds.len() as f32,
        MolSort::HBondDonors => char?.h_bond_donor.len() as f32,
        MolSort::HBondAcceptors => char?.h_bond_acceptor.len() as f32,
        MolSort::Manual | MolSort::Name | MolSort::Type => return None,
    })
}

/// Moves a dragged molecule row before or after another. Rearranging sorted rows starts the
/// manual order from the sorted one.
fn move_mol(
    state: &mut State,
    dragged: (PickerKind, usize),
    target: (PickerKind, usize),
    after: bool,
) {
    if dragged == target {
        return;
    }

    let p = &state.ui.mol_picker;
    let mut order = p.order.clone();
    sort_mols(state, &mut order, p.sort, p.sort_descending);

    order.retain(|&id| id != dragged);
    if let Some(pos) = order.iter().position(|&id| id == target) {
        order.insert(pos + after as usize, dragged);
    }

    state.ui.mol_picker.order = order;
    state.ui.mol_picker.sort = MolSort::Manual;
}

/// Sorts molecules, starting from their manual order; ties keep it.
fn sort_mols(state: &State, ids: &mut [(PickerKind, usize)], sort: MolSort, descending: bool) {
    match sort {
        MolSort::Manual => (),
        MolSort::Name => {
            ids.sort_by_cached_key(|&(kind, i)| {
                let PickerKind::Molecule(t) = kind else {
                    return state.small_mol_topologies[i]
                        .name
                        .as_deref()
                        .unwrap_or("Unnamed set")
                        .to_lowercase();
                };

                match state.get_mol(t, i) {
                    Some(MolGenericRef::Small(m)) => m.common.name(Some(&m.idents)).to_lowercase(),
                    Some(m) => m.common().name(None).to_lowercase(),
                    None => String::new(),
                }
            });

            if descending {
                ids.reverse();
            }
        }
        _ => {
            let mut keyed: Vec<_> = ids
                .iter()
                .map(|&id| (sort_val(state, id, sort), id))
                .collect();

            keyed.sort_by(|(a, _), (b, _)| match (a, b) {
                (Some(a), Some(b)) if descending => b.total_cmp(a),
                (Some(a), Some(b)) => a.total_cmp(b),
                // Molecules without a value go last, in either direction.
                _ => b.is_some().cmp(&a.is_some()),
            });

            for (id, (_, sorted)) in ids.iter_mut().zip(keyed) {
                *id = sorted;
            }
        }
    }
}

#[cfg(feature = "sonification")]
pub fn sonification_input(
    state: &State,
    mol_type: MolType,
    i_mol: usize,
) -> Result<(MoleculeCommon, ForceFieldParams), String> {
    if state.force_fields.family != dynamics::ForceFieldFamily::Amber {
        let mol = state
            .get_mol(mol_type, i_mol)
            .ok_or("Molecule index is out of bounds")?;
        return state
            .force_fields
            .sonification_input(mol_type, i_mol, mol.common());
    }

    match mol_type {
        MolType::Peptide => {
            let mol = state
                .peptides
                .get(i_mol)
                .ok_or_else(|| "Peptide index is out of bounds.".to_string())?;
            let params = state
                .ff_param_set
                .amber()
                .unwrap()
                .peptide
                .as_ref()
                .ok_or_else(|| "No peptide force-field parameters are loaded.".to_string())?;

            Ok((mol.common.clone(), params.clone()))
        }
        MolType::Ligand => {
            let mol = state
                .ligands
                .get(i_mol)
                .ok_or_else(|| "Ligand index is out of bounds.".to_string())?;
            let params = state
                .ff_param_set
                .amber()
                .unwrap()
                .small_mol
                .as_ref()
                .ok_or_else(|| {
                    "No small-molecule force-field parameters are loaded.".to_string()
                })?;

            Ok((
                mol.common.clone(),
                sidebar::merge_mol_specific_params(
                    params,
                    sidebar::mol_specific_params(&state.mol_specific_params, &mol.common.ident),
                ),
            ))
        }
        MolType::NucleicAcid => {
            let mol = state
                .nucleic_acids
                .get(i_mol)
                .ok_or_else(|| "Nucleic acid index is out of bounds.".to_string())?;
            let params = match mol.na_type {
                NucleicAcidType::Dna => &state.ff_param_set.amber().unwrap().dna,
                NucleicAcidType::Rna => &state.ff_param_set.amber().unwrap().rna,
            }
            .as_ref()
            .ok_or_else(|| format!("No {} force-field parameters are loaded.", mol.na_type))?;

            Ok((mol.common.clone(), params.clone()))
        }
        MolType::Lipid => {
            let mol = state
                .lipids
                .get(i_mol)
                .ok_or_else(|| "Lipid index is out of bounds.".to_string())?;
            let params = state
                .ff_param_set
                .amber()
                .unwrap()
                .lipids
                .as_ref()
                .ok_or_else(|| "No lipid force-field parameters are loaded.".to_string())?;

            Ok((mol.common.clone(), params.clone()))
        }
        MolType::Pocket | MolType::Water => {
            Err("This molecule type cannot be sonified.".to_string())
        }
    }
}

/// Select, close, hide etc molecules from ones opened.
pub fn mol_picker(
    state: &mut State,
    scene: &mut Scene,
    ui: &mut Ui,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
) {
    project_row(state, scene, redraw, updates, ui);

    let mut actions = PickerActions::default();

    if state.volatile.active_mol.is_some() || state.volatile.active_seq.is_some() {
        state.ui.mol_picker.topologies.active = None;
    }

    let counts = [
        (PickerKind::Molecule(MolType::Peptide), state.peptides.len()),
        (PickerKind::Molecule(MolType::Ligand), state.ligands.len()),
        (PickerKind::Topology, state.small_mol_topologies.len()),
        (PickerKind::Molecule(MolType::Lipid), state.lipids.len()),
        (
            PickerKind::Molecule(MolType::NucleicAcid),
            state.nucleic_acids.len(),
        ),
        (PickerKind::Molecule(MolType::Pocket), state.pockets.len()),
    ];
    let linked: std::collections::HashSet<_> = state
        .ui
        .mol_picker
        .topologies
        .ligands
        .values()
        .copied()
        .collect();
    let total = counts.iter().map(|c| c.1).sum::<usize>() - linked.len();
    let present: Vec<_> = counts
        .iter()
        .filter(|(kind, count)| {
            *count
                > if *kind == PickerKind::Molecule(MolType::Ligand) {
                    linked.len()
                } else {
                    0
                }
        })
        .map(|c| c.0)
        .collect();

    let p = &mut state.ui.mol_picker;
    sync_order(&mut p.order, &counts);

    let filtering =
        !p.search.trim().is_empty() || present.iter().any(|t| p.hidden_types.contains(t));

    if total >= 2 || filtering {
        mol_picker_toolbar(p, &present, ui);
    }

    // The molecules to show, in display order.
    let p = &state.ui.mol_picker;
    let query = p.search.trim().to_lowercase();

    let mut ids: Vec<_> = p
        .order
        .iter()
        .copied()
        .filter(|(t, i)| *t != PickerKind::Molecule(MolType::Ligand) || !linked.contains(i))
        .filter(|(t, _)| !p.hidden_types.contains(t))
        .filter(|&id| query.is_empty() || matches_search(state, id, &query))
        .collect();

    sort_mols(state, &mut ids, p.sort, p.sort_descending);

    if ids.len() < total {
        label!(
            ui,
            format!("Showing {} of {total}", ids.len()),
            Color32::GRAY
        );
    }

    // A row dropped onto another: (dragged, target, whether to place it after the target).
    let mut dropped = None;

    let mut topology_action = None;
    for &(kind, i) in &ids {
        let row = ui
            .push_id((kind.to_string(), i), |ui| match kind {
                PickerKind::Molecule(mol_type) => {
                    mol_picker_one(state, ui, redraw, mol_type, i, &mut actions)
                }
                PickerKind::Topology => Some(super::conformer_sets::row(
                    state,
                    i,
                    ui,
                    &query,
                    &mut topology_action,
                )),
            })
            .inner;

        // Mark where a dragged row will go, and move it there on release.
        if let Some(row) = row
            && let Some((dragged, after)) = row_drop::<DraggedMol>(ui, &row)
        {
            dropped = Some(((dragged.0, dragged.1), (kind, i), after));
        }
    }

    if let Some((ligand, set)) = actions.capture {
        super::conformer_sets::capture(state, ligand, set);
    }
    if let Some(action) = topology_action {
        super::conformer_sets::apply(state, scene, updates, redraw, action);
    }

    if let Some((dragged, target, after)) = dropped {
        move_mol(state, dragged, target, after);
    }

    // Removed, for now.

    // for (i_mol, pm) in state.pharmacophores.iter_mut().enumerate() {
    //     label!(
    //         ui,
    //         format!("Pharmacophore name: {} ident: {}", pm.name, pm.mol_ident),
    //         Color32::WHITE
    //     );
    //     //
    //     // if let Some(pm) = pharmacophore
    //     //     && !pm.features.is_empty()
    //     // {
    //     pharmacophore::pharmacophore_summary(
    //         pm,
    //         i_mol,
    //         &mut state.ui.popup,
    //         &mut state.pharmacophore,
    //         ui,
    //     );
    //     // }
    // }

    // todo: AAs here too?

    // Peptide-relative UI state follows whichever peptide was selected in the picker.
    if actions.recenter_orbit {
        state.volatile.active_seq = None;
        state.ui.seq_selection.clear();
    }

    if actions.recenter_orbit
        && let Some((MolType::Peptide, peptide_i)) = state.volatile.active_mol
        && let Some(peptide) = state.peptides.get(peptide_i)
    {
        state.volatile.active_peptide = Some(peptide_i);
        state.volatile.set_aa_seq(Some(peptide));
        state.volatile.flags.ss_mesh_created = false;
        state.volatile.flags.sas_mesh_created = false;
    }

    #[cfg(feature = "sonification")]
    if let Some(AudioAction::Toggle(mol_type, i_mol)) = actions.audio_action {
        sidebar::toggle_audio(state, mol_type, i_mol);
    }

    // Before closing, so the index is still valid.
    if let Some(molecule) = actions.cam_to {
        move_cam_to_mol_front(state, scene, molecule, updates);
    }

    if let Some((mol_type, i_mol)) = actions.close {
        close_mol(mol_type, i_mol, state, scene, redraw, updates);
    } else if let Some(conversion) = actions.convert {
        convert_molecule(state, scene, redraw, updates, conversion);
    }

    if actions.recenter_orbit
        && let Some(center) = scene.input_settings.control_scheme.orbit_center_mut()
    {
        *center = orbit_center(state);
    }

    crate::volume::sidebar(state, scene, updates, redraw, ui);
    crate::ui::wavefunction::sidebar(state, ui);
    seq_picker(state, ui);
    density_picker(state, scene, updates, ui);
}

fn density_picker(state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates, ui: &mut Ui) {
    let maps = &mut state.density_maps;
    if maps.items.is_empty() {
        return;
    }

    ui.label(RichText::new("Electron density maps").strong());
    let mut close = None;
    let mut frame = None;
    for (i, map) in maps.items.iter_mut().enumerate() {
        ui.push_id(("density_map", i), |ui| {
            let active = maps.active == Some(i);
            highlighted_box(active, COLOR_ROW_OTHER).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.add_space(DRAG_HANDLE_WIDTH + ui.spacing().item_spacing.x);
                    type_indicator(
                        ui,
                        'D',
                        COLOR_TYPE_DENSITY_MAP,
                        "Electron density map",
                        false,
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add_space(COL_SPACING / 2.);
                        if ui
                            .button(RichText::new("❌").color(COLOR_REMOVE))
                            .on_hover_text("Close this density map")
                            .clicked()
                        {
                            close = Some(i);
                        }
                        if ui
                            .button(RichText::new("👁 Dots").color(active_color(map.display.dots)))
                            .on_hover_text("Show or hide this map's density dots")
                            .clicked()
                        {
                            map.display.dots = !map.display.dots;
                            maps.dots_dirty = true;
                        }
                        if ui
                            .button(RichText::new("👁 Iso").color(active_color(map.display.surface)))
                            .on_hover_text("Show or hide this map's isosurface")
                            .clicked()
                        {
                            map.display.surface = !map.display.surface;
                            maps.surfaces_dirty = true;
                        }

                        let help = map
                            .path
                            .as_ref()
                            .map_or_else(|| map.name.clone(), |path| path.display().to_string());
                        let row = ui
                            .add_sized(
                                vec2(ui.available_width(), ui.spacing().interact_size.y),
                                egui::Button::new(&map.name).truncate().selected(active),
                            )
                            .on_hover_text(format!("{help}\nSelect map. Middle click to close."));
                        if row.clicked() {
                            maps.active = Some(i);
                        }
                        if row.middle_clicked() {
                            close = Some(i);
                        }
                    });
                });
                if active {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().slider_width = 72.;
                        if ui
                            .add(
                                Slider::new(&mut map.display.contour, 0.6..=3.).text("Contour (σ)"),
                            )
                            .changed()
                        {
                            map.invalidate_mesh();
                            maps.surfaces_dirty |= map.display.surface;
                        }
                        if ui
                            .small_button("Cam")
                            .on_hover_text("Frame this map")
                            .clicked()
                        {
                            frame = Some(i);
                        }
                    });
                    ui.spacing_mut().slider_width = 72.;
                    maps.surfaces_dirty |=
                        opacity_slider(ui, &mut map.display.opacity) && map.display.surface;
                }
            });
        });
    }

    if let Some(i) = frame {
        frame_map(state, scene, updates, i);
    }
    if let Some(i) = close {
        state.close_density(i);
    }
}

/// Select and close opened sequences. Like the molecule rows, but sequences aren't
/// rendered, so there are no visibility, camera, or MD controls.
fn seq_picker(state: &mut State, ui: &mut Ui) {
    // Applied after the loop; avoids borrow errors, and index shifts while iterating.
    let mut close = None;
    let mut toggle_active = None;

    for (i, seq) in state.sequences.iter().enumerate() {
        let active = state.volatile.active_seq == Some(i);

        highlighted_box(active, COLOR_ROW_OTHER).show(ui, |ui| {
            ui.horizontal(|ui| {
                // No drag handle here; pad by its width so the indicator lines up with the
                // molecule rows'.
                ui.add_space(DRAG_HANDLE_WIDTH + ui.spacing().item_spacing.x);
                type_indicator(ui, 'S', COLOR_TYPE_SEQ, "Sequence", false);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(COL_SPACING / 2.);
                    if close_button(ui, "Close this sequence.") {
                        close = Some(i);
                    }

                    let seq_label = if seq.seq_type() == SeqType::AminoAcid {
                        "AA Seq"
                    } else {
                        "NA Seq"
                    };

                    label!(ui, seq_label, Color32::GRAY);

                    {
                        let sel_btn = name_button(
                            ui,
                            seq.display_name(),
                            "Make this sequence the active / selected one. Middle click to close it.",
                            active,
                        );

                        if sel_btn.clicked() {
                            toggle_active = Some(i);
                        }

                        if sel_btn.middle_clicked() {
                            close = Some(i);
                        }
                    }
                });
            });

            let color_details = if active {
                Color32::WHITE
            } else {
                Color32::GRAY
            };

            let details = format!(
                "{} · {} {}",
                seq.seq_type(),
                seq.data.len(),
                seq.seq_type().residue_unit()
            );

            let resp = label!(ui, details, color_details);
            if let Some(descrip) = seq.description() {
                resp.on_hover_text(descrip);
            }

            ui.separator();
        });
    }

    if let Some(i) = toggle_active {
        let next = if state.volatile.active_seq == Some(i) {
            None
        } else {
            Some(i)
        };
        state.select_sequence(next);
    }

    if let Some(i) = close {
        state.close_sequence(i);
    }
}
