use std::collections::HashSet;

use bio_files::ResidueType;
use egui::{
    Button, Color32, ComboBox, Grid, PopupCloseBehavior, RichText, ScrollArea, TextEdit, Ui, vec2,
};
use graphics::{EngineUpdates, Scene};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{
    MolType, Residue,
    common::MolVisibility,
    peptide::MoleculePeptide,
    pocket::{POCKET_DIST_THRESH_DEFAULT, Pocket},
};
use na_seq::{AaIdent, AminoAcid};

use crate::{
    button,
    cam::{cam_look_at, move_cam_to_sel},
    drawing::{
        MoleculeView, aa_highlight::AMINO_ACIDS, peptide::draw_peptide, wrappers::draw_all_pockets,
    },
    label,
    peptide_ligands::{attach_lig, detach_het_res, remove_het_res, set_res_hetero},
    render::MESH_POCKET_START,
    selection::{SelAtom, Selection, aa_res_matches, parse_aa_res},
    state::{ResMgmtFilter, State},
    ui::{
        COL_SPACING, COLOR_ACTION, COLOR_AMBER, COLOR_REMOVE, ROW_SPACING,
        misc::{active_color, selector},
    },
    util::{RedrawFlags, handle_err, handle_success, make_lig_from_res, orbit_center},
};

/// Fits "Unhide", so columns don't shift when a row toggles.
const HIDE_BTN_WIDTH: f32 = 54.;
/// Fits "Non-Het".
const HET_BTN_WIDTH: f32 = 58.;

/// A toggle for whether residues are part of the active site. See `Residue::active_site`.
pub(in crate::ui) fn active_site_btn(active: bool, residues_desc: &str, ui: &mut Ui) -> bool {
    ui.button(RichText::new("Active site").color(active_color(active)))
        .on_hover_text(format!(
            "Toggle whether {residues_desc} part of the active site. Active-site residues can \
            have their own view; see \"Active site\" in the view settings."
        ))
        .clicked()
}

/// The residue's chain ID, from its first atom.
pub(in crate::ui) fn res_chain_id<'a>(mol: &'a MoleculePeptide, res: &Residue) -> &'a str {
    res.atoms
        .first()
        .and_then(|&i| mol.common.atoms[i].chain)
        .and_then(|c| mol.chains.get(c))
        .map(|c| c.id.as_str())
        .unwrap_or("?")
}

/// Each whitespace-separated term must match the name, serial number, or chain ID. "chain" limits
/// the next term to the chain ID. "ser42", "ser 42" or "s42" match that residue exactly. `query`
/// must be lowercase.
pub(super) fn res_matches_search(query: &str, res: &Residue, chain: &str) -> bool {
    let name = if res.res_type == ResidueType::AminoAcid(AminoAcid::Cit) {
        "cit (x) cir citrulline".to_owned()
    } else {
        res.res_type.to_string().to_lowercase()
    };
    let serial_number = res.serial_number.to_string();
    let chain = chain.to_lowercase();

    let mut terms = query.split_whitespace().peekable();
    while let Some(term) = terms.next() {
        // "ser 42" spans two terms.
        let aa_res = parse_aa_res(term).or_else(|| {
            let pair = parse_aa_res(&format!("{term} {}", terms.peek()?))?;
            terms.next();
            Some(pair)
        });

        let matched = if term == "chain" {
            terms.next().is_none_or(|id| id == chain)
        } else if let Some((aa, sn)) = aa_res {
            aa_res_matches(res, aa, sn)
        } else {
            name.contains(term) || serial_number.contains(term) || term == chain
        };

        if !matched {
            return false;
        }
    }

    true
}

/// Whether the Hetero / Amino acid / Both filter lists this residue. Never lists water.
fn res_in_type_filter(mol: &MoleculePeptide, res_i: usize, filter: ResMgmtFilter) -> bool {
    let res = &mol.residues[res_i];
    if res.atoms.is_empty() || res.res_type == ResidueType::Water {
        return false;
    }

    match filter {
        ResMgmtFilter::Hetero => mol.is_ligand_res(res_i),
        ResMgmtFilter::AminoAcid => !mol.is_ligand_res(res_i),
        ResMgmtFilter::Both => true,
    }
}

/// Lists chains with residues in the type filter; unchecked ones aren't listed in the table.
fn chain_filter(
    mol: &MoleculePeptide,
    filter: ResMgmtFilter,
    excluded: &mut HashSet<String>,
    ui: &mut Ui,
) {
    let mut chain_ids: Vec<&str> = Vec::new();
    for (i, res) in mol.residues.iter().enumerate() {
        let id = res_chain_id(mol, res);
        if res_in_type_filter(mol, i, filter) && !chain_ids.contains(&id) {
            chain_ids.push(id);
        }
    }
    chain_ids.sort_unstable();

    let shown: Vec<&str> = chain_ids
        .iter()
        .copied()
        .filter(|id| !excluded.contains(*id))
        .collect();
    let text = if shown.len() == chain_ids.len() {
        "All chains".to_owned()
    } else if shown.is_empty() {
        "No chains".to_owned()
    } else {
        format!("Chains {}", shown.join(", "))
    };

    ComboBox::from_id_salt("res_mgmt_chains")
        .selected_text(text)
        .height(400.)
        .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
        .show_ui(ui, |ui| {
            if ui.button("All").clicked() {
                excluded.clear();
            }

            for &id in &chain_ids {
                ui.horizontal(|ui| {
                    let mut listed = !excluded.contains(id);
                    if ui.checkbox(&mut listed, id).changed() {
                        if listed {
                            excluded.remove(id);
                        } else {
                            excluded.insert(id.to_owned());
                        }
                    }

                    if ui
                        .small_button("Only")
                        .on_hover_text("List only this chain.")
                        .clicked()
                    {
                        excluded.extend(chain_ids.iter().map(|c| c.to_string()));
                        excluded.remove(id);
                    }
                });
            }
        })
        .response
        .on_hover_text("Limit the table to these chains.");
}

pub(super) enum ChainAction {
    Toggle(usize),
    SetAll(bool),
}

/// Each chain supplies its label and whether it's shown.
pub(super) fn chain_buttons<'a>(
    ui: &mut Ui,
    label: &str,
    chains: impl Iterator<Item = (&'a str, bool)>,
) -> Option<ChainAction> {
    let mut clicked = None;

    ui.horizontal_wrapped(|ui| {
        ui.label(label);

        if ui.button("All").on_hover_text("Show all chains.").clicked() {
            clicked = Some(ChainAction::SetAll(true));
        }
        if ui
            .button("None")
            .on_hover_text("Hide all chains.")
            .clicked()
        {
            clicked = Some(ChainAction::SetAll(false));
        }

        for (i, (id, shown)) in chains.enumerate() {
            let color = active_color(shown);

            if ui.button(RichText::new(id).color(color)).clicked() {
                clicked = Some(ChainAction::Toggle(i));
            }
        }
    });

    clicked
}

pub(super) fn apply_chain_visibility(
    state: &mut State,
    peptide_i: usize,
    action: ChainAction,
    mut indices: impl Iterator<Item = usize>,
    redraw: &mut RedrawFlags,
) {
    let chains = &mut state.peptides[peptide_i].chains;
    match action {
        ChainAction::Toggle(button) => {
            let Some(i) = indices.nth(button) else {
                return;
            };

            chains[i].visible = !chains[i].visible;
        }
        ChainAction::SetAll(visible) => {
            for i in indices {
                chains[i].visible = visible;
            }
        }
    }

    if state.ui.mol_view_peptide == MoleculeView::Ribbon {
        state.volatile.flags.update_ss_mesh = true;
    } else {
        state.volatile.flags.ss_mesh_dirty = true;
    }

    redraw.peptide = true;
}

pub(super) fn select_peptide_residue(state: &mut State, peptide_i: usize, res_i: usize) {
    if state.volatile.active_peptide != Some(peptide_i) {
        state.volatile.active_peptide = Some(peptide_i);
        state.volatile.set_aa_seq(state.peptides.get(peptide_i));
        state.volatile.flags.ss_mesh_created = false;
        state.volatile.flags.sas_mesh_created = false;
    }

    state.ui.selection = Selection::Residue(res_i);
}

#[derive(Clone, Default)]
struct Substitution {
    replacement: Option<AminoAcid>,
    equivalent: bool,
    replace_nh2: bool,
}

fn substitute_button(
    ui: &mut Ui,
    mol: &MoleculePeptide,
    index: usize,
    from: AminoAcid,
) -> Option<(Vec<usize>, AminoAcid, bool)> {
    let button = ui
        .button("Substitute")
        .on_hover_text("Replace this amino acid in a copy of the protein.");
    let id = ui.make_persistent_id(("substitute", &mol.common.ident, index, from));
    let mut choice = if button.clicked() {
        Substitution::default()
    } else {
        ui.data(|d| d.get_temp::<Substitution>(id))?
    };

    // The amino acid dropdown needs egui's single menu slot.
    let mut apply = None;
    let dialog = egui::Modal::new(id).show(ui.ctx(), |ui| {
        ui.set_width(310.);
        let equivalents = mol.equivalent_residues(index);
        let res = &mol.residues[index];
        let chain = res_chain_id(mol, res);
        let aa = from.to_str(AaIdent::ThreeLetters);
        let name = format!("{chain}:{aa}{}", res.serial_number);

        ui.horizontal(|ui| {
            ui.strong(format!("Replace {name} with"));
            ComboBox::from_id_salt(id)
                .width(135.)
                .selected_text(
                    choice
                        .replacement
                        .map(substitute_name)
                        .unwrap_or_else(|| "Choose...".into()),
                )
                .show_ui(ui, |ui| {
                    for aa in AMINO_ACIDS {
                        if aa != from && aa != AminoAcid::Sec {
                            ui.selectable_value(
                                &mut choice.replacement,
                                Some(aa),
                                substitute_name(aa),
                            );
                        }
                    }
                });
        });

        if from == AminoAcid::Arg && choice.replacement == Some(AminoAcid::Cit) {
            ui.horizontal(|ui| {
                ui.label("Oxygen replaces");
                ui.selectable_value(&mut choice.replace_nh2, false, "NH1");
                ui.selectable_value(&mut choice.replace_nh2, true, "NH2");
            });
        } else {
            choice.replace_nh2 = false;
        }

        if equivalents.len() > 1 {
            ui.checkbox(&mut choice.equivalent, "Apply to equivalent visible chains")
                .on_hover_text(
                    "Match identical sequences or numbered residues with at least 90% overlap and no amino acid mismatches.",
                );
        } else {
            choice.equivalent = false;
        }

        let sites = if choice.equivalent { equivalents } else { vec![index] };
        let labels = sites
            .iter()
            .map(|&i| {
                let r = &mol.residues[i];

                format!("{}:{}", res_chain_id(mol, r), r.serial_number)
            })
            .collect::<Vec<_>>()
            .join(", ");
        ui.label(format!("Sites  {labels}"));
        ui.weak(
            "Keep the backbone fixed and relax side-chain clashes. The original protein stays in the scene, hidden.",
        );

        if choice.replacement == Some(AminoAcid::Cit) {
            ui.colored_label(
                COLOR_AMBER,
                "Cit uses experimental Amber parameters. Check the urea orientation before calculating.",
            );
        }

        ui.add_space(ROW_SPACING);
        ui.horizontal(|ui| {
            let confirm = Button::new(RichText::new("Create substituted copy").color(COLOR_ACTION));
            if ui.add_enabled(choice.replacement.is_some(), confirm).clicked()
                && let Some(aa) = choice.replacement
            {
                apply = Some((sites, aa, choice.replace_nh2));
                ui.close();
            }

            if ui.button("Cancel").clicked() {
                ui.close();
            }
        });
    });

    if dialog.should_close() {
        ui.data_mut(|d| d.remove::<Substitution>(id));
    } else {
        ui.data_mut(|d| d.insert_temp(id, choice));
    }

    apply
}

fn substitute_name(aa: AminoAcid) -> String {
    if aa == AminoAcid::Cit {
        return "Cit (citrulline)".into();
    }

    aa.to_string()
}

fn apply_substitution(
    state: &mut State,
    source: usize,
    sites: &[usize],
    to: AminoAcid,
    replace_nh2: bool,
    redraw: &mut RedrawFlags,
) -> std::io::Result<()> {
    let p = &state.peptides[source];
    let r = &p.residues[sites[0]];
    let ResidueType::AminoAcid(from) = r.res_type else {
        return Err(std::io::Error::other("Choose an amino acid."));
    };

    let chains = sites
        .iter()
        .map(|&i| res_chain_id(p, &p.residues[i]))
        .collect::<Vec<_>>()
        .join("+");
    let stem = format!(
        "{} {}-{}{}{}",
        p.common.ident,
        chains,
        from.to_str(AaIdent::ThreeLetters),
        r.serial_number,
        to.to_str(AaIdent::ThreeLetters)
    );
    let stem = if replace_nh2 {
        format!("{stem} (O at NH2)")
    } else {
        stem
    };
    let mut name = stem.clone();
    let mut suffix = 2;
    while state.peptides.iter().any(|p| p.common.ident == name) {
        name = format!("{stem} ({suffix})");
        suffix += 1;
    }

    let mut obstacles = Vec::new();
    for ligand in &state.ligands {
        if ligand.common.visible() {
            for (atom, &pos) in ligand.common.atoms.iter().zip(&ligand.common.atom_posits) {
                let mut a = atom.to_generic();
                a.posit = pos;
                obstacles.push(a);
            }
        }
    }

    let mut variant = p.substituted(
        sites,
        to,
        replace_nh2,
        &state.templates.amino_acid,
        &obstacles,
        name.clone(),
    )?;
    variant.source_cif = Some(crate::file_io::peptide_cif::variant_source(&variant)?);

    let index = state.peptides.len();
    state.peptides.push(variant);
    state.peptides[source].common.visibility = MolVisibility::Hidden;
    state.volatile.active_mol = Some((MolType::Peptide, index));
    select_peptide_residue(state, index, sites[0]);
    state.volatile.flags.update_ss_mesh = true;
    state.volatile.aa_seq_display_cache.dirty = true;

    let qc = state.ui.tool_windows.quantum_chem();
    if !qc.busy() {
        qc.pocket.substitution(source, index);
    }

    redraw.set_all();
    handle_success(
        &mut state.ui,
        format!("Created {name}. The original protein is hidden."),
    );

    Ok(())
}

/// Create ligands from hetero residues and pockets around protein residues.
// todo: Move A/R
pub(in crate::ui::popup) fn lig_pocket_from_het_res(
    state: &mut State,
    scene: &mut Scene,
    ui: &mut Ui,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
) {
    let Some(peptide_i) = state.peptide_for_tools_i() else {
        return;
    };
    let mol = &state.peptides[peptide_i];

    label!(
        ui,
        format!("Residues and chains from {}", mol.common.ident),
        Color32::WHITE
    );
    let chains = mol.chains.iter().map(|c| (c.id.as_str(), c.visible));
    let chain_vis_action = chain_buttons(ui, "Chain vis:", chains);
    ui.separator();
    ui.add_space(ROW_SPACING);

    ui.horizontal(|ui| {
        let filter_opts = [
            (
                ResMgmtFilter::Hetero,
                "Hetero",
                "List ligands, ions, cofactors, and other hetero groups.",
            ),
            (
                ResMgmtFilter::AminoAcid,
                "Amino acid",
                "List amino acid residues.",
            ),
            (
                ResMgmtFilter::Both,
                "Both",
                "List all residues except water.",
            ),
        ];

        if let Some(filter) = selector(ui, state.ui.popup.res_mgmt_filter, &filter_opts) {
            state.ui.popup.res_mgmt_filter = filter;
        }

        ui.add_space(COL_SPACING / 2.);

        ui.add(
            TextEdit::singleline(&mut state.ui.popup.res_mgmt_search)
                .hint_text("Search name, number, chain")
                .desired_width(200.),
        )
        .on_hover_text(
            "Space-separated terms; each must match the residue's name, number, or chain. \
            \"chain B\" matches chain B only. \"Ser42\", \"Ser 42\" or \"S42\" match that residue.",
        );

        ui.add_space(COL_SPACING / 2.);
        chain_filter(
            mol,
            state.ui.popup.res_mgmt_filter,
            &mut state.ui.popup.res_mgmt_chains_excluded,
            ui,
        );

        ui.add_space(COL_SPACING / 2.);
        ui.toggle_value(&mut state.ui.popup.res_mgmt_active_only, "Active site only")
            .on_hover_text("List only residues that are part of the active site.");
    });
    ui.add_space(ROW_SPACING / 2.);

    ui.checkbox(
        &mut state.ui.popup.lig_include_disconnected,
        "Include disconnected fragments",
    )
    .on_hover_text(
        "Applies to Make lig and Detach. When unchecked, keep only the bonded component with \
        the most heavy atoms (then total atoms), using the loaded bond graph. \
        Detach removes the whole residue from the protein; excluded fragments are discarded.",
    );
    let include_disconnected = state.ui.popup.lig_include_disconnected;

    // Avoids a double borrow.
    let mut create_lig_from_res = None;
    let mut pocket_to_add = None;
    let mut res_to_detach = None;
    let mut res_to_select = None;
    let mut cam_target = None;
    let mut res_to_toggle_hidden = None;
    let mut res_to_toggle_active = None;
    let mut res_to_set_hetero = None;
    let mut res_to_remove = None;
    let mut substitute = None;
    let mut close = false;

    let filter = state.ui.popup.res_mgmt_filter;
    let search = state.ui.popup.res_mgmt_search.to_lowercase();
    let chains_excluded = &state.ui.popup.res_mgmt_chains_excluded;
    let active_only = state.ui.popup.res_mgmt_active_only;

    let mut residues: Vec<_> = mol
        .residues
        .iter()
        .enumerate()
        .filter(|(i, res)| {
            let chain = res_chain_id(mol, res);

            res_in_type_filter(mol, *i, filter)
                && (!active_only || res.active_site)
                && !chains_excluded.contains(chain)
                && res_matches_search(&search, res, chain)
        })
        .map(|(i, _)| i)
        .collect();
    residues.sort_by_key(|&i| !mol.is_ligand_res(i));
    if residues.is_empty() {
        ui.label("None");
    }

    ScrollArea::vertical().max_height(400.).show(ui, |ui| {
        Grid::new("res_mgmt_grid")
            .num_columns(11)
            .spacing([ROW_SPACING, ROW_SPACING / 2.])
            .striped(true)
            .show(ui, |ui| {
                for res_i in residues {
                    let res = &mol.residues[res_i];
                    // Match the detach API's definition: a hetero group, excluding amino acids/water.
                    let is_ligand = mol.is_ligand_res(res_i);
                    let name = res.res_type.to_string();
                    let hidden = mol.hidden_residues.contains(&res_i);
                    let hetero = res
                        .atoms
                        .iter()
                        .all(|&i| mol.common.atoms.get(i).is_some_and(|a| a.hetero));

                    let selected = state.ui.selection == Selection::Residue(res_i);
                    if ui
                        .selectable_label(selected, RichText::new(&name).color(Color32::WHITE))
                        .on_hover_text("Select this residue, and move the camera to it.")
                        .clicked()
                    {
                        res_to_select = Some(res_i);
                    }
                    ui.label(res.serial_number.to_string());
                    ui.label(format!("chain {}", res_chain_id(mol, res)));
                    ui.label(format!("{} atoms", res.atoms.len()));

                    if ui
                        .button("Cam")
                        .on_hover_text(
                            "Move the camera to this residue, looking at it. Doesn't change the \
                            selection.",
                        )
                        .clicked()
                    {
                        cam_target = mol
                            .sel_atom_index(&Selection::Residue(res_i))
                            .and_then(|i| mol.common.atom_posits.get(i).copied());
                    }

                    // What clicking sets, as with Hide/Unhide.
                    let het_text = if hetero { "Non-Het" } else { "Hetero" };
                    if ui
                        .add(Button::new(het_text).min_size(vec2(HET_BTN_WIDTH, 0.)))
                        .on_hover_text(
                            "Set whether this residue's atoms are hetero (HETATM in the mmCIF). \
                            MD and protein force field typing skip hetero atoms.",
                        )
                        .clicked()
                    {
                        res_to_set_hetero = Some((res_i, !hetero));
                    }

                    if active_site_btn(res.active_site, "this residue is", ui) {
                        res_to_toggle_active = Some(res_i);
                    }

                    if let ResidueType::AminoAcid(aa) = res.res_type {
                        let result = ui.push_id((peptide_i, res_i), |ui| {
                            substitute_button(ui, mol, res_i, aa)
                        });

                        if let Some(change) = result.inner {
                            substitute = Some(change);
                        }
                    } else if is_ligand
                        && ui
                            .button(RichText::new("Make lig").color(COLOR_ACTION))
                            .on_hover_text(
                                "Create a ligand using molecules from this residue. It stays part \
                                of the protein too.",
                            )
                            .clicked()
                    {
                        let mut selected = res.clone();
                        if !include_disconnected {
                            selected.atoms = mol.common.largest_connected_component(&res.atoms);
                        }
                        create_lig_from_res = Some(selected);
                        close = true;
                    }

                    if !is_ligand
                        && ui
                            .button(RichText::new("Make pocket").color(COLOR_ACTION))
                            .on_hover_text("Create a pocket around this protein residue.")
                            .clicked()
                    {
                        let lig_ctr = {
                            let mut ctr = Vec3::new_zero();
                            for atom_i in &res.atoms {
                                // Using local coordinates; this should be independent of the user positioning the protein.
                                if *atom_i >= mol.common.atoms.len() {
                                    eprintln!(
                                        "Error: Atom index out of bounds: {} > {}",
                                        atom_i,
                                        mol.common.atoms.len()
                                    );
                                    continue;
                                }

                                ctr += mol.common.atoms[*atom_i].posit;
                            }
                            ctr / res.atoms.len() as f64
                        };

                        let ident = format!("Pocket_{name}");
                        pocket_to_add = Some(Pocket::new(
                            mol,
                            lig_ctr,
                            POCKET_DIST_THRESH_DEFAULT,
                            &ident,
                        ));

                        close = true;
                    }

                    // Empty cells keep the columns aligned on rows without these buttons.
                    if is_ligand {
                        if button!(
                            ui,
                            "Detach",
                            COLOR_ACTION,
                            "Remove this residue from the protein, and its mmCIF data, and open it as a \
                            standalone ligand in its current position. You can then move it, and add it \
                            back to the protein with \"Add to protein\"; this restores the retained atoms' mmCIF records. \
                            A DNA or other non-protein polymer chain detaches whole."
                        )
                        .clicked()
                        {
                            res_to_detach = Some(res_i);
                        }
                    } else {
                        ui.label("");
                    }

                    let hide_text = if hidden { "Unhide" } else { "Hide" };
                    if ui
                        .add(
                            Button::new(RichText::new(hide_text).color(active_color(!hidden)))
                                .min_size(vec2(HIDE_BTN_WIDTH, 0.)),
                        )
                        .on_hover_text("Toggle drawing this residue. Doesn't change the molecule.")
                        .clicked()
                    {
                        res_to_toggle_hidden = Some(res_i);
                    }

                    if is_ligand {
                        if button!(
                            ui,
                            "Remove",
                            COLOR_REMOVE,
                            "Remove this residue from the protein, along with the records describing it \
                            in its mmCIF data. A DNA or other non-protein polymer chain goes whole."
                        )
                        .clicked()
                        {
                            res_to_remove = Some(res_i);
                        }
                    } else {
                        ui.label("");
                    }

                    ui.end_row();
                }
            });
    });

    if let Some((sites, to, replace_nh2)) = substitute {
        if let Err(e) = apply_substitution(state, peptide_i, &sites, to, replace_nh2, redraw) {
            handle_err(&mut state.ui, format!("Unable to substitute residue. {e}"));
        }

        return;
    }

    if close {
        state.ui.popup.lig_pocket_creation = false;
    }

    if let Some(action) = chain_vis_action {
        apply_chain_visibility(state, peptide_i, action, 0..mol.chains.len(), redraw);
    }

    if let Some(res_i) = res_to_select {
        state.volatile.active_mol = Some((MolType::Peptide, peptide_i));
        select_peptide_residue(state, peptide_i, res_i);

        if let Some(center) = scene.input_settings.control_scheme.orbit_center_mut() {
            state.volatile.orbit_center = state.volatile.active_mol;
            *center = orbit_center(state);
        }
        move_cam_to_sel(state, scene, updates);
        redraw.set_all();
    }

    if let Some(target) = cam_target {
        cam_look_at(scene, target);
        updates.camera = true;
        state.ui.cam_snapshot = None;
    }

    if let Some(res_i) = res_to_toggle_hidden {
        let hidden_residues = &mut state.peptides[peptide_i].hidden_residues;
        if !hidden_residues.remove(&res_i) {
            hidden_residues.insert(res_i);
        }

        state.volatile.flags.ss_mesh_dirty = true;
        draw_peptide(state, scene, updates);
    }

    if let Some(res_i) = res_to_toggle_active {
        let res = &mut state.peptides[peptide_i].residues[res_i];
        res.active_site = !res.active_site;
        redraw.peptide = true;
    }

    if let Some((res_i, hetero)) = res_to_set_hetero {
        set_res_hetero(state, peptide_i, res_i, hetero, scene, updates);
    }

    if let Some(mut pocket) = pocket_to_add {
        pocket.mesh_i_rel = state.pockets.len(); // relative: 0 for first pocket, 1 for second, …
        let target_mesh_i = MESH_POCKET_START + pocket.mesh_i_rel;
        while scene.meshes.len() <= target_mesh_i {
            scene.meshes.push(Default::default());
        }
        scene.meshes[target_mesh_i] = pocket.surface_mesh.clone();

        state.pockets.push(pocket);
        state.volatile.active_mol = Some((MolType::Pocket, state.pockets.len() - 1));
        draw_all_pockets(state, scene, updates);

        updates.meshes = true;
    }

    if let Some(res) = &create_lig_from_res {
        make_lig_from_res(state, res, scene, updates);
    }

    if let Some(res_i) = res_to_detach {
        detach_het_res(
            state,
            peptide_i,
            res_i,
            include_disconnected,
            scene,
            updates,
        );
    }

    if let Some(res_i) = res_to_remove {
        remove_het_res(state, peptide_i, res_i, scene, updates);
    }
}

/// Add a ligand to a protein as a hetero residue; e.g. to save them together as one mmCIF.
pub(in crate::ui::popup) fn lig_attach_popup(
    state: &mut State,
    scene: &mut Scene,
    ui: &mut Ui,
    updates: &mut EngineUpdates,
) {
    let Some(mut attach) = state.ui.popup.lig_attach.take() else {
        return;
    };
    let Some(lig) = state.ligands.get(attach.lig_i) else {
        return;
    };
    if state.peptides.is_empty() {
        return;
    }
    attach.peptide_i = attach.peptide_i.min(state.peptides.len() - 1);

    label!(
        ui,
        format!(
            "Ligand: {}",
            lig.common.name.as_deref().unwrap_or(&lig.common.ident)
        ),
        Color32::WHITE
    );

    if let Some(origin) = &lig.cif_origin {
        let auth = origin
            .auth_ids
            .first()
            .map(|(chain, seq, _)| format!(" (chain {chain} {seq})"))
            .unwrap_or_default();

        ui.label(format!("Detached from {}{auth}", origin.source_ident))
            .on_hover_text(
                "Adding it back restores its mmCIF records: its entity and chemical component, \
                atom names, B-factors etc. If it's returned unmoved to the protein it came from, \
                this also restores its connections, binding sites, and validation records.",
            );
    }
    ui.add_space(ROW_SPACING);

    ui.horizontal(|ui| {
        ui.label("Protein:");

        let prev = attach.peptide_i;
        ComboBox::from_id_salt("lig_attach_peptide")
            .selected_text(
                state.peptides[attach.peptide_i]
                    .common
                    .name
                    .as_deref()
                    .unwrap_or(&state.peptides[attach.peptide_i].common.ident),
            )
            .show_ui(ui, |ui| {
                for (i, pep) in state.peptides.iter().enumerate() {
                    ui.selectable_value(
                        &mut attach.peptide_i,
                        i,
                        pep.common.name.as_deref().unwrap_or(&pep.common.ident),
                    );
                }
            });

        if attach.peptide_i != prev {
            attach.comp_id = state.peptides[attach.peptide_i].suggest_comp_id(lig);
        }
    });

    ui.horizontal(|ui| {
        ui.label("Residue name:").on_hover_text(
            "Its chemical component ID in the mmCIF, e.g. \"ATP\": 1-5 letters and digits. \
            Using one the protein already has makes this another copy of that component.",
        );
        ui.add(
            TextEdit::singleline(&mut attach.comp_id)
                .desired_width(50.)
                .char_limit(5),
        );
    });

    ui.checkbox(&mut attach.close_lig, "Close the standalone ligand")
        .on_hover_text("Once added, it's part of the protein; this closes the separate copy.");

    if state.peptides[attach.peptide_i].source_cif.is_none() {
        ui.label(
            RichText::new(
                "This protein has no mmCIF data; this adds the ligand to its model only.",
            )
            .color(Color32::GOLD),
        );
    }
    ui.add_space(ROW_SPACING);

    let mut done = false;
    if button!(
        ui,
        "Add",
        COLOR_ACTION,
        "Add the ligand to the protein, in its current position. Hydrogens are included only if \
        the protein's mmCIF has them."
    )
    .clicked()
    {
        done = attach_lig(state, &attach, scene, updates);
    }

    if !done {
        state.ui.popup.lig_attach = Some(attach);
    }
}
