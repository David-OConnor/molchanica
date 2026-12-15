//! Paginated reaction cards shared by the ligand and protein sidebars.

use std::collections::{BTreeSet, HashMap, HashSet};

use bio_apis::{
    chebi, pubchem,
    rhea::{Reaction, ReactionSide},
};
use bio_files::ResidueType;
use egui::{
    Align, Align2, Button, Color32, FontId, Frame, Layout, RichText, ScrollArea, Sense, Slider,
    TextStyle, Ui, pos2, vec2,
};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::peptide::MoleculePeptide;
use na_seq::AaIdent;

use crate::{
    mol_diagrams::{DIAGRAM_SCALE_MAX, DIAGRAM_SCALE_MIN, DiagramRequest},
    prefs::ToSave,
    reactions::{
        Entry, McsaEntry, McsaHit, McsaMapping, McsaMatch, ParticipantAction, Query,
        ReactionsState, Results, mcsa_residue_matches, open_url,
    },
    state::State,
    ui::{
        COLOR_ACTION, COLOR_AMBER,
        misc::selector,
        popup::protein_res_management::{active_site_btn, res_chain_id},
        util::open_chebi_download,
    },
    util::{RedrawFlags, handle_err, make_lig_3d},
};

const PER_PAGE: usize = 4;
/// Width of the column holding a "+" between participants.
pub(super) const PLUS_WIDTH: f32 = 14.0;

/// Finish imports even when the user has closed the popup or changed the selected molecule.
pub(super) fn poll_downloads(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
) {
    for (id, result) in state.ui.reactions.take_downloads() {
        // Opening a ChEBI molecule appends it to the ligand list. Keep its index so the
        // conversion below targets the molecule from this download, regardless of selection.
        let downloaded_lig_i = state.ligands.len();
        let result = result.and_then(|downloaded| {
            open_chebi_download(state, scene, redraw, updates, id, downloaded)
        });

        if result.is_ok()
            && state
                .ligands
                .get(downloaded_lig_i)
                .is_some_and(|lig| lig.common.is_2d)
        {
            // We make 3D because most (or all?) of the ChEBI molecules we load from this
            // are 2d, with incorrect proportions and bond lengths.
            make_lig_3d(state, downloaded_lig_i, scene, updates);
        }
        match result {
            Ok(()) => {
                state.ui.reactions.download_message =
                    Some(format!("Opened CHEBI:{id} in Molchanica."));
            }
            Err(error) => {
                handle_err(&mut state.ui, error.clone());
                state.ui.reactions.download_error = Some(error);
            }
        }
    }

    #[cfg(feature = "synthesis")]
    super::reactions_synthesis::poll_downloads(state, scene, redraw, updates);
}

/// `peptide` is the protein the window was opened for, if any.
pub(super) fn reactions_window(
    state: &mut ReactionsState,
    to_save: &mut ToSave,
    mut peptide: Option<&mut MoleculePeptide>,
    redraw: &mut RedrawFlags,
    ui: &mut Ui,
) {
    state.diagrams.poll(ui.ctx());
    ui.heading(RichText::new(&state.title).color(Color32::WHITE));
    let has_chebi_id = matches!(state.selected.as_ref(), Some(Query::Chebi(_)));
    if state.pubchem_cid.is_some() || has_chebi_id {
        ui.horizontal_wrapped(|ui| {
            if let Some(cid) = state.pubchem_cid {
                if ui
                    .button(RichText::new(format!("CID: {cid}")).color(Color32::WHITE))
                    .on_hover_text("Open this molecule's PubChem page in your web browser")
                    .clicked()
                {
                    pubchem::open_overview(cid);
                }
            }
            if let Some(Query::Chebi(id)) = &state.selected {
                if ui
                    .button(RichText::new(format!("CHEBI:{id}")).color(Color32::WHITE))
                    .on_hover_text("Open this molecule's ChEBI page in your web browser")
                    .clicked()
                {
                    chebi::open_overview(*id);
                }
            }
        });
    }
    ui.horizontal_wrapped(|ui| {
        ui.label("Click a molecule to:");

        if let Some(action) = selector(
            ui,
            state.participant_action,
            &[
                (
                    ParticipantAction::OpenChebiPage,
                    "Open ChEBI molecule page in browser",
                    "Clicking a molecule opens its ChEBI page in your web browser.",
                ),
                (
                    ParticipantAction::Download,
                    "Download and open in Molchanica",
                    "Clicking a molecule downloads it from ChEBI, and opens it in Molchanica.",
                ),
                (
                    ParticipantAction::OpenRheaPage,
                    "Open Rhea page for this molecule",
                    "Clicking a molecule shows its Rhea reactions in this window.",
                ),
            ],
        ) {
            state.participant_action = action;
        }

        ui.add_space(12.0);
        diagram_scale_slider(to_save, ui);
    });
    let diagram_scale = to_save.reaction_diagram_scale;

    if !state.downloads.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.spinner();
            ui.label("Downloading from ChEBI:");
            for id in state.downloads.keys() {
                ui.label(format!("CHEBI:{id}"));
            }
        });
    }

    if let Some(message) = &state.download_message {
        ui.label(message);
    }

    if let Some(error) = &state.download_error {
        ui.colored_label(Color32::LIGHT_RED, error);
        ui.label("Click the molecule again to retry.");
    }

    let Some(query) = state.selected.clone() else {
        if let Some(message) = &state.message {
            ui.colored_label(Color32::LIGHT_RED, message);
        } else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Loading molecule identifiers to find its ChEBI ID…");
            });
        }
        return;
    };

    let Some(entry) = state.cache.get(&query) else {
        return;
    };
    let displayed_query = match entry {
        Entry::Ready(results) => &results.query,
        _ => &query,
    };

    let mut search_mcsa = false;
    ui.horizontal_wrapped(|ui| {
        if matches!(displayed_query, Query::Pdb(_)) {
            ui.label("Resolving the protein's UniProt mapping…");
        } else {
            ui.label("Search Rhea:");
        }
        for (label, url) in displayed_query.search_links() {
            ui.hyperlink_to(label, url);
        }

        ui.add_space(12.0);
        search_mcsa = mcsa_button(
            state.mcsa.get(displayed_query),
            matches!(entry, Entry::Ready(_)),
            ui,
        );
    });
    if let Entry::Ready(results) = entry {
        search_mcsa |= mcsa_results(
            &mut state.mcsa,
            McsaFilter::Chains(&mut state.mcsa_chains_excluded),
            &state.title,
            results,
            peptide.as_deref_mut(),
            redraw,
            ui,
        );
    }
    ui.separator();

    let mut retry = false;
    let mut clicked_participant = None;
    let mut diagram_requests = Vec::new();

    match entry {
        Entry::Loading(_) => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Loading reactions from Rhea…");
            });
        }
        Entry::Failed(error) => {
            ui.colored_label(Color32::LIGHT_RED, error);
            retry = ui.button("Retry").clicked();
        }
        Entry::Ready(results) => {
            if !results.warnings.is_empty() {
                ui.colored_label(
                    Color32::YELLOW,
                    "Some UniProt lookups failed; results may be incomplete.",
                );
                for warning in &results.warnings {
                    ui.label(warning);
                }
                retry = ui.button("Retry lookups").clicked();
            }
            let count = results.reactions.len();
            if count == 0 {
                if results.warnings.is_empty() {
                    ui.label("No Rhea reactions found for this search.");
                }
            } else {
                let pages = count.div_ceil(PER_PAGE);
                state.page = state.page.min(pages - 1);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(state.page > 0, Button::new("Previous"))
                        .clicked()
                    {
                        state.page -= 1;
                    }
                    ui.label(format!("Page {} of {pages}", state.page + 1));
                    if ui
                        .add_enabled(state.page + 1 < pages, Button::new("Next"))
                        .clicked()
                    {
                        state.page += 1;
                    }
                    let first = state.page * PER_PAGE + 1;
                    let last = ((state.page + 1) * PER_PAGE).min(count);
                    ui.label(format!("{first}–{last} of {count} reactions"));
                });
                ui.add_space(6.0);

                ScrollArea::vertical()
                    .id_salt(("rhea_reactions", &query, state.page))
                    .max_height(ui.available_height())
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for reaction in results
                            .reactions
                            .iter()
                            .skip(state.page * PER_PAGE)
                            .take(PER_PAGE)
                        {
                            reaction_card(
                                reaction,
                                state,
                                diagram_scale,
                                &mut clicked_participant,
                                &mut diagram_requests,
                                ui,
                            );
                            ui.add_space(8.0);
                        }
                    });
            }
        }
    }

    state
        .diagrams
        .request(&diagram_requests, diagram_scale, ui.ctx());

    if search_mcsa {
        state.search_mcsa(&query);
        ui.ctx().request_repaint();
    }

    if retry {
        state.cache.remove(&query);
        state.load(query);
        state.page = 0;
        ui.ctx().request_repaint();
    }

    if let Some((id, name)) = clicked_participant {
        match state.participant_action {
            ParticipantAction::OpenChebiPage => chebi::open_overview(id),
            ParticipantAction::Download => state.download(id),
            ParticipantAction::OpenRheaPage => state.show_chebi_participant(id, name),
        }
        ui.ctx().request_repaint();
    }
}

/// "Search M-CSA" until a search finds entries; then a button opening the selected entry.
/// Returns true to search.
fn mcsa_button(mcsa: Option<&McsaEntry>, rhea_ready: bool, ui: &mut Ui) -> bool {
    match mcsa {
        Some(McsaEntry::Ready { hits, selected }) => {
            if let Some(hit) = hits.get(*selected)
                && ui
                    .button(RichText::new("Open M-CSA page in browser").color(Color32::WHITE))
                    .on_hover_text(format!("M-CSA {}: {}", hit.id, hit.name))
                    .clicked()
            {
                open_url(&hit.url);
            }

            false
        }
        _ => ui
            .add_enabled(
                rhea_ready && !matches!(mcsa, Some(McsaEntry::Loading(_))),
                Button::new(RichText::new("Search M-CSA").color(Color32::WHITE)),
            )
            .on_hover_text(
                "Find mechanism entries and their catalytic residues in M-CSA, by UniProt \
                accession, Rhea cross-reference, or EC number.",
            )
            .clicked(),
    }
}

pub(super) enum McsaFilter<'a> {
    Chains(&'a mut HashSet<String>),
    Pocket {
        distances: &'a [Option<f64>],
        cutoff: f64,
        eligible: &'a mut BTreeSet<usize>,
    },
}

pub(super) fn nearest_copy(
    mapping: &McsaMapping,
    distances: &[Option<f64>],
) -> Option<(usize, f64)> {
    mapping
        .matched
        .iter()
        .filter_map(|&i| {
            let d = distances.get(i).copied().flatten()?;

            d.is_finite().then_some((i, d))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// Keep the nearest visible copy of each catalytic residue.
fn screen_mapping(
    mol: &MoleculePeptide,
    mapping: &mut McsaMapping,
    distances: &[Option<f64>],
    cutoff: f64,
) -> String {
    if mapping.matched.is_empty() && mapping.mismatched.is_empty() {
        return "No corresponding position in this protein.".into();
    }

    let distance = |i: usize| distances.get(i).copied().flatten();
    let nearest = nearest_copy(mapping, distances);
    if let Some((i, d)) = nearest
        && d <= cutoff
    {
        mapping.matched.retain(|&index| index == i);

        return String::new();
    }

    let mut issues = Vec::new();
    if let Some((i, d)) = nearest {
        issues.push(format!(
            "Closest match {} is {d:.1} Å away, beyond {cutoff:.1} Å",
            res_desc(mol, i)
        ));
    } else if let Some(&i) = mapping.matched.iter().find(|&&i| distance(i).is_some()) {
        issues.push(format!("No ligand distance for {}", res_desc(mol, i)));
    }
    mapping.matched.clear();

    for (i, code) in &mapping.mismatched {
        if distance(*i).is_some() {
            let expected = if code.is_empty() {
                "unknown amino acid"
            } else {
                code
            };
            issues.push(format!("Expected {expected}, found {}", res_desc(mol, *i)));
        }
    }

    if issues.is_empty() {
        return "No match on a visible protein chain.".into();
    }

    issues.join(" · ")
}

/// Display the selected entry and return whether to retry the search.
pub(super) fn mcsa_results(
    mcsa: &mut HashMap<Query, McsaEntry>,
    filter: McsaFilter<'_>,
    title: &str,
    results: &Results,
    peptide: Option<&mut MoleculePeptide>,
    redraw: &mut RedrawFlags,
    ui: &mut Ui,
) -> bool {
    let query = &results.query;
    let Some(entry) = mcsa.get_mut(query) else {
        return false;
    };

    match entry {
        McsaEntry::Loading(_) => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Searching M-CSA…");
            });
        }
        McsaEntry::Failed(error) => {
            let mut retry = false;
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(Color32::LIGHT_RED, error.as_str());
                retry = ui.button("Retry").clicked();
            });

            return retry;
        }
        McsaEntry::Ready { hits, .. } if hits.is_empty() => {
            ui.horizontal_wrapped(|ui| {
                ui.label("No M-CSA entries found.");

                let term: String = title
                    .bytes()
                    .map(|b| match b {
                        b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' => {
                            (b as char).to_string()
                        }
                        _ => format!("%{b:02X}"),
                    })
                    .collect();
                ui.hyperlink_to(
                    format!("Search M-CSA for \"{title}\""),
                    format!("https://www.ebi.ac.uk/thornton-srv/m-csa/search/?s={term}"),
                );
            });
        }
        McsaEntry::Ready { hits, selected } => {
            ScrollArea::vertical()
                .id_salt(("mcsa_results", query))
                .max_height(70.0)
                .show(ui, |ui| {
                    for tier in [McsaMatch::UniProt, McsaMatch::RheaXref, McsaMatch::Ec] {
                        let mut tier_hits = hits
                            .iter()
                            .enumerate()
                            .filter(|(_, h)| h.matched == tier)
                            .peekable();
                        if tier_hits.peek().is_none() {
                            continue;
                        }

                        ui.horizontal_wrapped(|ui| {
                            ui.weak(format!("M-CSA – {}", tier.label()));
                            for (i, hit) in tier_hits {
                                ui.selectable_value(
                                    selected,
                                    i,
                                    format!("{}: {}", hit.id, hit.name),
                                )
                                .on_hover_text(format!(
                                    "EC {}. Click to show its catalytic residues.",
                                    hit.ecs.join(", ")
                                ));
                            }
                        });
                    }
                });

            if let Some(hit) = hits.get(*selected) {
                ui.add_space(4.0);
                mcsa_residues(hit, peptide, results, filter, redraw, ui);
            }
        }
    }

    false
}

fn role_color(function_type: &str) -> Color32 {
    match function_type {
        "reactant" => Color32::from_rgb(240, 165, 95),
        "interaction" => Color32::from_rgb(125, 195, 230),
        _ => Color32::from_rgb(175, 175, 190),
    }
}

/// E.g. "Ser42 (chain A)".
fn res_desc(mol: &MoleculePeptide, res_i: usize) -> String {
    let Some(res) = mol.residues.get(res_i) else {
        return String::new();
    };

    let name = match &res.res_type {
        ResidueType::AminoAcid(aa) => aa.to_str(AaIdent::ThreeLetters),
        other => other.to_string(),
    };
    format!(
        "{name}{} (chain {})",
        res.serial_number,
        res_chain_id(mol, res)
    )
}

fn mcsa_residues(
    hit: &McsaHit,
    peptide: Option<&mut MoleculePeptide>,
    results: &Results,
    mut filter: McsaFilter<'_>,
    redraw: &mut RedrawFlags,
    ui: &mut Ui,
) {
    const PDB_LABEL_GUIDE: &str = "PDB residue: author number, then PDB sequence number in \
        parentheses if different, chain, then biological-assembly chain in parentheses if \
        different.";

    if hit.residues.is_empty() {
        ui.label(format!(
            "M-CSA lists no catalytic residues for entry {}.",
            hit.id
        ));
        return;
    }

    let mut pdb_ids: Vec<&str> = hit
        .residues
        .iter()
        .filter_map(|r| r.reference_chain())
        .map(|c| c.pdb_id.as_str())
        .filter(|id| !id.is_empty())
        .collect();
    pdb_ids.sort_unstable();
    pdb_ids.dedup();

    let mut uniprot_ids: Vec<&str> = hit
        .residues
        .iter()
        .filter_map(|r| r.reference_sequence())
        .map(|s| s.uniprot_id.as_str())
        .filter(|id| !id.is_empty())
        .collect();
    uniprot_ids.sort_unstable();
    uniprot_ids.dedup();

    let mut rows = Vec::new();
    let mut warnings = Vec::new();
    let mut chain_ids = Vec::new();
    if let Some(mol) = peptide.as_deref() {
        let mut matched_chains = HashSet::new();
        for residue in &hit.residues {
            let mut mapping = mcsa_residue_matches(mol, residue, results);
            let warning = match &mut filter {
                McsaFilter::Chains(excluded) => {
                    let missing = mapping.matched.is_empty();
                    mapping.matched.retain(|&i| {
                        let id = res_chain_id(mol, &mol.residues[i]);
                        matched_chains.insert(id);
                        !excluded.contains(id)
                    });

                    if missing {
                        format!("No matching residue in {}.", mol.common.ident)
                    } else if mapping.matched.is_empty() {
                        "Its matching residues are in unchecked chains.".to_owned()
                    } else {
                        String::new()
                    }
                }
                McsaFilter::Pocket {
                    distances,
                    cutoff,
                    eligible,
                } => {
                    let warning = screen_mapping(mol, &mut mapping, distances, *cutoff);
                    eligible.extend(mapping.matched.iter().copied());

                    warning
                }
            };
            warnings.push(warning);
            rows.push(mapping.matched);
        }

        chain_ids = mol
            .chains
            .iter()
            .map(|c| c.id.as_str())
            .filter(|id| matched_chains.contains(id))
            .collect();
        chain_ids.dedup();
    }

    let pocket = matches!(filter, McsaFilter::Pocket { .. });
    let is_active = |res_is: &[usize]| {
        peptide.as_deref().is_some_and(|mol| {
            res_is
                .iter()
                .all(|&i| mol.residues.get(i).is_some_and(|r| r.active_site))
        })
    };

    let mut all_matched: Vec<usize> = rows.iter().flatten().copied().collect();
    all_matched.sort_unstable();
    all_matched.dedup();
    // Residues to set, and whether to make them part of the active site.
    let mut to_set: Option<(Vec<usize>, bool)> = None;

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!("Catalytic residues ({}):", hit.residues.len()))
                .color(Color32::WHITE),
        );
        for id in &pdb_ids {
            ui.hyperlink_to(
                format!("PDB {id}"),
                format!("https://www.rcsb.org/structure/{id}"),
            )
            .on_hover_text("M-CSA's reference structure");
        }
        for id in &uniprot_ids {
            ui.hyperlink_to(
                format!("UniProt {id}"),
                format!("https://www.uniprot.org/uniprotkb/{id}"),
            )
            .on_hover_text("M-CSA's reference sequence");
        }

        ui.add_space(12.0);
        ui.weak("Roles:");
        for function_type in ["reactant", "interaction", "spectator"] {
            ui.label(RichText::new(function_type).color(role_color(function_type)));
        }

        if pocket || !chain_ids.is_empty() {
            ui.add_space(12.0);
            if ui
                .add_enabled(
                    !all_matched.is_empty() && !is_active(&all_matched),
                    Button::new(RichText::new("Add all to the active site").color(COLOR_ACTION)),
                )
                .on_hover_text(if pocket {
                    "Mark the closest visible match within the cutoff for each listed residue."
                } else {
                    "Mark matching residues in the checked chains."
                })
                .clicked()
            {
                to_set = Some((all_matched.clone(), true));
            }
        }

        if let McsaFilter::Chains(chains_excluded) = &mut filter
            && !chain_ids.is_empty()
        {
            ui.weak("Chains:");
            for &id in &chain_ids {
                let mut checked = !chains_excluded.contains(id);
                if ui
                    .checkbox(&mut checked, id)
                    .on_hover_text(format!(
                        "Include chain {id}'s residues when marking the active site from these."
                    ))
                    .changed()
                {
                    if checked {
                        chains_excluded.remove(id);
                    } else {
                        chains_excluded.insert(id.to_owned());
                    }
                }
            }
        }
    });

    if pocket && warnings.iter().any(|w| !w.is_empty()) {
        ui.colored_label(
            COLOR_AMBER,
            format!(
                "Add all skips flagged matches ({} eligible).",
                all_matched.len()
            ),
        );
    }

    ScrollArea::vertical()
        .id_salt(("mcsa_residues", hit.id))
        .max_height(220.0)
        .show(ui, |ui| {
            for (i, residue) in hit.residues.iter().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    if let Some(mol) = peptide.as_deref() {
                        let res_is = &rows[i];

                        if res_is.is_empty() {
                            ui.add_enabled(false, Button::new("Active site"))
                                .on_disabled_hover_text(&warnings[i]);
                        } else {
                            let desc: Vec<_> = res_is.iter().map(|&r| res_desc(mol, r)).collect();
                            let verb = if res_is.len() == 1 { "is" } else { "are" };
                            let active = is_active(res_is);

                            if active_site_btn(active, &format!("{} {verb}", desc.join(", ")), ui) {
                                to_set = Some((res_is.clone(), !active));
                            }
                        }
                    }

                    match residue.reference_chain() {
                        Some(chain) => {
                            ui.label(RichText::new(chain.label()).strong().color(Color32::WHITE))
                                .on_hover_text(PDB_LABEL_GUIDE);
                        }
                        None => {
                            ui.weak("Not found in PDB");
                        }
                    }
                    if let Some(seq) = residue.reference_sequence() {
                        ui.label(format!("UniProt {}", seq.label()));
                    }

                    ui.weak(residue.location_description());
                    if !residue.ptm.is_empty() {
                        ui.label(format!("PTM: {}", residue.ptm))
                            .on_hover_text("Modified residue code");
                    }

                    if let Some(chain) = residue.reference_chain()
                        && !chain.domain_cath_id.is_empty()
                    {
                        ui.hyperlink_to(
                            format!("CATH {}", chain.domain_cath_id),
                            format!(
                                "https://www.cathdb.info/version/latest/superfamily/{}",
                                chain.domain_cath_id
                            ),
                        )
                        .on_hover_text(format!("Domain {}", chain.domain_name));
                    }
                });

                ui.indent(("mcsa_residue", hit.id, i), |ui| {
                    if let McsaFilter::Pocket { distances, .. } = &filter
                        && let Some(mol) = peptide.as_deref()
                    {
                        if let Some(&r) = rows[i].first()
                            && let Some(distance) = distances[r]
                        {
                            ui.label(format!("{} · {distance:.1} Å", res_desc(mol, r)));
                        } else {
                            ui.colored_label(COLOR_AMBER, &warnings[i]);
                        }
                    }

                    ui.horizontal_wrapped(|ui| {
                        let roles = residue.distinct_roles();
                        for (j, role) in roles.iter().enumerate() {
                            let text = if j + 1 < roles.len() {
                                format!("{},", role.function)
                            } else {
                                role.function.clone()
                            };
                            let hover = [&role.function_type, &role.group_function, &role.emo]
                                .into_iter()
                                .filter(|s| !s.is_empty())
                                .map(String::as_str)
                                .collect::<Vec<_>>()
                                .join(" · ");

                            ui.label(RichText::new(text).color(role_color(&role.function_type)))
                                .on_hover_text(hover);
                        }
                    });

                    if !residue.main_annotation.is_empty() {
                        ui.add(
                            egui::Label::new(RichText::new(&residue.main_annotation).weak()).wrap(),
                        );
                    }
                });
                ui.add_space(4.0);
            }
        });

    if let Some((res_is, active)) = to_set
        && let Some(mol) = peptide
    {
        for i in res_is {
            if let Some(res) = mol.residues.get_mut(i) {
                res.active_site = active;
            }
        }
        redraw.peptide = true;
    }
}

fn reaction_card(
    reaction: &Reaction,
    state: &ReactionsState,
    diagram_scale: f32,
    clicked: &mut Option<(u32, String)>,
    diagram_requests: &mut Vec<DiagramRequest>,
    ui: &mut Ui,
) {
    Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.hyperlink_to(
                reaction.accession(),
                format!("https://www.rhea-db.org/rhea/{}", reaction.id),
            );
            if !reaction.ec_numbers.is_empty() {
                ui.weak("EC");

                for (index, number) in reaction.ec_numbers.iter().enumerate() {
                    if index > 0 {
                        ui.weak(",");
                    }
                    ui.hyperlink_to(number, format!("https://enzyme.expasy.org/EC/{number}"))
                        .on_hover_text("Open the ExPASy ENZYME entry in browser");
                }
            }
            ui.weak(format!("{} annotated enzymes", reaction.enzyme_count));
        });
        ui.add(egui::Label::new(&reaction.equation).wrap());
        ui.add_space(6.0);

        // Split only at spaced delimiters: H(+) and names containing '+' remain intact, and
        // stoichiometric coefficients stay attached to their participants. Master reactions have
        // undefined direction, so '=' is more accurate than implying a one-way or reversible arrow.
        if let Some((left, right)) = reaction.equation.split_once(" = ") {
            let equals_width = 36.0;
            let spacing = ui.spacing().item_spacing.x;
            let available_for_sides = ui.available_width() - equals_width - 2.0 * spacing;
            let side_width = (available_for_sides / 2.0).max(0.0);

            // Top-aligned, unlike `ui.horizontal`: that centers each column on the height of the
            // columns before it, which pushed the "=" and right side below the left side.
            ui.with_layout(Layout::left_to_right(Align::Min), |ui| {
                ui.allocate_ui_with_layout(
                    vec2(side_width, 0.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_max_width(side_width);
                        side(
                            left,
                            &reaction.reactants,
                            "Left side",
                            Color32::from_rgb(125, 195, 230),
                            state,
                            diagram_scale,
                            clicked,
                            diagram_requests,
                            ui,
                        );
                    },
                );

                // Line up with the molecule names, below each side's label.
                let label_height =
                    ui.text_style_height(&TextStyle::Small) + ui.spacing().item_spacing.y;
                let name_height = name_row_height(ui);
                let (rect, response) = ui.allocate_exact_size(
                    vec2(equals_width, label_height + name_height),
                    Sense::hover(),
                );
                ui.painter().text(
                    pos2(
                        rect.center().x,
                        rect.min.y + label_height + name_height / 2.0,
                    ),
                    Align2::CENTER_CENTER,
                    "=",
                    FontId::proportional(28.0),
                    ui.visuals().text_color(),
                );
                response.on_hover_text("Direction unspecified");

                ui.allocate_ui_with_layout(
                    vec2(side_width, 0.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_max_width(side_width);
                        side(
                            right,
                            &reaction.products,
                            "Right side",
                            Color32::from_rgb(150, 215, 170),
                            state,
                            diagram_scale,
                            clicked,
                            diagram_requests,
                            ui,
                        );
                    },
                );
            });
        }
        if let Some(go) = &reaction.go {
            ui.add_space(4.0);
            ui.weak(&go.label);
        }
    });
}

fn side(
    equation: &str,
    participants: &ReactionSide,
    label: &str,
    color: Color32,
    state: &ReactionsState,
    diagram_scale: f32,
    clicked: &mut Option<(u32, String)>,
    diagram_requests: &mut Vec<DiagramRequest>,
    ui: &mut Ui,
) {
    ui.label(RichText::new(label).small().color(color));

    let names: Vec<&str> = equation.split(" + ").collect();
    let spacing = ui.spacing().item_spacing.x;
    let molecule_width = ui
        .available_width()
        .min(crate::mol_diagrams::DIAGRAM_WIDTH * diagram_scale);

    // Wrap manually, so each row of names sits on its own row of diagrams. Count a "+" column
    // with every molecule; this may fit one fewer on the first row, but never overflows.
    let column_width = molecule_width + PLUS_WIDTH + 2.0 * spacing;
    let per_row = (((ui.available_width() + spacing) / column_width) as usize).max(1);

    // `Align::Min`: a vertically-centered row staggers entries of different heights.
    let row_layout = Layout::left_to_right(Align::Min);

    for (row, row_names) in names.chunks(per_row).enumerate() {
        let first = row * per_row;

        // Names. A wrapped name makes the whole row taller, keeping the diagrams level.
        ui.with_layout(row_layout, |ui| {
            for (index, &participant) in row_names.iter().enumerate() {
                let index = first + index;
                if index > 0 {
                    let (rect, _) = ui
                        .allocate_exact_size(vec2(PLUS_WIDTH, name_row_height(ui)), Sense::hover());
                    ui.painter().text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        "+",
                        TextStyle::Button.resolve(ui.style()),
                        color,
                    );
                }

                cell(ui, molecule_width, |ui| {
                    // The filtered ChEBI-only list cannot be zipped with names: generic
                    // RHEA-COMP participants would shift every subsequent link.
                    let Some(id) = participant_chebi_id(participants, equation, index) else {
                        Frame::new()
                            .fill(color.gamma_multiply(0.12))
                            .corner_radius(4)
                            .inner_margin(5)
                            .show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(RichText::new(participant).strong()).wrap(),
                                )
                                .on_hover_text(
                                    "Rhea does not provide a ChEBI ID for this participant.",
                                );
                            });
                        return;
                    };

                    let queried = matches!(
                        state.selected.as_ref(),
                        Some(Query::Chebi(query_id)) if *query_id == id
                    );
                    let loading = state.participant_action == ParticipantAction::Download
                        && state.downloads.contains_key(&id);
                    let action = match state.participant_action {
                        ParticipantAction::OpenChebiPage => "Open ChEBI molecule page in browser",
                        ParticipantAction::Download => "Download and open in Molchanica",
                        ParticipantAction::OpenRheaPage => "Open reaction",
                    };
                    let fill = if queried {
                        Color32::from_rgb(90, 105, 35)
                    } else {
                        color.gamma_multiply(0.12)
                    };
                    let text_color = if queried { Color32::WHITE } else { color };
                    let button = Button::new(RichText::new(participant).strong().color(text_color))
                        .fill(fill)
                        .frame(true)
                        .wrap_mode(egui::TextWrapMode::Wrap);

                    if ui
                        .add_enabled(!loading, button)
                        .on_hover_text(format!("CHEBI:{id} — {action}"))
                        .clicked()
                    {
                        let name = participants
                            .participant_names
                            .get(index)
                            .cloned()
                            .unwrap_or_else(|| participant.to_owned());
                        *clicked = Some((id, name));
                    }
                });
            }
        });

        // Diagrams, in the same column positions as the names above.
        ui.with_layout(row_layout, |ui| {
            for index in first..first + row_names.len() {
                if index > 0 {
                    ui.allocate_exact_size(vec2(PLUS_WIDTH, 0.0), Sense::hover());
                }

                cell(ui, molecule_width, |ui| {
                    if let Some(id) = participant_chebi_id(participants, equation, index) {
                        let retry = state.diagrams.show(id, diagram_scale, ui);
                        diagram_requests.push(DiagramRequest::new(id, None, retry));
                    } else {
                        ui.weak("No 2D structure: no ChEBI ID supplied.");
                    }
                });
            }
        });
    }
}

/// Scales the 2D molecule diagrams in both reaction popups. Saved with the preferences.
pub(super) fn diagram_scale_slider(to_save: &mut ToSave, ui: &mut Ui) {
    ui.label("Diagram size:");
    if ui
        .add(
            Slider::new(
                &mut to_save.reaction_diagram_scale,
                DIAGRAM_SCALE_MIN..=DIAGRAM_SCALE_MAX,
            )
            .fixed_decimals(1)
            .suffix("×"),
        )
        .on_hover_text("Scale the molecule structure diagrams.")
        .changed()
    {
        // Flushed by `check_prefs_save`, rather than writing the file on every drag step.
        to_save.save_flag = true;
    }
}

/// A fixed-width, top-aligned column entry, so names and diagrams share column positions.
pub(super) fn cell(ui: &mut Ui, width: f32, add_contents: impl FnOnce(&mut Ui)) {
    ui.allocate_ui_with_layout(vec2(width, 0.0), Layout::top_down(Align::Min), |ui| {
        ui.set_width(width);
        add_contents(ui);
    });
}

/// Height of a single-line molecule button; "+" and "=" are centered on it.
pub(super) fn name_row_height(ui: &Ui) -> f32 {
    let text = ui.text_style_height(&TextStyle::Button) + 2.0 * ui.spacing().button_padding.y;
    text.max(ui.spacing().interact_size.y)
}

fn participant_chebi_id(side: &ReactionSide, equation: &str, index: usize) -> Option<u32> {
    // If an unexpected equation cannot be aligned, leave it unlinked rather than guess an ID.
    if side.participant_identifiers.len() != equation.split(" + ").count() {
        return None;
    }
    side.participant_identifiers
        .get(index)?
        .strip_prefix("CHEBI:")?
        .parse()
        .ok()
}
