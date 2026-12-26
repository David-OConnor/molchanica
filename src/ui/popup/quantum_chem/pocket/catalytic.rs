//! Review protein contacts and mapped M-CSA residues for the selected poses.

use std::collections::BTreeSet;

use egui::{Button, DragValue, RichText, ScrollArea, TextEdit, TextWrapMode, Ui};
use mol_defs::molecules::peptide::MoleculePeptide;
use na_seq::Element;

use super::{Window, hetero, regions::RegionData, section_header};
use crate::{
    quantum_chem::pocket::{self, Residue},
    reactions::{Entry, McsaEntry, Query, ReactionsState, mcsa_residue_matches},
    state::State,
    ui::{
        COLOR_ACTION, COLOR_ACTIVE, COLOR_AMBER, COLOR_REMOVE,
        misc::active_color,
        popup::{
            protein_res_management::{res_chain_id, res_matches_search},
            reactions::{McsaFilter, mcsa_results, nearest_copy},
        },
    },
    util::RedrawFlags,
};

/// Residue search, distance filters and M-CSA lookup.
pub(super) struct Controls {
    pub(super) search: String,
    nearby: bool,
    side_cutoff: f64,
    mcsa_cutoff: f64,
    query: Option<Query>,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            search: String::new(),
            nearby: false,
            side_cutoff: 4.,
            mcsa_cutoff: 8.,
            query: None,
        }
    }
}

fn catalytic_header(marked: &[&Residue], ui: &mut Ui) -> bool {
    let open = section_header(ui, "2   Catalytic residue selection", |ui, _| {
        if marked.is_empty() {
            ui.colored_label(COLOR_AMBER, "0 catalytic residues selected");
            return;
        }

        let count = marked.len();
        let names = marked
            .iter()
            .map(|r| r.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");

        ui.colored_label(COLOR_ACTIVE, format!("{count} selected: {names}"));
    });

    if open {
        ui.label(
            "Marks the residues involved in catalysis. In section 4, you can let them move \
             and choose individual side chains for the QM region.",
        );
    }

    open
}

impl Window {
    pub(super) fn catalytic_residues(
        &mut self,
        state: &mut State,
        redraw: &mut RedrawFlags,
        ui: &mut Ui,
    ) -> RegionData {
        let Some(p) = state.peptides.get(self.protein) else {
            if catalytic_header(&[], ui) {
                ui.weak("Select a protein in Complex.");
            }

            return RegionData::default();
        };

        let mut ligand_atoms = Vec::new();
        let pose = self.mols(state).and_then(|mols| {
            if p.common.atom_posits.len() != p.common.atoms.len() {
                return Err("The protein needs a complete 3D pose.".into());
            }

            for (_, _, mol) in mols.into_iter().skip(1) {
                let start = ligand_atoms.len();
                for (atom, &pos) in mol.atoms.iter().zip(&mol.atom_posits) {
                    if atom.element != Element::Hydrogen {
                        ligand_atoms.push(pos);
                    }
                }

                if ligand_atoms.len() == start {
                    return Err(format!("{} needs a 3D pose with heavy atoms.", mol.ident));
                }
            }

            Ok(())
        });

        if pose.is_err() {
            ligand_atoms.clear();
        }

        // Omit before numbering so the ORCA preview uses the prepared atom order.
        let ids = hetero::indices(p, &self.settings).collect::<Vec<_>>();
        let mut data = RegionData {
            list: pocket::residues(p, &ids, &ligand_atoms),
            indices: ids,
            evidence: BTreeSet::new(),
        };
        let list = &mut data.list;

        let mut distances = vec![None; p.residues.len()];
        for r in list.iter() {
            if r.protein {
                distances[r.index] = Some(r.distance);
            }
        }

        let marked: Vec<_> = list.iter().filter(|r| r.catalytic()).collect();
        let controls = &mut self.catalytic;
        if !catalytic_header(&marked, ui) {
            controls.folded_matches(
                p,
                &mut state.ui.reactions,
                &distances,
                &mut data.evidence,
                ui,
            );

            return data;
        }

        if let Err(message) = &pose
            && super::complex::has_visible_protein(p)
        {
            ui.colored_label(COLOR_AMBER, message);
        }

        let p = &mut state.peptides[self.protein];
        ui.horizontal_wrapped(|ui| {
            let search = ui
                .add(
                    TextEdit::singleline(&mut controls.search)
                        .hint_text("Search residues (Arg, 42, Arg 90)")
                        .desired_width(200.),
                )
                .on_hover_text(
                    "A number alone matches that residue number exactly. Try 42, R90 or Arg 90 chain B.",
                );
            if !controls.search.is_empty() && ui.small_button("Clear").clicked() {
                controls.search.clear();
                search.request_focus();
            }

            let nearby = controls.nearby && pose.is_ok();
            let searching = !controls.search.trim().is_empty();
            let label = match (nearby, searching) {
                (true, false) => RichText::new("Hide nearby residues").color(COLOR_REMOVE),
                (false, false) => RichText::new("Find nearby residues"),
                (true, true) => RichText::new("Search all visible residues"),
                (false, true) => RichText::new("Limit to nearby residues"),
            };
            if ui
                .add_enabled(pose.is_ok(), Button::new(label))
                .on_hover_text(
                    "Minimum distance from a side-chain heavy atom to any ligand heavy atom.",
                )
                .clicked()
            {
                controls.nearby = !controls.nearby;
            }

            ui.label("Side-chain cutoff");
            ui.add(
                DragValue::new(&mut controls.side_cutoff)
                    .range(1.0..=12.)
                    .speed(0.1)
                    .suffix(" Å"),
            );
        });

        let cutoff = (controls.nearby && pose.is_ok()).then_some(controls.side_cutoff);
        candidate_rows(p, list, &controls.search, cutoff, redraw, ui);

        controls.mcsa(
            p,
            &mut state.ui.reactions,
            &distances,
            &mut data.evidence,
            redraw,
            ui,
        );

        if !marked.is_empty() {
            ui.collapsing("Review catalytic residues on visible chains", |ui| {
                ui.horizontal_wrapped(|ui| {
                    for r in marked {
                        if ui
                            .small_button(format!("{} ×", r.name))
                            .on_hover_text("Remove from the active site")
                            .clicked()
                        {
                            p.residues[r.index].active_site = false;
                            redraw.peptide = true;
                        }
                    }
                });
            });
        }

        for r in list {
            r.marked = p.residues[r.index].active_site;
        }

        data
    }
}

fn candidate_rows(
    p: &mut MoleculePeptide,
    list: &[Residue],
    search: &str,
    cutoff: Option<f64>,
    redraw: &mut RedrawFlags,
    ui: &mut Ui,
) {
    let search = search.trim().to_lowercase();
    if cutoff.is_none() && search.is_empty() {
        return;
    }

    let serial = search.parse::<u32>().ok();
    let mut candidates: Vec<_> = list
        .iter()
        .filter(|r| r.protein && cutoff.is_none_or(|d| r.side_distance <= d))
        .filter(|r| {
            let res = &p.residues[r.index];
            if let Some(sn) = serial {
                return res.serial_number == sn;
            }

            search.is_empty() || res_matches_search(&search, res, res_chain_id(p, res))
        })
        .collect();

    if candidates.is_empty() {
        ui.weak(if search.is_empty() {
            "No side-chain contacts. Check the ligand pose, visible chains and cutoff."
        } else if cutoff.is_some() {
            "No matching residues within the side-chain cutoff."
        } else {
            "No matching residues on visible chains."
        });
        return;
    }

    candidates.sort_by(|a, b| a.side_distance.total_cmp(&b.side_distance));
    ui.horizontal_wrapped(|ui| {
        let count = candidates.len();
        let noun = if count == 1 {
            "candidate"
        } else {
            "candidates"
        };
        ui.label(format!("{count} {noun}"));

        let can_add = candidates.iter().any(|r| !p.residues[r.index].active_site);
        let label = if search.is_empty() {
            "Add nearby to active site"
        } else {
            "Add matches to active site"
        };
        if ui
            .add_enabled(
                can_add,
                Button::new(RichText::new(label).color(COLOR_ACTION)),
            )
            .clicked()
        {
            for r in &candidates {
                p.residues[r.index].active_site = true;
            }
            redraw.peptide = true;
        }

        if cutoff.is_some() {
            ui.weak("Proximity alone cannot establish a catalytic role.");
        }
    });

    ScrollArea::vertical()
        .id_salt("nearby_catalytic")
        .max_height(140.)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for r in candidates {
                    let active = &mut p.residues[r.index].active_site;
                    let label = if r.side_distance.is_finite() {
                        format!("{}   {:.2} Å", r.name, r.side_distance)
                    } else {
                        r.name.clone()
                    };
                    let button = Button::new(RichText::new(label).color(active_color(*active)))
                        .wrap_mode(TextWrapMode::Extend);
                    let hint = if *active {
                        "Remove from the active site"
                    } else {
                        "Add to the active site"
                    };

                    if ui.add(button).on_hover_text(hint).clicked() {
                        *active = !*active;
                        redraw.peptide = true;
                    }
                }
            });
        });
}

impl Controls {
    fn protein_query(&self, p: &MoleculePeptide) -> Query {
        // SIFTS may arrive while a PDB lookup is in progress.
        match &self.query {
            Some(Query::Pdb(id)) if id == &p.common.ident => Query::Pdb(id.clone()),
            _ => Query::protein(p),
        }
    }

    /// Keep the Moveable residues labels current while this section is closed.
    fn folded_matches(
        &self,
        p: &MoleculePeptide,
        lookup: &mut ReactionsState,
        distances: &[Option<f64>],
        eligible: &mut BTreeSet<usize>,
        ui: &Ui,
    ) {
        let Some(query) = &self.query else {
            return;
        };

        if *query != self.protein_query(p) {
            return;
        }

        let Some(Entry::Ready(results)) = lookup.cache.get(query) else {
            return;
        };

        let Some(entry) = lookup.mcsa.get(&results.query) else {
            lookup.search_mcsa(query);
            ui.request_repaint();
            return;
        };

        if let McsaEntry::Ready { hits, selected } = entry
            && let Some(hit) = hits.get(*selected)
        {
            for residue in &hit.residues {
                let mapping = mcsa_residue_matches(p, residue, results);
                if let Some((i, d)) = nearest_copy(&mapping, distances)
                    && d <= self.mcsa_cutoff
                {
                    eligible.insert(i);
                }
            }
        }
    }

    fn mcsa(
        &mut self,
        p: &mut MoleculePeptide,
        lookup: &mut ReactionsState,
        distances: &[Option<f64>],
        eligible: &mut BTreeSet<usize>,
        redraw: &mut RedrawFlags,
        ui: &mut Ui,
    ) {
        let query = self.protein_query(p);

        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Query M-CSA")
                .on_hover_text("Search by UniProt, Rhea cross-references and EC number.")
                .clicked()
            {
                self.query = Some(query.clone());
                lookup.load(query.clone());
                ui.ctx().request_repaint();
            }

            ui.label("M-CSA cutoff");
            ui.add(
                DragValue::new(&mut self.mcsa_cutoff)
                    .range(1.0..=20.)
                    .speed(0.1)
                    .suffix(" Å"),
            )
            .on_hover_text(
                "Heavy-atom distance to the nearest ligand, including backbone contacts.",
            );

            if self.query.as_ref() == Some(&query)
                && ui
                    .small_button(RichText::new("Hide M-CSA results").color(COLOR_REMOVE))
                    .clicked()
            {
                self.query = None;
            }
        });

        if self.query.as_ref() != Some(&query) {
            return;
        }

        let Some(entry) = lookup.cache.get(&query) else {
            return;
        };

        match entry {
            Entry::Loading(_) => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Looking up UniProt and Rhea records…");
                });
            }
            Entry::Failed(error) => {
                ui.colored_label(COLOR_AMBER, error);
                if ui.button("Retry lookup").clicked() {
                    lookup.cache.remove(&query);
                    lookup.load(query);
                    ui.ctx().request_repaint();
                }
            }
            Entry::Ready(results) => {
                for warning in &results.warnings {
                    ui.colored_label(COLOR_AMBER, warning);
                }

                let title = p.common.ident.clone();
                let filter = McsaFilter::Pocket {
                    distances,
                    cutoff: self.mcsa_cutoff,
                    eligible,
                };

                if !lookup.mcsa.contains_key(&results.query)
                    || mcsa_results(
                        &mut lookup.mcsa,
                        filter,
                        &title,
                        results,
                        Some(p),
                        redraw,
                        ui,
                    )
                {
                    lookup.search_mcsa(&query);
                    ui.ctx().request_repaint();
                }
            }
        }
    }
}
