//! Review protein contacts and mapped M-CSA residues for the selected poses.

use std::collections::BTreeSet;

use egui::{Button, DragValue, RichText, ScrollArea, TextWrapMode, Ui};
use mol_defs::molecules::{MolType, peptide::MoleculePeptide};
use na_seq::Element;

use super::{Window, regions::RegionData, section_header};
use crate::{
    quantum_chem::pocket::{self, Residue},
    reactions::{Entry, McsaEntry, Query, ReactionsState, mcsa_residue_matches},
    state::State,
    ui::{
        COLOR_ACTION, COLOR_ACTIVE, COLOR_AMBER, COLOR_REMOVE,
        misc::active_color,
        popup::{
            quantum_chem::visible_indices,
            reactions::{McsaFilter, mcsa_results, nearest_copy},
        },
    },
    util::RedrawFlags,
};

/// Distance filters and M-CSA search used to review potential catalytic residues.
pub(super) struct Controls {
    nearby: bool,
    side_cutoff: f64,
    mcsa_cutoff: f64,
    query: Option<Query>,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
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
        let ids = visible_indices(state, (MolType::Peptide, self.protein, &p.common))
            .filter(|&i| {
                !p.common.atoms[i]
                    .residue
                    .is_some_and(|r| self.placement.omits(r))
            })
            .collect::<Vec<_>>();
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
            let label = if controls.nearby {
                RichText::new("Hide nearby residues").color(COLOR_REMOVE)
            } else {
                RichText::new("Find nearby residues")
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

        if controls.nearby && pose.is_ok() {
            let mut contacts: Vec<_> = list
                .iter()
                .filter(|r| distances[r.index].is_some() && r.side_distance <= controls.side_cutoff)
                .collect();
            contacts.sort_by(|a, b| a.side_distance.total_cmp(&b.side_distance));
            nearby_rows(p, &contacts, redraw, ui);
        }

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

fn nearby_rows(
    p: &mut MoleculePeptide,
    contacts: &[&Residue],
    redraw: &mut RedrawFlags,
    ui: &mut Ui,
) {
    if contacts.is_empty() {
        ui.weak("No side-chain contacts. Check the ligand pose, visible chains and cutoff.");
        return;
    }

    ui.horizontal_wrapped(|ui| {
        let count = contacts.len();
        let noun = if count == 1 {
            "candidate"
        } else {
            "candidates"
        };
        ui.label(format!("{count} {noun}"));

        let can_add = contacts.iter().any(|r| !p.residues[r.index].active_site);
        if ui
            .add_enabled(
                can_add,
                Button::new(RichText::new("Add nearby to active site").color(COLOR_ACTION)),
            )
            .clicked()
        {
            for r in contacts {
                p.residues[r.index].active_site = true;
            }
            redraw.peptide = true;
        }

        ui.weak("Proximity alone cannot establish a catalytic role.");
    });

    ScrollArea::vertical()
        .id_salt("nearby_catalytic")
        .max_height(140.)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for r in contacts {
                    let active = &mut p.residues[r.index].active_site;
                    let label = format!("{}   {:.2} Å", r.name, r.side_distance);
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
