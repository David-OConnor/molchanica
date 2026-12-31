//! Choose the assembly and place reactants before taking the QC snapshot.

use bio_files::ResidueType;
use egui::{Button, ComboBox, PopupCloseBehavior, RichText, TextEdit, Ui};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{Atom, MolType, peptide::MoleculePeptide};
use na_seq::Element;

use super::{Window, mol_name, section_header};
use crate::{
    drawing::peptide::PointGrid,
    state::State,
    ui::{
        COLOR_ACTION, COLOR_ACTIVE, COLOR_AMBER,
        popup::{
            atom_pairs, binding,
            move_to::{self, Target},
            protein_res_management,
        },
    },
    util::{RedrawFlags, handle_err},
};

const REFERENCE_DISTANCE: f32 = 5.;

pub(super) fn protein_atom(p: &MoleculePeptide, atom: &Atom) -> bool {
    !atom.hetero
        && atom
            .residue
            .and_then(|r| p.residues.get(r))
            .is_some_and(|r| matches!(r.res_type, ResidueType::AminoAcid(_)))
}

fn protein_chains(p: &MoleculePeptide) -> impl Iterator<Item = usize> + '_ {
    p.chains.iter().enumerate().filter_map(|(i, c)| {
        c.atoms
            .iter()
            .any(|&a| protein_atom(p, &p.common.atoms[a]))
            .then_some(i)
    })
}

pub(super) fn has_visible_protein(p: &MoleculePeptide) -> bool {
    if p.chains.is_empty() {
        return p.common.atoms.iter().any(|a| protein_atom(p, a));
    }

    protein_chains(p).any(|i| p.chains[i].visible)
}

/// Build the grid only when checking a selected reference or an open picker.
fn reference_filter(p: &MoleculePeptide) -> impl FnMut(&Target) -> bool + '_ {
    let mut grid = None;
    let mol = &p.common;

    move |t| {
        let Some(r) = t.residue else {
            return true;
        };

        let points = grid.get_or_insert_with(|| {
            let positions = mol
                .atoms
                .iter()
                .zip(&mol.atom_posits)
                .filter(|(a, _)| a.element != Element::Hydrogen && protein_atom(p, a))
                .filter(|(a, _)| {
                    a.chain
                        .and_then(|i| p.chains.get(i))
                        .map_or(p.chains.is_empty(), |c| c.visible)
                })
                .map(|(_, &pos)| pos.into())
                .collect::<Vec<_>>();

            PointGrid::new(&positions, REFERENCE_DISTANCE)
        });

        p.residues[r].atoms.iter().any(|&i| {
            let atom = &mol.atoms[i];

            atom.hetero
                && atom.element != Element::Hydrogen
                && mol
                    .atom_posits
                    .get(i)
                    .is_some_and(|&pos| points.any_within(pos.into(), REFERENCE_DISTANCE))
        })
    }
}

/// Tracks the reactant being placed and its target.
#[derive(Default)]
pub(super) struct Placement {
    pub(super) slot: usize,
    pub(super) target: Option<Target>,
    pub(super) placed: bool,
    pub(super) pairs: atom_pairs::Editor,
    search: String,
}

fn ligand_name(state: &State, i: usize) -> String {
    mol_name(state, &(MolType::Ligand, i, &state.ligands[i].common))
}

impl Window {
    pub(in crate::ui::popup) fn move_overlay(&self) -> Option<atom_pairs::Overlay> {
        self.placement.pairs.overlay()
    }

    pub(in crate::ui::popup) fn move_target(&self) -> Option<&Target> {
        if !self.visible
            || self.settings.water
            || self.ligands.is_empty()
            || self.review.is_some()
            || self.report.is_some()
            || self.placement.placed
        {
            return None;
        }

        self.placement.target.as_ref()
    }

    fn ligand_picker(&mut self, state: &State, slot: usize, width: f32, ui: &mut Ui) -> bool {
        let mut selected = self.ligands.get(slot).copied();
        let label = selected
            .map(|i| ligand_name(state, i))
            .unwrap_or_else(|| "Choose ligand…".into());
        ui.label(if slot == 0 && self.ligands.len() <= 1 {
            "Ligand:".into()
        } else {
            format!("Ligand {}:", slot + 1)
        });
        ComboBox::from_id_salt(("reactant", slot))
            .width(width)
            .truncate()
            .selected_text(&label)
            .show_ui(ui, |ui| {
                if state.ligands.is_empty() {
                    ui.weak("Open a small molecule first.");
                }

                for i in 0..state.ligands.len() {
                    if Some(i) == selected || !self.ligands.contains(&i) {
                        ui.selectable_value(&mut selected, Some(i), ligand_name(state, i));
                    }
                }
            })
            .response
            .on_hover_text(label);

        if let Some(i) = selected {
            if let Some(prev) = self.ligands.get_mut(slot) {
                *prev = i;
            } else {
                self.ligands.push(i);
            }
        }

        self.ligands.len() > 1
            && ui
                .small_button("Remove")
                .on_hover_text("Remove this reactant from the calculation.")
                .clicked()
    }

    fn molecule_pickers(&mut self, state: &State, ui: &mut Ui) {
        let protein = self.protein;
        let width = ((ui.available_width() - 240.) * 0.5).clamp(110., 230.);
        let mut remove = None;

        ui.horizontal_wrapped(|ui| {
            if !self.settings.water {
                let name = |i: usize| {
                    state
                        .peptides
                        .get(i)
                        .map(|p| mol_name(state, &(MolType::Peptide, i, &p.common)))
                        .unwrap_or_else(|| "Choose protein…".into())
                };
                let label = name(self.protein);
                ui.label("Protein:");
                ComboBox::from_id_salt("pocket_protein")
                    .width(width)
                    .truncate()
                    .selected_text(&label)
                    .show_ui(ui, |ui| {
                        if state.peptides.is_empty() {
                            ui.weak("Open a protein first.");
                        }

                        for i in 0..state.peptides.len() {
                            ui.selectable_value(&mut self.protein, i, name(i));
                        }
                    })
                    .response
                    .on_hover_text(label);
            }

            if self.ligand_picker(state, 0, width, ui) {
                remove = Some(0);
            }

            if !self.ligands.is_empty() && self.ligands.len() < state.ligands.len() {
                ui.menu_button("+ Ligand", |ui| {
                    for i in 0..state.ligands.len() {
                        if !self.ligands.contains(&i) && ui.button(ligand_name(state, i)).clicked()
                        {
                            self.ligands.push(i);
                            self.placement.slot = self.ligands.len() - 1;
                            ui.close();
                        }
                    }
                });
            }
        });

        for slot in 1..self.ligands.len() {
            ui.horizontal(|ui| {
                if self.ligand_picker(state, slot, width, ui) {
                    remove = Some(slot);
                }
            });
        }
        if let Some(slot) = remove {
            self.ligands.remove(slot);
            if slot < self.placement.slot {
                self.placement.slot -= 1;
            }
        }

        if protein != self.protein {
            self.placement = Placement::default();
            self.sterics = Default::default();
            self.settings.include.clear();
            self.settings.exclude.clear();
            self.settings.quantum.clear();
            self.settings.included_hetero.clear();
            self.hetero_search.clear();
            self.manual_electronic.qm = false;
            self.catalytic.search.clear();
            self.filter.clear();
            self.seed = None;
        }
    }

    pub(super) fn participants(
        &mut self,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        redraw: &mut RedrawFlags,
        ui: &mut Ui,
    ) {
        let previous = self.ligands.clone();
        self.ligands.retain(|&i| i < state.ligands.len());

        let open = section_header(ui, "1   Molecule arrangement / complex", |ui, open| {
            if open {
                ui.selectable_value(&mut self.settings.water, false, "Protein pocket");
                ui.selectable_value(&mut self.settings.water, true, "Water / free");
            }

            let mut parts = Vec::new();
            if self.settings.water {
                if !open {
                    parts.push("Water / free".into());
                }
            } else if let Some(p) = state.peptides.get(self.protein) {
                let name = mol_name(state, &(MolType::Peptide, self.protein, &p.common));
                parts.push(format!("Enzyme: {name}"));
            }

            if !self.ligands.is_empty() {
                let label = if self.ligands.len() == 1 {
                    "Ligand"
                } else {
                    "Ligands"
                };
                let names = self
                    .ligands
                    .iter()
                    .map(|&i| ligand_name(state, i))
                    .collect::<Vec<_>>();
                parts.push(format!("{label}: {}", names.join(" + ")));
            }

            if !parts.is_empty() {
                ui.colored_label(COLOR_ACTIVE, parts.join(". "));
            }
        });

        if open {
            if !self.settings.water {
                ui.label("Selects the enzyme and ligand, and positions the ligand in the catalytic site.");
            }

            self.molecule_pickers(state, ui);
        }

        if previous != self.ligands {
            self.sterics = Default::default();
            self.comparison = None;
            self.placement.placed = false;
            self.placement.slot = self
                .placement
                .slot
                .min(self.ligands.len().saturating_sub(1));
            self.seed = None;

            // Keep atom picks with their reactant when a slot is removed.
            for change in &mut self.changes {
                for entry in &mut change.pair {
                    if let Some(site) = entry
                        && let Some(i) = previous.get(site.ligand)
                    {
                        if let Some(slot) = self.ligands.iter().position(|l| l == i) {
                            site.ligand = slot;
                        } else {
                            *entry = None;
                            change.end.clear();
                            change.product_distance = None;
                        }
                    }
                }
            }
        }

        if !open {
            return;
        }

        if self.settings.water {
            ui.label("Implicit water. The run starts from the reactants’ positions in the scene.");
            return;
        }

        let Some(p) = state.peptides.get(self.protein) else {
            return;
        };

        let indices = protein_chains(p).collect::<Vec<_>>();
        let chains = indices.iter().map(|&i| {
            let c = &p.chains[i];

            (c.id.as_str(), c.visible)
        });
        if !indices.is_empty()
            && let Some(action) =
                protein_res_management::chain_buttons(ui, "Visible chains:", chains)
        {
            protein_res_management::apply_chain_visibility(
                state,
                self.protein,
                action,
                indices.into_iter(),
                redraw,
            );
        }

        let p = &state.peptides[self.protein];
        self.hetero_controls(p, ui);

        let visible = has_visible_protein(p);
        if !visible {
            self.placement.clear_target();
            ui.colored_label(COLOR_AMBER, "Show at least one protein chain.");
        } else if !self.ligands.is_empty() {
            self.placement.show(
                state,
                self.protein,
                &self.ligands,
                scene,
                updates,
                redraw,
                ui,
            );
            self.reference_control(&state.peptides[self.protein], ui);
            self.steric_controls(state, scene, updates, redraw, ui);
        }

        ui.horizontal_wrapped(|ui| {
            let ligand = self.ligands.get(self.placement.slot).copied();
            if ui
                .add_enabled(
                    visible && ligand.is_some(),
                    Button::new("Find a binding site with Boltz-2"),
                )
                .on_hover_text("Open Binding with this ligand and the visible protein chains.")
                .on_disabled_hover_text("Choose a ligand and show a protein chain.")
                .clicked()
                && let Some(i) = ligand
                && let Err(error) = binding::open_for_complex(state, self.protein, i)
            {
                handle_err(&mut state.ui, error);
            }
        });
    }
}

impl Placement {
    pub(super) fn clear_target(&mut self) {
        self.pairs = Default::default();
        self.target = None;
        self.search.clear();
    }

    fn reference_picker(
        &mut self,
        p: &MoleculePeptide,
        mut choices: Vec<Target>,
        heavy: usize,
        ui: &mut Ui,
    ) -> Option<Target> {
        let mut nearby = reference_filter(p);
        if self
            .target
            .as_ref()
            .is_some_and(|t| !choices.contains(t) || !nearby(t))
        {
            self.target = None;
            self.search.clear();
        }

        let mut pick = None;
        let label = self
            .target
            .as_ref()
            .map_or("Choose a reference…", |t| t.label.as_str());
        ComboBox::from_id_salt("placement_target")
            .width(250.)
            .height(265.)
            .truncate()
            .selected_text(label)
            .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
            .show_ui(ui, |ui| {
                ui.add(
                    TextEdit::singleline(&mut self.search)
                        .hint_text("Name, residue number or chain")
                        .desired_width(250.),
                );
                let query = self.search.trim().to_lowercase();
                choices.retain(|t| t.matches_search(&query) && nearby(t));
                choices.sort_by_key(|t| (t.residue.is_none(), t.heavy.abs_diff(heavy)));
                if choices.is_empty() {
                    ui.weak("No matching nearby hetero residues or reference ligands.");
                }

                for t in choices {
                    let text = format!("{} · {} heavy atoms", t.label, t.heavy);
                    if ui
                        .selectable_label(self.target.as_ref() == Some(&t), text)
                        .clicked()
                    {
                        pick = Some(t);
                        ui.close();
                    }
                }
            })
            .response
            .on_hover_text(format!(
                "Fit to a separate ligand or a hetero residue within {REFERENCE_DISTANCE} Å \
                 of a visible amino acid. Automatic alignment uses heavy atoms."
            ));

        pick
    }

    fn show(
        &mut self,
        state: &mut State,
        protein: usize,
        ligands: &[usize],
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        redraw: &mut RedrawFlags,
        ui: &mut Ui,
    ) {
        let choices = move_to::pocket_targets(state, protein, ligands);

        ui.horizontal_wrapped(|ui| {
            if ligands.len() > 1 {
                ui.label("Move");
                let previous = self.slot;
                ComboBox::from_id_salt("mobile_ligand")
                    .width(150.)
                    .truncate()
                    .selected_text(ligand_name(state, ligands[self.slot]))
                    .show_ui(ui, |ui| {
                        for (slot, &i) in ligands.iter().enumerate() {
                            ui.selectable_value(
                                &mut self.slot,
                                slot,
                                format!("{} · {}", slot + 1, ligand_name(state, i)),
                            );
                        }
                    });
                if previous != self.slot {
                    self.placed = false;
                }

                ui.label("to:");
            } else {
                ui.label("Move to:");
            }

            if choices.is_empty() {
                self.target = None;
                self.search.clear();
                ui.weak("No bound reference. Open a reference ligand or use Boltz-2.");
                return;
            }

            let heavy = move_to::heavy_count(&state.ligands[ligands[self.slot]].common);
            let pick = self.reference_picker(&state.peptides[protein], choices, heavy, ui);

            if let Some(target) = pick {
                self.placed = false;
                self.target = Some(target);
                self.search.clear();
            }

            if let Some(target) = &self.target
                && ui
                    .small_button("Cam")
                    .on_hover_text("View the reference.")
                    .clicked()
            {
                target.focus(state, scene, updates);
            }
        });

        let source = (MolType::Ligand, ligands[self.slot]);
        let complete = self.pairs.show(state, source, self.target.as_ref(), ui);
        let Some(target) = &self.target else { return };
        if self.pairs.has_preview() {
            self.placed = false;
        }

        let mobile = &state.ligands[source.1].common;
        let ready = complete
            && !mobile.is_2d
            && move_to::can_move(state, move_to::heavy_count(mobile), self.target.as_ref());
        if ui
            .add_enabled(
                ready,
                Button::new(RichText::new("Move").color(COLOR_ACTION)),
            )
            .on_hover_text(
                "Fit the selected ligand to the reference. Undo restores its previous pose.",
            )
            .on_disabled_hover_text(
                "Choose a 3D ligand and a reference with heavy atoms. Pause MD before moving.",
            )
            .clicked()
        {
            match move_to::move_to(state, scene, redraw, updates, source, target, &self.pairs) {
                Ok(()) => {
                    self.pairs.dismiss_preview();
                    self.placed = true;
                }
                Err(error) => handle_err(&mut state.ui, error),
            }
        }
    }
}
