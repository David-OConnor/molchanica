use std::collections::HashSet;

use egui::{Button, RichText, ScrollArea, TextEdit, Ui};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{MolGenericRef, MolType, Residue, common::MoleculeCommon};
use na_seq::Element;

use super::protein_res_management::{ChainAction, chain_buttons, select_peptide_residue};
use crate::ui::COLOR_ACTION;
use crate::{
    cam,
    edit_history::Operation,
    mol_manip::{self, ManipMode, ManipTarget, Pose},
    mol_placement::place,
    selection::{
        MoleculeAtoms, SelAtom, Selection,
        expression::{object_key, objects},
    },
    state::{OperatingMode, State},
    util::{RedrawFlags, handle_err, handle_success},
};

type Object = (MolType, usize);

#[derive(Debug, PartialEq)]
struct Target {
    object: Object,
    residue: Option<usize>,
    chain: Option<String>,
    label: String,
    heavy: usize,
}

impl Target {
    fn matches_search(&self, query: &str) -> bool {
        if query.is_empty() {
            return true;
        }

        let label = self.label.to_lowercase();
        let mut terms = query.split_whitespace();
        while let Some(term) = terms.next() {
            if term == "chain" {
                let Some(chain) = &self.chain else {
                    return false;
                };

                if let Some(id) = terms.next()
                    && !chain.eq_ignore_ascii_case(id)
                {
                    return false;
                }
            } else if !label.contains(term) {
                return false;
            }
        }

        true
    }

    fn focus(&self, state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates) {
        let Some(r) = self.residue else {
            cam::move_cam_to_mol_front(state, scene, self.object, updates);
            return;
        };

        let Some(mol) = state.get_mol(self.object.0, self.object.1) else {
            return;
        };

        let atom = match &mol {
            MolGenericRef::Peptide(p) => p.sel_atom_index(&Selection::Residue(r)),
            _ => residues(&mol)[r].atoms.first().copied(),
        };

        if let Some(pos) = atom.and_then(|i| mol.common().atom_posits.get(i)) {
            cam::cam_look_at(scene, *pos);
            updates.camera = true;
            state.ui.cam_snapshot = None;
        }
    }

    fn select_residue(&self, state: &mut State, redraw: &mut RedrawFlags) {
        let Some(r) = self.residue else {
            return;
        };

        let (kind, i) = self.object;
        redraw.set_from_sel(&state.ui.selection);
        match kind {
            MolType::Peptide => select_peptide_residue(state, i, r),
            MolType::NucleicAcid => {
                state.ui.selection = Selection::ResiduesNucleicAcid((i, vec![r]));
            }
            MolType::Lipid => {
                state.ui.selection = Selection::Atoms(vec![MoleculeAtoms {
                    mol_type: kind,
                    mol_i: i,
                    atoms: state.lipids[i].residues[r].atoms.clone(),
                }]);
            }
            _ => return,
        }

        redraw.set_from_sel(&state.ui.selection);
    }
}

#[derive(Debug)]
pub(crate) struct MoveTo {
    source: Object,
    source_key: String,
    selected: Option<Target>,
    search: String,
    chains_excluded: HashSet<Option<String>>,
}

impl MoveTo {
    fn filter_targets(&mut self, ui: &mut Ui, choices: &mut Vec<Target>) -> bool {
        let mut chains: Vec<_> = choices.iter().map(|t| &t.chain).collect();
        chains.sort_unstable_by_key(|id| (id.is_none(), *id));
        chains.dedup();

        let excluded = &mut self.chains_excluded;
        let buttons = chains
            .iter()
            .map(|id| (id.as_deref().unwrap_or("No chain"), !excluded.contains(*id)));
        let action = chain_buttons(ui, "Chains:", buttons);
        match action {
            Some(ChainAction::SetAll(true)) => excluded.clear(),
            Some(ChainAction::SetAll(false)) => excluded.extend(chains.into_iter().cloned()),
            Some(ChainAction::Toggle(i)) => {
                if !excluded.remove(chains[i]) {
                    excluded.insert(chains[i].clone());
                }
            }
            None => (),
        }

        let search = ui
            .add(
                TextEdit::singleline(&mut self.search)
                    .hint_text("Search name, number, chain")
                    .desired_width(240.),
            )
            .on_hover_text(
                "Search by residue or molecule name, number, or chain. Combine terms like \"TSA chain M\".",
            );
        let query = self.search.trim().to_lowercase();
        choices.retain(|t| !excluded.contains(&t.chain) && t.matches_search(&query));

        action.is_some() || search.changed()
    }

    fn target_list(
        &mut self,
        state: &mut State,
        scene: &mut Scene,
        ui: &mut Ui,
        redraw: &mut RedrawFlags,
        updates: &mut EngineUpdates,
        heavy: usize,
    ) {
        let mut choices = targets(state, self.source);
        if choices.is_empty() {
            self.selected = None;
            ui.label("Open a target molecule or a structure with a hetero residue.");
            return;
        }

        let changed = self.filter_targets(ui, &mut choices);
        ui.separator();
        if choices.is_empty() {
            self.selected = None;
            ui.label("No matching targets.");
            return;
        }

        choices.sort_by_key(|t| (t.heavy.abs_diff(heavy), t.residue.is_none()));
        let mut selected = choices
            .iter()
            .position(|t| Some(t) == self.selected.as_ref())
            .unwrap_or(0);

        let row_height = ui.spacing().interact_size.y;
        let list_height = 280.;
        let mut list = ScrollArea::vertical().max_height(list_height);
        if changed || self.selected.is_none() {
            let stride = row_height + ui.spacing().item_spacing.y;
            let row_bottom = selected as f32 * stride + row_height;
            list = list.vertical_scroll_offset((row_bottom - list_height).max(0.));
        }

        list.show_rows(ui, row_height, choices.len(), |ui, rows| {
            for i in rows {
                let t = &choices[i];
                ui.horizontal(|ui| {
                    if ui
                        .button("Cam")
                        .on_hover_text("View this target without selecting it.")
                        .clicked()
                    {
                        t.focus(state, scene, updates);
                    }

                    let label = format!("{} · {} heavy atoms", t.label, t.heavy);
                    if ui
                        .add(Button::selectable(i == selected, label).truncate())
                        .clicked()
                    {
                        selected = i;
                        t.select_residue(state, redraw);
                    }
                });
            }
        });

        self.selected = Some(choices.swap_remove(selected));
    }
}

fn movable(kind: MolType) -> bool {
    matches!(
        kind,
        MolType::Ligand | MolType::NucleicAcid | MolType::Lipid
    )
}

fn heavy_count(mol: &MoleculeCommon) -> usize {
    mol.atoms
        .iter()
        .filter(|a| a.element != Element::Hydrogen)
        .count()
}

fn residues<'a>(mol: &MolGenericRef<'a>) -> &'a [Residue] {
    match mol {
        MolGenericRef::Peptide(m) => &m.residues,
        MolGenericRef::NucleicAcid(m) => &m.residues,
        MolGenericRef::Lipid(m) => &m.residues,
        _ => &[],
    }
}

fn targets(state: &State, source: Object) -> Vec<Target> {
    let mut result = Vec::new();
    for (kind, i, mol) in objects(state) {
        let object = (kind, i);
        if object == source {
            continue;
        }

        let name = mol.name();
        let common = mol.common();
        if kind != MolType::Peptide {
            result.push(Target {
                object,
                residue: None,
                chain: None,
                label: format!("{name} · {kind} {}", i + 1),
                heavy: heavy_count(common),
            });
        }

        for (r, res) in residues(&mol).iter().enumerate() {
            let Some(first) = res
                .atoms
                .iter()
                .map(|&j| &common.atoms[j])
                .find(|a| a.hetero)
            else {
                continue;
            };

            let chain = match (&mol, first.chain) {
                (MolGenericRef::Peptide(p), Some(c)) => p.chains.get(c).map(|c| c.id.clone()),
                (_, c) => c.map(|c| (c + 1).to_string()),
            };
            let mut label = res.res_type.to_string();
            if res.serial_number != 0 {
                label.push_str(&format!(" {}", res.serial_number));
            } else {
                label.push_str(&format!(" (atom {})", first.serial_number));
            }
            if let Some(chain) = &chain {
                label.push_str(&format!(" · chain {chain}"));
            }

            result.push(Target {
                object,
                residue: Some(r),
                chain,
                label: format!("{label} · {name}"),
                heavy: res
                    .atoms
                    .iter()
                    .filter(|&&j| common.atoms[j].element != Element::Hydrogen)
                    .count(),
            });
        }
    }

    result
}

pub(in crate::ui) fn button(state: &mut State, ui: &mut Ui) {
    let Some(source) = state.volatile.active_mol.filter(|(kind, _)| movable(*kind)) else {
        return;
    };

    if ui
        .button("Move to")
        .on_hover_text("Fit this molecule to another molecule or a hetero residue.")
        .clicked()
        && let Some(mol) = state.active_mol()
    {
        state.ui.popup.move_to = Some(MoveTo {
            source,
            source_key: object_key(&mol),
            selected: None,
            search: String::new(),
            chains_excluded: HashSet::new(),
        });
    }
}

pub(super) fn show(
    state: &mut State,
    scene: &mut Scene,
    ui: &Ui,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
) {
    let Some(mut dialog) = state.ui.popup.move_to.take() else {
        return;
    };

    let source = dialog.source;
    let Some(mobile) = state.active_mol() else {
        return;
    };

    if state.volatile.active_mol != Some(source)
        || object_key(&mobile) != dialog.source_key
        || state.volatile.operating_mode != OperatingMode::Primary
    {
        return;
    }

    let heavy = heavy_count(mobile.common());
    let heading = format!("Move {} · {heavy} heavy atoms", mobile.name());
    let mut apply = false;
    let open =
        super::show_popup(
            super::popup("Move to").default_width(500.),
            ui.ctx(),
            |ui| {
                ui.label(heading);
                dialog.target_list(state, scene, ui, redraw, updates, heavy);
                ui.separator();

                let ready = dialog.selected.as_ref().is_some_and(|t| t.heavy > 0)
                    && heavy > 0
                    && !state.volatile.md_local.running()
                    && !state.volatile.md_local.draw_md_mols;
                apply = ui
                .add_enabled(ready, Button::new(RichText::new("Move").color(COLOR_ACTION)))
                .on_hover_text(
                    "Rotate bonds to fit the target conformation while preserving bond lengths.",
                )
                .on_disabled_hover_text(
                    "Select a target with heavy atoms in the main molecule view and pause MD.",
                )
                .clicked();
            },
        );

    if !open {
        return;
    }

    if !apply {
        state.ui.popup.move_to = Some(dialog);
        return;
    }

    let mobile = state.active_mol().unwrap();
    let target = dialog.selected.as_ref().unwrap();
    let fixed = state.get_mol(target.object.0, target.object.1).unwrap();
    let subset = target.residue.map(|r| residues(&fixed)[r].atoms.as_slice());
    let placement = match place(mobile.common(), fixed.common(), subset) {
        Ok(p) => p,
        Err(e) => {
            handle_err(&mut state.ui, e);
            state.ui.popup.move_to = Some(dialog);
            return;
        }
    };

    mol_manip::end_transform(state, scene, false, redraw, updates);
    let mode = ManipMode::Move(ManipTarget::Mol(source.0, source.1));
    let before = Pose::capture(state, mode);
    let mut mobile = state.active_mol_mut().unwrap();
    mobile.common_mut().atom_posits = placement.positions;

    if let (Some(before), Some(after)) = (before, Pose::capture(state, mode)) {
        state.volatile.history.push(Operation::Pose {
            before,
            after,
            label: "Move to",
        });
    }

    redraw.set(source.0);
    state.to_save.save_flag = true;
    cam::frame_mol(state, scene, source, updates);
    cam::set_fog(state, &mut scene.camera);

    let detail = if placement.matched == 0 {
        "aligned heavy-atom centers".into()
    } else {
        format!(
            "{} heavy-atom pairs, rigid RMSD {:.2} Å, fitted RMSD {:.2} Å",
            placement.matched, placement.rigid_rmsd, placement.rmsd
        )
    };
    handle_success(
        &mut state.ui,
        format!("Moved to {} ({detail}).", target.label),
    );
}
