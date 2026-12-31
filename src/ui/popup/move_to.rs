use std::collections::HashSet;

use egui::{Button, RichText, ScrollArea, TextEdit, Ui};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{MolGenericRef, MolType, Residue, common::MoleculeCommon};
use na_seq::Element;

use super::{
    atom_pairs::Editor,
    protein_res_management::{ChainAction, chain_buttons},
    sterics,
};
use crate::{
    cam,
    drawing::{MoleculeView, representations::MovePreview},
    mol_manip,
    selection::{
        SelAtom, Selection,
        expression::{object_key, objects},
    },
    state::{OperatingMode, State},
    ui::{COLOR_ACTION, flag_btn},
    util::{RedrawFlags, handle_err, handle_success},
};

pub(super) type Object = (MolType, usize);

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Target {
    pub(super) object: Object,
    pub residue: Option<usize>,
    chain: Option<String>,
    pub label: String,
    pub heavy: usize,
}

impl Target {
    pub(super) fn is_current(&self, state: &State) -> bool {
        targets(state, |object| object == self.object).contains(self)
    }

    pub(super) fn resolve<'a>(
        &self,
        state: &'a State,
    ) -> Result<(MolGenericRef<'a>, Option<&'a [usize]>), &'static str> {
        let mol = state
            .get_mol(self.object.0, self.object.1)
            .ok_or("Choose a placement target.")?;
        let subset = match self.residue {
            Some(i) => {
                let residue = residues(&mol).get(i).ok_or("Choose a residue again.")?;

                Some(residue.atoms.as_slice())
            }
            None => None,
        };

        Ok((mol, subset))
    }

    pub(super) fn matches_search(&self, query: &str) -> bool {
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

    pub(super) fn focus(&self, state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates) {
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
}

#[derive(Debug)]
pub(crate) struct MoveTo {
    source: Object,
    source_key: String,
    selected: Option<Target>,
    search: String,
    chains_excluded: HashSet<Option<String>>,
    resolve_clashes: bool,
    pairs: Editor,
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

        let search_changed = ui
            .horizontal(|ui| {
                let search = ui
                    .add(
                        TextEdit::singleline(&mut self.search)
                            .hint_text("Search name, number, or chain")
                            .desired_width(240.),
                    )
                    .on_hover_text(
                        "Search by name or number. Add \"chain B\" to limit matches to chain B.",
                    );
                flag_btn(
                    &mut self.resolve_clashes,
                    "Identify and resolve steric clashes",
                    "Adjust the pose against visible surroundings, excluding the fitting target.",
                    ui,
                );

                search.changed()
            })
            .inner;

        let query = self.search.trim().to_lowercase();
        choices.retain(|t| !excluded.contains(&t.chain) && t.matches_search(&query));

        action.is_some() || search_changed
    }

    fn target_list(
        &mut self,
        state: &mut State,
        scene: &mut Scene,
        ui: &mut Ui,
        updates: &mut EngineUpdates,
        heavy: usize,
    ) {
        let mut choices = targets(state, |object| object != self.source);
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
        let list_height = if self.pairs.enabled { 145. } else { 280. };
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

pub(super) fn heavy_count(mol: &MoleculeCommon) -> usize {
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

pub(super) fn pocket_targets(state: &State, protein: usize, ligands: &[usize]) -> Vec<Target> {
    targets(state, |(kind, i)| match kind {
        MolType::Peptide => i == protein,
        MolType::Ligand => !ligands.contains(&i),
        _ => false,
    })
}

fn targets(state: &State, include: impl Fn(Object) -> bool) -> Vec<Target> {
    let mut result = Vec::new();
    for (kind, i, mol) in objects(state) {
        let object = (kind, i);
        if !include(object) {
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

            let mut label = res.res_type.to_string();
            if label.to_ascii_lowercase().contains("water") {
                continue;
            }

            let chain = match (&mol, first.chain) {
                (MolGenericRef::Peptide(p), Some(c)) => p.chains.get(c).map(|c| c.id.clone()),
                (_, c) => c.map(|c| (c + 1).to_string()),
            };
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

pub(in crate::ui) fn buttons(state: &mut State, ui: &mut Ui) {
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
            resolve_clashes: true,
            pairs: Editor::default(),
        });
    }

    sterics::button(state, source, ui);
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
    let Some(mobile) = state.get_mol(source.0, source.1) else {
        return;
    };

    let picking_reference = dialog.pairs.enabled
        && dialog
            .selected
            .as_ref()
            .is_some_and(|t| state.volatile.active_mol == Some(t.object));
    if (state.volatile.active_mol != Some(source) && !picking_reference)
        || object_key(&mobile) != dialog.source_key
        || state.volatile.operating_mode != OperatingMode::Primary
    {
        return;
    }

    let heavy = heavy_count(mobile.common());
    let heading = format!("Move {} · {heavy} heavy atoms", mobile.name());
    let mut apply = false;
    let open = super::show_popup(
        super::popup("Move to").default_width(530.).vscroll(true),
        ui.ctx(),
        |ui| {
            ui.label(heading);
            dialog.target_list(state, scene, ui, updates, heavy);
            ui.separator();

            let complete = dialog
                .pairs
                .show(state, source, dialog.selected.as_ref(), ui);
            let ready = complete && can_move(state, heavy, dialog.selected.as_ref());
            apply = ui
                .add_enabled(
                    ready,
                    Button::new(RichText::new("Move").color(COLOR_ACTION)),
                )
                .on_hover_text(
                    "Fit this molecule to the reference. Undo restores the previous pose.",
                )
                .on_disabled_hover_text("Choose a reference, complete any atom pairs and pause MD.")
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

    let Some(target) = dialog.selected.as_ref() else {
        return;
    };

    if let Err(e) = move_to(state, scene, redraw, updates, source, target, &dialog.pairs) {
        handle_err(&mut state.ui, e);
        state.ui.popup.move_to = Some(dialog);
        return;
    }

    state.volatile.active_mol = Some(source);
    if dialog.resolve_clashes {
        sterics::after_move(
            state,
            scene,
            redraw,
            updates,
            source,
            target,
            dialog.pairs.restraints(),
        );
    }
}

/// The standalone picker takes precedence while both windows are open.
pub(in crate::ui) fn preview(state: &mut State) -> Option<MovePreview> {
    if state.volatile.operating_mode != OperatingMode::Primary
        || state.volatile.md_local.draw_md_mols
    {
        return None;
    }

    let (target, overlay) = if let Some(dialog) = &state.ui.popup.move_to {
        (dialog.selected.clone()?, dialog.pairs.overlay())
    } else if state.ui.popup.quantum_chem {
        let qc = state.ui.tool_windows.quantum_chem();
        if qc.busy() {
            return None;
        }

        (qc.pocket.move_target()?.clone(), qc.pocket.move_overlay())
    } else {
        return None;
    };

    let (mol, subset) = target.resolve(state).ok()?;
    let view = match (&mol, target.residue) {
        (MolGenericRef::Peptide(p), Some(r)) if p.residues[r].active_site => state
            .ui
            .mol_view_active_site
            .view()
            .unwrap_or(state.ui.mol_view),
        _ => state.ui.mol_view,
    };

    let mut preview = MovePreview::new(mol.common(), subset, view == MoleculeView::SpaceFill);
    if let Some(((kind, index), xyz)) = overlay
        && let Some(mobile) = state.get_mol(kind, index)
    {
        preview.add_fit(mobile.common(), &xyz);
    }

    Some(preview)
}

pub(super) fn can_move(state: &State, heavy: usize, target: Option<&Target>) -> bool {
    sterics::can_edit(state) && heavy > 0 && target.is_some_and(|t| t.heavy > 0)
}

pub(super) fn move_to(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    source: Object,
    target: &Target,
    pairs: &Editor,
) -> Result<(), String> {
    let mobile = state
        .get_mol(source.0, source.1)
        .ok_or("Choose a molecule to move.")?;
    if !movable(source.0)
        || source == target.object
        || !can_move(state, heavy_count(mobile.common()), Some(target))
    {
        return Err("Choose a separate target in the main molecule view and pause MD.".into());
    }

    let (fixed, subset) = target.resolve(state)?;
    let placement = pairs.place(mobile.common(), fixed.common(), subset)?;

    mol_manip::end_transform(state, scene, false, redraw, updates);
    sterics::apply_pose(
        state,
        scene,
        redraw,
        updates,
        source,
        placement.positions,
        "Move to",
    )?;

    let detail = if pairs.enabled {
        format!("Anchor RMSD {:.3} Å", placement.rmsd)
    } else if placement.matched == 0 {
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

    Ok(())
}
