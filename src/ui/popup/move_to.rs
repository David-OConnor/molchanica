use egui::{Button, ScrollArea, Ui};
use graphics::{ControlScheme, EngineUpdates, Scene};
use mol_defs::molecules::{MolGenericRef, MolType, Residue, common::MoleculeCommon};
use na_seq::Element;

use crate::{
    cam,
    edit_history::Operation,
    mol_manip::{self, ManipMode, ManipTarget, Pose},
    mol_placement::place,
    selection::expression::{object_key, objects},
    state::{OperatingMode, State},
    util::{RedrawFlags, handle_err, handle_success},
};

type Object = (MolType, usize);

#[derive(Debug, PartialEq)]
struct Target {
    object: Object,
    residue: Option<usize>,
    label: String,
    heavy: usize,
}

#[derive(Debug)]
pub(crate) struct MoveTo {
    source: Object,
    source_key: String,
    selected: Option<Target>,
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

fn targets(state: &State, source: Object, heavy: usize) -> Vec<Target> {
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
            if let Some(chain) = chain {
                label.push_str(&format!(" · chain {chain}"));
            }
            result.push(Target {
                object,
                residue: Some(r),
                label: format!("{label} · {name}"),
                heavy: res
                    .atoms
                    .iter()
                    .filter(|&&j| common.atoms[j].element != Element::Hydrogen)
                    .count(),
            });
        }
    }

    result.sort_by_key(|t| (t.heavy.abs_diff(heavy), t.residue.is_none()));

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
    let mut choices = targets(state, source, heavy);
    let mut selected = choices
        .iter()
        .position(|t| Some(t) == dialog.selected.as_ref())
        .unwrap_or(0);
    let mut apply = false;
    let open = super::show_popup(
        super::popup("Move to").default_width(410.),
        ui.ctx(),
        |ui| {
            ui.label(format!("Move {} · {heavy} heavy atoms", mobile.name()));
            ui.separator();
            if choices.is_empty() {
                ui.label("Open a target molecule or a structure with a hetero residue.");
            } else {
                let row_height = ui.spacing().interact_size.y;
                let mut list = ScrollArea::vertical().max_height(280.);
                if dialog.selected.is_none() {
                    list = list.vertical_scroll_offset(0.);
                }
                list.show_rows(ui, row_height, choices.len(), |ui, rows| {
                    for i in rows {
                        let t = &choices[i];
                        ui.selectable_value(
                            &mut selected,
                            i,
                            format!("{} · {} heavy atoms", t.label, t.heavy),
                        );
                    }
                });
            }
            ui.separator();
            let ready = choices.get(selected).is_some_and(|t| t.heavy > 0)
                && heavy > 0
                && !state.volatile.md_local.running()
                && !state.volatile.md_local.draw_md_mols;
            apply = ui
                .add_enabled(ready, Button::new("Move"))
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

    dialog.selected = (!choices.is_empty()).then(|| choices.swap_remove(selected));
    if !apply {
        state.ui.popup.move_to = Some(dialog);
        return;
    }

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
    let center = mobile.common().centroid().into();

    if let (Some(before), Some(after)) = (before, Pose::capture(state, mode)) {
        state.volatile.history.push(Operation::Pose {
            before,
            after,
            label: "Move to",
        });
    }

    redraw.set(source.0);
    state.to_save.save_flag = true;
    state.volatile.orbit_center = Some(source);
    if let ControlScheme::Arc { center: pivot } = &mut scene.input_settings.control_scheme {
        *pivot = center;
    }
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
