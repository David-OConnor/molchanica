use egui::{Button, Id, Label, RichText, Ui};
use graphics::{EngineUpdates, Scene};

use super::quantum_chem::{QuickRun, start_quick};
use crate::{
    button,
    selection::Selection,
    split_join::{JoinLigand, join_ligands},
    state::{OperatingMode, State},
    ui::{COLOR_ACTION, flag_btn, misc::selector},
    util::{RedrawFlags, handle_err},
};

const TITLE: &str = "Join mols";

pub(in crate::ui) fn button(state: &mut State, active: usize, ui: &mut Ui, redraw_lig: &mut bool) {
    if let Selection::AtomLig(endpoint) = state.ui.selection
        && endpoint.0 == active
        && let Some(lig) = state.ligands.get(active)
        && button!(
            ui,
            TITLE,
            COLOR_ACTION,
            "Combine two ligands, optionally bonding the selected atoms."
        )
        .clicked()
    {
        if state.ui.join_ligand.is_none() {
            state.ui.join_ligand = Some(JoinLigand::new(lig, endpoint));
            *redraw_lig = true;
        }

        state.ui.popup.focus_window = Some(Id::unique(TITLE));
    }
}

fn atom_label(state: &State, (mol_i, atom_i): (usize, usize)) -> Option<String> {
    let lig = state.ligands.get(mol_i)?;
    let atom = lig.common.atoms.get(atom_i)?;

    Some(format!(
        "{} #{} · Ligand {} · {}",
        atom.element.to_letter(),
        atom.serial_number,
        mol_i + 1,
        lig.common.name(Some(&lig.idents))
    ))
}

fn options(join: &mut JoinLigand, ui: &mut Ui) {
    ui.horizontal(|ui| {
        flag_btn(
            &mut join.add_bond,
            "Add covalent bond",
            "Add a single bond and adjust its length and twist. Keep all atoms, including hydrogens.",
            ui,
        );
        flag_btn(
            &mut join.optimize_geometry,
            "Optimize geometry",
            "Run Quick geom opt (g-xTB with axtb) on the entire joined molecule, even without a new bond.",
            ui,
        );
    });

    let modes = [
        (
            true,
            "Replace existing mols",
            "Close both original ligands.",
        ),
        (false, "Create new mol", "Keep both original ligands open."),
    ];
    ui.horizontal(|ui| {
        if let Some(replace) = selector(ui, join.replace_existing, &modes) {
            join.replace_existing = replace;
        }
    });
}

pub(super) fn show(
    state: &mut State,
    scene: &mut Scene,
    ui: &Ui,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
) {
    let Some(mut join) = state.ui.join_ligand.take() else {
        return;
    };

    if state.volatile.operating_mode != OperatingMode::Primary {
        return;
    }

    let Some(first) = atom_label(state, join.endpoint).filter(|_| join.is_current(state)) else {
        redraw.ligand = true;
        handle_err(
            &mut state.ui,
            "The first ligand changed. Select its atom and start the join again.".to_owned(),
        );
        return;
    };

    let second = match state.ui.selection {
        Selection::AtomLig(atom) if atom.0 != join.endpoint.0 => {
            atom_label(state, atom).map(|label| (atom, label))
        }
        _ => None,
    };

    let mut apply = None;
    let mut cancel = false;
    let open = super::show_popup(super::popup(TITLE).default_width(360.), ui.ctx(), |ui| {
        ui.add(Label::new(format!("First atom · {first}")).truncate());
        if let Some((_, label)) = &second {
            ui.add(Label::new(format!("Second atom · {label}")).truncate());
        } else {
            ui.label("Select an atom in another ligand without Shift.");
        }

        ui.separator();
        options(&mut join, ui);
        ui.separator();

        let busy = join.optimize_geometry && state.ui.tool_windows.quantum_chem().busy();
        if busy {
            ui.label("Wait for the current quantum chemistry job or turn off Optimize geometry.");
        }

        ui.horizontal(|ui| {
            let join_btn = Button::new(RichText::new(TITLE).color(COLOR_ACTION));
            if ui
                .add_enabled(second.is_some() && !busy, join_btn)
                .clicked()
            {
                apply = second.map(|(atom, _)| atom);
            }

            cancel = ui.button("Cancel").clicked();
        });
    });

    if !open || cancel {
        redraw.ligand = true;
        return;
    }

    let Some(atom) = apply else {
        state.ui.join_ligand = Some(join);
        return;
    };

    if let Err(e) = join_ligands(state, &join, atom, scene, redraw, updates) {
        handle_err(&mut state.ui, format!("Unable to join ligands: {e}"));
        state.ui.join_ligand = Some(join);
        return;
    }

    if join.optimize_geometry {
        start_quick(state, ui, QuickRun::GeomOpt);
    }
}
