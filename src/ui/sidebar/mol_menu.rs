use bio_apis::pubchem;
use bio_files::ResidueType;
use egui::{Button, Ui};
use graphics::Scene;
use mol_defs::molecules::MolType;

use super::{conformer_sets, mol_picker};
use crate::{
    button,
    md::mdposit,
    peptide_ligands::LigAttachUi,
    state::State,
    superposition::Kind,
    threads::molecule_cid,
    ui::{
        COLOR_ACTION,
        popup::{move_to, quantum_chem, sterics, superposition},
    },
    util::{RedrawFlags, handle_err, handle_success},
};

pub(super) enum Tool {
    Align(Kind),
    MoveTo,
    Sterics,
    AddToProtein,
    SimilarMols,
    Quick(quantum_chem::QuickRun),
    Dihe,
}

pub(super) fn topology(
    ui: &mut Ui,
    state: &State,
    ligand: usize,
) -> Option<(usize, Option<usize>)> {
    if ui.button("Create topology").clicked() {
        return Some((ligand, None));
    }

    for (i, set) in state.small_mol_topologies.iter().enumerate() {
        let name = conformer_sets::set_name(set);
        if ui.button(format!("Move to topology {name}")).clicked() {
            return Some((ligand, Some(i)));
        }
    }

    None
}

pub(super) fn trajectories(ui: &mut Ui, state: &mut State, i: usize) {
    let pep = &state.peptides[i];
    let pdb_id = mdposit::pdb_id(&pep.idents);
    let running = state.volatile.mdposit.quick_running();
    let find = ui.add_enabled(pdb_id.is_some(), Button::new("MdPosit Traj"));
    let quick = ui.add_enabled(pdb_id.is_some() && !running, Button::new("Quick Traj"));

    let Some(pdb_id) = pdb_id else {
        find.on_disabled_hover_text("Requires a PDB ID.");
        quick.on_disabled_hover_text("Requires a PDB ID.");
        return;
    };

    let find = find.on_hover_text(format!("Find MDposit trajectories for {pdb_id}."));
    if find.clicked() {
        state
            .volatile
            .mdposit
            .open(pdb_id, find.rect.left_bottom(), ui.ctx());
        ui.close();
        return;
    }

    if quick
        .on_hover_text(format!(
            "Download and play the best matching MDposit trajectory for {pdb_id}."
        ))
        .on_disabled_hover_text("An MDposit trajectory is downloading.")
        .clicked()
    {
        let residues = pep
            .residues
            .iter()
            .filter(|res| matches!(res.res_type, ResidueType::AminoAcid(_)))
            .count();

        state.volatile.mdposit.quick(
            pdb_id.clone(),
            residues,
            &state.to_save.md,
            state.volatile.prefs_dir.clone(),
            ui.ctx(),
        );
        handle_success(
            &mut state.ui,
            format!("Finding an MDposit trajectory for {pdb_id}…"),
        );
        ui.close();
    }
}

pub(super) fn tools(ui: &mut Ui, state: &State, kind: MolType, can_align: bool) -> Option<Tool> {
    if kind == MolType::Peptide
        && ui
            .button("Dihe")
            .on_hover_text("Show this protein's Ramachandran plot.")
            .clicked()
    {
        return Some(Tool::Dihe);
    }

    if matches!(kind, MolType::Peptide | MolType::Ligand) {
        let (alignment, partner) = if kind == MolType::Peptide {
            (Kind::Protein, "protein")
        } else {
            (Kind::Small, "small molecule")
        };
        if ui
            .add_enabled(can_align, Button::new("Align"))
            .on_hover_text(format!("Align this {partner} to another {partner}."))
            .on_disabled_hover_text(format!("Open another {partner} to align against."))
            .clicked()
        {
            return Some(Tool::Align(alignment));
        }
    }

    if move_to::movable(kind) {
        if ui
            .button("Move to")
            .on_hover_text("Fit this molecule to another molecule or a hetero residue.")
            .clicked()
        {
            return Some(Tool::MoveTo);
        }

        if ui
            .button(sterics::TITLE)
            .on_hover_text(
                "Check this molecule against visible 3D surroundings, including hydrogens.",
            )
            .clicked()
        {
            return Some(Tool::Sterics);
        }
    }

    if kind == MolType::Ligand {
        ui.separator();

        if !state.peptides.is_empty()
            && button!(
                ui,
                "Add to protein",
                COLOR_ACTION,
                "Add this ligand to a protein as a hetero residue at its current position."
            )
            .clicked()
        {
            return Some(Tool::AddToProtein);
        }

        if ui
            .button("Similar mols")
            .on_hover_text("Find similar compounds using this molecule's PubChem CID.")
            .clicked()
        {
            return Some(Tool::SimilarMols);
        }

        ui.separator();

        return quantum_chem::quick_buttons(ui).map(Tool::Quick);
    }

    None
}

fn similar_mols(state: &mut State, i: usize) {
    let Some(cid) = molecule_cid(&state.ligands[i]) else {
        handle_err(
            &mut state.ui,
            "This molecule needs a PubChem CID to search for similar compounds.".into(),
        );
        return;
    };

    match pubchem::find_similar_mols(cid) {
        Ok(cids) => {
            let ids = cids
                .iter()
                .take(20)
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            handle_success(&mut state.ui, format!("Similar PubChem CIDs: {ids}"));
        }
        Err(_) => handle_err(
            &mut state.ui,
            "Problem finding similar molecules on PubChem".into(),
        ),
    }
}

pub(super) fn open(
    state: &mut State,
    scene: &mut Scene,
    ui: &Ui,
    redraw: &mut RedrawFlags,
    source: (MolType, usize),
    tool: Tool,
) {
    mol_picker::activate(state, scene, redraw, source);

    match tool {
        Tool::Align(kind) => superposition::open_for_mobile(state, kind, source.1),
        Tool::MoveTo => move_to::open(state, source),
        Tool::Sterics => sterics::open(state, source),
        Tool::AddToProtein => state.ui.popup.lig_attach = Some(LigAttachUi::new(state, source.1)),
        Tool::SimilarMols => similar_mols(state, source.1),
        Tool::Quick(run) => quantum_chem::start_quick(state, ui, run),
        Tool::Dihe => state.ui.popup.rama_plot = true,
    }
}
