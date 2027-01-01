use bio_apis::pubchem;
use bio_files::ResidueType;
use egui::{Button, Color32, Ui};
use graphics::{EngineUpdates, Scene};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{MolGenericRefMut, MolType};

use super::{
    conformer_sets::{set_name, topology_text},
    mol_picker,
};
use crate::{
    button,
    cam::move_mol_to_cam,
    md::mdposit,
    peptide_ligands::LigAttachUi,
    pocket_render::PocketRender,
    state::State,
    superposition::Kind,
    threads::molecule_cid,
    ui::popup::{move_to, quantum_chem, sterics, superposition},
    util::{RedrawFlags, handle_err, handle_success},
};

pub(super) enum Tool {
    Align(Kind),
    MoveToCam,
    MoveTo,
    AddCopy,
    ResetPos,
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
    if ui.button(topology_text("Create topology")).clicked() {
        return Some((ligand, None));
    }

    for (i, set) in state.small_mol_topologies.iter().enumerate() {
        let name = set_name(set);
        let label = topology_text(format!("Move to topology {name}"));
        if ui.button(label).clicked() {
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

    if button!(
        ui,
        "Move to cam",
        Color32::WHITE,
        "Move this molecule a short distance in front of the camera."
    )
    .clicked()
    {
        return Some(Tool::MoveToCam);
    }

    if move_to::movable(kind)
        && button!(
            ui,
            "Move to mol or res",
            Color32::WHITE,
            "Fit this molecule to another molecule or a hetero residue."
        )
        .clicked()
    {
        return Some(Tool::MoveTo);
    }

    if button!(
        ui,
        "Add copy",
        Color32::WHITE,
        "Load an additional copy of this molecule."
    )
    .clicked()
    {
        return Some(Tool::AddCopy);
    }

    if button!(
        ui,
        "Reset pos",
        Color32::WHITE,
        "Restore this molecule's original coordinates."
    )
    .clicked()
    {
        return Some(Tool::ResetPos);
    }

    if move_to::movable(kind)
        && ui
            .button(sterics::TITLE)
            .on_hover_text(
                "Check this molecule against visible 3D surroundings, including hydrogens.",
            )
            .clicked()
    {
        return Some(Tool::Sterics);
    }

    if kind == MolType::Ligand {
        ui.separator();

        if !state.peptides.is_empty()
            && ui
                .button("Add to protein")
                .on_hover_text(
                    "Add this ligand to a protein as a hetero residue at its current position.",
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

fn add_copy(state: &mut State, (kind, i): (MolType, usize)) {
    fn duplicate<T: Clone>(mols: &mut Vec<T>, i: usize) -> usize {
        let index = mols.len();
        mols.push(mols[i].clone());

        index
    }

    let (index, offset) = match kind {
        MolType::Peptide => (duplicate(&mut state.peptides, i), 40.),
        MolType::Ligand => (duplicate(&mut state.ligands, i), 10.),
        MolType::NucleicAcid => (duplicate(&mut state.nucleic_acids, i), 20.),
        MolType::Lipid => (duplicate(&mut state.lipids, i), 20.),
        MolType::Pocket => (duplicate(&mut state.pockets, i), 40.),
        MolType::Water => return,
    };

    if let Some(mut mol) = state.get_mol_mut(kind, index) {
        mol.common_mut().shift(Vec3::new(offset, 0., 0.));

        if let MolGenericRefMut::Pocket(pocket) = mol {
            pocket.rebuild_mesh_vol();
        }
    }
}

pub(super) fn open(
    state: &mut State,
    scene: &mut Scene,
    ui: &Ui,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    source: (MolType, usize),
    tool: Tool,
) {
    mol_picker::activate(state, scene, redraw, source);

    match tool {
        Tool::Align(kind) => superposition::open_for_mobile(state, kind, source.1),
        Tool::MoveToCam | Tool::ResetPos => {
            let Some(mut mol) = state.get_mol_mut(source.0, source.1) else {
                return;
            };

            if matches!(tool, Tool::MoveToCam) {
                move_mol_to_cam(mol.common_mut(), &scene.camera);
            } else {
                mol.common_mut().reset_posits();
            }

            if let MolGenericRefMut::Pocket(pocket) = mol {
                pocket.regen_mesh_vol(&mut scene.meshes, updates);
            }

            redraw.set(source.0);
        }
        Tool::MoveTo => move_to::open(state, source),
        Tool::AddCopy => {
            add_copy(state, source);
            redraw.set(source.0);
            updates.meshes = true;
        }
        Tool::Sterics => sterics::open(state, source),
        Tool::AddToProtein => state.ui.popup.lig_attach = Some(LigAttachUi::new(state, source.1)),
        Tool::SimilarMols => similar_mols(state, source.1),
        Tool::Quick(run) => quantum_chem::start_quick(state, ui, run),
        Tool::Dihe => state.ui.popup.rama_plot = true,
    }
}
