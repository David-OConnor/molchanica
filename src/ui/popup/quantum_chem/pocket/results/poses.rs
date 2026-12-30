//! View a geometry or save an independent project with the same molecular templates.

use std::{io, path::Path};

use bio_files::Xyz;
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{MolType, MoleculeGeneric, common::MolVisibility};

use super::{Report, connected_molecules};
use crate::{
    cam::{MolCameraTarget, move_cam_to_target_front},
    drawing::MoleculeView,
    file_io::FileDialog,
    project::{self, qc},
    quantum_chem::orca::qmmm,
    state::{DistFilter, State},
};

pub(super) fn export_dialog(label: &str) -> FileDialog {
    let mut dialog = FileDialog::new()
        .title("Save structure as a separate project")
        .add_save_extension("Molchanica project", "mcproj");
    dialog.save_file(&format!("{label}.mcproj"));

    dialog
}

#[derive(Clone, Copy)]
pub(super) enum Structure {
    Stage(usize),
    Frame(usize),
}

impl Structure {
    fn bonds(self, r: &Report) -> Option<Vec<[usize; 2]>> {
        let mut edges = r.signature.bonds.clone();
        let mut update = |stage, frame| {
            for (edge, forming) in r.stage_changes(stage, frame) {
                if forming {
                    edges.push(edge);
                } else {
                    edges.retain(|p| *p != edge);
                }
            }
        };

        match self {
            Self::Stage(2) => return None,
            Self::Frame(_) | Self::Stage(1) => {
                let frame = match self {
                    Self::Frame(n) => n,
                    _ => r.frame?,
                };

                update(0, None);
                update(1, Some(frame));
            }
            Self::Stage(index) => update(index, None),
        }
        edges.sort_unstable();
        edges.dedup();

        (edges != r.signature.bonds).then_some(edges)
    }
}

fn molecules(
    state: &State,
    r: &Report,
    path: &Path,
    structure: Structure,
    label: &str,
) -> io::Result<Vec<qc::Source>> {
    let mut sources = qmmm::load_from(
        state,
        path,
        &r.root,
        qmmm::Templates::Saved(r.signature.ligands.len() + usize::from(!r.settings.water)),
    )?;
    if let Some(edges) = structure.bonds(r) {
        let mut xyz = Xyz::load(path)?;
        let count = r.signature.ligands.iter().map(Vec::len).sum::<usize>();
        let start = xyz
            .atoms
            .len()
            .checked_sub(count)
            .ok_or_else(|| io::Error::other("Missing ligand atoms."))?;
        xyz.atoms.drain(..start);
        let prefix = match structure {
            Structure::Stage(i) if r.points[i].as_ref().and_then(|p| p.product) == Some(true) => {
                "Product"
            }
            _ => "Fragment",
        };

        sources.truncate(usize::from(!r.settings.water));
        for mut mol in connected_molecules(xyz, &edges, prefix) {
            mol.update_characterization();
            sources.push(qc::Source {
                indices: (0..mol.common.atoms.len()).collect(),
                molecule: MoleculeGeneric::Small(mol),
                parameters: None,
            });
        }
    }

    for src in &mut sources {
        let m = src.molecule.common_mut();
        let name = m
            .name
            .as_deref()
            .unwrap_or(&m.ident)
            .trim_end_matches(" (ORCA)");
        m.name = Some(format!("{name} ({label})"));
        m.visibility = MolVisibility::Visible;
    }

    Ok(sources)
}

fn focus(state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates, first: usize) {
    let target = MolCameraTarget::from_atom_positions(
        state.ligands[first..]
            .iter()
            .flat_map(|m| m.common.atom_posits.iter().copied().map(Into::into)),
        &scene.camera,
    );
    if let Some(target) = target {
        move_cam_to_target_front(state, scene, target, updates);
    }
}

pub(super) fn view(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    r: &Report,
    path: &Path,
    structure: Structure,
    label: &str,
) -> io::Result<()> {
    let first = state.ligands.len();
    for src in molecules(state, r, path, structure, label)? {
        if let Some(params) = src.parameters {
            state
                .mol_specific_params
                .entry(src.molecule.common().ident.clone())
                .or_insert(params);
        }

        state.load_qc_molecule(src.molecule, scene, updates);
    }

    focus(state, scene, updates, first);

    Ok(())
}

pub(super) fn save(
    scene: &Scene,
    r: &Report,
    index: usize,
    label: &str,
    path: &Path,
) -> io::Result<()> {
    let point = r.points[index]
        .as_ref()
        .ok_or_else(|| io::Error::other("Missing stage geometry."))?;
    let mut state = State::default();
    let sources = molecules(&state, r, &point.xyz, Structure::Stage(index), label)?;
    for src in sources {
        if let Some(params) = src.parameters {
            state
                .mol_specific_params
                .insert(src.molecule.common().ident.clone(), params);
        }

        match src.molecule {
            MoleculeGeneric::Small(m) => state.ligands.push(m),
            MoleculeGeneric::Peptide(p) => state.peptides.push(p),
            _ => {
                return Err(io::Error::other(
                    "Unexpected molecule in the saved complex.",
                ));
            }
        }
    }

    let mut view = Scene {
        camera: scene.camera.clone(),
        lighting: scene.lighting.clone(),
        input_settings: scene.input_settings.clone(),
        background_color: scene.background_color,
        ..Default::default()
    };
    state.volatile.active_mol = Some((MolType::Ligand, 0));
    if !state.peptides.is_empty() && state.ligands.len() == 1 {
        state.ui.mol_view_peptide = MoleculeView::Sticks;
        state.ui.dist_filter = DistFilter::NearLig;
        state.ui.nearby_dist_thresh = 6;
    }

    focus(&mut state, &mut view, &mut EngineUpdates::default(), 0);
    project::write_snapshot(&state, &view, path)?;

    Ok(())
}
