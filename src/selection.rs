//! For determining which items the user has selected using the mouse cursor. Involves
//! mapping 2D to 3D coordinates, and choosing the right item from what's open and visible.

pub mod expression;

use std::{fmt, fmt::Display, str::FromStr};

use bincode::{Decode, Encode};
use bio_files::ResidueType;
use graphics::{ControlScheme, EngineUpdates, Scene};
use lin_alg::f32::Vec3 as Vec3F32;
use mol_defs::molecules::{
    Atom, AtomRole, Bond, Chain, MolType, common::MoleculeCommon, peptide::MoleculePeptide,
};
use na_seq::{AminoAcid, Element, Element::Hydrogen};

use crate::{
    drawing::MoleculeView,
    mol_editor::sync_md,
    mol_manip,
    mol_manip::{ManipMode, ManipTarget},
    state::{OperatingMode, State, StateUi},
    util::{RedrawFlags, orbit_center},
};

// For hydrogens
const SELECTION_DIST_THRESH_H: f32 = 0.5; // e.g. ball + stick, or stick.
const SELECTION_DIST_THRESH_SMALL: f32 = 0.8; // e.g. ball + stick, or stick.
const SELECTION_DIST_THRESH_BOND: f32 = 0.6; // e.g. ball + stick, or stick.
// Setting this high rel to `THRESH_SMALL` will cause more accidental selections of nearby atoms that
// the cursor is closer to the center of, but are behind the desired one.
// Setting it too low will cause the selector to "miss", even though the cursor is on an atom visual.
const SELECTION_DIST_THRESH_LARGE: f32 = 1.2; // e.g. VDW views like spheres.

const SEL_NEAR_PAD: f32 = 4.;

/// One molecule's portion of a selection, evaluated against the currently loaded objects.
#[derive(Clone, PartialEq, Debug)]
pub struct MoleculeAtoms {
    pub mol_type: MolType,
    pub mol_i: usize,
    pub atoms: Vec<usize>,
}

#[derive(Clone, PartialEq, Debug, Default)]
pub enum Selection {
    #[default]
    None,
    /// A selection expression may span several molecules and molecule types.
    Atoms(Vec<MoleculeAtoms>),
    /// Of the protein
    AtomPeptide(usize),
    /// Of the protein
    Residue(usize),
    /// Of the protein; multiple residues
    Residues(Vec<usize>),
    /// Of the protein
    AtomsPeptide(Vec<usize>),
    /// Molecule index, atom index
    AtomLig((usize, usize)),
    /// Mol, set of atom indices
    AtomsLig((usize, Vec<usize>)),
    /// Molecule index, atom index
    AtomNucleicAcid((usize, usize)),
    /// Molecule index, residue indices
    ResiduesNucleicAcid((usize, Vec<usize>)),
    /// Molecule index, atom index
    AtomLipid((usize, usize)),
    AtomPocket((usize, usize)),
    BondPeptide(usize),
    BondLig((usize, usize)),
    BondsLig((usize, Vec<usize>)),
    BondNucleicAcid((usize, usize)),
    BondLipid((usize, usize)),
    BondPocket((usize, usize)),
    ComponentEditor(usize),
}

impl Selection {
    pub(crate) fn is_peptide(&self) -> bool {
        if let Self::Atoms(objects) = self {
            return objects.iter().any(|o| o.mol_type == MolType::Peptide);
        }
        matches!(
            self,
            Self::AtomPeptide(_)
                | Self::Residue(_)
                | Self::Residues(_)
                | Self::AtomsPeptide(_)
                | Self::BondPeptide(_)
        )
    }

    pub fn is_bond(&self) -> bool {
        matches!(
            self,
            Self::BondPeptide(_)
                | Self::BondLig(_)
                | Self::BondsLig(_)
                | Self::BondNucleicAcid(_)
                | Self::BondLipid(_)
                | Self::BondPocket(_)
        )
    }

    /// Note: This doesn't work for multi-atom selections
    pub fn from_atom(mol_type: MolType, mol_i: usize, atom_i: usize) -> Self {
        match mol_type {
            MolType::Peptide => Self::AtomPeptide(atom_i),
            MolType::Ligand => Self::AtomLig((mol_i, atom_i)),
            MolType::NucleicAcid => Self::AtomNucleicAcid((mol_i, atom_i)),
            MolType::Lipid => Self::AtomLipid((mol_i, atom_i)),
            MolType::Pocket => Self::AtomPocket((mol_i, atom_i)),
            MolType::Water => Self::None,
        }
    }

    pub fn from_bond(mol_type: MolType, mol_i: usize, bond_i: usize) -> Self {
        match mol_type {
            MolType::Peptide => Self::BondPeptide(bond_i),
            MolType::Ligand => Self::BondLig((mol_i, bond_i)),
            MolType::NucleicAcid => Self::BondNucleicAcid((mol_i, bond_i)),
            MolType::Lipid => Self::BondLipid((mol_i, bond_i)),
            MolType::Pocket => Self::BondPocket((mol_i, bond_i)),
            MolType::Water => Self::None,
        }
    }

    /// Whether this peptide selection includes `residue_i`.
    ///
    /// Ribbon geometry is colored per residue, so atom and bond selections must be projected onto
    /// the residue(s) containing their atoms. Non-peptide selections never select a ribbon residue.
    pub(crate) fn includes_peptide_residue(
        &self,
        residue_i: usize,
        atoms: &[Atom],
        bonds: &[Bond],
    ) -> bool {
        let atom_is_in_residue = |atom_i: usize| {
            atoms
                .get(atom_i)
                .is_some_and(|atom| atom.residue == Some(residue_i))
        };

        match self {
            Self::AtomPeptide(atom_i) => atom_is_in_residue(*atom_i),
            Self::AtomsPeptide(atom_is) => atom_is.iter().any(|&i| atom_is_in_residue(i)),
            Self::BondPeptide(bond_i) => bonds.get(*bond_i).is_some_and(|bond| {
                atom_is_in_residue(bond.atom_0) || atom_is_in_residue(bond.atom_1)
            }),
            Self::Residue(selected_i) => *selected_i == residue_i,
            Self::Residues(selected_is) => selected_is.contains(&residue_i),
            _ => false,
        }
    }
}

fn selection_dist_thresh(view: MoleculeView, bond_mode: bool) -> f32 {
    match view {
        MoleculeView::SpaceFill => SELECTION_DIST_THRESH_LARGE,
        _ if bond_mode => SELECTION_DIST_THRESH_BOND,
        _ => SELECTION_DIST_THRESH_SMALL,
    }
}

#[derive(Debug)]
struct Nearest {
    mol_type: MolType,
    mol_i: usize,
    atom_i: usize,
}

impl Nearest {
    pub fn indices(&self) -> (usize, usize) {
        (self.mol_i, self.atom_i)
    }
}

/// From under the cursor; pick the one near the ray, closest to the camera. This function is
/// run after the ray geometry is calculated, and is responsible for determining which atoms, residues, etc
/// are available for selection. It takes into account graphical filters, so only visible items
/// are selected.
///
/// Can select atoms from the protein, or ligand. Returns both the selection, and the distance;
/// we use this if running this for both atoms and bonds, so we can find the closest of the two.
///
/// todo: Refactor this to fix DRY among mol types.
pub fn find_sel_from_cursor_ray(
    items_pep_along_ray: &[(usize, usize)],
    items_lig_along_ray: &[(usize, usize)],
    items_na_along_ray: &[(usize, usize)],
    items_lipid_along_ray: &[(usize, usize)],
    items_pocket_along_ray: &[(usize, usize)],
    atoms_pep: &[Vec<Atom>],
    // ress: &[Residue],
    atoms_lig: &[Vec<Atom>],
    atoms_na: &[Vec<Atom>],
    atoms_lipid: &[Vec<Atom>],
    atoms_pocket: &[Vec<Atom>],
    ray: &(Vec3F32, Vec3F32),
    ui: &StateUi,
    chains: &[Vec<Chain>],
    // These aren't required if not in bond mode.
    bonds_pep: &[Vec<Bond>],
    bonds_lig: &[Vec<Bond>],
    bonds_na: &[Vec<Bond>],
    bonds_lipid: &[Vec<Bond>],
    bonds_pocket: &[Vec<Bond>],
    bond_mode: bool,
    shift_held: bool,
) -> (Selection, f32, Option<(MolType, usize)>) {
    if items_pep_along_ray.is_empty()
        && items_lig_along_ray.is_empty()
        && items_na_along_ray.is_empty()
        && items_lipid_along_ray.is_empty()
        && items_pocket_along_ray.is_empty()
    {
        return (Selection::None, f32::INFINITY, None);
    }

    const INIT_DIST: f32 = f32::INFINITY;

    let ray_dir = (ray.1 - ray.0).to_normalized();
    let mut near_t = INIT_DIST;

    let mut nearest = Nearest {
        mol_type: MolType::Peptide,
        mol_i: 0,
        atom_i: 0,
    };
    let mut near_dist = INIT_DIST;

    for (i_mol, i_atom) in items_pep_along_ray {
        let (Some(atoms_this), Some(bonds_this), Some(chains_this)) = (
            atoms_pep.get(*i_mol),
            bonds_pep.get(*i_mol),
            chains.get(*i_mol),
        ) else {
            continue;
        };
        let chain_atom_i = if bond_mode {
            let Some(bond) = bonds_this.get(*i_atom) else {
                continue;
            };
            bond.atom_0
        } else {
            *i_atom
        };
        let chain_hidden = {
            let chains_this_atom: Vec<&Chain> = chains_this
                .iter()
                .filter(|c| c.atoms.contains(&chain_atom_i))
                .collect();

            let mut hidden = false;
            for chain in &chains_this_atom {
                if !chain.visible {
                    hidden = true;
                    break;
                }
            }
            hidden
        };

        if chain_hidden {
            continue;
        }

        // In bond mode `i_atom` is a bond index; in atom mode it's an atom index.
        let atom = if bond_mode {
            if *i_atom >= bonds_this.len() {
                continue;
            }
            &atoms_this[bonds_this[*i_atom].atom_0]
        } else {
            if *i_atom >= atoms_this.len() {
                eprintln!("Error: atom i {i_atom} out of bounds: {}", atoms_this.len());
                continue;
            }
            &atoms_this[*i_atom]
        };

        // Ligands etc. that are part of a peptide have the sidechain role, but are drawn per the
        // small-molecule view, so stay selectable.
        let lig_atom = atom.hetero && atom.role != Some(AtomRole::Water);

        if !lig_atom
            && (ui.visibility.hide_sidechains
                || matches!(ui.mol_view_peptide, MoleculeView::Backbone))
            && let Some(role) = atom.role
            && (role == AtomRole::Sidechain || role == AtomRole::H_Sidechain)
        {
            continue;
        }

        if let Some(role) = atom.role {
            if !lig_atom && ui.visibility.hide_sidechains && role == AtomRole::Sidechain {
                continue;
            }
            if role == AtomRole::Water
                && (ui.visibility.hide_water
                    || matches!(
                        ui.mol_view_peptide,
                        MoleculeView::SpaceFill | MoleculeView::Backbone
                    ))
            {
                continue;
            }
        }

        if ui.visibility.hide_hydrogen && atom.element == Hydrogen {
            continue;
        }

        if ui.visibility.hide_hetero && atom.hetero {
            continue;
        }

        if ui.visibility.hide_protein && !atom.hetero {
            continue;
        }

        let posit: Vec3F32 = if bond_mode {
            let bond = &bonds_this[*i_atom];
            let atom_0 = &atoms_this[bond.atom_0];
            let atom_1 = &atoms_this[bond.atom_1];

            if ui.visibility.hide_hydrogen
                && (atom_0.element == Hydrogen || atom_1.element == Hydrogen)
            {
                continue;
            }

            ((atom_0.posit + atom_1.posit) / 2.).into()
        } else {
            let atom = &atoms_this[*i_atom];

            if ui.visibility.hide_hydrogen && atom.element == Hydrogen {
                continue;
            }

            atom.posit.into()
        };

        let (dist_to_ray, t) = ray_metrics(ray.0, ray_dir, posit);
        if t < 0.0 {
            continue;
        }

        let eps = 1e-4;
        if dist_to_ray + eps < near_dist || ((dist_to_ray - near_dist).abs() <= eps && t < near_t) {
            nearest = Nearest {
                mol_type: MolType::Peptide,
                mol_i: *i_mol,
                atom_i: *i_atom,
            };
            near_dist = dist_to_ray;
            near_t = t;
        }
    }

    // Second pass for ligands; we skip most of the hidden checks here that apply to protein atoms.

    nearest_in_group(
        items_lig_along_ray,
        atoms_lig,
        bonds_lig,
        MolType::Ligand,
        bond_mode,
        ui.visibility.hide_hydrogen,
        ray.0,
        ray_dir,
        &mut nearest,
        &mut near_dist,
        &mut near_t,
    );

    nearest_in_group(
        items_na_along_ray,
        atoms_na,
        bonds_na,
        MolType::NucleicAcid,
        bond_mode,
        ui.visibility.hide_hydrogen,
        ray.0,
        ray_dir,
        &mut nearest,
        &mut near_dist,
        &mut near_t,
    );

    nearest_in_group(
        items_lipid_along_ray,
        atoms_lipid,
        bonds_lipid,
        MolType::Lipid,
        bond_mode,
        ui.visibility.hide_hydrogen,
        ray.0,
        ray_dir,
        &mut nearest,
        &mut near_dist,
        &mut near_t,
    );

    nearest_in_group(
        items_pocket_along_ray,
        atoms_pocket,
        bonds_pocket,
        MolType::Pocket,
        bond_mode,
        ui.visibility.hide_hydrogen,
        ray.0,
        ray_dir,
        &mut nearest,
        &mut near_dist,
        &mut near_t,
    );

    // This is equivalent to our empty check above, but catches the case of the atom count being
    // empty due to hidden chains.
    if near_dist == INIT_DIST {
        return (Selection::None, f32::INFINITY, None);
    }

    let indices = nearest.indices();

    let sel = match ui.view_sel_level {
        ViewSelLevel::AtomBond => {
            if bond_mode {
                match nearest.mol_type {
                    MolType::Peptide => Selection::BondPeptide(nearest.atom_i),
                    MolType::Ligand => {
                        if shift_held {
                            match &ui.selection {
                                Selection::BondLig((_mol_i_prev, bond_i_prev)) => {
                                    let updated = vec![*bond_i_prev];
                                    multi_sel_helper(
                                        updated,
                                        indices.0,
                                        indices.1,
                                        MolType::Ligand,
                                        bond_mode,
                                    )
                                }
                                Selection::BondsLig((_mol_i_prev, atoms_i_prev)) => {
                                    let updated = atoms_i_prev.clone();
                                    multi_sel_helper(
                                        updated,
                                        indices.0,
                                        indices.1,
                                        MolType::Ligand,
                                        bond_mode,
                                    )
                                }

                                _ => Selection::BondLig(indices),
                            }
                        } else {
                            Selection::BondLig(indices)
                        }
                    }
                    MolType::NucleicAcid => Selection::BondNucleicAcid(indices),
                    MolType::Lipid => Selection::BondLipid(indices),
                    MolType::Pocket => Selection::BondPocket(indices),
                    MolType::Water => unimplemented!(),
                }
            } else {
                match nearest.mol_type {
                    MolType::Peptide => {
                        if shift_held {
                            match &ui.selection {
                                Selection::AtomPeptide(atom_i) => {
                                    let updated = vec![*atom_i];
                                    multi_sel_helper(
                                        updated,
                                        indices.0,
                                        indices.1,
                                        MolType::Peptide,
                                        bond_mode,
                                    )
                                }
                                Selection::AtomsPeptide(atoms_i) => {
                                    let updated = atoms_i.clone();
                                    multi_sel_helper(
                                        updated,
                                        indices.0,
                                        indices.1,
                                        MolType::Peptide,
                                        bond_mode,
                                    )
                                }
                                _ => Selection::AtomPeptide(nearest.atom_i),
                            }
                        } else {
                            Selection::AtomPeptide(nearest.atom_i)
                        }
                    }
                    MolType::Ligand => {
                        if shift_held {
                            match &ui.selection {
                                Selection::AtomLig((_mol_i_prev, atom_i_prev)) => {
                                    let updated = vec![*atom_i_prev];
                                    multi_sel_helper(
                                        updated,
                                        indices.0,
                                        indices.1,
                                        MolType::Ligand,
                                        bond_mode,
                                    )
                                }
                                Selection::AtomsLig((_mol_i_prev, atoms_i_prev)) => {
                                    let updated = atoms_i_prev.clone();
                                    multi_sel_helper(
                                        updated,
                                        indices.0,
                                        indices.1,
                                        MolType::Ligand,
                                        bond_mode,
                                    )
                                }

                                _ => Selection::AtomLig(indices),
                            }
                        } else {
                            Selection::AtomLig(indices)
                        }
                    }
                    MolType::NucleicAcid => Selection::AtomNucleicAcid(indices),
                    MolType::Lipid => Selection::AtomLipid(indices),
                    MolType::Pocket => Selection::AtomPocket(indices),
                    MolType::Water => unreachable!(),
                }
            }
        }

        ViewSelLevel::Residue => {
            match nearest.mol_type {
                // Return raw atom/bond; handle_selection_attempt converts to Residue after
                // picking the winner between atom and bond paths (same logic as Atom/Bond mode).
                MolType::Peptide => {
                    if bond_mode {
                        Selection::BondPeptide(nearest.atom_i)
                    } else {
                        Selection::AtomPeptide(nearest.atom_i)
                    }
                }
                // Preserve atom-versus-bond picking until the winning molecule is known.
                MolType::Ligand | MolType::NucleicAcid | MolType::Lipid | MolType::Pocket => {
                    if bond_mode {
                        Selection::from_bond(nearest.mol_type, indices.0, indices.1)
                    } else {
                        Selection::from_atom(nearest.mol_type, indices.0, indices.1)
                    }
                }
                MolType::Water => unreachable!(),
            }
        }
    };

    (sel, near_dist, Some((nearest.mol_type, nearest.mol_i)))
}

/// Helper
pub fn points_along_ray_inner(
    result: &mut Vec<(usize, usize)>,
    ray: &(Vec3F32, Vec3F32),
    ray_dir: Vec3F32,
    dist_thresh: f32,
    i_mol: usize,
    i_atom_or_bond: usize,
    posit: Vec3F32,
    el: Option<Element>,
) {
    // Compute the closest point on the ray to the atom position
    let to_atom: Vec3F32 = posit - ray.0;
    let t = to_atom.dot(ray_dir);
    if t < 0. || t > (ray.1 - ray.0).magnitude() {
        return;
    }

    let closest_point = ray.0 + ray_dir * t;

    // Compute the perpendicular distance to the ray
    let dist_to_ray = (posit - closest_point).magnitude();

    // We render Hydrogens smaller; use a smaller thresh
    let mut thresh = dist_thresh;
    if el == Some(Hydrogen) && thresh == SELECTION_DIST_THRESH_SMALL {
        thresh = SELECTION_DIST_THRESH_H;
    }

    if dist_to_ray < thresh {
        result.push((i_mol, i_atom_or_bond));
    }
}

/// Used for cursor selection. Returns (atom indices prot, atom indices lig)
fn points_along_ray_atom(
    ray: (Vec3F32, Vec3F32),
    atoms: &[Vec<Atom>],
    dist_thresh: f32,
    // Each tuple is (mol i, atom i in that mol)
) -> Vec<(usize, usize)> {
    let mut result = Vec::new();

    let ray_dir = (ray.1 - ray.0).to_normalized();

    for (i_mol, atoms_) in atoms.iter().enumerate() {
        for (i, atom) in atoms_.iter().enumerate() {
            points_along_ray_inner(
                &mut result,
                &ray,
                ray_dir,
                dist_thresh,
                i_mol,
                i,
                atom.posit.into(),
                Some(atom.element),
            );
        }
    }

    result
}

/// A helper
fn nearest_in_group(
    items: &[(usize, usize)],
    atoms: &[Vec<Atom>], // All atoms
    bonds: &[Vec<Bond>], // All bonds
    mol_type: MolType,
    bond_mode: bool,
    hide_h: bool,
    ray_origin: Vec3F32,
    ray_dir: Vec3F32,
    nearest: &mut Nearest,
    near_dist: &mut f32,
    near_t: &mut f32, // tie-break: depth along ray
) {
    let eps = 1e-4;

    for (i_mol, i_atom_bond) in items.iter() {
        let posit: Vec3F32 = if bond_mode {
            if *i_mol >= bonds.len() {
                eprintln!(
                    "Error: bond mode but i_mol {i_mol} >= bonds.len() : {:?}",
                    bonds
                );
                return;
            }

            let bond = &bonds[*i_mol][*i_atom_bond];
            let atom_0 = &atoms[*i_mol][bond.atom_0];
            let atom_1 = &atoms[*i_mol][bond.atom_1];

            if hide_h && (atom_0.element == Hydrogen || atom_1.element == Hydrogen) {
                continue;
            }

            ((atom_0.posit + atom_1.posit) / 2.).into()
        } else {
            let atom = &atoms[*i_mol][*i_atom_bond];
            if hide_h && atom.element == Hydrogen {
                continue;
            }
            atom.posit.into()
        };

        let (dist_to_ray, t) = ray_metrics(ray_origin, ray_dir, posit);
        if t < 0.0 {
            continue;
        }

        if dist_to_ray + eps < *near_dist
            || ((dist_to_ray - *near_dist).abs() <= eps && t < *near_t)
        {
            *nearest = Nearest {
                mol_type,
                mol_i: *i_mol,
                atom_i: *i_atom_bond,
            };
            *near_dist = dist_to_ray;
            *near_t = t;
        }
    }
}

/// Used for cursor selection. Returns (atom indices prot, atom indices lig)
pub fn points_along_ray_bond(
    ray: (Vec3F32, Vec3F32),
    bonds: &[Vec<Bond>],
    // We need atoms to get positions
    atoms: &[Vec<Atom>],
    dist_thresh: f32,
) -> Vec<(usize, usize)> {
    let mut result = Vec::new();

    let ray_dir = (ray.1 - ray.0).to_normalized();

    for (i_mol, bonds) in bonds.iter().enumerate() {
        for (i, bond) in bonds.iter().enumerate() {
            let a0 = atoms[i_mol][bond.atom_0].posit;
            let a1 = atoms[i_mol][bond.atom_1].posit;
            let posit = (a0 + a1) / 2.0;

            points_along_ray_inner(
                &mut result,
                &ray,
                ray_dir,
                dist_thresh,
                i_mol,
                i,
                posit.into(),
                None,
            );
        }
    }

    result
}

// We're updating the position to use `atom_posits` instead of the internal `Atom` posit field,
// but this involves re-building.
// todo: I don't like this rebuilding.
fn get_atoms(mol: &MoleculeCommon) -> Vec<Atom> {
    // todo: I don't like this clone!
    mol.atoms
        .iter()
        .enumerate()
        .map(|(i, a)| Atom {
            posit: mol.atom_posits[i],
            element: a.element,
            residue: a.residue,
            hetero: a.hetero,
            role: a.role,
            ..Default::default()
        })
        .collect()
}

pub(crate) fn handle_selection_attempt(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
) {
    let Some(cursor) = state.ui.cursor_pos else {
        return;
    };

    let mut selected_ray = scene.screen_to_render(cursor);

    // Clip the near end of this to prevent false selections that seem to the user
    // to be behind the camera.
    let diff = selected_ray.1 - selected_ray.0;

    if !state
        .to_save
        .inspection
        .slab
        .as_ref()
        .is_some_and(|s| s.enabled)
    {
        selected_ray.0 += diff.to_normalized() * SEL_NEAR_PAD;
    }

    // todo: Lots of DRY here!

    // todo: Handle MD viewer selection, but it will take some work.
    // todo: For now, abort.
    if state.volatile.md_local.draw_md_mols {
        if state.ui.inspection.picking {
            crate::inspection::pick_trajectory(state, scene, cursor);
        }
        return;
    }

    let mut lig_atoms = Vec::new();
    for mol in &state.ligands {
        lig_atoms.push(get_atoms(&mol.common));
    }

    let mut na_atoms = Vec::new();
    for mol in &state.nucleic_acids {
        na_atoms.push(get_atoms(&mol.common));
    }
    let mut lipid_atoms = Vec::new();
    for mol in &state.lipids {
        lipid_atoms.push(get_atoms(&mol.common));
    }

    let mut pocket_atoms = Vec::new();
    for mol in &state.pockets {
        pocket_atoms.push(get_atoms(&mol.common));
    }

    let pep_atoms: Vec<_> = state
        .peptides
        .iter()
        .map(|mol| get_atoms(&mol.common))
        .collect();
    let pep_chains: Vec<_> = state
        .peptides
        .iter()
        .map(|mol| mol.chains.clone())
        .collect();
    let pep_bonds: Vec<_> = state
        .peptides
        .iter()
        .map(|mol| mol.common.bonds.clone())
        .collect();

    // If we don't scale the selection distance appropriately, an atom etc
    // behind the desired one, but closer to the ray, may be selected; likely
    // this is undesired.
    let (sel_atoms, dist_atoms, atom_mol) = {
        let dist_thresh_peptide = selection_dist_thresh(state.ui.mol_view_peptide, false);
        let dist_thresh_mol = selection_dist_thresh(state.ui.mol_view, false);

        let atoms_along_ray_pep =
            points_along_ray_atom(selected_ray, &pep_atoms, dist_thresh_peptide);

        let atoms_along_ray_lig = points_along_ray_atom(selected_ray, &lig_atoms, dist_thresh_mol);
        let atoms_along_ray_na = points_along_ray_atom(selected_ray, &na_atoms, dist_thresh_mol);
        let atoms_along_ray_lipid =
            points_along_ray_atom(selected_ray, &lipid_atoms, dist_thresh_mol);
        let atoms_along_ray_pocket =
            points_along_ray_atom(selected_ray, &pocket_atoms, dist_thresh_mol);

        let atoms_along_ray_pep: Vec<_> = atoms_along_ray_pep
            .into_iter()
            .filter(|(i, atom_i)| {
                state.get_mol(MolType::Peptide, *i).is_some_and(|m| {
                    m.common().visible()
                        && crate::drawing::representations::default_visible(state, &m)
                }) && !state.peptides[*i].atom_hidden(*atom_i)
            })
            .collect();
        let atoms_along_ray_lig: Vec<_> = atoms_along_ray_lig
            .into_iter()
            .filter(|(i, _)| {
                state.get_mol(MolType::Ligand, *i).is_some_and(|m| {
                    m.common().visible()
                        && crate::drawing::representations::default_visible(state, &m)
                })
            })
            .collect();
        let atoms_along_ray_na: Vec<_> = atoms_along_ray_na
            .into_iter()
            .filter(|(i, _)| {
                state.get_mol(MolType::NucleicAcid, *i).is_some_and(|m| {
                    m.common().visible()
                        && crate::drawing::representations::default_visible(state, &m)
                })
            })
            .collect();
        let atoms_along_ray_lipid: Vec<_> = atoms_along_ray_lipid
            .into_iter()
            .filter(|(i, _)| {
                state.get_mol(MolType::Lipid, *i).is_some_and(|m| {
                    m.common().visible()
                        && crate::drawing::representations::default_visible(state, &m)
                })
            })
            .collect();
        let atoms_along_ray_pocket: Vec<_> = atoms_along_ray_pocket
            .into_iter()
            .filter(|(i, _)| {
                state.get_mol(MolType::Pocket, *i).is_some_and(|m| {
                    m.common().visible()
                        && crate::drawing::representations::default_visible(state, &m)
                })
            })
            .collect();

        find_sel_from_cursor_ray(
            &atoms_along_ray_pep,
            &atoms_along_ray_lig,
            &atoms_along_ray_na,
            &atoms_along_ray_lipid,
            &atoms_along_ray_pocket,
            &pep_atoms,
            // pep_res,
            &lig_atoms,
            &na_atoms,
            &lipid_atoms,
            &pocket_atoms,
            &selected_ray,
            &state.ui,
            &pep_chains,
            &pep_bonds,
            &[],
            &[],
            &[],
            &[],
            false,
            state.volatile.inputs_commanded.run,
        )
    };

    let (sel_bonds, dist_bonds, bond_mol) = {
        let dist_thresh_peptide = selection_dist_thresh(state.ui.mol_view_peptide, true);
        let dist_thresh_mol = selection_dist_thresh(state.ui.mol_view, true);

        let mut lig_bonds = Vec::new();
        // todo: I don' tlike these clones.
        for mol in &state.ligands {
            lig_bonds.push(mol.common.bonds.clone());
        }

        let mut na_bonds = Vec::new();
        for mol in &state.nucleic_acids {
            na_bonds.push(mol.common.bonds.clone());
        }
        let mut lipid_bonds = Vec::new();
        for mol in &state.lipids {
            lipid_bonds.push(mol.common.bonds.clone());
        }

        let mut pocket_bonds = Vec::new();
        for mol in &state.pockets {
            pocket_bonds.push(mol.common.bonds.clone());
        }

        let atoms_along_ray_pep =
            points_along_ray_bond(selected_ray, &pep_bonds, &pep_atoms, dist_thresh_peptide);
        let atoms_along_ray_lig =
            points_along_ray_bond(selected_ray, &lig_bonds, &lig_atoms, dist_thresh_mol);
        let atoms_along_ray_lipid =
            points_along_ray_bond(selected_ray, &lipid_bonds, &lipid_atoms, dist_thresh_mol);
        let atoms_along_ray_na =
            points_along_ray_bond(selected_ray, &na_bonds, &na_atoms, dist_thresh_mol);
        let atoms_along_ray_pocket =
            points_along_ray_bond(selected_ray, &pocket_bonds, &pocket_atoms, dist_thresh_mol);

        let atoms_along_ray_pep: Vec<_> = atoms_along_ray_pep
            .into_iter()
            .filter(|(i, bond_i)| {
                let visible = state.get_mol(MolType::Peptide, *i).is_some_and(|m| {
                    m.common().visible()
                        && crate::drawing::representations::default_visible(state, &m)
                });
                if !visible {
                    return false;
                }

                let pep = &state.peptides[*i];
                let bond = &pep.common.bonds[*bond_i];

                !pep.atom_hidden(bond.atom_0) && !pep.atom_hidden(bond.atom_1)
            })
            .collect();
        let atoms_along_ray_lig: Vec<_> = atoms_along_ray_lig
            .into_iter()
            .filter(|(i, _)| {
                state.get_mol(MolType::Ligand, *i).is_some_and(|m| {
                    m.common().visible()
                        && crate::drawing::representations::default_visible(state, &m)
                })
            })
            .collect();
        let atoms_along_ray_na: Vec<_> = atoms_along_ray_na
            .into_iter()
            .filter(|(i, _)| {
                state.get_mol(MolType::NucleicAcid, *i).is_some_and(|m| {
                    m.common().visible()
                        && crate::drawing::representations::default_visible(state, &m)
                })
            })
            .collect();
        let atoms_along_ray_lipid: Vec<_> = atoms_along_ray_lipid
            .into_iter()
            .filter(|(i, _)| {
                state.get_mol(MolType::Lipid, *i).is_some_and(|m| {
                    m.common().visible()
                        && crate::drawing::representations::default_visible(state, &m)
                })
            })
            .collect();
        let atoms_along_ray_pocket: Vec<_> = atoms_along_ray_pocket
            .into_iter()
            .filter(|(i, _)| {
                state.get_mol(MolType::Pocket, *i).is_some_and(|m| {
                    m.common().visible()
                        && crate::drawing::representations::default_visible(state, &m)
                })
            })
            .collect();

        find_sel_from_cursor_ray(
            &atoms_along_ray_pep,
            &atoms_along_ray_lig,
            &atoms_along_ray_na,
            &atoms_along_ray_lipid,
            &atoms_along_ray_pocket,
            &pep_atoms,
            // pep_res,
            &lig_atoms,
            &na_atoms,
            &lipid_atoms,
            &pocket_atoms,
            &selected_ray,
            &state.ui,
            &pep_chains,
            &pep_bonds,
            &lig_bonds,
            &na_bonds,
            &lipid_bonds,
            &pocket_bonds,
            true,
            state.volatile.inputs_commanded.run,
        )
    };

    // A layer can reveal atoms hidden by the default view, or use a different radius.
    let (sel_atoms, dist_atoms, atom_mol) = if let Some((picked, distance, mol)) =
        crate::drawing::representations::pick(state, selected_ray)
        && distance < dist_atoms.min(dist_bonds)
    {
        (picked, distance, Some(mol))
    } else {
        (sel_atoms, dist_atoms, atom_mol)
    };

    // Change the active molecule to the one that owns the winning atom or bond.
    let winner_mol = if dist_atoms < dist_bonds {
        atom_mol
    } else {
        bond_mol
    };
    if let Some(mol) = winner_mol {
        if let (MolType::Peptide, peptide_i) = mol
            && state.volatile.active_peptide != Some(peptide_i)
        {
            state.volatile.flags.ss_mesh_created = false;
            state.volatile.flags.sas_mesh_created = false;
            state.volatile.active_peptide = Some(peptide_i);
            state.volatile.set_aa_seq(state.peptides.get(peptide_i));
        }
        state.volatile.active_mol = Some(mol);
        state.volatile.active_seq = None;
        state.ui.seq_selection.clear();
    }

    let selection = if dist_atoms < dist_bonds {
        sel_atoms
    } else {
        sel_bonds
    };

    // In Residue mode, select the residue of the winning atom or bond.
    let selection = if state.ui.view_sel_level == ViewSelLevel::Residue {
        let shift_held = state.volatile.inputs_commanded.run;
        match &selection {
            Selection::AtomPeptide(atom_i) => {
                let peptide_i = winner_mol
                    .filter(|(t, _)| *t == MolType::Peptide)
                    .map(|(_, i)| i);
                match peptide_i
                    .and_then(|i| pep_atoms.get(i))
                    .and_then(|atoms| atoms.get(*atom_i))
                    .and_then(|a| a.residue)
                {
                    None => Selection::None,
                    Some(new_res_i) => {
                        if shift_held {
                            residue_multi_sel_helper(&state.ui.selection, new_res_i)
                        } else {
                            Selection::Residue(new_res_i)
                        }
                    }
                }
            }
            Selection::BondPeptide(bond_i) => {
                let new_res_i = winner_mol
                    .filter(|(t, _)| *t == MolType::Peptide)
                    .and_then(|(_, i)| state.peptides.get(i).map(|p| (i, p)))
                    .and_then(|(i, p)| p.common.bonds.get(*bond_i).map(|b| (i, b)))
                    .and_then(|(i, b)| pep_atoms.get(i).and_then(|atoms| atoms.get(b.atom_0)))
                    .and_then(|a| a.residue);
                match new_res_i {
                    None => Selection::None,
                    Some(new_res_i) => {
                        if shift_held {
                            residue_multi_sel_helper(&state.ui.selection, new_res_i)
                        } else {
                            Selection::Residue(new_res_i)
                        }
                    }
                }
            }
            Selection::AtomNucleicAcid(_) | Selection::BondNucleicAcid(_) => {
                nucleic_residue_selection(state, &selection, shift_held).unwrap_or(selection)
            }
            _ => selection,
        }
    } else {
        selection
    };

    if selection == state.ui.selection {
        // Toggle.
        state.ui.selection = Selection::None;
    } else {
        state.ui.selection = selection;
    }

    if let ControlScheme::Arc { center } = &mut scene.input_settings.control_scheme {
        state.volatile.orbit_center = state.volatile.active_mol;
        *center = orbit_center(state);
    }

    redraw.set_all();
}

fn nucleic_residue_selection(
    state: &State,
    selection: &Selection,
    extend: bool,
) -> Option<Selection> {
    let (mol_i, atom_i) = match *selection {
        Selection::AtomNucleicAcid((m, a)) => (m, a),
        Selection::BondNucleicAcid((m, b)) => {
            (m, state.get_nucleic_acid(m)?.common.bonds.get(b)?.atom_0)
        }
        _ => return None,
    };

    let mol = state.get_nucleic_acid(mol_i)?;
    let i = mol.common.atoms.get(atom_i)?.residue?;
    mol.residues.get(i)?;
    let mut residues = match &state.ui.selection {
        Selection::ResiduesNucleicAcid((m, residues)) if extend && *m == mol_i => residues.clone(),
        _ => Vec::new(),
    };
    if let Some(pos) = residues.iter().position(|&r| r == i) {
        residues.remove(pos);
    } else {
        residues.push(i);
    }

    Some(if residues.is_empty() {
        Selection::None
    } else {
        Selection::ResiduesNucleicAcid((mol_i, residues))
    })
}

/// A stripped-down version, for the mol editor. See notes there where applicable.
/// Note that this allows selecting *either atoms or bonds*, depending on where the click
/// occurs.
pub fn handle_selection_attempt_mol_editor(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut bool,
    engine_updates: &mut EngineUpdates,
) {
    let Some(cursor) = state.ui.cursor_pos else {
        return;
    };

    let mut selected_ray = scene.screen_to_render(cursor);

    let diff = selected_ray.1 - selected_ray.0;

    selected_ray.0 += diff.to_normalized() * SEL_NEAR_PAD;

    let mol = &state.mol_editor.mol;

    let atoms: Vec<_> = mol
        .common
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| Atom {
            posit: mol.common.atom_posits[i],
            element: a.element,
            ..Default::default()
        })
        .collect();

    let (sel_atoms, dist_atoms, _atom_mol) = {
        let dist_thresh = selection_dist_thresh(state.ui.mol_view, false);
        let atoms_along_ray_lig =
            points_along_ray_atom(selected_ray, std::slice::from_ref(&atoms), dist_thresh);

        find_sel_from_cursor_ray(
            &[],
            &atoms_along_ray_lig,
            &[],
            &[],
            &[],
            &Vec::new(),
            // &Vec::new(),
            std::slice::from_ref(&atoms),
            &[],
            &[],
            &[],
            &selected_ray,
            &state.ui,
            &Vec::new(),
            &Vec::new(),
            &[],
            &[],
            &[],
            &[],
            false,
            state.volatile.inputs_commanded.run,
        )
    };

    let (sel_bonds, dist_bonds, _bond_mol) = {
        let dist_thresh = selection_dist_thresh(state.ui.mol_view, true);
        let bonds = mol.common.bonds.clone(); // todo: This clone...

        let bonds_along_ray_lig = points_along_ray_bond(
            selected_ray,
            std::slice::from_ref(&bonds),
            std::slice::from_ref(&atoms),
            dist_thresh,
        );

        find_sel_from_cursor_ray(
            &[],
            &bonds_along_ray_lig,
            &[],
            &[],
            &[],
            &Vec::new(),
            // &Vec::new(),
            &[atoms],
            &[],
            &[],
            &[],
            &selected_ray,
            &state.ui,
            &Vec::new(),
            &Vec::new(),
            &[bonds],
            &[],
            &[],
            &[],
            true,
            state.volatile.inputs_commanded.run,
        )
    };

    // todo: This fn is DRY with the non-editor version.

    let selection = if dist_atoms < dist_bonds {
        sel_atoms
    } else {
        sel_bonds
    };

    if selection == state.ui.selection {
        // Toggle.
        state.ui.selection = Selection::None;
    } else {
        state.ui.selection = selection;
    }

    // Adjust the atom or bond being manipulated, or deselect manipulation if appropriate.
    let manip_mode_new = match state.volatile.mol_manip.mode {
        ManipMode::Rotate(ManipTarget::Mol(_, mol_i)) => match &state.ui.selection {
            Selection::AtomLig(_) => ManipMode::None,
            Selection::BondLig(_) => ManipMode::Rotate(ManipTarget::Mol(MolType::Ligand, mol_i)),
            _ => ManipMode::None,
        },
        ManipMode::Move(ManipTarget::Mol(_, mol_i)) => match &state.ui.selection {
            Selection::AtomLig(_) => ManipMode::Move(ManipTarget::Mol(MolType::Ligand, mol_i)),
            Selection::BondLig(_) => ManipMode::None,
            _ => ManipMode::None,
        },
        _ => ManipMode::None,
    };

    let mut rebuild_md = false;
    let mut redraw_flags = RedrawFlags {
        ligand: *redraw,
        ..Default::default()
    };

    mol_manip::set_manip(
        state,
        scene,
        &mut redraw_flags,
        &mut rebuild_md,
        manip_mode_new,
        engine_updates,
    );
    *redraw = redraw_flags.ligand;

    if rebuild_md {
        sync_md(state);
    }

    *redraw = true;
}

/// Handles logic for building multi-residue selections on shift-click. Uses toggling behavior.
fn residue_multi_sel_helper(current: &Selection, new_res_i: usize) -> Selection {
    let mut updated = match current {
        Selection::Residue(i) => vec![*i],
        Selection::Residues(v) => v.clone(),
        _ => vec![],
    };
    if updated.contains(&new_res_i) {
        updated.retain(|i| i != &new_res_i);
    } else {
        updated.push(new_res_i);
    }
    match updated.len() {
        0 => Selection::None,
        1 => Selection::Residue(updated[0]),
        _ => Selection::Residues(updated),
    }
}

/// Handles logic regarding selection changes updating multi-atom lists, or reverting
/// to single-atom variants. Uses toggling behavior.
fn multi_sel_helper(
    mut updated: Vec<usize>,
    mol_i: usize,
    atom_or_bond_i: usize,
    mol_type: MolType,
    bond_mode: bool,
) -> Selection {
    if updated.contains(&atom_or_bond_i) {
        updated.retain(|idx| idx != &atom_or_bond_i);
    } else {
        updated.push(atom_or_bond_i);
    }

    // todo: We should handle the case where the mol i isn't from the previous mol.
    match updated.len() {
        0 => Selection::None,
        // Single-selection variants
        1 => {
            let result = (mol_i, updated[0]);
            match mol_type {
                MolType::Ligand => {
                    if bond_mode {
                        Selection::BondLig(result)
                    } else {
                        Selection::AtomLig(result)
                    }
                }
                MolType::Peptide => Selection::AtomPeptide(updated[0]),
                _ => unimplemented!(),
            }
        }
        // Multi-selection variants
        _ => match mol_type {
            MolType::Ligand => {
                if bond_mode {
                    Selection::BondsLig((mol_i, updated))
                } else {
                    Selection::AtomsLig((mol_i, updated))
                }
            }
            MolType::Peptide => Selection::AtomsPeptide(updated),
            _ => unimplemented!(),
        },
    }
}

// todo: Experimenting
fn ray_metrics(ray_origin: Vec3F32, ray_dir: Vec3F32, posit: Vec3F32) -> (f32, f32) {
    let to_p = posit - ray_origin;
    let t = to_p.dot(ray_dir);
    let closest = ray_origin + ray_dir * t;
    let dist_to_ray = (posit - closest).magnitude();
    (dist_to_ray, t)
}

/// Choose individual atoms/bonds or whole residues for selection and coloring.
#[derive(Clone, Copy, PartialEq, Debug, Default, Encode, Decode)]
pub enum ViewSelLevel {
    #[default]
    AtomBond,
    Residue,
}

impl ViewSelLevel {
    pub fn cycle(self) -> Self {
        match self {
            Self::AtomBond => Self::Residue,
            Self::Residue => Self::AtomBond,
        }
    }

    /// Keep the corresponding peptide residues or representative atoms selected when toggling.
    fn convert_selection(self, selection: &Selection, peptide: &MoleculePeptide) -> Selection {
        let selected_residues = || {
            (0..peptide.residues.len()).filter(|&i| {
                selection.includes_peptide_residue(i, &peptide.common.atoms, &peptide.common.bonds)
            })
        };

        match (self, selection) {
            (
                Self::Residue,
                Selection::AtomPeptide(_) | Selection::AtomsPeptide(_) | Selection::BondPeptide(_),
            ) => {
                let residues: Vec<_> = selected_residues().collect();

                match residues.len() {
                    0 => Selection::None,
                    1 => Selection::Residue(residues[0]),
                    _ => Selection::Residues(residues),
                }
            }
            (Self::AtomBond, Selection::Residue(_) | Selection::Residues(_)) => {
                let atoms: Vec<_> = selected_residues()
                    .filter_map(|i| {
                        let mut atoms = peptide.residues[i]
                            .atoms
                            .iter()
                            .copied()
                            .filter(|&a| a < peptide.common.atoms.len());

                        atoms
                            .clone()
                            .find(|&a| peptide.common.atoms[a].role == Some(AtomRole::C_Alpha))
                            .or_else(|| atoms.next())
                    })
                    .collect();

                match atoms.len() {
                    0 => Selection::None,
                    1 => Selection::AtomPeptide(atoms[0]),
                    _ => Selection::AtomsPeptide(atoms),
                }
            }
            _ => selection.clone(),
        }
    }
}

impl Display for ViewSelLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AtomBond => write!(f, "Atom/Bond"),
            Self::Residue => write!(f, "Residue"),
        }
    }
}

fn cycle_helper(sel_current: &Selection, item_i: usize, items_len: usize, dir: isize) -> Selection {
    let new_item_i = item_i as isize + dir;

    if new_item_i < items_len as isize && new_item_i >= 0 {
        match sel_current {
            Selection::AtomPeptide(_) => Selection::AtomPeptide(new_item_i as usize),
            Selection::AtomLig((mol_i, _)) => Selection::AtomLig((*mol_i, new_item_i as usize)),
            Selection::AtomLipid((mol_i, _)) => Selection::AtomLipid((*mol_i, new_item_i as usize)),
            Selection::AtomNucleicAcid((mol_i, _)) => {
                Selection::AtomNucleicAcid((*mol_i, new_item_i as usize))
            }
            Selection::BondPeptide(_) => Selection::BondPeptide(new_item_i as usize),
            Selection::BondLig((mol_i, _)) => Selection::BondLig((*mol_i, new_item_i as usize)),
            Selection::BondLipid((mol_i, _)) => Selection::BondLipid((*mol_i, new_item_i as usize)),
            Selection::BondNucleicAcid((mol_i, _)) => {
                Selection::BondNucleicAcid((*mol_i, new_item_i as usize))
            }
            _ => sel_current.clone(),
        }
    } else {
        sel_current.clone()
    }
}

/// Change the selection to the next or previous atom in a molecule.
fn cycle_atom_bond(state: &State, mol: &MoleculeCommon, dir: isize) -> Selection {
    match state.ui.selection {
        Selection::AtomPeptide(atom_i) => {
            let Some(mol) = state
                .peptide_for_tools_i()
                .and_then(|i| state.peptides.get(i))
            else {
                return Selection::None;
            };

            // This peptide atom logic is a bit different, to stay within the chain.
            for chain in &mol.chains {
                if chain.atoms.contains(&atom_i) {
                    let mut new_atom_i = atom_i as isize;

                    while new_atom_i < (mol.common.atoms.len() as isize) - 1 && new_atom_i >= 0 {
                        new_atom_i += dir;
                        let new_i = new_atom_i as usize;
                        if chain.atoms.contains(&new_i) {
                            return Selection::AtomPeptide(new_i);
                        }
                    }
                    break;
                }
            }
            Selection::None
        }
        Selection::AtomLig((_, i))
        | Selection::AtomLipid((_, i))
        | Selection::AtomNucleicAcid((_, i)) => {
            cycle_helper(&state.ui.selection, i, mol.atoms.len(), dir)
        }
        Selection::BondPeptide(i)
        | Selection::BondLig((_, i))
        | Selection::BondLipid((_, i))
        | Selection::BondNucleicAcid((_, i)) => {
            cycle_helper(&state.ui.selection, i, mol.bonds.len(), dir)
        }
        _ => Selection::None,
    }
}

/// Cycles to the next atom, bond, or residue in the current molecule. Its specific behavior
/// depends on the current selection, and the selection mode.
pub fn cycle_selected(state: &mut State, scene: &mut Scene, reverse: bool) {
    if let Some(i) = state.volatile.active_seq {
        let Some(seq) = state.sequences.get(i) else {
            return;
        };
        if seq.data.is_empty() {
            state.ui.seq_selection.clear();
            return;
        }

        let next = match state.ui.seq_selection.first().copied() {
            Some(pos) if reverse => pos.saturating_sub(1),
            Some(pos) => (pos + 1).min(seq.data.len() - 1),
            None => 0,
        };
        state.ui.seq_selection = vec![next];
        return;
    }

    let Some(mol) = state.active_mol() else {
        return;
    };
    let nucleic = match mol {
        mol_defs::molecules::MolGenericRef::NucleicAcid(m) if !m.residues.is_empty() => Some(m),
        _ => None,
    };
    let mol = mol.common();

    let dir = if reverse { -1 } else { 1 };

    match state.ui.view_sel_level {
        ViewSelLevel::AtomBond => {
            state.ui.selection = cycle_atom_bond(state, mol, dir);
        }
        ViewSelLevel::Residue => {
            let (kind, mol_i) = state.volatile.active_mol.unwrap();
            if let Some(nucleic) = nucleic {
                let current = match &state.ui.selection {
                    Selection::ResiduesNucleicAcid((m, indices)) if *m == mol_i => {
                        indices.first().copied()
                    }
                    _ => None,
                };
                let next = current
                    .map(|i| i.saturating_add_signed(dir).min(nucleic.residues.len() - 1))
                    .unwrap_or(0);
                state.ui.selection = Selection::ResiduesNucleicAcid((mol_i, vec![next]));
            } else if kind != MolType::Peptide {
                state.ui.selection = cycle_atom_bond(state, mol, dir);
                return;
            } else if let Some(mol) = state
                .peptide_for_tools_i()
                .and_then(|i| state.peptides.get(i))
            {
                match &state.ui.selection {
                    Selection::Residue(res_i) => {
                        for chain in &mol.chains {
                            if chain.residues.contains(res_i) {
                                // Pick a residue from the chain the current selection is on.
                                let mut new_res_i = *res_i as isize;

                                while new_res_i < (mol.residues.len() as isize) - 1
                                    && new_res_i >= 0
                                {
                                    new_res_i += dir;
                                    let nri = new_res_i as usize;
                                    if chain.residues.contains(&nri) {
                                        state.ui.selection = Selection::Residue(nri);
                                        break;
                                    }
                                }
                                break;
                            }
                        }
                    }
                    Selection::Residues(is) => {
                        // Cycle from the first residue in the set.
                        if let Some(&first) = is.first() {
                            for chain in &mol.chains {
                                if chain.residues.contains(&first) {
                                    let mut new_res_i = first as isize;
                                    while new_res_i < (mol.residues.len() as isize) - 1
                                        && new_res_i >= 0
                                    {
                                        new_res_i += dir;
                                        let nri = new_res_i as usize;
                                        if chain.residues.contains(&nri) {
                                            state.ui.selection = Selection::Residue(nri);
                                            break;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    _ => {
                        if !mol.residues.is_empty() {
                            state.ui.selection = Selection::Residue(0);
                        }
                    }
                }
            }
        }
    }

    // Don't change the orbit center for the mol editor. Also note that its naive behavior CAO Dec 2025
    // may attempt to center around a molecule open in the primary mode, not even a valid editor-mode atom.
    if state.volatile.operating_mode == OperatingMode::Primary
        && let ControlScheme::Arc { center } = &mut scene.input_settings.control_scheme
    {
        *center = orbit_center(state);
    }
}

/// Select an atom or residue by serial number. Or select a residue by AA name.
/// Return true if selected something.
/// Depending on context, can search for residues, atoms, or other
/// parts of the molecule from residue name, amino acid number, or atom/residue serial number. (View select mode
/// determines which number is searched for.)
///
/// A query can match more than one thing: e.g. a residue number in each chain, or each bond of an
/// atom. If `advance`, and the selection is already one of the matches, move to the next one.
pub fn select_from_search(state: &mut State, advance: bool) -> bool {
    let query = state.ui.atom_res_search.trim().to_lowercase();
    if query.is_empty() {
        return false;
    }

    if state.volatile.active_seq.is_some() {
        let seq_text = &state.volatile.seq_text;
        let hits: Vec<usize> =
            if let Ok(pos) = query.strip_prefix('#').unwrap_or(&query).parse::<usize>() {
                pos.checked_sub(1)
                    .filter(|&i| i < seq_text.len())
                    .into_iter()
                    .collect()
            } else {
                seq_text
                    .match_indices(&query.to_ascii_uppercase())
                    .map(|(i, _)| i)
                    .collect()
            };
        if hits.is_empty() {
            return false;
        }

        let hit_i = state
            .ui
            .seq_selection
            .first()
            .and_then(|selected| hits.iter().position(|i| i == selected));
        let hit_i = match hit_i {
            Some(i) if advance => (i + 1) % hits.len(),
            Some(i) => i,
            None => 0,
        };
        state.ui.seq_selection = vec![hits[hit_i]];
        return true;
    }

    let (hits, preferred) = search_hits(state, &query);
    if hits.is_empty() {
        return false;
    }

    let hit_i = match hits.iter().position(|hit| *hit == state.ui.selection) {
        Some(i) if advance => (i + 1) % hits.len(),
        Some(i) => i,
        None => preferred,
    };

    state.ui.selection = hits[hit_i].clone();
    true
}

/// Everything in the active molecule matching a (trimmed, lowercase) search query, in the order
/// they are cycled through, and the index of the one to select first.
fn search_hits(state: &State, query: &str) -> (Vec<Selection>, usize) {
    let none = (Vec::new(), 0);

    let Some((mol_type, mol_i)) = state.volatile.active_mol else {
        return none;
    };
    let Some(mol) = state.get_mol(mol_type, mol_i) else {
        return none;
    };
    if state.ui.view_sel_level == ViewSelLevel::Residue
        && let mol_defs::molecules::MolGenericRef::NucleicAcid(mol) = &mol
        && !mol.residues.is_empty()
    {
        let serial = query.strip_prefix('#').unwrap_or(query).parse::<u32>();
        let hits = mol
            .residues
            .iter()
            .enumerate()
            .filter(|(_, r)| match serial {
                Ok(sn) => r.serial_number == sn,
                Err(_) => expression::residue_name(r).eq_ignore_ascii_case(query),
            });

        return (
            hits.map(|(i, _)| Selection::ResiduesNucleicAcid((mol_i, vec![i])))
                .collect(),
            0,
        );
    }

    let mol = mol.common();

    let pep = if mol_type == MolType::Peptide {
        state.peptides.get(mol_i)
    } else {
        None
    };

    // A number is a serial number; the view/select level determines of what. Match it exactly:
    // "335" must not stop at residue 3 or 33.
    if let Ok(sn) = query.strip_prefix('#').unwrap_or(query).parse::<u32>() {
        let mut hits = Vec::new();
        let mut preferred = 0;

        let atom_hits = |hits: &mut Vec<Selection>| {
            for (i, atom) in mol.atoms.iter().enumerate() {
                if atom.serial_number == sn {
                    hits.push(Selection::from_atom(mol_type, mol_i, i));
                }
            }
        };

        match state.ui.view_sel_level {
            ViewSelLevel::AtomBond => {
                // Start with the atom, then let Enter cycle through its connected bonds.
                atom_hits(&mut hits);

                for (i, bond) in mol.bonds.iter().enumerate() {
                    if bond.atom_0_sn == sn || bond.atom_1_sn == sn {
                        hits.push(Selection::from_bond(mol_type, mol_i, i));
                    }
                }
            }
            ViewSelLevel::Residue => match pep {
                Some(pep) => {
                    for (i, res) in pep.residues.iter().enumerate() {
                        if res.serial_number == sn {
                            hits.push(Selection::Residue(i));
                        }
                    }

                    // Residue serial numbers are only unique within a chain. Start on the chain
                    // the selection is already on.
                    if let Some(chain) = selected_chain(pep, &state.ui.selection) {
                        preferred = hits
                            .iter()
                            .position(|hit| match hit {
                                Selection::Residue(i) => res_chain(pep, *i) == Some(chain),
                                _ => false,
                            })
                            .unwrap_or(0);
                    }
                }
                // Non-peptide molecules have no residues; fall back to atoms.
                None => atom_hits(&mut hits),
            },
        }

        if !hits.is_empty() {
            return (hits, preferred);
        }
    }

    // The rest are residue names, which only peptides have.
    let Some(pep) = pep else {
        return none;
    };

    // A 1 or 3-letter AA ident: select all residues of that AA, together.
    if (query.len() == 1 || query.len() == 3)
        && let Ok(aa) = AminoAcid::from_str(query)
    {
        let residues: Vec<_> = pep
            .residues
            .iter()
            .enumerate()
            .filter(|(_, res)| matches!(res.res_type, ResidueType::AminoAcid(aa_) if aa_ == aa))
            .map(|(i, _)| i)
            .collect();

        if residues.is_empty() {
            return none;
        }
        return (vec![Selection::Residues(residues)], 0);
    }

    // A hetero residue name, e.g. a ligand, or an ion such as "ZN" or "CL". Prefer exact name
    // matches, so "CL" doesn't land on e.g. "CLR" first. This is independent of the view/select
    // level, so you don't have to be in residue mode to use it.
    let hetero_hits = |matches: &dyn Fn(&str) -> bool| -> Vec<Selection> {
        pep.residues
            .iter()
            .enumerate()
            .filter(|(_, res)| match &res.res_type {
                ResidueType::Other(name) => matches(&name.to_lowercase()),
                _ => false,
            })
            .map(|(i, _)| Selection::Residue(i))
            .collect()
    };

    let mut hits = hetero_hits(&|name| name == query);

    // Substring matches only for text: A numeric query that didn't match a serial number above
    // would otherwise jump to any ligand with those digits in its name.
    if hits.is_empty() && query.len() >= 2 && query.parse::<u32>().is_err() {
        hits = hetero_hits(&|name| name.contains(query));
    }

    (hits, 0)
}

/// The index of the chain a peptide residue is on, from its atoms.
fn res_chain(pep: &MoleculePeptide, res_i: usize) -> Option<usize> {
    let atom_i = *pep.residues.get(res_i)?.atoms.first()?;
    pep.common.atoms.get(atom_i)?.chain
}

/// The index of the chain the current peptide selection is on, if any.
fn selected_chain(pep: &MoleculePeptide, sel: &Selection) -> Option<usize> {
    match sel {
        Selection::Residue(i) => res_chain(pep, *i),
        Selection::Residues(is) => res_chain(pep, *is.first()?),
        Selection::AtomPeptide(i) => pep.common.atoms.get(*i)?.chain,
        _ => None,
    }
}

impl State {
    /// Apply the same selection conversion and mesh updates for the dropdown and hotkeys.
    pub fn set_view_sel_level(&mut self, level: ViewSelLevel) {
        if level == self.ui.view_sel_level {
            return;
        }

        if level == ViewSelLevel::Residue
            && let Some(selection) = nucleic_residue_selection(self, &self.ui.selection, false)
        {
            self.ui.selection = selection;
        } else if level == ViewSelLevel::AtomBond
            && let Selection::ResiduesNucleicAcid((i, indices)) = &self.ui.selection
        {
            self.ui.selection = self
                .get_nucleic_acid(*i)
                .and_then(|m| m.residues.get(*indices.first()?))
                .and_then(|r| r.atoms.first())
                .map_or(Selection::None, |&a| Selection::AtomNucleicAcid((*i, a)));
        } else if let Some(peptide) = self.peptide_for_tools() {
            self.ui.selection = level.convert_selection(&self.ui.selection, peptide);
        }
        self.ui.view_sel_level = level;

        if self.ui.mol_view_peptide == MoleculeView::Ribbon {
            self.volatile.flags.update_ss_mesh = true;
        } else {
            self.volatile.flags.ss_mesh_dirty = true;
        }
    }

    /// Resolve an atom or residue selection to a camera target. For multiple peptide atoms or
    /// residues, use the first selected item. Invalid and unsupported selections have no target.
    pub fn selected_target(&self) -> Option<lin_alg::f64::Vec3> {
        if matches!(
            self.ui.selection,
            Selection::Atoms(_) | Selection::ResiduesNucleicAcid(_)
        ) {
            let points = expression::positions(self);
            return (!points.is_empty()).then(|| {
                points
                    .iter()
                    .copied()
                    .fold(lin_alg::f64::Vec3::new_zero(), |sum, p| sum + p)
                    / points.len() as f64
            });
        }
        let (mol_type, (mol_i, atom_i)) = match &self.ui.selection {
            Selection::AtomPeptide(_)
            | Selection::AtomsPeptide(_)
            | Selection::Residue(_)
            | Selection::Residues(_) => {
                return self
                    .peptide_for_tools()?
                    .get_sel_atom(&self.ui.selection)
                    .map(|atom| atom.posit);
            }
            Selection::AtomLig(indices) => (MolType::Ligand, *indices),
            Selection::AtomNucleicAcid(indices) => (MolType::NucleicAcid, *indices),
            Selection::AtomLipid(indices) => (MolType::Lipid, *indices),
            Selection::AtomPocket(indices) => (MolType::Pocket, *indices),
            _ => return None,
        };

        self.get_mol(mol_type, mol_i)?
            .common()
            .atom_posits
            .get(atom_i)
            .copied()
    }
}

/// Resolving a selection to a specific atom. `MoleculePeptide` is defined in `mol_defs`, which has
/// no notion of what the user has selected, so this hangs off an extension trait here.
pub trait SelAtom {
    fn get_sel_atom(&self, sel: &Selection) -> Option<&Atom>;
}

impl SelAtom for MoleculePeptide {
    /// If a residue, get the alpha C. If multiple, get an arbitrary one.
    /// todo: Make this work for non-peptides.
    fn get_sel_atom(&self, sel: &Selection) -> Option<&Atom> {
        match sel {
            Selection::AtomPeptide(i) => self.common.atoms.get(*i),
            Selection::Residue(i) => self.get_res_sel_atom(*i),
            Selection::AtomsPeptide(is) => self.common.atoms.get(*is.first()?),
            Selection::Residues(is) => self.get_res_sel_atom(*is.first()?),
            Selection::None => None,
            _ => None, // Bonds
        }
    }
}
