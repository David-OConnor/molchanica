//! Additive representations. Each layer owns its selection, style, and mesh instances.
//! Default views remain available independently for every object.

use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
};

use graphics::{EngineUpdates, Entity, EntityUpdate, Mesh, Outline, Scene, UP_VEC};
use lin_alg::f32::{Quaternion, Vec3};
use mol_defs::{
    molecules::{MolGenericRef, MolType, common::MoleculeCommon},
    sfc_mesh::{SOLVENT_RAD, make_sas_mesh},
};
use na_seq::Element;

use crate::{
    drawing::{
        ATOM_SHININESS, BALL_STICK_RADIUS, COLOR_SELECTED, EntityClass, MESH_BALL_STICK_SPHERE,
        MESH_SPACEFILL_SPHERE, MoleculeView,
        atoms_bonds::{BOND_RADIUS_BASE, bond_entities, bond_extent_radius},
        ribbon_mesh::build_ribbon_mesh,
    },
    inspection::AtomRef,
    render::{Color, MESH_BOND, MESH_POCKET_START},
    selection::{
        Selection, ViewSelLevel,
        expression::{self, object_key},
        pick::{self, PickRay, PickScore},
    },
    state::{OperatingMode, ResColoring, State},
    util::clear_mol_entity_indices,
};

#[derive(
    Clone, Debug, PartialEq, bincode::Encode, bincode::Decode, serde::Serialize, serde::Deserialize,
)]
pub struct Representation {
    pub name: String,
    pub expression: String,
    pub view: MoleculeView,
    pub visible: bool,
    /// None retains element/residue colors.
    pub color: Option<[f32; 3]>,
    pub opacity: f32,
    /// Atom and bond radius multiplier; coordinates are never scaled.
    pub size: f32,
}

impl Representation {
    pub(crate) fn valid(&self) -> bool {
        (0.0..=1.0).contains(&self.opacity)
            && (0.1..=3.0).contains(&self.size)
            && self
                .color
                .is_none_or(|c| c.iter().all(|v| (0.0..=1.0).contains(v)))
    }

    pub fn new(expression: String, view: MoleculeView) -> Self {
        Self {
            name: format!("{view}: {expression}"),
            expression,
            view,
            visible: true,
            color: None,
            opacity: if view == MoleculeView::Surface {
                0.45
            } else {
                1.
            },
            size: 1.,
        }
    }
}

/// Atoms and bonds picked for a pending measurement; distinct from `COLOR_SELECTED`.
const COLOR_MEASURE_PICK: Color = (0.1, 0.45, 1.);
/// Encloses drawn bonds, including double and triple ones.
const HIGHLIGHT_BOND_RADIUS: f32 = 0.2;
const COLOR_MOVE_TARGET: Color = (1., 0.23, 0.);

/// Display-only geometry, independent of saved visibility and selection.
#[derive(PartialEq)]
pub(crate) struct MovePreview {
    mesh: usize,
    atoms: Vec<(Vec3, f32)>,
    bonds: Vec<[Vec3; 2]>,
    fit_atoms: Vec<Vec3>,
    fit_bonds: Vec<[Vec3; 2]>,
}

impl MovePreview {
    pub(crate) fn new(mol: &MoleculeCommon, subset: Option<&[usize]>, space_fill: bool) -> Self {
        let position = |i: usize| {
            mol.atom_posits
                .get(i)
                .copied()
                .unwrap_or(mol.atoms[i].posit)
                .into()
        };

        let mesh = if space_fill {
            MESH_SPACEFILL_SPHERE
        } else {
            MESH_BALL_STICK_SPHERE
        };
        let mut atoms = Vec::with_capacity(subset.map_or(mol.atoms.len(), |ids| ids.len()));
        let mut bonds = Vec::new();

        // For a residue, visit only its atoms and their neighbors.
        let add_atom = |i: usize| {
            let Some(atom) = mol.atoms.get(i) else {
                return;
            };

            let radius = if space_fill {
                atom.element.vdw_radius() + 0.04
            } else if atom.element == Element::Hydrogen {
                0.17
            } else {
                0.38
            };
            atoms.push((position(i), radius));

            if !space_fill && let Some(neighbors) = mol.adjacency_list.get(i) {
                for &j in neighbors {
                    if j > i && j < mol.atoms.len() && subset.is_none_or(|ids| ids.contains(&j)) {
                        bonds.push([position(i), position(j)]);
                    }
                }
            }
        };

        match subset {
            Some(ids) => ids.iter().copied().for_each(add_atom),
            None => (0..mol.atoms.len()).for_each(add_atom),
        }

        Self {
            mesh,
            atoms,
            bonds,
            fit_atoms: Vec::new(),
            fit_bonds: Vec::new(),
        }
    }

    pub(crate) fn add_fit(&mut self, mol: &MoleculeCommon, positions: &[lin_alg::f64::Vec3]) {
        self.fit_atoms = positions.iter().map(|&p| p.into()).collect();
        for bond in &mol.bonds {
            if let (Some(&a), Some(&b)) = (
                self.fit_atoms.get(bond.atom_0),
                self.fit_atoms.get(bond.atom_1),
            ) {
                self.fit_bonds.push([a, b]);
            }
        }
    }
}

#[derive(Default)]
pub struct RepresentationCache {
    fingerprint: Option<u64>,
    mesh_slots: Vec<usize>,
    selection: Selection,
    measure_picks: Vec<AtomRef>,
    measure_bonds: Vec<[AtomRef; 2]>,
    move_preview: Option<MovePreview>,
    pub errors: Vec<String>,
}

pub fn default_visible(state: &State, mol: &MolGenericRef<'_>) -> bool {
    !state
        .to_save
        .hidden_default_objects
        .contains(&object_key(mol))
}

/// Layer picking uses its own atom set, independently of the default-view filters.
pub fn pick(state: &State, ray: &PickRay) -> Option<(Selection, PickScore, (MolType, usize))> {
    let mut best = None;
    let mut best_score = PickScore::NONE;
    for layer in &state.to_save.representations {
        if !layer.visible || layer.opacity <= 0. {
            continue;
        }
        let Ok(selected) = expression::evaluate(state, &layer.expression) else {
            continue;
        };
        for selected in selected {
            let Some(mol) = state.get_mol(selected.mol_type, selected.mol_i) else {
                continue;
            };
            let common = mol.common();
            if !common.visible() {
                continue;
            }
            if layer.view == MoleculeView::Ribbon && selected.mol_type != MolType::Peptide {
                continue;
            }
            let mut mask = vec![false; common.atoms.len()];
            for &a in &selected.atoms {
                mask[a] = true;
            }
            if layer.view == MoleculeView::Ribbon {
                // Backbone atoms of the selected residues stand in for the ribbon.
                let residues: std::collections::HashSet<_> = selected
                    .atoms
                    .iter()
                    .filter_map(|&a| common.atoms[a].residue)
                    .collect();
                for (i, atom) in common.atoms.iter().enumerate() {
                    mask[i] =
                        atom.is_backbone() && atom.residue.is_some_and(|r| residues.contains(&r));
                }
            } else if layer.view == MoleculeView::Backbone {
                for (i, atom) in common.atoms.iter().enumerate() {
                    mask[i] &= atom.is_backbone();
                }
            }
            let position = |a: usize| -> Vec3 {
                common
                    .atom_posits
                    .get(a)
                    .copied()
                    .unwrap_or(common.atoms[a].posit)
                    .into()
            };
            let mut consider = |score: Option<PickScore>, selection: Selection| {
                if let Some(score) = score
                    && score < best_score
                {
                    best_score = score;
                    best = Some((selection, score, (selected.mol_type, selected.mol_i)));
                }
            };
            // Ribbon and surfaces aren't scaled by size.
            let size = match layer.view {
                MoleculeView::Ribbon | MoleculeView::Surface | MoleculeView::Dots => 1.,
                _ => layer.size,
            };
            for (a, &included) in mask.iter().enumerate() {
                if !included {
                    continue;
                }
                // Layers draw every ball-and-stick atom at the same radius.
                let radius = match layer.view {
                    MoleculeView::BallAndStick => Some(BALL_STICK_RADIUS),
                    view => pick::atom_radius(view, &common.atoms[a]),
                };
                consider(
                    radius.and_then(|r| ray.sphere(position(a), r * size)),
                    Selection::from_atom(selected.mol_type, selected.mol_i, a),
                );
            }
            if matches!(
                layer.view,
                MoleculeView::Sticks | MoleculeView::BallAndStick | MoleculeView::Backbone
            ) {
                for (i, bond) in common.bonds.iter().enumerate() {
                    if mask.get(bond.atom_0) != Some(&true) || mask.get(bond.atom_1) != Some(&true)
                    {
                        continue;
                    }
                    let to_h = common.atoms[bond.atom_0].element == Element::Hydrogen
                        || common.atoms[bond.atom_1].element == Element::Hydrogen;
                    let Some(radius) = bond_extent_radius(bond, selected.mol_type, to_h) else {
                        continue;
                    };

                    consider(
                        ray.capsule(position(bond.atom_0), position(bond.atom_1), radius * size),
                        Selection::from_bond(selected.mol_type, selected.mol_i, i),
                    );
                }
            }
        }
    }
    best
}

pub fn add(state: &mut State, expression: &str, view: MoleculeView) -> Result<usize, String> {
    let expression = expression::freeze_current(state, expression)?;
    let atoms = expression::evaluate(state, &expression)?;
    if view == MoleculeView::Ribbon && atoms.iter().any(|a| a.mol_type != MolType::Peptide) {
        return Err("Cartoon layers require a protein selection".into());
    }
    let count = atoms.iter().map(|a| a.atoms.len()).sum();
    if count == 0 {
        return Ok(0);
    }

    if state
        .to_save
        .representations
        .iter()
        .any(|l| l.view == view && l.expression == expression && l.visible)
    {
        return Ok(count);
    }

    state
        .to_save
        .representations
        .push(Representation::new(expression, view));
    state.to_save.save_flag = true;

    Ok(count)
}

/// Materialize affected defaults so selection edits also apply to the base view.
fn materialize_defaults(
    state: &mut State,
    selected: &[crate::selection::MoleculeAtoms],
    view: Option<MoleculeView>,
) {
    let mut layers = Vec::new();
    let mut hidden = Vec::new();
    for s in selected {
        let Some(mol) = state.get_mol(s.mol_type, s.mol_i) else {
            continue;
        };
        if !default_visible(state, &mol) {
            continue;
        }

        let default = if s.mol_type == MolType::Peptide {
            crate::drawing::effective_mol_view_peptide(state, s.mol_i)
        } else {
            state.ui.mol_view
        };
        if view.is_some_and(|v| {
            v != default && !(s.mol_type == MolType::Peptide && v == state.ui.mol_view)
        }) {
            continue;
        }

        let mut members = Vec::new();
        let mut hetero = Vec::new();
        for (i, atom) in mol.common().atoms.iter().enumerate() {
            let vis = &state.ui.visibility;
            if (vis.hide_hydrogen && atom.element == Element::Hydrogen)
                || (s.mol_type == MolType::Peptide
                    && ((vis.hide_hetero && atom.hetero)
                        || (vis.hide_protein && !atom.hetero)
                        || (vis.hide_water
                            && atom.role == Some(mol_defs::molecules::AtomRole::Water))
                        || (vis.hide_sidechains && !atom.hetero && !atom.is_backbone())))
            {
                continue;
            }
            if let MolGenericRef::Peptide(p) = &mol
                && (atom
                    .chain
                    .and_then(|c| p.chains.get(c))
                    .is_some_and(|c| !c.visible)
                    || p.atom_hidden(i))
            {
                continue;
            }

            if s.mol_type == MolType::Peptide
                && atom.hetero
                && atom.role != Some(mol_defs::molecules::AtomRole::Water)
            {
                hetero.push(i);
            } else {
                members.push(i);
            }
        }
        for (atoms, view) in [(members, default), (hetero, state.ui.mol_view)] {
            if atoms.is_empty() {
                continue;
            }

            let expression = expression::snapshot(
                state,
                &[crate::selection::MoleculeAtoms {
                    mol_type: s.mol_type,
                    mol_i: s.mol_i,
                    atoms,
                }],
            );
            layers.push(Representation::new(expression, view));
        }
        hidden.push(object_key(&mol));
    }
    state.to_save.hidden_default_objects.extend(hidden);
    state.to_save.representations.extend(layers);
}

pub fn hide(state: &mut State, input: &str, view: Option<MoleculeView>) -> Result<usize, String> {
    let selected = expression::evaluate(state, input)?;
    let count = selected.iter().map(|s| s.atoms.len()).sum();
    if count == 0 {
        return Ok(0);
    }

    for layer in &state.to_save.representations {
        if view.is_none_or(|v| v == layer.view) {
            expression::evaluate(state, &layer.expression)?;
        }
    }

    materialize_defaults(state, &selected, view);
    let target = expression::snapshot(state, &selected);
    let mut replacements = Vec::new();
    for (i, layer) in state.to_save.representations.iter().enumerate() {
        if view.is_some_and(|v| v != layer.view) {
            continue;
        }

        let target = if layer.view == MoleculeView::Ribbon {
            format!("byres ({target})")
        } else {
            target.clone()
        };
        let overlap =
            expression::evaluate(state, &format!("({}) and ({target})", layer.expression))?;
        if overlap.is_empty() {
            continue;
        }

        let remaining =
            expression::evaluate(state, &format!("({}) and not ({target})", layer.expression))?;
        replacements.push((i, expression::snapshot(state, &remaining)));
    }
    for (i, expression) in replacements {
        state.to_save.representations[i].expression = expression;
    }
    state
        .to_save
        .representations
        .retain(|l| l.expression != "none");
    state.volatile.flags.update_ss_mesh = true;
    state.to_save.save_flag = true;

    Ok(count)
}

pub fn replace(state: &mut State, input: &str, view: MoleculeView) -> Result<usize, String> {
    let selected = expression::evaluate(state, input)?;
    if view == MoleculeView::Ribbon && selected.iter().any(|s| s.mol_type != MolType::Peptide) {
        return Err("Cartoon layers require a protein selection".into());
    }

    let snapshot = expression::snapshot(state, &selected);
    hide(state, &snapshot, None)?;

    add(state, &snapshot, view)
}

pub fn recolor(state: &mut State, input: &str, color: [f32; 3]) -> Result<usize, String> {
    let selected = expression::evaluate(state, input)?;
    if selected.is_empty() {
        return Ok(0);
    }

    let target = expression::snapshot(state, &selected);
    let mut layers = Vec::new();
    for layer in &state.to_save.representations {
        if layer.color.is_none() {
            layers.push(layer.clone());
            continue;
        }

        if expression::evaluate(state, &format!("({}) and ({target})", layer.expression))?
            .is_empty()
        {
            layers.push(layer.clone());
            continue;
        }

        for (expr, color) in [
            (
                format!("({}) and not ({target})", layer.expression),
                layer.color,
            ),
            (
                format!("({}) and ({target})", layer.expression),
                Some(color),
            ),
        ] {
            let atoms = expression::evaluate(state, &expr)?;
            if atoms.is_empty() {
                continue;
            }

            let mut part = layer.clone();
            part.expression = expression::snapshot(state, &atoms);
            part.color = color;
            layers.push(part);
        }
    }
    state.to_save.representations = layers;

    crate::inspection::color_selection(state, &target, color)
}

fn fingerprint(state: &State) -> u64 {
    let mut hash = DefaultHasher::new();
    let mode = state.volatile.mol_manip.mode;
    if crate::mol_manip::atom_pull_mode(state, mode)
        && let Some((kind, i)) = mode.mol()
    {
        (kind as u8, i, state.ui.selection.selected_atoms(kind, i)).hash(&mut hash);
    }
    format!("{:?}", state.to_save.named_selections).hash(&mut hash);
    format!("{:?}", state.to_save.representations).hash(&mut hash);
    format!("{:?}", state.to_save.inspection.colors).hash(&mut hash);
    format!("{:?}", state.to_save.inspection.solid_colors).hash(&mut hash);
    state.to_save.sa_surface_precision.to_bits().hash(&mut hash);
    state.ui.visibility.labels.bond_order.hash(&mut hash);
    state.ui.label_max_dist.to_bits().hash(&mut hash);
    for (kind, i, mol) in expression::objects(state) {
        (kind as u8).hash(&mut hash);
        i.hash(&mut hash);
        object_key(&mol).hash(&mut hash);
        let common = mol.common();
        common.visibility.hash(&mut hash);
        common.name.hash(&mut hash);
        common.filename.hash(&mut hash);
        common.ident.hash(&mut hash);
        common.atoms.len().hash(&mut hash);
        common.bonds.len().hash(&mut hash);
        for bond in &common.bonds {
            bond.atom_0.hash(&mut hash);
            bond.atom_1.hash(&mut hash);
            (bond.bond_type as u8).hash(&mut hash);
            bond.non_integer_bond_order
                .map(f32::to_bits)
                .hash(&mut hash);
        }
        match &mol {
            MolGenericRef::Peptide(p) => {
                for residue in &p.residues {
                    residue.serial_number.hash(&mut hash);
                    residue.res_type.to_string().hash(&mut hash);
                }
                for chain in &p.chains {
                    chain.id.hash(&mut hash);
                }
                format!("{:?}", p.secondary_structure).hash(&mut hash);
            }
            MolGenericRef::NucleicAcid(p) => {
                for residue in &p.residues {
                    residue.serial_number.hash(&mut hash);
                    residue.res_type.to_string().hash(&mut hash);
                }
            }
            MolGenericRef::Lipid(p) => {
                for residue in &p.residues {
                    residue.serial_number.hash(&mut hash);
                    residue.res_type.to_string().hash(&mut hash);
                }
            }
            _ => (),
        }
        for (i, atom) in common.atoms.iter().enumerate() {
            atom.serial_number.hash(&mut hash);
            atom.element.hash(&mut hash);
            atom.residue.hash(&mut hash);
            atom.chain.hash(&mut hash);
            atom.partial_charge.map(f32::to_bits).hash(&mut hash);
            atom.occupancy.map(f32::to_bits).hash(&mut hash);
            atom.type_in_res_general.hash(&mut hash);
            atom.alt_conformation_id.hash(&mut hash);
            atom.role.map(|role| role as u8).hash(&mut hash);
            atom.type_in_res
                .as_ref()
                .map(std::mem::discriminant)
                .hash(&mut hash);
            if let Some(na_seq::AtomTypeInRes::H(name) | na_seq::AtomTypeInRes::Hetero(name)) =
                &atom.type_in_res
            {
                name.hash(&mut hash);
            }
            atom.hetero.hash(&mut hash);
            let p = common.atom_posits.get(i).copied().unwrap_or(atom.posit);
            p.x.to_bits().hash(&mut hash);
            p.y.to_bits().hash(&mut hash);
            p.z.to_bits().hash(&mut hash);
        }
    }
    hash.finish()
}

fn style_entity(entity: &mut Entity, layer: &Representation) {
    entity.class = EntityClass::Representation as u32;
    entity.opacity *= layer.opacity;
    if let Some([r, g, b]) = layer.color {
        entity.color = (r, g, b);
    }
}

fn mesh_entity(
    mesh: Mesh,
    layer: &Representation,
    meshes: &mut Vec<Mesh>,
    entities: &mut Vec<Entity>,
    mesh_start: usize,
) {
    if mesh.vertices.is_empty() {
        return;
    }
    let mut mesh = mesh;
    if let Some([r, g, b]) = layer.color {
        for vertex in &mut mesh.vertices {
            vertex.color = Some(((r * 255.) as u8, (g * 255.) as u8, (b * 255.) as u8, 255));
        }
    }
    let mut entity = Entity::new(
        mesh_start + meshes.len(),
        Vec3::new_zero(),
        Quaternion::new_identity(),
        1.,
        (0.6, 0.75, 0.9),
        ATOM_SHININESS,
    );
    style_entity(&mut entity, layer);
    meshes.push(mesh);
    entities.push(entity);
}

fn draw_layer(
    state: &State,
    layer: &Representation,
    mesh_start: usize,
    meshes: &mut Vec<Mesh>,
    entities: &mut Vec<Entity>,
) -> Result<(), String> {
    for selected in expression::evaluate(state, &layer.expression)? {
        let Some(mol) = state.get_mol(selected.mol_type, selected.mol_i) else {
            continue;
        };
        let common = mol.common();
        if !common.visible() {
            continue;
        }
        let mode = state.volatile.mol_manip.mode;
        let tint_move = crate::mol_manip::atom_pull_mode(state, mode)
            && mode.mol() == Some((selected.mol_type, selected.mol_i));
        let pull_selection = state
            .ui
            .selection
            .selected_atoms(selected.mol_type, selected.mol_i);
        let tint = |color, index| {
            if tint_move {
                super::imd_atom_color(color, pull_selection, index)
            } else {
                color
            }
        };
        let scalar_colors = crate::inspection::color_for(state, &mol);
        let solid_colors = state.to_save.inspection.solid_colors.get(&object_key(&mol));
        let atom_color = |serial, fallback| {
            solid_colors
                .and_then(|c| c.get(&serial))
                .copied()
                .map(Into::into)
                .or_else(|| scalar_colors.map(|c| c.color(serial)))
                .unwrap_or(fallback)
        };
        let mut mask = vec![false; common.atoms.len()];
        for &a in &selected.atoms {
            mask[a] = true;
        }
        let position = |a: usize| -> Vec3 {
            common
                .atom_posits
                .get(a)
                .copied()
                .unwrap_or(common.atoms[a].posit)
                .into()
        };

        if layer.view == MoleculeView::Ribbon {
            let MolGenericRef::Peptide(pep) = mol else {
                return Err("Cartoon layers require a protein selection".into());
            };
            // Keep source indices intact. Clearing roles outside the selected residues makes
            // the ribbon builder omit their backbone frames and break at selection boundaries.
            let residues: std::collections::HashSet<_> = selected
                .atoms
                .iter()
                .filter_map(|&a| common.atoms[a].residue)
                .collect();
            let mut atoms = common.atoms.clone();
            for atom in &mut atoms {
                if !atom.residue.is_some_and(|r| residues.contains(&r)) {
                    atom.role = None;
                    atom.type_in_res = None;
                }
            }
            let mut chains = pep.chains.clone();
            for chain in &mut chains {
                chain.visible = true;
            }
            let mesh = build_ribbon_mesh(
                &pep.secondary_structure,
                &atoms,
                &common.bonds,
                &common.atom_posits,
                &pep.residues,
                &chains,
                // As with chain visibility, a layer draws what it selects.
                &std::collections::HashSet::new(),
                ResColoring::Chain,
                ViewSelLevel::Residue,
                &Selection::None,
                &crate::inspection::ribbon_colors(state, pep),
                pep.sifts_mapping.as_deref(),
            );
            mesh_entity(mesh, layer, meshes, entities, mesh_start);
            continue;
        }

        if matches!(layer.view, MoleculeView::Surface | MoleculeView::Dots) {
            let atoms: Vec<_> = selected
                .atoms
                .iter()
                .map(|&a| (position(a), common.atoms[a].element.vdw_radius()))
                .collect();
            let precision = state.to_save.sa_surface_precision.max(0.3);
            // Avoid allocating an enormous voxel grid for a distant, disconnected selection.
            let mut low = atoms[0].0;
            let mut high = low;
            for (p, _) in &atoms {
                low.x = low.x.min(p.x);
                low.y = low.y.min(p.y);
                low.z = low.z.min(p.z);
                high.x = high.x.max(p.x);
                high.y = high.y.max(p.y);
                high.z = high.z.max(p.z);
            }
            let extent = high - low + Vec3::splat(12.);
            if (extent.x / precision) as f64
                * (extent.y / precision) as f64
                * (extent.z / precision) as f64
                > 30_000_000.
            {
                return Err("Surface selection spans too much space; use a smaller selection or coarser surface precision".into());
            }
            let mut mesh = make_sas_mesh(&atoms, SOLVENT_RAD, precision);
            if layer.color.is_none()
                && (scalar_colors.is_some()
                    || state
                        .to_save
                        .inspection
                        .solid_colors
                        .contains_key(&object_key(&mol)))
            {
                let subset = common.subset(&selected.atoms).map_err(|e| e.to_string())?;
                let atom_colors: Vec<_> = subset
                    .atoms
                    .iter()
                    .map(|a| Some(atom_color(a.serial_number, a.element.color())))
                    .collect();
                let mapped = crate::sfc_mesh::get_mesh_colors_with_atoms(
                    &mesh,
                    &subset,
                    mol_defs::sfc_mesh::MeshColoring::Solid,
                    &[],
                    &atom_colors,
                    &mut EngineUpdates::default(),
                );
                crate::sfc_mesh::apply_mesh_colors(&mut mesh, &mapped);
            }
            if layer.view == MoleculeView::Dots {
                for vertex in mesh.vertices {
                    let mut entity = Entity::new(
                        MESH_BALL_STICK_SPHERE,
                        Vec3::new(vertex.position[0], vertex.position[1], vertex.position[2]),
                        Quaternion::new_identity(),
                        0.08 * layer.size,
                        (0.6, 0.75, 0.9),
                        ATOM_SHININESS,
                    );
                    style_entity(&mut entity, layer);
                    if layer.color.is_none()
                        && let Some((r, g, b, _)) = vertex.color
                    {
                        entity.color = (r as f32 / 255., g as f32 / 255., b as f32 / 255.);
                    }
                    entities.push(entity);
                }
            } else {
                mesh_entity(mesh, layer, meshes, entities, mesh_start);
            }
            continue;
        }

        if layer.view == MoleculeView::Backbone {
            for (a, atom) in common.atoms.iter().enumerate() {
                mask[a] &= atom.is_backbone();
            }
        }
        if matches!(
            layer.view,
            MoleculeView::BallAndStick | MoleculeView::SpaceFill
        ) {
            for &a in &selected.atoms {
                let atom = &common.atoms[a];
                let (mesh, radius) = if layer.view == MoleculeView::SpaceFill {
                    (MESH_SPACEFILL_SPHERE, atom.element.vdw_radius())
                } else {
                    (MESH_BALL_STICK_SPHERE, BALL_STICK_RADIUS)
                };
                let mut entity = Entity::new(
                    mesh,
                    position(a),
                    Quaternion::new_identity(),
                    radius * layer.size,
                    atom.element.color(),
                    ATOM_SHININESS,
                );
                style_entity(&mut entity, layer);
                if layer.color.is_none() {
                    entity.color = atom_color(atom.serial_number, atom.element.color());
                }
                entity.color = tint(entity.color, a);
                entities.push(entity);
            }
        }
        if layer.view == MoleculeView::SpaceFill {
            continue;
        }
        let mut neighbors = vec![Vec::new(); common.atoms.len()];
        for bond in &common.bonds {
            if bond.atom_0 < neighbors.len() && bond.atom_1 < neighbors.len() {
                neighbors[bond.atom_0].push(bond.atom_1);
                neighbors[bond.atom_1].push(bond.atom_0);
            }
        }
        for bond in &common.bonds {
            let (a, b) = (bond.atom_0, bond.atom_1);
            if !mask.get(a).copied().unwrap_or(false)
                || !mask.get(b).copied().unwrap_or(false)
                || (position(a) - position(b)).magnitude_squared() < 1e-10
            {
                continue;
            }
            let neighbor = neighbors[a]
                .iter()
                .copied()
                .find(|&i| i != b)
                .map(position)
                .unwrap_or(position(a));
            let color = |i: usize| {
                layer.color.map(|[r, g, b]| (r, g, b)).unwrap_or_else(|| {
                    atom_color(
                        common.atoms[i].serial_number,
                        common.atoms[i].element.color(),
                    )
                })
            };
            let mut bonds = bond_entities(
                position(a),
                position(b),
                tint(color(a), a),
                tint(color(b), b),
                bond,
                selected.mol_type,
                &common.ident,
                false,
                layer.view != MoleculeView::BallAndStick,
                (neighbor, false),
                false,
                common.atoms[a].element == Element::Hydrogen
                    || common.atoms[b].element == Element::Hydrogen,
                state
                    .ui
                    .visibility
                    .labels
                    .bond_order
                    .then_some(state.ui.label_max_dist),
            );
            for entity in &mut bonds {
                let color = entity.color;
                style_entity(entity, layer);
                if tint_move {
                    entity.color = color;
                }
                if entity.overlay_text.is_some() {
                    entity.opacity = 0.;
                    continue;
                }
                if let Some(scale) = &mut entity.scale_partial {
                    scale.x *= layer.size;
                    scale.z *= layer.size;
                } else {
                    entity.scale *= layer.size;
                }
            }
            entities.extend(bonds);
        }
    }
    Ok(())
}

/// Called after normal drawing, including input-driven molecule transformations. Geometry is
/// rebuilt only when definitions or molecule data change, not when the camera moves.
pub(crate) fn update(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    move_preview: Option<MovePreview>,
) {
    let enabled = state.volatile.operating_mode == OperatingMode::Primary
        && !state.volatile.md_local.draw_md_mols;
    let has_content = enabled
        && (!state.to_save.representations.is_empty()
            || matches!(state.ui.selection, Selection::Atoms(_)));
    let fingerprint = if has_content { fingerprint(state) } else { 0 };
    let pocket_end = state
        .pockets
        .iter()
        .map(|p| p.mesh_i_rel + 1)
        .chain(
            state
                .ligands
                .iter()
                .filter_map(|m| m.pharmacophore.pocket.as_ref().map(|p| p.mesh_i_rel + 1)),
        )
        .max()
        .unwrap_or(0)
        .max(state.pockets.len() + state.ligands.len());
    let mesh_start = MESH_POCKET_START + pocket_end;
    let cache = &mut state.volatile.representations;
    let preview_changed = cache.move_preview != move_preview;
    cache.move_preview = move_preview;

    let geometry_changed = cache.fingerprint != Some(fingerprint)
        || cache.mesh_slots.first().is_some_and(|&i| i != mesh_start);
    if !geometry_changed {
        if preview_changed
            || cache.selection != state.ui.selection
            || cache.measure_picks != state.ui.inspection.pending
            || cache.measure_bonds != state.ui.inspection.pending_bonds
        {
            update_highlight(state, scene, updates, enabled);
        }
        return;
    }

    let mut meshes = Vec::new();
    let mut entities = Vec::new();
    let mut errors = Vec::new();
    if has_content {
        for layer in &state.to_save.representations {
            if layer.visible && layer.opacity > 0. {
                let (mesh_count, entity_count) = (meshes.len(), entities.len());
                if let Err(error) = draw_layer(state, layer, mesh_start, &mut meshes, &mut entities)
                {
                    meshes.truncate(mesh_count);
                    entities.truncate(entity_count);
                    errors.push(format!("{}: {error}", layer.name));
                }
            }
        }
    }

    scene
        .entities
        .retain(|e| e.class != EntityClass::Representation as u32);
    scene.entities.extend(entities);
    let cache = &mut state.volatile.representations;
    let had_meshes = !cache.mesh_slots.is_empty();
    for &slot in &cache.mesh_slots {
        if slot >= mesh_start && slot < scene.meshes.len() {
            scene.meshes[slot] = Mesh::default();
        }
    }
    cache.mesh_slots.clear();
    if !meshes.is_empty() {
        scene.meshes.resize_with(
            scene.meshes.len().max(mesh_start + meshes.len()),
            Mesh::default,
        );
        for (i, mesh) in meshes.into_iter().enumerate() {
            scene.meshes[mesh_start + i] = mesh;
            cache.mesh_slots.push(mesh_start + i);
        }
    }
    updates.meshes |= had_meshes || !cache.mesh_slots.is_empty();
    cache.fingerprint = Some(fingerprint);
    cache.errors = errors;
    clear_mol_entity_indices(state, None);
    updates.entities = EntityUpdate::All;
    update_highlight(state, scene, updates, enabled);
}

fn highlight_atom(scene: &mut Scene, mesh: usize, position: Vec3, radius: f32, color: Color) {
    let mut entity = Entity::new(
        mesh,
        position,
        Quaternion::new_identity(),
        radius,
        color,
        ATOM_SHININESS,
    );
    entity.class = EntityClass::SelectionHighlight as u32;
    scene.entities.push(entity);
}

fn highlight_bond(scene: &mut Scene, [p0, p1]: [Vec3; 2], color: Color) {
    let diff = p1 - p0;
    let len = diff.magnitude();
    if len < 1e-6 {
        return;
    }

    let radius = HIGHLIGHT_BOND_RADIUS / BOND_RADIUS_BASE;
    let mut entity = Entity::new(
        MESH_BOND,
        (p0 + p1) / 2.,
        Quaternion::from_unit_vecs(UP_VEC, diff / len),
        1.,
        color,
        ATOM_SHININESS,
    );
    entity.scale_partial = Some(Vec3::new(radius, len, radius));
    entity.class = EntityClass::SelectionHighlight as u32;
    scene.entities.push(entity);
}

fn update_highlight(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    enabled: bool,
) {
    scene
        .entities
        .retain(|e| e.class != EntityClass::SelectionHighlight as u32);
    if enabled && let Selection::Atoms(selected) = &state.ui.selection {
        for selected in selected {
            let Some(mol) = state.get_mol(selected.mol_type, selected.mol_i) else {
                continue;
            };
            if !mol.common().visible() {
                continue;
            }

            for &i in &selected.atoms {
                let Some(point) = mol.common().atom_posits.get(i) else {
                    continue;
                };

                highlight_atom(
                    scene,
                    MESH_BALL_STICK_SPHERE,
                    (*point).into(),
                    0.35,
                    COLOR_SELECTED,
                );
            }
        }
    }

    if enabled {
        for pick in &state.ui.inspection.pending {
            let Some(point) = pick.position(state) else {
                continue;
            };

            highlight_atom(
                scene,
                MESH_BALL_STICK_SPHERE,
                point.into(),
                0.35,
                COLOR_MEASURE_PICK,
            );
        }

        for [a, b] in &state.ui.inspection.pending_bonds {
            let (Some(p0), Some(p1)) = (a.position(state), b.position(state)) else {
                continue;
            };

            highlight_bond(scene, [p0.into(), p1.into()], COLOR_MEASURE_PICK);
        }

        if let Some(preview) = &state.volatile.representations.move_preview {
            let start = scene.entities.len();
            for &(position, radius) in &preview.atoms {
                highlight_atom(scene, preview.mesh, position, radius, COLOR_MOVE_TARGET);
            }

            for &bond in &preview.bonds {
                highlight_bond(scene, bond, COLOR_MOVE_TARGET);
            }

            // Keep the silhouette visible through the surrounding protein.
            for entity in &mut scene.entities[start..] {
                entity.outline = Some(Outline {
                    color: COLOR_MOVE_TARGET,
                    thickness: 2.,
                });
            }

            const FIT: Color = (0.0, 0.95, 1.0);
            let start = scene.entities.len();
            for &p in &preview.fit_atoms {
                highlight_atom(scene, MESH_BALL_STICK_SPHERE, p, 0.41, FIT);
            }
            for &bond in &preview.fit_bonds {
                highlight_bond(scene, bond, FIT);
            }
            for entity in &mut scene.entities[start..] {
                entity.outline = Some(Outline {
                    color: FIT,
                    thickness: 2.,
                });
            }
        }
    }

    let cache = &mut state.volatile.representations;
    cache.selection = state.ui.selection.clone();
    cache.measure_picks = state.ui.inspection.pending.clone();
    cache.measure_bonds = state.ui.inspection.pending_bonds.clone();
    clear_mol_entity_indices(state, None);
    updates.entities = EntityUpdate::All;
}
