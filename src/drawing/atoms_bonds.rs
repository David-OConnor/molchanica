use bio_apis::pdbe::SiftsUniprotMapping;
use bio_files::BondType;
use graphics::{Entity, TextOverlay, UP_VEC};
use lin_alg::f32::{Quaternion, Vec3};
use mol_defs::{
    mol_components::MolComponents,
    molecules::{Atom, Bond, Chain, MolType, Residue},
};
use na_seq::Element;

use crate::{
    drawing,
    drawing::{
        CHARGE_MAP_MAX, CHARGE_MAP_MIN, COLOR_SELECTED, DIMMED_AMT, MESH_BOND_CAP, MolTypeExt,
    },
    inspection::Palette,
    render::{BACKGROUND_COLOR, Color, MESH_BOND, MESH_PARTIAL_BOND, MESH_PARTIAL_BOND_CAP},
    selection::{Selection, ViewSelLevel},
    state::ResColoring,
    util::res_color,
};

/// The first endpoint stays visible while the user selects the second ligand.
pub const COLOR_JOIN_ANCHOR: Color = (1.0, 0.5, 0.0);

pub(super) fn is_join_anchor(
    ui: &crate::state::StateUi,
    mol_type: MolType,
    mol_i: usize,
    atom_i: usize,
) -> bool {
    mol_type == MolType::Ligand
        && ui
            .join_ligand
            .as_ref()
            .is_some_and(|join| join.endpoint == (mol_i, atom_i))
}

pub const BOND_RADIUS_BASE: f32 = 0.08;
// These ratios scale the base bond radius above.
const BOND_RADIUS_LIG_RATIO: f32 = 1.3;
// Of bond radius.
// const BOND_RADIUS_LIG_RATIO_SEL: f32 = 1.6;
const BOND_RADIUS_LIG_RATIO_SEL: f32 = 1.3; // Currently the same as not-selected.
// Of bond radius.
const BOND_RADIUS_RATIO_H: f32 = 0.5;
// Of bond radius. Covalent to H.
const BOND_RADIUS_LIPID_RATIO: f32 = 0.6;
// Aromatic inner radius, relative to bond radius.
const BOND_RADIUS_AR_INNER_RATIO: f32 = 0.4;
// Of bond radius.
const AR_INNER_OFFSET: f32 = 0.3;
// Å
// const AR_INNER_SHORTEN_FACTOR: f32 = 0.7;
const AR_SHORTEN_AMT: f32 = 0.4;
// Å. Applied to each half.
const DBL_BOND_OFFSET: f32 = 0.1;
// Two of these is the separation.
const TRIPLE_BOND_OFFSET: f32 = 0.1;
// Of bond radius; each cylinder of a double or triple bond.
const DBL_BOND_RADIUS_RATIO: f32 = 0.7;
const TRIPLE_BOND_RADIUS_RATIO: f32 = 0.6;
// Bound the geometry generated from imported bond orders.
const MAX_RENDERED_BOND_ORDER: f32 = 64.;

// todo: Shinyness broken?
pub const ATOM_SHININESS: f32 = 0.9;
pub(in crate::drawing) const BODY_SHINYNESS: f32 = 0.9;

pub const BALL_STICK_RADIUS: f32 = 0.3;
pub const BALL_STICK_RADIUS_H: f32 = 0.1;

// These are generally for solvents other than rigid water.
pub const MD_WRAPPED_BOND_HIDE_THRESH: f32 = 3.0;
pub const MD_SOLVENT_ATOM_RADIUS_SCALE: f32 = 0.4; // e.g. for ball and stick.
pub const MD_SOLVENT_BOND_RADIUS_SCALE: f32 = 0.2;

pub(crate) const BALL_RADIUS_WATER_O: f32 = 0.09;
pub(in crate::drawing) const BALL_RADIUS_WATER_H: f32 = 0.06;
pub(in crate::drawing) const WATER_BOND_THICKNESS: f32 = 0.1;

const COLOR_H_BOND: Color = (1., 0.5, 0.1);

const RADIUS_H_BOND: f32 = 0.2; // A scaler relative to covalent sticks.

// For the central cylinder which indicates strength
const RADIUS_H_BOND_CENTER: f32 = 0.8; // A scaler relative to covalent sticks.

// These low-profile radii make drawing H bonds less obstructive to the view in MD mode, where
// there are likely to be many due to water.
const RADIUS_H_BOND_LOW_PROFILE: f32 = 0.07; // A scaler relative to covalent sticks.

// For the central cylinder which indicates strength
const RADIUS_H_BOND_CENTER_LOW_PROFILE: f32 = 0.3; // A scaler relative to covalent sticks.

const H_BOND_DASH_LEN: f32 = 0.15; // Å
const H_BOND_GAP_LEN: f32 = 0.15; // Å
// Maximum length of the central strength-indicating cylinder, at strength = 1.
const H_BOND_CENTER_LEN_MAX: f32 = 1.5; // Å

pub fn use_md_compact_solvent_style(draw_md_mols: bool, mol_ident: &str) -> bool {
    if !draw_md_mols {
        return false;
    }

    let ident = mol_ident.to_ascii_lowercase();
    ident.contains("solv") || ident.contains("octan")
}

pub fn hide_md_wrapped_covalent_bond(draw_md_mols: bool, posit_0: Vec3, posit_1: Vec3) -> bool {
    draw_md_mols && (posit_0 - posit_1).magnitude() > MD_WRAPPED_BOND_HIDE_THRESH
}

/// A general function that sets color based criteria like element, partial charge,
/// if selected or not etc.
pub fn atom_color(
    atom: &Atom,
    mol_i: usize,
    item_i: usize,
    residues: &[Residue],
    sifts: Option<&[SiftsUniprotMapping]>,
    aa_count: usize, // # AA residues; used for color-mapping.
    chain_count: usize,
    atoms: &[Atom],
    chains: &[Chain],
    selection: &Selection,
    view_sel_level: ViewSelLevel,
    res_coloring: ResColoring,
    charge_palette: Option<Palette>,
    mol_type: MolType,
    components: &Option<MolComponents>,
) -> Color {
    let mut result = match view_sel_level {
        ViewSelLevel::AtomBond => {
            if let Some(palette) = charge_palette {
                if let Some(q) = atom.partial_charge {
                    palette.color(q, CHARGE_MAP_MIN, CHARGE_MAP_MAX)
                } else {
                    // Don't revert to atom color, as that could be misinterpreted.
                    (0.5, 0.5, 0.5)
                }
            } else {
                atom.element.color()
            }
        }
        ViewSelLevel::Residue => {
            let mut color = Element::Hydrogen.color(); // todo temp workaround for a bug we haven't tracked down.

            if let Some(res_i) = &atom.residue {
                let res = &residues[*res_i];
                color = res_color(
                    res,
                    res_coloring,
                    atom.residue,
                    aa_count,
                    chain_count,
                    sifts,
                    atoms,
                    chains,
                );

                // Todo: WOrkaround for a problem we're having with Hydrogen's showing like hetero atoms
                // todo in residue mode. Likely due to them not having their AA set.
                // our workaround of setting to 1, 1, 1 is taking effect instead...
                // This sets white vice the residue color, but this may be OK.
                if atom.element == Element::Hydrogen {
                    color = atom.element.color();
                }
            }
            color
        }
    };

    // If selected, the selected color overrides the element or residue color.
    match selection {
        Selection::AtomPeptide(sel_i) => {
            if mol_type == MolType::Peptide && *sel_i == item_i {
                result = COLOR_SELECTED;
            }
        }
        Selection::Residue(sel_i) => {
            if let Some(res_i) = atom.residue
                && mol_type == MolType::Peptide
                && res_i == *sel_i
            {
                result = COLOR_SELECTED;
            }
        }
        Selection::Residues(sel_is) => {
            if let Some(res_i) = atom.residue
                && mol_type == MolType::Peptide
                && sel_is.contains(&res_i)
            {
                result = COLOR_SELECTED;
            }
        }
        Selection::AtomsPeptide(sel_is) => {
            if sel_is.contains(&item_i) {
                result = COLOR_SELECTED;
            }
        }
        Selection::AtomLig((i_mol_sel, i_atom)) => {
            if mol_type == MolType::Ligand && *i_atom == item_i && *i_mol_sel == mol_i {
                result = COLOR_SELECTED;
            }
        }
        Selection::AtomsLig((i_mol_sel, is_atom)) => {
            if mol_type == MolType::Ligand && is_atom.contains(&item_i) && *i_mol_sel == mol_i {
                result = COLOR_SELECTED;
            }
        }
        Selection::AtomNucleicAcid((i_mol_sel, sel_i)) => {
            if mol_type == MolType::NucleicAcid && *sel_i == item_i && *i_mol_sel == mol_i {
                result = COLOR_SELECTED;
            }
        }
        Selection::ResiduesNucleicAcid((i_mol_sel, residues)) => {
            if mol_type == MolType::NucleicAcid
                && *i_mol_sel == mol_i
                && atom.residue.is_some_and(|i| residues.contains(&i))
            {
                result = COLOR_SELECTED;
            }
        }
        Selection::AtomLipid((i_mol_sel, sel_i)) => {
            if mol_type == MolType::Lipid && *sel_i == item_i && *i_mol_sel == mol_i {
                result = COLOR_SELECTED;
            }
        }
        Selection::BondLig((i_mol_sel, sel_i)) => {
            if mol_type == MolType::Ligand && *sel_i == item_i && *i_mol_sel == mol_i {
                result = COLOR_SELECTED;
            }
        }
        Selection::ComponentEditor(comp_i) => {
            if let Some(c) = components {
                let atoms_this_comp = &c.components[*comp_i].atoms;

                if atoms_this_comp.contains(&item_i) {
                    result = COLOR_SELECTED;
                }
            }
        }
        _ => (),
    }

    result
}

/// For dimmed molecules: blends toward the background. Selected atoms stay highlighted.
/// Apply after other coloring, so it isn't overridden.
pub fn dim_color(color: Color) -> Color {
    if color == COLOR_SELECTED {
        return color;
    }

    // Desaturate first; otherwise the more saturated initial colors will be relatively visible, while unsaturated
    // ones will appear blackish.
    drawing::blend_color(color, BACKGROUND_COLOR, DIMMED_AMT)
}

/// Adds two colored cylinder halves with optional rounded caps.
fn add_bond(
    posits: (Vec3, Vec3),
    colors: (Color, Color),
    center: Vec3,
    orientation: Quaternion,
    dist_half: f32,
    caps: bool,
    radius_scaler: f32,
    mol_type: MolType,
    opacity: f32,
) -> Vec<Entity> {
    let mut result = Vec::new();

    // Split the bond into two entities, so you can color-code them separately based
    // on which atom the half is closer to.
    let center_0 = (posits.0 + center) / 2.;
    let center_1 = (posits.1 + center) / 2.;

    let entity_type = mol_type.entity_type() as u32;
    let (mesh, cap_mesh) = if opacity < 1. {
        (MESH_PARTIAL_BOND, MESH_PARTIAL_BOND_CAP)
    } else {
        (MESH_BOND, MESH_BOND_CAP)
    };

    let mut entity_0 = Entity::new(mesh, center_0, orientation, 1., colors.0, BODY_SHINYNESS);
    entity_0.class = entity_type;

    let mut entity_1 = Entity::new(mesh, center_1, orientation, 1., colors.1, BODY_SHINYNESS);
    entity_1.class = entity_type;

    if caps {
        // These spheres are to put a rounded cap on each bond.
        // todo: You only need a dome; performance implications.
        let mut cap_0 = Entity::new(
            cap_mesh,
            posits.0,
            Quaternion::new_identity(),
            BOND_RADIUS_BASE * radius_scaler,
            colors.0,
            BODY_SHINYNESS,
        );
        let mut cap_1 = Entity::new(
            cap_mesh,
            posits.1,
            Quaternion::new_identity(),
            BOND_RADIUS_BASE * radius_scaler,
            colors.1,
            BODY_SHINYNESS,
        );

        cap_0.class = entity_type;
        cap_1.class = entity_type;
        result.push(cap_0);
        result.push(cap_1);
    }

    let scale = Some(Vec3::new(radius_scaler, dist_half, radius_scaler));
    entity_0.scale_partial = scale;
    entity_1.scale_partial = scale;

    result.push(entity_0);
    result.push(entity_1);

    for entity in &mut result {
        entity.opacity = opacity;
    }

    result
}

/// Orient multiple-bond offsets toward the neighbor, or choose a perpendicular when the
/// neighbor lies on the bond axis (including the endpoint fallback for an isolated bond).
/// `axis` must be a unit vector.
fn bond_offset_direction(axis: Vec3, center: Vec3, neighbor: Vec3) -> Vec3 {
    let to_neighbor = neighbor - center;
    let projected = to_neighbor - axis * axis.dot(to_neighbor);

    if projected.magnitude_squared() > 1e-12 {
        return projected.to_normalized();
    }

    // Keep bonds in the XY plane when possible, matching the editor's initial camera view.
    // Choose a reference away from the bond axis so its projection cannot vanish.
    let reference = if axis.y.abs() < 0.9 {
        Vec3::new(0., 1., 0.)
    } else {
        Vec3::new(1., 0., 0.)
    };

    (reference - axis * axis.dot(reference)).to_normalized()
}

/// Scales `BOND_RADIUS_BASE` for single and aromatic bonds.
fn bond_radius_scaler(mol_type: MolType, mol_active: bool, to_hydrogen: bool) -> f32 {
    let mut result = match mol_type {
        MolType::Ligand | MolType::NucleicAcid if mol_active => BOND_RADIUS_LIG_RATIO_SEL,
        MolType::Ligand | MolType::NucleicAcid => BOND_RADIUS_LIG_RATIO,
        MolType::Lipid if mol_active => BOND_RADIUS_LIG_RATIO_SEL,
        MolType::Lipid => BOND_RADIUS_LIPID_RATIO,
        _ => 1.,
    };

    if to_hydrogen {
        result *= BOND_RADIUS_RATIO_H;
    }

    result
}

fn stick_dimensions(count: usize, single_radius_scaler: f32) -> (f32, f32) {
    match count {
        1 => (0., single_radius_scaler),
        2 => (2. * DBL_BOND_OFFSET, DBL_BOND_RADIUS_RATIO),
        _ => (TRIPLE_BOND_OFFSET, TRIPLE_BOND_RADIUS_RATIO),
    }
}

fn stick_layouts(count: usize, upper_opacity: f32) -> impl Iterator<Item = (usize, f32)> {
    [
        (count.saturating_sub(1), 1. - upper_opacity),
        (count, upper_opacity),
    ]
    .into_iter()
    .filter(|&(count, opacity)| count > 0 && opacity > 0.)
}

/// Radius enclosing the drawn sticks, excluding the aromatic inner stick.
pub(crate) fn bond_extent_radius(bond: &Bond, mol_type: MolType, to_hydrogen: bool) -> Option<f32> {
    let single_radius_scaler = bond_radius_scaler(mol_type, false, to_hydrogen);

    match bond_mesh(bond) {
        BondMesh::Aromatic => Some(BOND_RADIUS_BASE * single_radius_scaler),
        BondMesh::Sticks {
            count,
            upper_opacity,
        } => stick_layouts(count, upper_opacity)
            .map(|(count, _)| {
                let (spacing, radius_scaler) = stick_dimensions(count, single_radius_scaler);

                BOND_RADIUS_BASE * radius_scaler + spacing * (count - 1) as f32 / 2.
            })
            .reduce(f32::max),
    }
}

pub(crate) enum BondMesh {
    Aromatic,
    /// The largest layout's stick count and opacity.
    Sticks {
        count: usize,
        upper_opacity: f32,
    },
}

pub(crate) fn is_aromatic_ring_edge(bond: &Bond) -> bool {
    // Preserve the placement of aromatic inner sticks in rings with mixed bond types.
    bond.bond_type == BondType::Aromatic
        || (bond.bond_type == BondType::NonInteger && (1.3..1.7).contains(&bond.order()))
}

pub(crate) fn bond_mesh(bond: &Bond) -> BondMesh {
    let count = match bond.bond_type {
        BondType::Aromatic => return BondMesh::Aromatic,
        BondType::Double => 2,
        BondType::Triple => 3,
        BondType::NonInteger => {
            let order = bond.order();
            let order = if order.is_finite() {
                order.clamp(0., MAX_RENDERED_BOND_ORDER)
            } else {
                1.
            };
            let count = order.ceil();

            return BondMesh::Sticks {
                count: count as usize,
                upper_opacity: order - (count - 1.).max(0.),
            };
        }
        _ => 1,
    };

    BondMesh::Sticks {
        count,
        upper_opacity: 1.,
    }
}

pub fn bond_entities(
    posit_0: Vec3,
    posit_1: Vec3,
    color_0: Color,
    color_1: Color,
    bond: &Bond,
    mol_type: MolType,
    mol_ident: &str,
    draw_md_mols: bool,
    // No caps for ball and stick
    caps: bool,
    // Neighbor position for orienting aromatic and multiple sticks.
    neighbor: (Vec3, bool),
    mol_active: bool,  // i.e. selected
    to_hydrogen: bool, // A covalent bond to H
    // Label non-integer bonds with their order, hidden beyond this camera distance, in Å.
    order_label: Option<f32>,
) -> Vec<Entity> {
    let mut result = Vec::new();

    if hide_md_wrapped_covalent_bond(draw_md_mols, posit_0, posit_1) {
        return result;
    }

    let center: Vec3 = (posit_0 + posit_1) / 2.;

    let diff = posit_0 - posit_1;
    let diff_unit = diff.to_normalized();
    let orientation = Quaternion::from_unit_vecs(UP_VEC, diff_unit);
    let dist_half = diff.magnitude() / 2.;

    let mut radius_scaler = bond_radius_scaler(mol_type, mol_active, to_hydrogen);

    if use_md_compact_solvent_style(draw_md_mols, mol_ident) {
        radius_scaler *= MD_SOLVENT_BOND_RADIUS_SCALE;
    }

    match bond_mesh(bond) {
        // Draw a normal mesh, the same as a single, and a second thinner and shorter inner one.
        BondMesh::Aromatic => {
            // Compute the dihedral angle so we always place the smaller, offset bond on the inside.

            let (posit_0_inner, posit_1_inner, center_inner, dist_half_inner) = {
                // Direction from the bond midpoint toward the neighbor atom, projected into the
                // plane perpendicular to the bond axis. A ring centroid points toward the ring
                // interior; bonds outside a ring may need the perpendicular fallback.
                let dir_in = bond_offset_direction(diff_unit, center, neighbor.0);
                let offset = dir_in * AR_INNER_OFFSET;

                let mut p0 = posit_0 + offset;
                let mut p1 = posit_1 + offset;

                // Make the length shorter.
                let diff = p1 - p0;
                let dist = diff.magnitude();
                let dir = diff / dist;

                let shorten_vec = dir * AR_SHORTEN_AMT;
                p0 += shorten_vec;
                p1 -= shorten_vec;

                (p0, p1, center + offset, (p1 - p0).magnitude() / 2.)
            };

            let thickness_outer = radius_scaler;
            let thickness_inner = radius_scaler * BOND_RADIUS_AR_INNER_RATIO;

            // Primary bond exactly like a normal single bond.
            result.extend(add_bond(
                (posit_0, posit_1),
                (color_0, color_1),
                center,
                orientation,
                dist_half,
                caps,
                thickness_outer,
                mol_type,
                1.,
            ));

            // Smaller bond on the inside.
            result.extend(add_bond(
                (posit_0_inner, posit_1_inner),
                (color_0, color_1),
                center_inner,
                orientation,
                dist_half_inner,
                caps,
                thickness_inner,
                mol_type,
                1.,
            ));
        }
        BondMesh::Sticks {
            count,
            upper_opacity,
        } => {
            let offset_dir = if count > 1 {
                bond_offset_direction(diff_unit, center, neighbor.0)
            } else {
                Vec3::new_zero()
            };

            for (count, opacity) in stick_layouts(count, upper_opacity) {
                let (spacing, radius_scaler) = stick_dimensions(count, radius_scaler);
                let step = offset_dir * spacing;
                let has_center = count % 2 == 1;
                let first_pair = if has_center { 1. } else { 0.5 };
                let offsets = has_center
                    .then_some(0.)
                    .into_iter()
                    .chain((0..count / 2).flat_map(|i| {
                        let offset = first_pair + i as f32;

                        [offset, -offset]
                    }));

                for offset in offsets {
                    let offset = step * offset;

                    result.extend(add_bond(
                        (posit_0 + offset, posit_1 + offset),
                        (color_0, color_1),
                        center + offset,
                        orientation,
                        dist_half,
                        caps,
                        radius_scaler,
                        mol_type,
                        opacity,
                    ));
                }
            }
        }
    }

    if let Some(max_dist) = order_label
        && bond.bond_type == BondType::NonInteger
        && let Some(order) = bond
            .non_integer_bond_order
            .filter(|order| order.is_finite())
    {
        let mut label = Entity::new(
            MESH_BOND_CAP,
            center,
            Quaternion::new_identity(),
            0.001,
            (0., 0., 0.),
            BODY_SHINYNESS,
        );
        label.opacity = 0.;
        label.class = mol_type.entity_type() as u32;
        label.overlay_text = Some(TextOverlay {
            text: format!("{order:.2}"),
            size: 20.,
            color: (255, 221, 143, 255),
            max_dist: Some(max_dist),
            bold: true,
            ..Default::default()
        });
        result.push(label);
    }

    result
}

// todo: You may need to make this not dependent on the h bond struct so you can handle
// todo also teh h boudn two mols variant
/// Draws a hydrogen bond as a dashed cylinder with a thicker central segment whose length
/// indicates bond strength, similar to MOE's visualization.
pub(in crate::drawing) fn draw_hydrogen_bond(
    posit_donor: Vec3,
    posit_acc: Vec3,
    mol_type: MolType,
    strength: f32,
    low_profile: bool,
) -> Vec<Entity> {
    let mut result = Vec::new();

    let diff = posit_donor - posit_acc;
    let total_len = diff.magnitude();
    if total_len < 0.001 {
        return result;
    }
    let dir = diff / total_len; // Unit vector from acceptor towards donor.
    let orientation = Quaternion::from_unit_vecs(UP_VEC, dir);
    let entity_type = mol_type.entity_type() as u32;
    let center = (posit_donor + posit_acc) / 2.;

    // Central thicker cylinder indicating strength. Its length scales with `strength` (0..1).
    let center_len = (strength.clamp(0., 1.) * H_BOND_CENTER_LEN_MAX).min(total_len * 0.4);

    let mut center_entity = Entity::new(
        MESH_BOND,
        center,
        orientation,
        1.,
        COLOR_H_BOND,
        BODY_SHINYNESS,
    );
    center_entity.class = entity_type;

    let (radius, radius_center) = if low_profile {
        (RADIUS_H_BOND_LOW_PROFILE, RADIUS_H_BOND_CENTER_LOW_PROFILE)
    } else {
        (RADIUS_H_BOND, RADIUS_H_BOND_CENTER)
    };

    center_entity.scale_partial = Some(Vec3::new(radius_center, center_len, radius_center));
    result.push(center_entity);

    // Dashes on each side, from the outer atom towards the central cylinder.
    let center_half = center_len / 2.;
    let side_len = total_len / 2. - center_half;

    for side in 0..2 {
        let start = if side == 0 { posit_donor } else { posit_acc };
        // Direction from this atom towards the bond center.
        let inward = if side == 0 { -dir } else { dir };

        let mut offset = 0.0_f32;
        while offset < side_len {
            let remaining = side_len - offset;
            if remaining < 0.01 {
                break;
            }
            let dash_len = H_BOND_DASH_LEN.min(remaining);
            let dash_center = start + inward * (offset + dash_len / 2.);

            let mut dash = Entity::new(
                MESH_BOND,
                dash_center,
                orientation,
                1.,
                COLOR_H_BOND,
                BODY_SHINYNESS,
            );
            dash.class = entity_type;
            dash.scale_partial = Some(Vec3::new(radius, dash_len, radius));
            result.push(dash);

            offset += dash_len + H_BOND_GAP_LEN;
        }
    }

    result
}
