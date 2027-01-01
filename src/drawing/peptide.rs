//! For drawing peptides/proteins. This is a separate module from that used for
//! other molecule types due to differences in how we render it. It also includes code for
//! drawing modes which only apply to peptides, e.g. ribbon and solvent-accessible-surface.
//!
//! Note: It may be possible/desirable to consolidate the draw function with the other types, e.g. in the
//! `atoms_bonds` module.

use std::collections::HashMap;

use bio_files::{BondType, ResidueType};
use egui::FontFamily;
use graphics::{EngineUpdates, Entity, EntityUpdate, Scene, TextOverlay};
use lin_alg::f32::{Quaternion, Vec3};
use mol_defs::{
    molecules::{Atom, AtomRole, Chain, MolType, peptide::MoleculePeptide},
    sfc_mesh::{SOLVENT_RAD, make_sas_mesh},
};
use na_seq::{AaIdent, Element};

use crate::{
    drawing,
    drawing::{
        BLEND_AMT_HETERO_RES, COLOR_HETERO_RES, COLOR_MOL_MOVING, COLOR_MOL_ROTATE,
        COLOR_SA_SURFACE, COLOR_SECONDARY_STRUCTURE, COLOR_SELECTED, COLOR_SFC_DOT, EntityClass,
        LABEL_COLOR_ATOM, LABEL_COLOR_MOL, LABEL_COLOR_MOL_SEL, MESH_BALL_STICK_SPHERE,
        MESH_SPACEFILL_SPHERE, MESH_SURFACE_DOT, MESH_WATER_SPHERE, MoleculeView, SAS_ISO_OPACITY,
        SIZE_SFC_DOT, active_site_view, active_site_view_bond, atoms_bonds,
        atoms_bonds::{
            ATOM_SHININESS, BALL_RADIUS_WATER_O, BALL_STICK_RADIUS, BALL_STICK_RADIUS_H,
            draw_hydrogen_bond, is_aromatic_ring_edge,
        },
        effective_mol_view_peptide,
    },
    mol_manip::{ManipMode, ManipTarget, RigidTransform},
    render::{MESH_CUBE, MESH_OTHER_RIBBONS, MESH_PEP_SOLVENT_SURFACE, MESH_SECONDARY_STRUCTURE},
    selection::Selection,
    state::{DistFilter, OperatingMode, ResColoring, ResidueLabel, State, StateUi, Visibility},
    util::{aromatic_ring_centroid, clear_mol_entity_indices, find_neighbor_posit, orbit_center},
};

/// Whether a protein's water is drawn, in this view. Independent of the hetero toggle.
pub fn water_shown(view: MoleculeView, vis: &Visibility) -> bool {
    !vis.hide_water && matches!(view, MoleculeView::Sticks | MoleculeView::BallAndStick)
}

/// The dots view of solvent-accessible-surface
fn draw_dots(
    update_mesh: &mut bool,
    mesh_created: bool,
    transform: RigidTransform,
    scene: &mut Scene,
) {
    // If the mesh is the default cube, build it. (On demand.)
    if !mesh_created {
        *update_mesh = true;
        return;
    }

    if scene.meshes[MESH_PEP_SOLVENT_SURFACE].vertices.len() > 1_000_000 {
        eprintln!("Not drawing dots due to a large-mol rendering problem.");
        return;
    }

    for vertex in &scene.meshes[MESH_PEP_SOLVENT_SURFACE].vertices {
        let position = Vec3::from_slice(&vertex.position).unwrap();
        let mut entity = Entity::new(
            MESH_SURFACE_DOT,
            transform.transform_point(position),
            Quaternion::new_identity(),
            SIZE_SFC_DOT,
            vertex
                .color
                .map(|(r, g, b, _)| (r as f32 / 255., g as f32 / 255., b as f32 / 255.))
                .unwrap_or(COLOR_SFC_DOT),
            ATOM_SHININESS,
        );
        entity.class = EntityClass::SaSurfaceDots as u32;
        scene.entities.push(entity);
    }
}

/// The mesh view of solvent-accessible-surface
// fn draw_sa_surface(update_mesh: &mut bool, mesh_created: bool, scene: &mut Scene, color_by_vertex: Option<Vec<(u8, u8, u8)>>) {
fn draw_sa_surface(
    update_mesh: &mut bool,
    mesh_created: bool,
    transform: RigidTransform,
    scene: &mut Scene,
) {
    // If the mesh is the default cube, build it. (On demand.)
    if !mesh_created {
        *update_mesh = true;
        return;
    }

    let mut ent = Entity::new(
        MESH_PEP_SOLVENT_SURFACE,
        transform.translation,
        transform.rotation,
        1.,
        COLOR_SA_SURFACE,
        ATOM_SHININESS,
    );

    ent.class = EntityClass::SaSurface as u32;
    ent.opacity = SAS_ISO_OPACITY;
    // if let Some(color) = color_by_vertex {
    //     ent.color_by_vertex = Some(color)
    // }

    scene.entities.push(ent);
}

/// In ribbon/cartoon view, atoms and bonds are not drawn, so `text_overlay` never fires.
/// This function creates tiny invisible entities at the first atom of each chain (for chain
/// labels) and at atom 0 (for the molecule label), mirroring the logic in `text_overlay` but
/// without the atom-SN label that makes no sense for a ribbon.
fn ribbon_text_overlay_entities(
    mol: &MoleculePeptide,
    mol_active: bool,
    ui: &StateUi,
) -> Vec<Entity> {
    let mut result = Vec::new();

    if ui.visibility.labels.mol {
        if let Some(&posit) = mol.common.atom_posits.first() {
            let color = if mol_active {
                LABEL_COLOR_MOL_SEL
            } else {
                LABEL_COLOR_MOL
            };

            let mut ent = Entity::new(
                MESH_CUBE,
                posit.into(),
                Quaternion::new_identity(),
                0.01,
                (0., 0., 0.),
                ATOM_SHININESS,
            );

            ent.overlay_text = Some(TextOverlay {
                text: mol
                    .common
                    .name
                    .as_deref()
                    .unwrap_or(&mol.common.ident)
                    .to_owned(),
                size: ui.label_sizes.protein,
                color,
                font_family: FontFamily::Proportional,
                max_dist: None,
                bold: false,
            });

            ent.class = EntityClass::Protein as u32;
            result.push(ent);
        }
    }

    if ui.visibility.labels.chain {
        for chain in &mol.chains {
            if !chain.visible {
                continue;
            }
            let Some(&first_atom_i) = chain.atoms.first() else {
                continue;
            };
            let Some(&posit) = mol.common.atom_posits.get(first_atom_i) else {
                continue;
            };
            let mut ent = Entity::new(
                MESH_CUBE,
                posit.into(),
                Quaternion::new_identity(),
                0.01,
                (0., 0., 0.),
                ATOM_SHININESS,
            );
            ent.overlay_text = Some(TextOverlay {
                text: chain.id.clone(),
                size: ui.label_sizes.chain,
                color: LABEL_COLOR_ATOM,
                font_family: FontFamily::Proportional,
                max_dist: None,
                bold: false,
            });
            ent.class = EntityClass::Protein as u32;
            result.push(ent);
        }
    }

    result
}

/// Independent label anchors avoid overwriting atom, chain, or molecule labels and work
/// even when no atom spheres are drawn. N, CA, C, and O define the backbone centroid.
fn residue_text_overlay_entities(
    mol: &MoleculePeptide,
    ui: &StateUi,
    label: ResidueLabel,
    filtered_out: &[bool],
) -> Vec<Entity> {
    let mut result = Vec::new();

    for residue in &mol.residues {
        let ResidueType::AminoAcid(aa) = residue.res_type else {
            continue;
        };

        if label == ResidueLabel::ActiveSite && !residue.active_site {
            continue;
        }

        let separate_view = residue.active_site && ui.mol_view_active_site.view().is_some();
        if ui.visibility.hide_protein && !separate_view {
            continue;
        }

        let mut chain_id = "";
        let mut center = Vec3::new_zero();
        let mut count = 0;
        let mut visible = false;

        for &i in &residue.atoms {
            let Some(atom) = mol.common.atoms.get(i) else {
                continue;
            };

            if !atom.is_backbone()
                || (atom.hetero && ui.visibility.hide_hetero && !separate_view)
                || mol.atom_hidden(i)
            {
                continue;
            }

            if let Some(chain) = atom.chain.and_then(|c| mol.chains.get(c)) {
                if !chain.visible {
                    continue;
                }

                chain_id = chain.id.trim();
            }

            if let Some(&position) = mol.common.atom_posits.get(i) {
                center += Vec3::from(position);
                count += 1;
                visible |= filtered_out.get(i) != Some(&true);
            }
        }

        if count == 0 || !visible {
            continue;
        }

        let (text, size, color, font_family) = match label {
            ResidueLabel::OneLetter => (
                aa.to_str(AaIdent::OneLetter),
                ui.label_sizes.residue,
                LABEL_COLOR_ATOM,
                FontFamily::Monospace,
            ),
            ResidueLabel::PeptideResidues | ResidueLabel::ActiveSite => {
                let name = aa.to_str(AaIdent::ThreeLetters);
                let number = residue.serial_number;
                let text = if chain_id.is_empty() {
                    format!("{name}{number}")
                } else {
                    format!("{chain_id}:{name}{number}")
                };

                (
                    text,
                    ui.label_sizes.atom_sn,
                    drawing::LABEL_COLOR_RESIDUE,
                    FontFamily::Proportional,
                )
            }
        };

        let mut entity = Entity::new(
            MESH_CUBE,
            center / count as f32,
            Quaternion::new_identity(),
            0.001,
            (0., 0., 0.),
            ATOM_SHININESS,
        );
        entity.overlay_text = Some(TextOverlay {
            text,
            size,
            color,
            font_family,
            max_dist: None,
            bold: false,
        });
        entity.opacity = 0.;
        entity.class = EntityClass::Protein as u32;
        result.push(entity);
    }

    result
}

/// Secondary structure, e.g. cartoon view for proteins.
pub fn draw_secondary_structure(
    update_mesh: &mut bool,
    mesh_created: bool,
    transform: RigidTransform,
    mesh_i: usize,
    scene: &mut Scene,
) {
    // If the mesh is the default cube, build it. (On demand.)
    if !mesh_created {
        *update_mesh = true;
    }

    let mut ent = Entity::new(
        mesh_i,
        transform.translation,
        transform.rotation,
        1.,
        COLOR_SECONDARY_STRUCTURE,
        ATOM_SHININESS,
    );
    ent.class = EntityClass::SecondaryStructure as u32;
    scene.entities.push(ent);
}

/// For the surface filter, the distance threshold is scaled by this to get a depth below the surface,
/// in Å. Depths of interest are much shallower than distances for the selection and ligand filters:
/// For typical proteins, ~half of atoms are exposed, and nearly all are within 6Å of the surface.
pub const SFC_DIST_SCALE: f32 = 0.1;
/// Grid spacing of the surface filter's SAS mesh, in Å. Higher is faster, but cruder.
const SFC_MESH_PRECISION: f32 = 2.;

/// Buckets points into cubic cells, for quickly checking if a point is near any of them.
pub(crate) struct PointGrid {
    cell_size: f32,
    cells: HashMap<(i32, i32, i32), Vec<Vec3>>,
}

impl PointGrid {
    /// `cell_size` must be at least the largest distance passed to `any_within`.
    pub(crate) fn new(pts: &[Vec3], cell_size: f32) -> Self {
        let mut result = Self {
            cell_size: cell_size.max(1.),
            cells: HashMap::new(),
        };

        for pt in pts {
            let key = result.key(*pt);
            result.cells.entry(key).or_default().push(*pt);
        }

        result
    }

    fn key(&self, pt: Vec3) -> (i32, i32, i32) {
        (
            (pt.x / self.cell_size).floor() as i32,
            (pt.y / self.cell_size).floor() as i32,
            (pt.z / self.cell_size).floor() as i32,
        )
    }

    /// If any point is within `dist` of `pt`.
    pub(crate) fn any_within(&self, pt: Vec3, dist: f32) -> bool {
        let dist_sq = dist.powi(2);
        let (x, y, z) = self.key(pt);

        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(cell) = self.cells.get(&(x + dx, y + dy, z + dz)) else {
                        continue;
                    };

                    if cell.iter().any(|p| (*p - pt).magnitude_squared() < dist_sq) {
                        return true;
                    }
                }
            }
        }

        false
    }
}

/// Positions of the selected atoms, of any molecule type. For bonds, this is both of their atoms;
/// for residues, all of their atoms.
fn sel_posits(state: &State) -> Vec<Vec3> {
    crate::selection::expression::positions(state)
        .into_iter()
        .map(Into::into)
        .collect()
}

/// Hides each atom not within `thresh` of any of `targets`. If there are no targets, hides nothing.
fn hide_far_from(posits: &[Vec3], targets: &[Vec3], thresh: f32) -> Vec<bool> {
    if targets.is_empty() {
        return vec![false; posits.len()];
    }

    let grid = PointGrid::new(targets, thresh);

    posits
        .iter()
        .map(|p| !grid.any_within(*p, thresh))
        .collect()
}

/// Hides protein atoms deeper than `thresh` below the protein's surface. We measure depth as an atom's
/// distance to the solvent-accessible surface mesh, less its VdW radius and the probe radius;
/// exposed atoms have a depth near 0. Hetero atoms, e.g. ligands and water, aren't hidden.
fn hide_far_from_sfc(pep: &MoleculePeptide, posits: &[Vec3], thresh: f32) -> Vec<bool> {
    let mol = &pep.common;

    let atoms: Vec<(Vec3, f32)> = mol
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| !a.hetero)
        .map(|(i, a)| (posits[i], a.element.vdw_radius()))
        .collect();

    // todo: Don't create this each drawing! Cache the atoms near the sfc pre-computed.
    let mesh = make_sas_mesh(&atoms, SOLVENT_RAD, SFC_MESH_PRECISION);

    let sfc_pts: Vec<Vec3> = mesh
        .vertices
        .iter()
        .map(|v| Vec3::from_slice(&v.position).unwrap())
        .collect();

    let vdw_max = mol
        .atoms
        .iter()
        .map(|a| a.element.vdw_radius())
        .fold(0., f32::max);

    let grid = PointGrid::new(&sfc_pts, thresh + SOLVENT_RAD + vdw_max);

    mol.atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            let dist = thresh + SOLVENT_RAD + atom.element.vdw_radius();
            !atom.hetero && !grid.any_within(posits[i], dist)
        })
        .collect()
}

// todo: Move this A/R. Util? Molecule? Method on peptide?
/// Filter by distance to the selection, active ligand, or protein surface; see `StateUi::dist_filter`.
/// Returns a flag for each of the peptide's atoms; `true` means it's filtered out.
pub fn filter_pep_atoms_by_dist(state: &State, pep: &MoleculePeptide) -> Vec<bool> {
    let posits: Vec<Vec3> = pep.common.atom_posits.iter().map(|p| (*p).into()).collect();
    let thresh = state.ui.nearby_dist_thresh as f32;

    match state.ui.dist_filter {
        DistFilter::None => vec![false; posits.len()],
        DistFilter::NearSel => hide_far_from(&posits, &sel_posits(state), thresh),
        DistFilter::NearLig => {
            // Don't treat the protein itself as the ligand; e.g. after clicking one of its atoms.
            let lig_posits: Vec<Vec3> = match state.volatile.active_mol {
                Some((mol_type, i)) if mol_type != MolType::Peptide => state
                    .get_mol(mol_type, i)
                    .map(|m| m.common().atom_posits.iter().map(|p| (*p).into()).collect())
                    .unwrap_or_default(),
                _ => Vec::new(),
            };

            hide_far_from(&posits, &lig_posits, thresh)
        }
        DistFilter::NearSfc => hide_far_from_sfc(pep, &posits, thresh * SFC_DIST_SCALE),
    }
}

/// Refreshes entities with the model passed.
/// Sensitive to various view configuration parameters.
pub fn draw_peptide(state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates) {
    if state.ui.mol_view_peptide == MoleculeView::Ribbon {
        if state.volatile.flags.ss_mesh_peptide != state.peptide_for_tools_i() {
            state.volatile.flags.ss_mesh_created = false;
            state.volatile.flags.update_ss_mesh = true;
        }
        if state.volatile.flags.ss_mesh_dirty {
            state.volatile.flags.update_ss_mesh = true;
            state.volatile.flags.ss_mesh_dirty = false;
        }
        let visible: Vec<bool> = state
            .peptides
            .iter()
            .map(|mol| mol.common.visible())
            .collect();
        if state.volatile.flags.ss_mesh_visible != visible {
            state.volatile.flags.update_ss_mesh = true;
        }
    }

    scene.entities.retain(|ent| {
        ent.class != EntityClass::Protein as u32
            && ent.class != EntityClass::SaSurface as u32
            && ent.class != EntityClass::SaSurfaceDots as u32
            && ent.class != EntityClass::SecondaryStructure as u32
    });
    for peptide in &mut state.peptides {
        peptide.common.entity_i_range = None;
    }

    // Edit small molecules only; not proteins.
    if state.volatile.operating_mode == OperatingMode::MolEditor {
        return;
    }

    for mol_i in 0..state.peptides.len() {
        draw_peptide_one(state, scene, mol_i);
    }

    let selected_peptide = state.peptide_for_tools_i();
    let has_other_ribbons = state.peptides.iter().enumerate().any(|(mol_i, mol)| {
        Some(mol_i) != selected_peptide
            && mol.common.visible()
            && crate::drawing::representations::default_visible(
                state,
                &mol_defs::molecules::MolGenericRef::Peptide(mol),
            )
            && effective_mol_view_peptide(state, mol_i) == MoleculeView::Ribbon
    });

    if has_other_ribbons && !state.ui.visibility.hide_protein {
        draw_secondary_structure(
            &mut state.volatile.flags.update_ss_mesh,
            state.volatile.flags.ss_mesh_created,
            RigidTransform::default(),
            MESH_OTHER_RIBBONS,
            scene,
        );
    }

    if let Some(center) = scene.input_settings.control_scheme.orbit_center_mut() {
        *center = orbit_center(state);
    }

    updates.entities = EntityUpdate::All;
    // Removing and re-appending protein entities can shift every later entity range even when the
    // total entity count stays unchanged.
    clear_mol_entity_indices(state, Some(MolType::Peptide));
}

fn draw_peptide_one(state: &mut State, scene: &mut Scene, mol_i: usize) {
    let mol_active = if let Some((active_mol_type, active_i)) = state.volatile.active_mol {
        MolType::Peptide == active_mol_type && mol_i == active_i
    } else {
        false
    };

    let Some(mol) = state.peptides.get(mol_i) else {
        return;
    };
    if !mol.common.visible()
        || !crate::drawing::representations::default_visible(
            state,
            &mol_defs::molecules::MolGenericRef::Peptide(mol),
        )
    {
        return;
    }

    let filtered_out_by_dist = filter_pep_atoms_by_dist(state, mol);

    let start_i = scene.entities.len();
    let mut entities = Vec::new();

    // todo:  Unless colored by res #, set to 0 to save teh computation.
    let aa_count = mol
        .residues
        .iter()
        .filter(|r| matches!(r.res_type, ResidueType::AminoAcid(_)))
        .count();

    let ui = &state.ui;
    let residue_colors = crate::inspection::residue_colors(state, mol);
    let object_key =
        crate::selection::expression::object_key(&mol_defs::molecules::MolGenericRef::Peptide(mol));
    let scalar_colors = state
        .to_save
        .inspection
        .colors
        .iter()
        .rev()
        .find(|c| c.enabled && c.object == object_key);
    let selected_peptide = state.peptide_for_tools_i() == Some(mol_i);
    // Dots and solvent-surface views still use shared mesh slots. Ribbons for other peptides
    // are collected into a second mesh by the scene flag handler.
    let mol_view = effective_mol_view_peptide(state, mol_i);
    let show_ribbon = mol_view == MoleculeView::Ribbon && !ui.visibility.hide_protein;

    if selected_peptide && show_ribbon {
        let transform =
            if state.volatile.flags.ss_mesh_created && !state.volatile.flags.update_ss_mesh {
                state.volatile.mol_manip.ribbon_mesh_transform
            } else {
                RigidTransform::default()
            };

        draw_secondary_structure(
            &mut state.volatile.flags.update_ss_mesh,
            state.volatile.flags.ss_mesh_created,
            transform,
            MESH_SECONDARY_STRUCTURE,
            scene,
        );
    }

    if show_ribbon {
        entities.extend(ribbon_text_overlay_entities(mol, mol_active, ui));
    }

    // Note that this renders over a sticks model.
    if selected_peptide
        && !state.ui.visibility.hide_protein
        && mol_view == MoleculeView::Dots
        && !state.volatile.mol_manip.peptide_mesh_manip_pending
    {
        let transform = state.volatile.mol_manip.surface_mesh_transform;
        draw_dots(
            &mut state.volatile.flags.update_sas_mesh,
            state.volatile.flags.sas_mesh_created,
            transform,
            scene,
        );
    }

    // todo: Consider if you handle this here, or in a sep fn.
    if selected_peptide && !state.ui.visibility.hide_protein && mol_view == MoleculeView::Surface {
        let transform = if state.volatile.flags.sas_mesh_created {
            state.volatile.mol_manip.surface_mesh_transform
        } else {
            RigidTransform::default()
        };
        draw_sa_surface(
            &mut state.volatile.flags.update_sas_mesh,
            state.volatile.flags.sas_mesh_created,
            transform,
            scene,
        );
    }

    let chains_invis: Vec<&Chain> = mol.chains.iter().filter(|c| !c.visible).collect();

    // Move to keeps the mobile molecule active while selecting a protein residue.
    let sel = match &ui.selection {
        Selection::Residue(_) if selected_peptide => &ui.selection,
        sel if mol_active && !sel.is_bond() => sel,
        _ => &Selection::None,
    };

    // Draw water oxygens as balls. Hydrogens, if present, are drawn as other atoms are.
    if water_shown(mol_view, &state.ui.visibility) {
        for (i_atom, atom) in mol.common.atoms.iter().enumerate() {
            if atom.role != Some(AtomRole::Water)
                || atom.element == Element::Hydrogen
                || filtered_out_by_dist[i_atom]
                || mol.atom_hidden(i_atom)
                || chains_invis.iter().any(|c| c.atoms.contains(&i_atom))
            {
                continue;
            }

            let color_atom = atoms_bonds::atom_color(
                atom,
                0,
                i_atom,
                &mol.residues,
                mol.sifts_mapping.as_deref(),
                aa_count,
                mol.chains.len(),
                &mol.common.atoms,
                &mol.chains,
                sel,
                state.ui.view_sel_level,
                ResColoring::default(),
                None,
                MolType::Peptide,
                &None,
            );

            let mut entity = Entity::new(
                MESH_WATER_SPHERE,
                mol.common.atom_posits[i_atom].into(),
                Quaternion::new_identity(),
                BALL_RADIUS_WATER_O,
                color_atom,
                ATOM_SHININESS,
            );

            entity.class = EntityClass::Protein as u32;
            entities.push(entity);
        }
    }

    // Ligands, ions etc. that are part of the peptide are drawn using the small-molecule view,
    // rather than the peptide one. Water keeps the peptide view.
    let het_view = ui.mol_view.non_peptide_or_default();
    let is_lig_atom = |atom: &Atom| atom.hetero && atom.role != Some(AtomRole::Water);

    // Draw atoms.
    for (i_atom, atom) in mol.common.atoms.iter().enumerate() {
        let lig_atom = is_lig_atom(atom);
        let active_view = active_site_view(ui.mol_view_active_site, &mol.residues, atom);
        let view = match active_view {
            Some(v) => v,
            None if lig_atom => het_view,
            None => mol_view,
        };

        if !matches!(view, MoleculeView::BallAndStick | MoleculeView::SpaceFill) {
            continue;
        }

        let mut chain_not_sel = false;
        for chain in &chains_invis {
            if chain.atoms.contains(&i_atom) {
                chain_not_sel = true;
                break;
            }
        }
        if chain_not_sel {
            continue;
        }

        if state.ui.visibility.hide_hydrogen && atom.element == Element::Hydrogen {
            continue;
        }

        if filtered_out_by_dist[i_atom] || mol.atom_hidden(i_atom) {
            continue;
        }

        if let Some(role) = atom.role {
            // Note: Ligand atoms have the sidechain role, from their atom names.
            if !lig_atom
                && active_view.is_none()
                && (state.ui.visibility.hide_sidechains || mol_view == MoleculeView::Backbone)
                && matches!(role, AtomRole::Sidechain | AtomRole::H_Sidechain)
            {
                continue;
            }
            if role == AtomRole::Water && !water_shown(mol_view, &state.ui.visibility) {
                continue;
            }
        }

        // Water toggles separately from hetero.
        let water = atom.role == Some(AtomRole::Water);
        if active_view.is_none()
            && ((state.ui.visibility.hide_hetero && atom.hetero && !water)
                || (state.ui.visibility.hide_protein && !atom.hetero))
        {
            continue;
        }

        let atom_posit = mol.common.atom_posits[i_atom];

        // todo: Use your new peptide field for filtered, instead of computing these each time.

        let (mut radius, mesh) = match view {
            MoleculeView::SpaceFill => (atom.element.vdw_radius(), MESH_SPACEFILL_SPHERE),
            _ => match atom.element {
                Element::Hydrogen => (BALL_STICK_RADIUS_H, MESH_BALL_STICK_SPHERE),
                _ => (BALL_STICK_RADIUS, MESH_BALL_STICK_SPHERE),
            },
        };

        if water && atom.element != Element::Hydrogen {
            radius = BALL_RADIUS_WATER_O
        }

        let mut color_atom = (0., 0., 0.);
        let mut manip_active = false;

        match state.volatile.mol_manip.mode {
            ManipMode::Move(ManipTarget::Mol(mol_type, i)) => {
                if mol_type == MolType::Peptide && i == mol_i {
                    color_atom = COLOR_MOL_MOVING;
                    manip_active = true;
                }
            }
            ManipMode::Rotate(ManipTarget::Mol(mol_type, i)) => {
                if mol_type == MolType::Peptide && i == mol_i {
                    color_atom = COLOR_MOL_ROTATE;
                    manip_active = true;
                }
            }
            _ => (),
        }

        if !manip_active {
            color_atom = atoms_bonds::atom_color(
                atom,
                0,
                i_atom,
                &mol.residues,
                mol.sifts_mapping.as_deref(),
                aa_count,
                mol.chains.len(),
                &mol.common.atoms,
                &mol.chains,
                sel,
                state.ui.view_sel_level,
                state.ui.res_coloring,
                state
                    .ui
                    .atom_color_by_charge
                    .then_some(state.ui.inspection.charge_palette),
                MolType::Peptide,
                &None,
            );
        }

        if atom.hetero && color_atom != COLOR_SELECTED {
            color_atom = drawing::blend_color(color_atom, COLOR_HETERO_RES, BLEND_AMT_HETERO_RES);
        }

        if !manip_active
            && color_atom != COLOR_SELECTED
            && let Some(colors) = scalar_colors
        {
            color_atom = colors.color(atom.serial_number);
        }

        if !manip_active
            && color_atom != COLOR_SELECTED
            && (scalar_colors.is_none() || ui.aa_selection.enabled)
            && let Some(color) = atom
                .residue
                .and_then(|r| residue_colors.get(r))
                .copied()
                .flatten()
        {
            color_atom = color;
        }

        if !manip_active
            && color_atom != COLOR_SELECTED
            && let Some(color) = crate::inspection::solid_color(
                state,
                &mol_defs::molecules::MolGenericRef::Peptide(mol),
                atom.serial_number,
            )
        {
            color_atom = color;
        }

        // Hetero atoms (e.g. ligands) stay bright, so they stand out.
        if !manip_active && mol.common.dimmed() && !atom.hetero {
            color_atom = atoms_bonds::dim_color(color_atom);
        }

        // todo: Come back to this.
        // if state.volatile.md_local.mol_dynamics.is_some()
        //     && state.ui.md.peptide_only_near_ligs
        //     && mol.common.selected_for_md
        //     && state
        //         .ligands
        //         .iter()
        //         .filter(|l| l.common.selected_for_md)
        //         .count()
        //         != 0
        //     && state
        //         .volatile
        //         .md_local
        //         .viewer
        //         .peptide_selected
        //         .contains(&(0, i_atom))
        // {
        //     color_atom = blend_color(color_atom, COLOR_MD_NEAR_MOL, BLEND_AMT_MD_NEAR_MOL);
        // }

        let mut entity = Entity::new(
            mesh,
            atom_posit.into(),
            Quaternion::new_identity(),
            radius,
            color_atom,
            ATOM_SHININESS,
        );

        // Note: We draw these on the bond entities if not in a view that shows atoms.
        drawing::text_overlay(
            &mut entity,
            mol.common.name.as_deref().unwrap_or(&mol.common.ident),
            i_atom,
            atom,
            mol_active,
            &mol.chains,
            mol.common.atoms.len(),
            ui.label_sizes.protein,
            ui,
        );

        entity.class = EntityClass::Protein as u32;
        entities.push(entity);
    }

    // For determining inside of rings.
    let mut hydrogen_is = Vec::with_capacity(mol.common.atoms.len());
    for atom in &mol.common.atoms {
        hydrogen_is.push(atom.element == Element::Hydrogen);
    }

    // Aromatic ring adjacency for the centroid search.
    let aromatic_adj = {
        let n = mol.common.atoms.len();
        let mut adj = vec![Vec::new(); n];
        for b in &mol.common.bonds {
            if is_aromatic_ring_edge(b) {
                adj[b.atom_0].push(b.atom_1);
                adj[b.atom_1].push(b.atom_0);
            }
        }
        adj
    };

    let mut atoms_labeled = vec![false; mol.common.atoms.len()];

    // Draw bonds.
    for (i_bond, bond) in mol.common.bonds.iter().enumerate() {
        let atom_0 = &mol.common.atoms[bond.atom_0];
        let atom_1 = &mol.common.atoms[bond.atom_1];

        // Bonds to ligand atoms follow the small-molecule view, as those atoms do. Bonds within
        // and between active-site residues follow theirs.
        let lig_bond = is_lig_atom(atom_0) || is_lig_atom(atom_1);
        let active_view =
            active_site_view_bond(ui.mol_view_active_site, &mol.residues, atom_0, atom_1);
        let view = match active_view {
            Some(v) => v,
            None if lig_bond => het_view,
            None => mol_view,
        };

        if lig_bond || active_view.is_some() {
            if view == MoleculeView::SpaceFill {
                continue;
            }
        } else {
            if mol_view == MoleculeView::Backbone && !bond.is_backbone {
                continue;
            }

            // Don't draw bonds if on the ribbon or spacefill views, and the atoms aren't hetero.
            if matches!(mol_view, MoleculeView::Ribbon | MoleculeView::SpaceFill)
                && !atom_0.hetero
                && !atom_1.hetero
            {
                continue;
            }
        }

        let atom_0_posit = mol.common.atom_posits[bond.atom_0];
        let atom_1_posit = mol.common.atom_posits[bond.atom_1];

        if filtered_out_by_dist[bond.atom_0]
            || mol.atom_hidden(bond.atom_0)
            || mol.atom_hidden(bond.atom_1)
        {
            continue;
        }

        let mut chain_not_sel = false;
        for chain in &chains_invis {
            if chain.atoms.contains(&bond.atom_0) {
                chain_not_sel = true;
                break;
            }
        }
        if chain_not_sel {
            continue;
        }

        if state.ui.visibility.hide_hydrogen
            && (atom_0.element == Element::Hydrogen || atom_1.element == Element::Hydrogen)
        {
            continue;
        }

        // O–H bonds, for waters with explicit hydrogens. Drawn only with the water.
        let water_bond =
            atom_0.role == Some(AtomRole::Water) || atom_1.role == Some(AtomRole::Water);
        if water_bond && !water_shown(mol_view, &state.ui.visibility) {
            continue;
        }

        // Assuming water won't be bonded to the main molecule.
        if !lig_bond
            && active_view.is_none()
            && (state.ui.visibility.hide_sidechains || mol_view == MoleculeView::Backbone)
            && let Some(role_0) = atom_0.role
            && let Some(role_1) = atom_1.role
            && (role_0 == AtomRole::Sidechain || role_1 == AtomRole::Sidechain)
        {
            continue;
        }

        if active_view.is_none()
            && ((state.ui.visibility.hide_hetero && atom_0.hetero && atom_1.hetero && !water_bond)
                || (state.ui.visibility.hide_protein && !atom_0.hetero && !atom_1.hetero))
        {
            continue;
        }

        let posit_0: Vec3 = atom_0_posit.into();
        let posit_1: Vec3 = atom_1_posit.into();

        // For determining how to orient multiple-bonds.
        let neighbor_posit = if bond.bond_type == BondType::Aromatic {
            let centroid: Vec3 = aromatic_ring_centroid(
                &aromatic_adj,
                &mol.common.atom_posits,
                bond.atom_0,
                bond.atom_1,
                &hydrogen_is,
            )
            .map(|c| c.into())
            .unwrap_or_else(|| mol.common.atom_posits[0].into());
            (centroid, false)
        } else {
            let neighbor_i = find_neighbor_posit(
                &mol.common.adjacency_list,
                bond.atom_0,
                bond.atom_1,
                &hydrogen_is,
            );
            match neighbor_i {
                Some((i, p1)) => (mol.common.atom_posits[i].into(), p1),
                None => (mol.common.atom_posits[0].into(), false),
            }
        };

        let mut color_0 = (0., 0., 0.);
        let mut color_1 = (0., 0., 0.);

        let mut manip_active = false;

        match state.volatile.mol_manip.mode {
            ManipMode::Move(ManipTarget::Mol(mol_type, i)) => {
                if mol_type == MolType::Peptide && i == mol_i {
                    color_0 = COLOR_MOL_MOVING;
                    color_1 = COLOR_MOL_MOVING;
                    manip_active = true;
                }
            }
            ManipMode::Rotate(ManipTarget::Mol(mol_type, i)) => {
                if mol_type == MolType::Peptide && i == mol_i {
                    color_0 = COLOR_MOL_ROTATE;
                    color_1 = COLOR_MOL_ROTATE;
                    manip_active = true;
                }
            }
            _ => (),
        }

        if !manip_active {
            color_0 = atoms_bonds::atom_color(
                atom_0,
                0,
                bond.atom_0,
                &mol.residues,
                mol.sifts_mapping.as_deref(),
                aa_count,
                mol.chains.len(),
                &mol.common.atoms,
                &mol.chains,
                sel,
                state.ui.view_sel_level,
                state.ui.res_coloring,
                state
                    .ui
                    .atom_color_by_charge
                    .then_some(state.ui.inspection.charge_palette),
                MolType::Peptide,
                &None,
            );
            color_1 = atoms_bonds::atom_color(
                atom_1,
                0,
                bond.atom_1,
                &mol.residues,
                mol.sifts_mapping.as_deref(),
                aa_count,
                mol.chains.len(),
                &mol.common.atoms,
                &mol.chains,
                sel,
                state.ui.view_sel_level,
                state.ui.res_coloring,
                state
                    .ui
                    .atom_color_by_charge
                    .then_some(state.ui.inspection.charge_palette),
                MolType::Peptide,
                &None,
            );
        }

        if mol_active
            && let Selection::BondPeptide(bond_i) = ui.selection
            && bond_i == i_bond
        {
            color_0 = COLOR_SELECTED;
            color_1 = COLOR_SELECTED;
        }

        if atom_0.hetero && color_0 != COLOR_SELECTED {
            color_0 = drawing::blend_color(color_0, COLOR_HETERO_RES, BLEND_AMT_HETERO_RES);
        }

        if atom_1.hetero && color_1 != COLOR_SELECTED {
            color_1 = drawing::blend_color(color_1, COLOR_HETERO_RES, BLEND_AMT_HETERO_RES);
        }

        if !manip_active {
            for (atom, color) in [(atom_0, &mut color_0), (atom_1, &mut color_1)] {
                if *color != COLOR_SELECTED
                    && let Some(colors) = scalar_colors
                {
                    *color = colors.color(atom.serial_number);
                }
                if *color != COLOR_SELECTED
                    && (scalar_colors.is_none() || ui.aa_selection.enabled)
                    && let Some(highlight) = atom
                        .residue
                        .and_then(|r| residue_colors.get(r))
                        .copied()
                        .flatten()
                {
                    *color = highlight;
                }
                if *color != COLOR_SELECTED
                    && let Some(override_color) = state
                        .to_save
                        .inspection
                        .solid_colors
                        .get(&object_key)
                        .and_then(|c| c.get(&atom.serial_number))
                {
                    *color = (*override_color).into();
                }

                if mol.common.dimmed() && !atom.hetero {
                    *color = atoms_bonds::dim_color(*color);
                }
            }
        }

        if state.volatile.md_local.mol_dynamics.is_some()
            && state.ui.md.peptide_only_near_ligs
            && mol.common.selected_for_md.is_some()
            && state
                .ligands
                .iter()
                .filter(|l| l.common.selected_for_md.is_some())
                .count()
                != 0
        // todo: Come back to this.
        {
            // if state
            //     .volatile
            //     .md_local
            //     .viewer
            //     .peptide_selected
            //     .contains(&(0, bond.atom_0))
            // {
            //     color_0 = blend_color(color_0, COLOR_MD_NEAR_MOL, BLEND_AMT_MD_NEAR_MOL);
            // }
            // if state
            //     .volatile
            //     .md_local
            //     .viewer
            //     .peptide_selected
            //     .contains(&(0, bond.atom_1))
            // {
            //     color_1 = blend_color(color_1, COLOR_MD_NEAR_MOL, BLEND_AMT_MD_NEAR_MOL);
            // }
        }

        let to_hydrogen =
            atom_0.element == Element::Hydrogen || atom_1.element == Element::Hydrogen;

        let mut ents_new = atoms_bonds::bond_entities(
            posit_0,
            posit_1,
            color_0,
            color_1,
            bond,
            MolType::Peptide,
            &mol.common.ident,
            false,
            view != MoleculeView::BallAndStick,
            neighbor_posit,
            false,
            to_hydrogen,
            ui.visibility.labels.bond_order.then_some(ui.label_max_dist),
        );

        if !matches!(view, MoleculeView::BallAndStick | MoleculeView::SpaceFill) {
            drawing::text_overlay_bond(
                &mut ents_new,
                bond,
                &mol.common.atoms,
                &mut atoms_labeled,
                mol.common.name.as_deref().unwrap_or(&mol.common.ident),
                mol_active,
                &mol.chains,
                mol.common.bonds.len(),
                ui.label_sizes.protein,
                ui,
            );
        }

        entities.extend(ents_new);
    }

    // Draw H bonds.
    // todo: DRY with Ligand
    // todo: This incorrectly hides hetero-only H bonds.
    if !state.ui.visibility.hide_h_bonds
        && !state.ui.visibility.hide_protein
        && !matches!(mol_view, MoleculeView::SpaceFill | MoleculeView::Ribbon)
    {
        for bond in &mol.bonds_hydrogen {
            let atom_donor = &mol.common.atoms[bond.donor];
            let atom_acceptor = &mol.common.atoms[bond.acceptor];

            // todo: DRY with above.
            if (state.ui.visibility.hide_sidechains || mol_view == MoleculeView::Backbone)
                && let Some(role_0) = atom_donor.role
                && let Some(role_1) = atom_acceptor.role
                && (role_0 == AtomRole::Sidechain || role_1 == AtomRole::Sidechain)
            {
                continue;
            }

            // todo: Should we pre-filter these atoms-to-disp by index? Would be faster, but
            // todo I don't wish to expend the effort on that here.

            if filtered_out_by_dist.get(bond.donor) == Some(&true)
                || mol.atom_hidden(bond.donor)
                || mol.atom_hidden(bond.acceptor)
            {
                continue;
            }

            let mut chain_not_sel = false;
            for chain in &chains_invis {
                if chain.atoms.contains(&bond.donor) || chain.atoms.contains(&bond.acceptor) {
                    chain_not_sel = true;
                    break;
                }
            }
            if chain_not_sel {
                continue;
            }

            if state.ui.visibility.hide_water {
                if let Some(role) = atom_donor.role
                    && role == AtomRole::Water
                {
                    continue;
                }
                if let Some(role) = atom_acceptor.role
                    && role == AtomRole::Water
                {
                    continue;
                }
            }
            entities.extend(draw_hydrogen_bond(
                mol.common.atom_posits[bond.donor].into(),
                mol.common.atom_posits[bond.acceptor].into(),
                MolType::Peptide,
                bond.strength,
                false,
            ));
        }
    }

    if let Some(label) = ui.visibility.labels.residue {
        entities.extend(residue_text_overlay_entities(
            mol,
            ui,
            label,
            &filtered_out_by_dist,
        ));
    }

    scene.entities.extend(entities);

    let end_i = scene.entities.len();
    if let Some(mol) = state.peptides.get_mut(mol_i) {
        mol.common.entity_i_range = Some((start_i, end_i));
    }
}
