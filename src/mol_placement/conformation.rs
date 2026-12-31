use std::collections::HashMap;

use bio_files::BondType;
use lin_alg::f64::{Quaternion, Vec3};
use mol_defs::molecules::{Bond, common::MoleculeCommon};
use na_seq::Element;

use super::{Placement, RigidFit};

pub(super) struct Hinge {
    pub(super) axis: [usize; 2],
    pub(super) moving: Vec<usize>,
    pub(super) ring: bool,
    rigid_dihedrals: Vec<([usize; 4], f64)>,
}

fn single(bond: &Bond) -> bool {
    matches!(
        bond.bond_type,
        BondType::Single | BondType::PolymericLink | BondType::Unknown
    ) || (bond.bond_type == BondType::NonInteger && (0.8..1.25).contains(&bond.order()))
}

/// Flood the moving component without crossing either end of the axis.
pub(super) fn branch(adj: &[Vec<usize>], start: usize, axis: [usize; 2]) -> Vec<usize> {
    let mut seen = vec![false; adj.len()];
    seen[axis[0]] = true;
    seen[axis[1]] = true;
    seen[start] = true;
    let mut atoms = vec![start];
    let mut i = 0;
    while i < atoms.len() {
        for &j in &adj[atoms[i]] {
            if !seen[j] {
                seen[j] = true;
                atoms.push(j);
            }
        }
        i += 1;
    }

    atoms.sort_unstable();
    atoms
}

pub(super) fn hinges(mol: &MoleculeCommon) -> Vec<Hinge> {
    let adj = &mol.adjacency_list;
    let mut result = Vec::new();
    if adj.len() != mol.atoms.len() {
        return result;
    }

    let mut carbonyl = vec![false; adj.len()];
    for bond in &mol.bonds {
        for (a, b) in [(bond.atom_0, bond.atom_1), (bond.atom_1, bond.atom_0)] {
            if bond.order() >= 1.6
                && mol.atoms[a].element == Element::Carbon
                && mol.atoms[b].element == Element::Oxygen
            {
                carbonyl[a] = true;
            }
        }
    }

    let mut rigid_neighbors = vec![Vec::new(); adj.len()];
    let mut ring_bonds = vec![Vec::new(); adj.len()];
    for bond in &mol.bonds {
        let [a, b] = [bond.atom_0, bond.atom_1];
        if adj[a].len() < 2 || adj[b].len() < 2 {
            continue;
        }
        let amide = (carbonyl[a] && mol.atoms[b].element == Element::Nitrogen)
            || (carbonyl[b] && mol.atoms[a].element == Element::Nitrogen);
        let flexible = single(bond) && !amide;
        if !flexible {
            rigid_neighbors[a].push(b);
            rigid_neighbors[b].push(a);
        }
        if bond.in_a_cycle(adj) {
            ring_bonds[a].push((b, flexible));
            ring_bonds[b].push((a, flexible));
            continue;
        }
        if !flexible {
            continue;
        }

        let mut moving = branch(adj, a, [a, b]);
        if moving.len() > adj.len() / 2 {
            moving = branch(adj, b, [a, b]);
        }
        result.push(Hinge {
            axis: [a, b],
            moving,
            ring: false,
            rigid_dihedrals: Vec::new(),
        });
    }

    // A crankshaft turns a ring atom and its substituents about its two ring neighbors.
    for (i, bonds) in ring_bonds.iter().enumerate() {
        if let &[(a, true), (b, true)] = bonds.as_slice() {
            let mut rigid_dihedrals = Vec::new();
            for pivot in [a, b] {
                for &k in &rigid_neighbors[pivot] {
                    for &l in &adj[k] {
                        if l != pivot {
                            let atoms = [i, pivot, k, l];
                            rigid_dihedrals.push((atoms, torsion(&mol.atom_posits, atoms)));
                        }
                    }
                }
            }
            result.push(Hinge {
                axis: [a, b],
                moving: branch(adj, i, [a, b]),
                ring: true,
                rigid_dihedrals,
            });
        }
    }
    result.sort_by_key(|h| std::cmp::Reverse(h.moving.len()));

    result
}

/// Limit changes in valence angles, handedness and planarity at a crankshaft endpoint.
fn valence_ok(mol: &MoleculeCommon, positions: &[Vec3], center: usize) -> bool {
    let mut arms = Vec::new();
    for &i in &mol.adjacency_list[center] {
        let old = (mol.atom_posits[i] - mol.atom_posits[center]).to_normalized();
        let new = (positions[i] - positions[center]).to_normalized();
        for (j, &(old_j, new_j)) in arms.iter().enumerate() {
            let angle = |u: Vec3, v: Vec3| u.dot(v).clamp(-1., 1.).acos();
            if (angle(old, old_j) - angle(new, new_j)).abs() > 8_f64.to_radians() {
                return false;
            }
            for &(old_k, new_k) in &arms[..j] {
                if (old.cross(old_j).dot(old_k) - new.cross(new_j).dot(new_k)).abs() > 0.15 {
                    return false;
                }
            }
        }
        arms.push((old, new));
    }

    true
}

/// Check new intramolecular contacts. Existing short distances and 1–2/1–3 pairs are exempt.
fn contacts(mol: &MoleculeCommon, positions: &[Vec3]) -> Vec<(usize, usize, f64)> {
    let mut contacts = Vec::new();
    let radii: Vec<_> = mol
        .atoms
        .iter()
        .map(|a| 0.72 * a.element.vdw_radius() as f64)
        .collect();
    let width = 2. * radii.iter().copied().fold(0., f64::max);
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (i, &p) in positions.iter().enumerate() {
        let (x, y, z) = (
            (p.x / width).floor() as i32,
            (p.y / width).floor() as i32,
            (p.z / width).floor() as i32,
        );
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(cell) = grid.get(&(x + dx, y + dy, z + dz)) else {
                        continue;
                    };
                    for &j in cell {
                        let d2 = (p - positions[j]).magnitude_squared();
                        let cutoff = (radii[i] + radii[j])
                            .min((mol.atom_posits[i] - mol.atom_posits[j]).magnitude());
                        if d2 + 1e-6 >= cutoff * cutoff {
                            continue;
                        }
                        let near = &mol.adjacency_list[i];
                        if !near.contains(&j)
                            && !near.iter().any(|&k| mol.adjacency_list[k].contains(&j))
                        {
                            contacts.push((i, j, cutoff - d2.sqrt()));
                        }
                    }
                }
            }
        }
        grid.entry((x, y, z)).or_default().push(i);
    }

    contacts
}

/// Least-squares rotation of the matched part about this axis.
fn rotate(
    mol: &MoleculeCommon,
    p: &mut [Vec3],
    hinge: &Hinge,
    targets: &[Option<Vec3>],
    scale: f64,
) {
    let [a, b] = hinge.axis;
    let pivot = p[a];
    let axis = p[b] - pivot;
    if axis.magnitude_squared() < 1e-16 {
        return;
    }

    let axis = axis.to_normalized();
    let (mut sine, mut cosine) = (0., 0.);
    for &i in &hinge.moving {
        if i == a || i == b {
            continue;
        }
        let Some(target) = targets[i] else { continue };
        let (u, v) = (p[i] - pivot, target - pivot);
        sine += axis.dot(u.cross(v));
        cosine += u.dot(v) - u.dot(axis) * v.dot(axis);
    }
    if sine.hypot(cosine) > 1e-12 {
        turn(mol, p, hinge, sine.atan2(cosine) * scale, axis, pivot);
    }
}

fn turn(
    mol: &MoleculeCommon,
    p: &mut [Vec3],
    hinge: &Hinge,
    mut angle: f64,
    axis: Vec3,
    pivot: Vec3,
) {
    if angle.abs() < 1e-5 {
        return;
    }

    let original: Vec<_> = hinge.moving.iter().map(|&i| p[i]).collect();
    while angle.abs() > 1e-5 {
        let q = Quaternion::from_axis_angle(axis, angle);
        for (&i, &old) in hinge.moving.iter().zip(&original) {
            p[i] = pivot + q.rotate_vec(old - pivot);
        }
        if !hinge.ring
            || (hinge.axis.iter().all(|&i| valence_ok(mol, p, i))
                && hinge.rigid_dihedrals.iter().all(|&(atoms, reference)| {
                    (torsion(p, atoms) - reference).cos() >= 8_f64.to_radians().cos()
                }))
        {
            return;
        }
        angle *= 0.5;
    }
    for (&i, old) in hinge.moving.iter().zip(original) {
        p[i] = old;
    }
}

fn dihedral(left: Vec3, axis: Vec3, right: Vec3) -> f64 {
    axis.dot(left.cross(right))
        .atan2(left.dot(right) - left.dot(axis) * right.dot(axis))
}

fn torsion(p: &[Vec3], [i, a, b, j]: [usize; 4]) -> f64 {
    dihedral(p[i] - p[a], (p[b] - p[a]).to_normalized(), p[j] - p[b])
}

/// Seed large torsion changes from corresponding atoms on both sides of the bond.
fn seed_torsions(
    mol: &MoleculeCommon,
    positions: &mut [Vec3],
    hinges: &[Hinge],
    targets: &[Option<Vec3>],
) {
    for hinge in hinges.iter().filter(|h| !h.ring) {
        let [a, b] = hinge.axis;
        let (Some(ta), Some(tb)) = (targets[a], targets[b]) else {
            continue;
        };
        let axis = positions[b] - positions[a];
        if axis.magnitude_squared().min((tb - ta).magnitude_squared()) < 1e-12 {
            continue;
        }

        let axis = axis.to_normalized();
        let target_axis = (tb - ta).to_normalized();
        let (mut sine, mut cosine) = (0., 0.);
        for &i in mol.adjacency_list[a].iter().filter(|&&i| i != b) {
            let Some(ti) = targets[i] else { continue };
            for &j in mol.adjacency_list[b].iter().filter(|&&j| j != a) {
                let Some(tj) = targets[j] else { continue };
                let delta = dihedral(ti - ta, target_axis, tj - tb)
                    - dihedral(
                        positions[i] - positions[a],
                        axis,
                        positions[j] - positions[b],
                    );
                let (s, c) = delta.sin_cos();
                sine += s;
                cosine += c;
            }
        }
        let sign = if hinge.moving.binary_search(&a).is_ok() {
            -1.
        } else {
            1.
        };
        turn(
            mol,
            positions,
            hinge,
            sign * sine.atan2(cosine),
            axis,
            positions[a],
        );
    }
}

/// Untangle close contacts introduced by seeding several torsions together.
fn relieve_contacts(mol: &MoleculeCommon, positions: &mut Vec<Vec3>, hinges: &[Hinge]) -> bool {
    let mut pairs = contacts(mol, positions);
    let mut scale = 1.;
    for _ in 0..32 {
        if pairs.is_empty() {
            return true;
        }

        let mut goals = vec![None; positions.len()];
        for &(i, j, depth) in &pairs {
            let direction = positions[i] - positions[j];
            if direction.magnitude_squared() < 1e-16 {
                return false;
            }
            let push = direction.to_normalized() * (0.5 * depth + 0.02);
            *goals[i].get_or_insert(positions[i]) += push;
            *goals[j].get_or_insert(positions[j]) -= push;
        }
        let mut trial = positions.clone();
        for h in hinges {
            rotate(mol, &mut trial, h, &goals, scale);
        }
        let new_pairs = contacts(mol, &trial);
        let cost = |pairs: &[(usize, usize, f64)]| pairs.iter().map(|p| p.2 * p.2).sum::<f64>();
        if cost(&new_pairs) < cost(&pairs) {
            *positions = trial;
            pairs = new_pairs;
        } else {
            scale *= 0.5;
        }
    }

    pairs.is_empty()
}

pub(super) fn superpose(positions: &mut [Vec3], indices: &[usize], target: &[Vec3]) -> f64 {
    let mobile = indices.iter().map(|&i| positions[i]).collect::<Vec<_>>();
    let rigid = RigidFit::new(&mobile, target);
    for p in positions.iter_mut() {
        *p = rigid.apply(*p);
    }
    let error: f64 = indices
        .iter()
        .zip(target)
        .map(|(&i, &t)| (positions[i] - t).magnitude_squared())
        .sum();

    (error / indices.len() as f64).sqrt()
}

pub(super) fn fit(mol: &MoleculeCommon, anchors: &[(usize, Vec3)], hinges: &[Hinge]) -> Placement {
    let (indices, target): (Vec<_>, Vec<_>) = anchors.iter().copied().unzip();
    let mut targets = vec![None; mol.atoms.len()];
    for &(i, p) in anchors {
        targets[i] = Some(p);
    }
    let mut positions = mol.atom_posits.clone();
    let rigid_rmsd = superpose(&mut positions, &indices, &target);
    let mut rmsd = rigid_rmsd;
    if rmsd > 1e-5 && !hinges.is_empty() {
        let mut seed = positions.clone();
        seed_torsions(mol, &mut seed, hinges, &targets);
        if relieve_contacts(mol, &mut seed, hinges) {
            let seeded_rmsd = superpose(&mut seed, &indices, &target);
            if seeded_rmsd < rmsd {
                positions = seed;
                rmsd = seeded_rmsd;
            }
        }
    }

    let mut scale = 1.;
    for sweep in 0..80 {
        if hinges.is_empty() || rmsd < 1e-5 {
            break;
        }

        let mut trial = positions.clone();
        for j in 0..hinges.len() {
            let h = if sweep % 2 == 0 {
                j
            } else {
                hinges.len() - 1 - j
            };
            rotate(mol, &mut trial, &hinges[h], &targets, scale);
        }
        let next = superpose(&mut trial, &indices, &target);
        if next >= rmsd || !contacts(mol, &trial).is_empty() {
            scale *= 0.5;
            if scale < 0.005 {
                break;
            }
            continue;
        }

        let change = rmsd - next;
        rmsd = next;
        positions = trial;
        if change < 1e-5 {
            break;
        }
    }

    Placement {
        positions,
        matched: anchors.len(),
        rigid_rmsd,
        rmsd,
    }
}
