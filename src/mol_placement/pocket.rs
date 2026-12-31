//! Local contact screening and restrained molecular placement.

use std::collections::HashMap;

use lin_alg::f64::{Quaternion, Vec3};
use mol_defs::molecules::{MolType, common::MoleculeCommon};
use na_seq::Element;

use super::{centroid, conformation};
use crate::{
    drug_design::binding::{CLASH_OVERLAP, CONTACT_DISTANCE},
    quantum_chem::atom_order,
};

#[derive(Clone, Copy)]
struct Fixed {
    object: (MolType, usize),
    index: usize,
    position: Vec3,
    element: Element,
    protein: bool,
}

pub(crate) struct Clash {
    pub mobile: usize,
    pub object: (MolType, usize),
    pub partner: usize,
    pub distance: f64,
    pub overlap: f64,
}

#[derive(Default)]
pub(crate) struct Report {
    pub total: usize,
    pub worst: Vec<Clash>,
    pub near_protein: bool,
    pub in_contact: bool,
    pub cost: f64,
}

// Use the Binding panel's heavy-atom threshold. Leave room for short polar H contacts.
pub(super) fn clearance(a: Element, b: Element) -> f64 {
    use Element::{Hydrogen, Nitrogen, Oxygen, Sulfur};

    let allowance = match (a, b) {
        (Hydrogen, Nitrogen | Oxygen | Sulfur) | (Nitrogen | Oxygen | Sulfur, Hydrogen) => 1.2,
        _ => CLASH_OVERLAP,
    };

    radius(a) + radius(b) - allowance
}

pub(super) fn radius(el: Element) -> f64 {
    let r = f64::from(el.vdw_radius());

    if r > 0. { r } else { 1.7 }
}

const CELL: f64 = 4.;

fn cell(p: Vec3) -> [i64; 3] {
    [p.x, p.y, p.z].map(|v| (v / CELL).floor() as i64)
}

#[derive(Default)]
pub(crate) struct Environment {
    cells: HashMap<[i64; 3], Vec<Fixed>>,
    max_radius: f64,
}

#[derive(Debug, Default)]
pub(crate) struct Restraints {
    pub fixed: Vec<usize>,
    pub rigid: bool,
}

pub(crate) enum Guide<'a> {
    Current,
    Pocket {
        positions: &'a [Vec3],
        explore: bool,
    },
}

impl Environment {
    pub fn add(
        &mut self,
        object: (MolType, usize),
        mol: &MoleculeCommon,
        indices: impl Iterator<Item = usize>,
    ) -> Result<(), String> {
        for index in indices {
            let a = &mol.atoms[index];
            let Some(&position) = mol.atom_posits.get(index).filter(|&&v| usable(v)) else {
                return Err(format!("Check the coordinates of {}.", mol.ident));
            };

            self.max_radius = self.max_radius.max(radius(a.element));
            self.cells.entry(cell(position)).or_default().push(Fixed {
                object,
                index,
                position,
                element: a.element,
                protein: object.0 == MolType::Peptide && !a.hetero,
            });
        }

        Ok(())
    }

    fn contacts(&self, mol: &MoleculeCommon, pose: &[Vec3], details: bool) -> Report {
        let mut report = Report::default();

        for (i, (&p, atom)) in pose.iter().zip(&mol.atoms).enumerate() {
            let el = atom.element;
            let [a, b, c] = cell(p);
            let range = (radius(el) + self.max_radius - CLASH_OVERLAP + 0.35).max(
                if details && !report.near_protein {
                    8.
                } else if details {
                    CONTACT_DISTANCE
                } else {
                    0.
                },
            );
            let reach = (range / CELL).ceil() as i64;
            for x in a - reach..=a + reach {
                for y in b - reach..=b + reach {
                    for z in c - reach..=c + reach {
                        let Some(atoms) = self.cells.get(&[x, y, z]) else {
                            continue;
                        };

                        for other in atoms {
                            let d2 = (p - other.position).magnitude_squared();
                            if d2 > range * range {
                                continue;
                            }

                            if details
                                && d2 <= 64.
                                && other.protein
                                && el != Element::Hydrogen
                                && other.element != Element::Hydrogen
                            {
                                report.near_protein = true;
                                report.in_contact |= d2 <= CONTACT_DISTANCE.powi(2);
                            }

                            let limit = clearance(el, other.element);
                            let d = d2.sqrt();
                            let depth = limit - d;
                            report.cost += (depth + 0.35).max(0.).powi(2);
                            if depth <= 0. {
                                continue;
                            }

                            report.cost += 24. * depth.powi(2);
                            report.total += 1;
                            if details {
                                report.worst.push(Clash {
                                    mobile: i,
                                    object: other.object,
                                    partner: other.index,
                                    distance: d,
                                    overlap: radius(el) + radius(other.element) - d,
                                });
                            }
                        }
                    }
                }
            }
        }

        report
    }

    pub fn check(&self, mol: &MoleculeCommon, pose: &[Vec3]) -> Report {
        let mut report = self.contacts(mol, pose, true);
        report.worst.sort_by(|a, b| b.overlap.total_cmp(&a.overlap));
        report.worst.truncate(12);

        report
    }

    pub fn arrange(
        &self,
        mol: &MoleculeCommon,
        old: &Report,
        guide: Guide<'_>,
        restraints: &Restraints,
    ) -> Result<(Vec<Vec3>, Report), String> {
        let require_contact = matches!(guide, Guide::Pocket { .. });
        let (positions, explore) = match guide {
            Guide::Current => (mol.atom_posits.as_slice(), old.total >= 4),
            Guide::Pocket { positions, explore } => {
                (positions, explore && (!old.in_contact || old.total >= 4))
            }
        };
        let positions = search(mol, self, positions, explore, restraints)?;
        let new = self.check(mol, &positions);
        if require_contact && !new.in_contact {
            return Err("The proposed pose is outside the pocket. Choose a closer reference. Pose unchanged.".into());
        }

        if new.total > 0
            && ((require_contact && !old.in_contact)
                || new.total >= old.total
                || new.cost >= old.cost)
        {
            return Err("No improvement found. Try another orientation. Pose unchanged.".into());
        }

        Ok((positions, new))
    }
}

pub(crate) fn usable(point: Vec3) -> bool {
    point.magnitude_squared() < 1e16
}

pub(crate) fn validate_mobile(mol: &MoleculeCommon) -> Result<(), String> {
    if mol.atoms.iter().all(|a| a.element == Element::Hydrogen) {
        return Err("Resolution needs at least one heavy atom.".into());
    }

    if mol.atoms.len() > 256 {
        return Err("Local arrangement supports molecules with up to 256 atoms.".into());
    }

    if mol.adjacency_list.len() != mol.atoms.len()
        || mol
            .adjacency_list
            .iter()
            .flatten()
            .any(|&i| i >= mol.atoms.len())
        || mol
            .bonds
            .iter()
            .any(|b| b.atom_0 >= mol.atoms.len() || b.atom_1 >= mol.atoms.len())
    {
        return Err("Check the bonds of the molecule to move.".into());
    }

    Ok(())
}

/// Match one bound template or complementary fragments in the protein's coordinate frame.
pub(crate) fn reference_fit(mol: &MoleculeCommon, target: &[(Element, Vec3)]) -> Option<Vec<Vec3>> {
    let mut ids = Vec::new();
    let mut mobile = Vec::new();
    for (i, atom) in mol.atoms.iter().enumerate() {
        if atom.element != Element::Hydrogen {
            ids.push(i);
            mobile.push((atom.element, mol.atom_posits[i]));
        }
    }
    if mobile.len() != target.len() || target.len() < 3 || target.len() > 64 {
        return None;
    }

    let map = atom_order::match_atoms(&mobile, target)?;
    if !map.proven || map.changes > 3 {
        return None;
    }

    let anchors: Vec<_> = ids
        .into_iter()
        .zip(map.order)
        .map(|(i, j)| (i, target[j].1))
        .collect();
    let mut hinges = conformation::hinges(mol);
    hinges.retain(|h| !h.ring);

    Some(conformation::fit(mol, &anchors, &hinges).positions)
}

fn center(mol: &MoleculeCommon, pose: &[Vec3]) -> Vec3 {
    let points = pose
        .iter()
        .zip(&mol.atoms)
        .filter_map(|(&p, a)| (a.element != Element::Hydrogen).then_some(p));

    centroid(points.clone(), points.count())
}

// Only non-neighbor contacts that can change with a torsion need to be tested.
fn internal_limits(
    mol: &MoleculeCommon,
    hinges: &[conformation::Hinge],
) -> Vec<(usize, usize, f64, f64)> {
    let mut pairs = Vec::new();

    for (i, a) in mol.atoms.iter().enumerate() {
        let neighbors = &mol.adjacency_list[i];
        for (j, b) in mol.atoms[..i].iter().enumerate() {
            if neighbors.contains(&j)
                || neighbors
                    .iter()
                    .any(|&k| mol.adjacency_list[k].contains(&j))
            {
                continue;
            }

            if hinges
                .iter()
                .any(|h| h.moving.binary_search(&i).is_ok() != h.moving.binary_search(&j).is_ok())
            {
                let r = radius(a.element) + radius(b.element);
                let old = (mol.atom_posits[i] - mol.atom_posits[j]).magnitude();
                pairs.push((i, j, old.min(0.82 * r), old.min(0.75 * r)));
            }
        }
    }

    pairs
}

pub(crate) fn recenter(mol: &MoleculeCommon, to: Vec3) -> Vec<Vec3> {
    let shift = to - center(mol, &mol.atom_posits);

    mol.atom_posits.iter().map(|&p| p + shift).collect()
}

/// Search local rigid motions and acyclic single-bond rotations. The pocket stays fixed.
fn search(
    mol: &MoleculeCommon,
    field: &Environment,
    guide: &[Vec3],
    explore: bool,
    restraints: &Restraints,
) -> Result<Vec<Vec3>, String> {
    let fixed = &restraints.fixed;
    if guide.len() != mol.atoms.len()
        || !guide.iter().copied().all(usable)
        || fixed.iter().any(|&i| i >= guide.len())
    {
        return Err("Invalid placement coordinates. Choose a different reference.".into());
    }

    let origin = center(mol, guide);
    let explore = explore && fixed.is_empty();
    let mut hinges = conformation::hinges(mol);
    hinges.retain_mut(|h| {
        if h.ring || restraints.rigid {
            return false;
        }

        // Turn the opposite branch if the smaller one contains an anchor.
        let moves = |&i: &usize| !h.axis.contains(&i) && h.moving.binary_search(&i).is_ok();
        if fixed.iter().any(moves) {
            if fixed.iter().any(|i| !h.axis.contains(i) && !moves(i)) {
                return false;
            }
            let [a, b] = h.axis;
            let start = if h.moving.contains(&a) { b } else { a };
            h.moving = conformation::branch(&mol.adjacency_list, start, h.axis);
        }

        true
    });
    let internal = internal_limits(mol, &hinges);
    let score = |pose: &[Vec3]| {
        if (center(mol, pose) - origin).magnitude_squared() > 2.5 * 2.5 {
            return f64::INFINITY;
        }

        // A fitted template can start just inside the cutoff. Let small turns relieve it.
        let mut strain = 0.;
        for &(i, j, preferred, min) in &internal {
            let d2 = (pose[i] - pose[j]).magnitude_squared();
            if d2 + 1e-6 < min * min && d2 + 1e-6 < (guide[i] - guide[j]).magnitude_squared() {
                return f64::INFINITY;
            }
            if d2 < preferred * preferred {
                strain += (preferred - d2.sqrt()).powi(2);
            }
        }

        let drift: f64 = pose
            .iter()
            .zip(guide)
            .zip(&mol.atoms)
            .filter(|(_, a)| a.element != Element::Hydrogen)
            .map(|((&p, &q), _)| (p - q).magnitude_squared())
            .sum();
        let report = field.contacts(mol, pose, false);

        report.cost + 32. * strain + drift * if explore { 0.003 } else { 0.12 }
    };

    let axes = [
        Vec3::new(1., 0., 0.),
        Vec3::new(0., 1., 0.),
        Vec3::new(0., 0., 1.),
    ];
    let refine = |mut best: Vec<Vec3>| {
        let mut cost = score(&best);
        let mut trial = best.clone();
        let mut budget = 48_000 / best.len();
        let mut attempt = |pose: &mut Vec<Vec3>,
                           cost: &mut f64,
                           pivot: Vec3,
                           axis: Vec3,
                           angle: f64,
                           indices: Option<&[usize]>| {
            if budget == 0 {
                return;
            }
            budget -= 1;

            trial.copy_from_slice(pose);
            let q = Quaternion::from_axis_angle(axis, angle);
            if let Some(ids) = indices {
                for &i in ids {
                    trial[i] = pivot + q.rotate_vec(pose[i] - pivot);
                }
            } else {
                for p in &mut trial {
                    *p = pivot + q.rotate_vec(*p - pivot);
                }
            }

            let value = score(&trial);
            if value < *cost {
                *cost = value;
                std::mem::swap(pose, &mut trial);
            }
        };

        for (level, degrees) in [60_f64, 25., 12., 6., 3., 1.5, 0.6].into_iter().enumerate() {
            let step = degrees.to_radians();
            for _ in 0..3 {
                let previous = cost;
                for h in &hinges {
                    let [a, b] = h.axis;
                    let pivot = best[a];
                    let axis = best[b] - pivot;
                    if axis.magnitude_squared() < 1e-12 {
                        continue;
                    }

                    let axis = axis.to_normalized();
                    let turns: &[f64] = if level == 0 {
                        &[1., -2., 3., -1., 2.]
                    } else {
                        &[1., -1.]
                    };
                    for &n in turns {
                        attempt(&mut best, &mut cost, pivot, axis, n * step, Some(&h.moving));
                    }
                }

                if let &[a, b] = fixed.as_slice() {
                    let pivot = best[a];
                    let axis = best[b] - pivot;
                    if axis.magnitude_squared() > 1e-12 {
                        for sign in [-1., 1.] {
                            attempt(
                                &mut best,
                                &mut cost,
                                pivot,
                                axis.to_normalized(),
                                sign * step,
                                None,
                            );
                        }
                    }
                }
                for axis in axes {
                    if fixed.len() >= 2 {
                        break;
                    }
                    let pivot = fixed
                        .first()
                        .map_or_else(|| center(mol, &best), |&i| best[i]);
                    for sign in [-1., 1.] {
                        attempt(&mut best, &mut cost, pivot, axis, sign * step, None);

                        if !fixed.is_empty() {
                            continue;
                        }
                        let shift = axis * (sign * step.min(0.5));
                        let moved: Vec<_> = best.iter().map(|&p| p + shift).collect();
                        let value = score(&moved);
                        if value < cost {
                            best = moved;
                            cost = value;
                        }
                    }
                }

                if cost < 1e-9 || cost >= previous - 1e-8 {
                    break;
                }
            }
        }

        (best, cost)
    };

    let (mut best, mut cost) = refine(guide.to_vec());

    // In the absence of a template a crowded ligand can face the wrong way.
    // Rank a small, deterministic set of orientations before repeating the local search.
    if explore && field.contacts(mol, &best, false).total > 0 {
        let mut seeds = Vec::new();
        for &axis in &axes {
            for turn in [1., -1., 2.] {
                let q = Quaternion::from_axis_angle(axis, turn * std::f64::consts::FRAC_PI_2);
                let seed: Vec<_> = guide
                    .iter()
                    .map(|&p| origin + q.rotate_vec(p - origin))
                    .collect();
                seeds.push((score(&seed), seed));
            }
        }
        seeds.sort_by(|a, b| a.0.total_cmp(&b.0));

        for (_, seed) in seeds.into_iter().take(3) {
            let (candidate, value) = refine(seed);
            if value < cost {
                best = candidate;
                cost = value;
            }
        }
    }

    if internal
        .iter()
        .any(|&(i, j, _, min)| (best[i] - best[j]).magnitude_squared() + 1e-6 < min * min)
    {
        return Err(
            "The search introduced an internal overlap. Try another reference. Pose unchanged."
                .into(),
        );
    }

    if fixed
        .iter()
        .any(|&i| (best[i] - guide[i]).magnitude_squared() > 1e-12)
    {
        return Err("The proposed pose moved an anchor. Pose unchanged.".into());
    }

    if !cost.is_finite() || !best.iter().all(|p| p.magnitude_squared().is_finite()) {
        return Err(
            "Could not find a valid local placement. Check the ligand and reference.".into(),
        );
    }

    Ok(best)
}
