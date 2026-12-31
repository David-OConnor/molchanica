//! Flexible placement from partially corresponding heavy atoms.

use std::collections::HashMap;

use lin_alg::f64::{Quaternion, Vec3};
use mol_defs::molecules::common::MoleculeCommon;
use na_seq::Element;

use crate::superposition::fit_rotation;

pub(crate) mod anchors;
mod conformation;
pub(crate) mod neb;
pub(crate) mod pocket;
pub(crate) mod reactants;

struct Site {
    index: usize,
    element: Element,
    position: Vec3,
    neighbors: Vec<usize>,
    neighbor_elements: Vec<u8>,
}

fn centroid(points: impl Iterator<Item = Vec3>, count: usize) -> Vec3 {
    points.fold(Vec3::new_zero(), |sum, p| sum + p) / count as f64
}

fn sites(mol: &MoleculeCommon, indices: impl Iterator<Item = usize>) -> Result<Vec<Site>, String> {
    let mut sites = Vec::new();
    for i in indices {
        let (Some(atom), Some(&p)) = (mol.atoms.get(i), mol.atom_posits.get(i)) else {
            return Err("Incomplete atom coordinates".into());
        };
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            return Err("Invalid atom coordinates".into());
        }

        if atom.element == Element::Hydrogen {
            continue;
        }

        let neighbors = mol.adjacency_list.get(i).cloned().unwrap_or_default();
        let mut neighbor_elements: Vec<_> = neighbors
            .iter()
            .filter_map(|&j| mol.atoms.get(j))
            .filter(|a| a.element != Element::Hydrogen)
            .map(|a| a.element.atomic_number())
            .collect();
        neighbor_elements.sort_unstable();
        sites.push(Site {
            index: i,
            element: atom.element,
            position: p,
            neighbors,
            neighbor_elements,
        });
    }
    if sites.is_empty() {
        return Err("Placement needs heavy atoms in both molecules".into());
    }

    Ok(sites)
}

/// Spread fitting landmarks across larger molecules to bound the correspondence search.
fn landmarks(mut sites: Vec<Site>, center: Vec3) -> Vec<Site> {
    const LIMIT: usize = 64;
    if sites.len() <= LIMIT {
        return sites;
    }

    let mut next = sites
        .iter()
        .enumerate()
        .min_by_key(|(_, a)| (a.position - center).magnitude_squared().to_bits())
        .unwrap()
        .0;
    let mut nearest = vec![f64::INFINITY; sites.len()];
    let mut selected = Vec::with_capacity(LIMIT);
    for _ in 0..LIMIT {
        let site = sites.swap_remove(next);
        nearest.swap_remove(next);
        for (d, a) in nearest.iter_mut().zip(&sites) {
            *d = d.min((a.position - site.position).magnitude_squared());
        }
        selected.push(site);
        next = nearest
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
    }

    selected
}

/// Keep every correspondence when the heavy atoms share the same order and graph.
fn same_topology(a: &[Site], b: &[Site]) -> bool {
    if a.len() != b.len() || !a.iter().zip(b).all(|(a, b)| a.element == b.element) {
        return false;
    }

    let indices = |sites: &[Site]| {
        sites
            .iter()
            .enumerate()
            .map(|(i, s)| (s.index, i))
            .collect::<HashMap<_, _>>()
    };
    let (ia, ib) = (indices(a), indices(b));
    let neighbors = |site: &Site, indices: &HashMap<usize, usize>| {
        let mut result: Vec<_> = site
            .neighbors
            .iter()
            .filter_map(|j| indices.get(j).copied())
            .collect();
        result.sort_unstable();
        result
    };

    a.iter()
        .zip(b)
        .all(|(a, b)| neighbors(a, &ia) == neighbors(b, &ib))
}

#[derive(Debug)]
pub(crate) struct Placement {
    pub positions: Vec<Vec3>,
    pub matched: usize,
    pub rigid_rmsd: f64,
    pub rmsd: f64,
}

struct RigidFit {
    rotation: Quaternion,
    from: Vec3,
    to: Vec3,
}

impl RigidFit {
    fn new(mobile: &[Vec3], target: &[Vec3]) -> Self {
        Self {
            rotation: fit_rotation(target, mobile)
                .unwrap_or_else(|_| axis_rotation(mobile, target)),
            from: centroid(mobile.iter().copied(), mobile.len()),
            to: centroid(target.iter().copied(), target.len()),
        }
    }

    pub fn apply(&self, p: Vec3) -> Vec3 {
        self.rotation.rotate_vec(p - self.from) + self.to
    }
}

/// For a line, only its direction constrains the rotation.
fn axis_rotation(mobile: &[Vec3], target: &[Vec3]) -> Quaternion {
    let best = (1..mobile.len()).max_by_key(|&i| {
        ((mobile[i] - mobile[0]).magnitude_squared() * (target[i] - target[0]).magnitude_squared())
            .to_bits()
    });
    let Some(i) = best else {
        return Quaternion::new_identity();
    };

    let (a, b) = (mobile[i] - mobile[0], target[i] - target[0]);
    if a.magnitude_squared().min(b.magnitude_squared()) < 1e-16 {
        return Quaternion::new_identity();
    }

    let (a, b) = (a.to_normalized(), b.to_normalized());
    let cross = a.cross(b);
    if cross.magnitude_squared() > 1e-20 {
        return Quaternion::from_axis_angle(
            cross.to_normalized(),
            cross.magnitude().atan2(a.dot(b)),
        );
    }
    if a.dot(b) < 0. {
        return Quaternion::from_axis_angle(a.any_perpendicular(), std::f64::consts::PI);
    }

    Quaternion::new_identity()
}

struct Pair {
    mobile: usize,
    target: usize,
    environment_cost: f64,
}

/// Grow a one-to-one correspondence using intramolecular distances and conserved bonds.
fn fit_seed(
    mobile: &[Site],
    target: &[Site],
    pairs: &[Pair],
    seed: usize,
) -> (Vec<(usize, usize)>, f64, f64) {
    let mut remaining: Vec<_> = (0..pairs.len()).collect();
    let mut distance_error = vec![0.; pairs.len()];
    let mut bond_errors = vec![0; pairs.len()];
    let mut mapping = Vec::new();
    let mut mobile_points = Vec::new();
    let mut target_points = Vec::new();
    let mut chemical_cost = 0.;
    let mut next = seed;

    loop {
        let pair = &pairs[next];
        let (a, b) = (&mobile[pair.mobile], &target[pair.target]);
        mapping.push((pair.mobile, pair.target));
        mobile_points.push(a.position);
        target_points.push(b.position);
        chemical_cost += pair.environment_cost + 4. * bond_errors[next] as f64;

        remaining.retain(|&i| pairs[i].mobile != pair.mobile && pairs[i].target != pair.target);
        let Some(&first) = remaining.first() else {
            break;
        };

        next = first;
        let mut best = f64::INFINITY;
        for &i in &remaining {
            let (c, d) = (&mobile[pairs[i].mobile], &target[pairs[i].target]);
            let discrepancy =
                (a.position - c.position).magnitude() - (b.position - d.position).magnitude();
            distance_error[i] += discrepancy * discrepancy;
            if a.neighbors.contains(&c.index) != b.neighbors.contains(&d.index) {
                bond_errors[i] += 1;
            }
            let cost = pairs[i].environment_cost
                + 4. * bond_errors[i] as f64
                + distance_error[i] / mobile_points.len() as f64;
            if cost < best {
                best = cost;
                next = i;
            }
        }
    }

    let placement = RigidFit::new(&mobile_points, &target_points);
    let error: f64 = mobile_points
        .iter()
        .zip(target_points)
        .map(|(&p, q)| (placement.apply(p) - q).magnitude_squared())
        .sum();
    mapping.sort_unstable();

    (mapping, chemical_cost, error + chemical_cost)
}

pub(crate) fn place(
    mobile: &MoleculeCommon,
    target: &MoleculeCommon,
    subset: Option<&[usize]>,
) -> Result<Placement, String> {
    if mobile.atom_posits.len() != mobile.atoms.len() {
        return Err("Incomplete mobile coordinates".into());
    }

    let molecule = mobile;
    let mobile = sites(mobile, 0..mobile.atoms.len())?;
    let target = match subset {
        Some(indices) => sites(target, indices.iter().copied())?,
        None => sites(target, 0..target.atoms.len())?,
    };
    let from = centroid(mobile.iter().map(|a| a.position), mobile.len());
    let to = centroid(target.iter().map(|a| a.position), target.len());
    if mobile.len() > 1 && same_topology(&mobile, &target) {
        let anchors: Vec<_> = mobile
            .iter()
            .zip(&target)
            .map(|(a, b)| (a.index, b.position))
            .collect();

        return Ok(conformation::fit(
            molecule,
            &anchors,
            &conformation::hinges(molecule),
        ));
    }

    let mobile = landmarks(mobile, from);
    let target = landmarks(target, to);

    let mut pairs = Vec::new();
    for (i, a) in mobile.iter().enumerate() {
        for (j, b) in target
            .iter()
            .enumerate()
            .filter(|(_, b)| a.element == b.element)
        {
            let environment_cost = if a.neighbor_elements == b.neighbor_elements {
                0.
            } else {
                1. + a
                    .neighbor_elements
                    .len()
                    .abs_diff(b.neighbor_elements.len()) as f64
            };
            pairs.push(Pair {
                mobile: i,
                target: j,
                environment_cost,
            });
        }
    }
    if pairs.is_empty() || mobile.len().min(target.len()) == 1 {
        return Ok(Placement {
            positions: molecule
                .atom_posits
                .iter()
                .map(|&p| p + (to - from))
                .collect(),
            matched: 0,
            rigid_rmsd: 0.,
            rmsd: 0.,
        });
    }

    // Try several anchors. A changed bond or substituent can make any single anchor ambiguous.
    let seed_cost = |p: &Pair| {
        let radius_delta = (mobile[p.mobile].position - from).magnitude()
            - (target[p.target].position - to).magnitude();
        p.environment_cost + radius_delta * radius_delta
    };

    pairs.sort_by_cached_key(|p| seed_cost(p).to_bits());
    let mut candidates: Vec<_> = (0..pairs.len().min(32))
        .map(|i| fit_seed(&mobile, &target, &pairs, i))
        .collect();
    candidates.sort_by(|a, b| a.2.total_cmp(&b.2));
    let hinges = conformation::hinges(molecule);
    let mut best = None;
    let mut best_score = f64::INFINITY;
    let mut tried = Vec::new();
    for (mapping, chemical_cost, _) in candidates {
        if tried.contains(&mapping) {
            continue;
        }

        let anchors: Vec<_> = mapping
            .iter()
            .map(|&(i, j)| (mobile[i].index, target[j].position))
            .collect();
        let fitted = conformation::fit(molecule, &anchors, &hinges);
        let score = fitted.rmsd.powi(2) * anchors.len() as f64 + chemical_cost;
        if score < best_score {
            best_score = score;
            best = Some(fitted);
        }
        tried.push(mapping);
        if tried.len() >= 4 || molecule.atoms.len() > 160 || hinges.is_empty() {
            break;
        }
    }

    best.ok_or_else(|| "Unable to fit the selected molecules".into())
}
