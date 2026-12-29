//! Generate encounter complexes from the selected intermolecular bond changes.

mod refine;

use std::{
    f64::consts::{PI, TAU},
    ops::Range,
};

use lin_alg::f64::{Quaternion, Vec3};
use mol_defs::molecules::common::MoleculeCommon;
use na_seq::Element;
use rand::{RngExt, SeedableRng, rngs::SmallRng};

use super::{axis_rotation, conformation, pocket};
use crate::{
    external_tools::RunControl,
    quantum_chem::{atom_order, pocket::Site},
};

const KEEP: usize = 12;

#[derive(Clone)]
pub(crate) struct Candidate {
    pub xyz: Vec<Vec3>,
    pub distances: Vec<f64>,
    pub angle: Option<f64>,
    pub penalty: f64,
    /// Relative kcal/mol for refined poses, absent for geometric candidates.
    pub energy: Option<f64>,
}

struct Atom {
    element: Element,
    part: usize,
    neighbors: Vec<usize>,
    double: Option<usize>,
    leaving: Option<usize>,
}

struct Rotor {
    axis: [usize; 2],
    moving: Vec<usize>,
}

/// A flat coordinate array in the same order as the reaction workflow.
pub(crate) struct System {
    pub original: Vec<Vec3>,
    pub parts: Vec<Range<usize>>,
    pub contact_sites: Vec<[Site; 2]>,
    atoms: Vec<Atom>,
    contacts: Vec<[usize; 2]>,
    tree: Vec<[usize; 2]>,
    rotors: Vec<Rotor>,
    guide: Vec<(usize, usize, f64)>,
    // Nonbonded clearance limits, excluding directly bonded atoms and 1–3 pairs.
    clearances: Vec<(usize, usize, f64)>,
}

impl System {
    pub fn new(
        reactants: &[MoleculeCommon],
        changes: &[(bool, [Site; 2])],
        products: &[MoleculeCommon],
    ) -> Result<Self, String> {
        let mut atoms = Vec::new();
        let mut original = Vec::new();
        let mut parts = Vec::new();
        let mut rotors = Vec::new();

        for (part, m) in reactants.iter().enumerate() {
            pocket::validate_mobile(m)?;
            if m.is_2d
                || m.atom_posits.len() != m.atoms.len()
                || !m.atom_posits.iter().copied().all(pocket::usable)
            {
                return Err(format!(
                    "Reactant {} needs complete 3D coordinates.",
                    part + 1
                ));
            }

            let start = original.len();
            original.extend_from_slice(&m.atom_posits);
            parts.push(start..original.len());

            for (i, atom) in m.atoms.iter().enumerate() {
                atoms.push(Atom {
                    element: atom.element,
                    part,
                    neighbors: m.adjacency_list[i].iter().map(|j| start + j).collect(),
                    double: None,
                    leaving: None,
                });
            }
            for bond in &m.bonds {
                if bond.order() >= 1.6 {
                    let (a, b) = (start + bond.atom_0, start + bond.atom_1);
                    atoms[a].double = Some(b);
                    atoms[b].double = Some(a);
                }
            }

            for h in conformation::hinges(m) {
                if !h.ring && h.moving.len() > 1 {
                    rotors.push(Rotor {
                        axis: h.axis.map(|i| start + i),
                        moving: h.moving.iter().map(|i| start + i).collect(),
                    });
                }
            }
        }

        let resolve = |s: Site| {
            let m = reactants.get(s.ligand).ok_or("Reselect the reactants.")?;
            let mut ids = m
                .atoms
                .iter()
                .enumerate()
                .filter(|(_, a)| a.serial_number == s.serial);
            let (i, _) = ids.next().ok_or("Reselect the reaction atoms.")?;
            if ids.next().is_some() {
                return Err("Ambiguous atom serial.");
            }

            Ok(parts[s.ligand].start + i)
        };

        let mut contacts = Vec::new();
        let mut contact_sites = Vec::new();
        let mut seen = Vec::new();
        for &(forming, [s, t]) in changes {
            let (a, b) = (resolve(s)?, resolve(t)?);
            let pair = [a.min(b), a.max(b)];
            if a == b || seen.contains(&pair) || atoms[a].neighbors.contains(&b) == forming {
                return Err(
                    "Check for duplicate pairs or bond changes conflicting with the reactants."
                        .into(),
                );
            }
            seen.push(pair);

            if !forming {
                atoms[a].leaving = Some(b);
                atoms[b].leaving = Some(a);
            } else if s.ligand != t.ligand {
                contacts.push([a, b]);
                contact_sites.push([s, t]);
            }
        }

        // Place each molecule once. Additional contacts still contribute to the score.
        let mut tree = Vec::new();
        let mut placed = vec![false; parts.len()];
        if parts.len() < 2 || contacts.is_empty() {
            return Err("Choose a Form pair between two reactants first.".into());
        }
        placed[0] = true;
        while tree.len() + 1 < parts.len() {
            let Some(&[a, b]) = contacts
                .iter()
                .filter(|&&[a, b]| placed[atoms[a].part] != placed[atoms[b].part])
                .min_by_key(|&&[a, b]| {
                    atoms[a].element == Element::Hydrogen || atoms[b].element == Element::Hydrogen
                })
            else {
                return Err("Connect all reactants with Form pairs before positioning.".into());
            };

            let pair = if placed[atoms[a].part] {
                [a, b]
            } else {
                [b, a]
            };
            placed[atoms[pair[1]].part] = true;
            tree.push(pair);
        }

        let mut clearances = Vec::new();
        for (i, a) in atoms.iter().enumerate() {
            for (j, b) in atoms[..i].iter().enumerate() {
                let mut limit = pocket::clearance(a.element, b.element);
                if a.part == b.part {
                    if a.neighbors.contains(&j)
                        || a.neighbors.iter().any(|n| b.neighbors.contains(n))
                    {
                        continue;
                    }
                    limit = limit.min((original[i] - original[j]).magnitude());
                }
                clearances.push((i, j, limit));
            }
        }

        let mut system = Self {
            original,
            parts,
            contact_sites,
            atoms,
            contacts,
            tree,
            rotors,
            clearances,
            guide: Vec::new(),
        };
        system.product_guide(products);

        Ok(system)
    }

    pub fn guided(&self) -> bool {
        !self.guide.is_empty()
    }

    // Match heavy atoms with separate fragments translated apart. Only use distances
    // within the same product; independent files need not share a coordinate frame.
    fn product_guide(&mut self, products: &[MoleculeCommon]) {
        if products.is_empty()
            || products.iter().any(|m| {
                m.is_2d
                    || m.atoms.len() != m.atom_posits.len()
                    || !m.atom_posits.iter().copied().all(pocket::usable)
            })
        {
            return;
        }

        let separated = |v: Vec3, origin: Vec3, part: usize| {
            v - origin + Vec3::new(part as f64 * 1000., 0., 0.)
        };
        let mut r = Vec::new();
        let mut rows = vec![None; self.atoms.len()];
        for (i, a) in self.atoms.iter().enumerate() {
            if a.element != Element::Hydrogen {
                rows[i] = Some(r.len());
                r.push((
                    a.element,
                    separated(
                        self.original[i],
                        self.original[self.parts[a.part].start],
                        a.part,
                    ),
                ));
            }
        }
        let mut p = Vec::new();
        let mut owner = Vec::new();
        for (part, m) in products.iter().enumerate() {
            for (a, &v) in m.atoms.iter().zip(&m.atom_posits) {
                if a.element != Element::Hydrogen {
                    p.push((a.element, separated(v, m.atom_posits[0], part)));
                    owner.push(part);
                }
            }
        }

        let Some(map) = atom_order::match_atoms(&r, &p).filter(|m| m.proven) else {
            return;
        };
        let mapped = |i: usize| rows[i].map(|j| map.order[j]);

        for &[a, b] in &self.contacts {
            let (Some(x), Some(y)) = (mapped(a), mapped(b)) else {
                continue;
            };
            if owner[x] != owner[y] || (p[x].1 - p[y].1).magnitude() > 1.25 * self.covalent(a, b) {
                continue;
            }

            // Compare local directions on either side of the future bond. The
            // actual bond length in the product is too short for a reactant pose.
            for &i in &self.atoms[a].neighbors {
                for &j in &self.atoms[b].neighbors {
                    if let (Some(u), Some(v)) = (mapped(i), mapped(j))
                        && owner[u] == owner[x]
                        && owner[v] == owner[x]
                    {
                        self.guide.push((
                            i,
                            j,
                            (p[u].1 - p[v].1).magnitude() + self.target(a, b)
                                - (p[x].1 - p[y].1).magnitude(),
                        ));
                    }
                }
            }
        }
    }

    fn covalent(&self, i: usize, j: usize) -> f64 {
        self.atoms[i].element.covalent_radius() + self.atoms[j].element.covalent_radius()
    }

    fn target(&self, i: usize, j: usize) -> f64 {
        let (a, b) = (self.atoms[i].element, self.atoms[j].element);
        let scale = if a == Element::Hydrogen || b == Element::Hydrogen {
            0.81
        } else {
            0.96
        };

        (scale * (pocket::radius(a) + pocket::radius(b))).max(1.45 * self.covalent(i, j))
    }

    fn carbonyl(&self, i: usize) -> Option<usize> {
        let a = &self.atoms[i];
        a.double
            .filter(|&j| a.element == Element::Carbon && self.atoms[j].element == Element::Oxygen)
    }

    // The two faces of a pi bond are distinct approach directions. For a
    // carbonyl, tilt both away from oxygen by 17 degrees (Bürgi–Dunitz).
    fn direction(&self, x: &[Vec3], i: usize, face: f64) -> Vec3 {
        let a = &self.atoms[i];
        let toward = |j: usize| unit(x[j] - x[i]);

        if let Some(j) = a.double
            && let Some(&k) = a.neighbors.iter().find(|&&k| k != j)
        {
            let normal = unit(toward(j).cross(toward(k)));
            if self.carbonyl(i).is_some() {
                return unit(normal * face - toward(j) * 0.306);
            }

            return normal * face;
        }

        // An amine that donates H during attack still approaches along
        // its lone pair. Only use a backside axis for a leaving group.
        if let Some(j) = a.leaving
            && self.atoms[j].element != Element::Hydrogen
        {
            return -toward(j);
        }

        let sum = a
            .neighbors
            .iter()
            .fold(Vec3::new_zero(), |v, &j| v - toward(j));
        if sum.magnitude_squared() < 0.01 {
            return Vec3::new_zero();
        }

        unit(sum)
    }

    fn intact(&self, x: &[Vec3]) -> bool {
        for (i, a) in self.atoms.iter().enumerate() {
            for j in 0..i {
                let r = self.covalent(i, j);
                let d = (x[i] - x[j]).magnitude();
                if a.neighbors.contains(&j) {
                    if d > 1.35 * r || d < 0.6 * r {
                        return false;
                    }
                } else if d < 1.2 * r {
                    return false;
                }
            }

            if let &[j, k, l, m] = a.neighbors.as_slice() {
                let volume = |v: &[Vec3]| (v[j] - v[m]).cross(v[k] - v[m]).dot(v[l] - v[m]);
                let before = volume(&self.original);
                if before.abs() > 0.1 && before * volume(x) <= 0. {
                    return false;
                }
            }
        }

        true
    }

    fn score(&self, x: &[Vec3]) -> Option<f64> {
        let mut cost = 0.;
        for &[i, j] in &self.contacts {
            let delta = x[j] - x[i];
            let d = delta.magnitude();
            if d < 1.36 * self.covalent(i, j) || d > self.target(i, j) + 2.5 {
                return None;
            }

            let transfer = [i, j]
                .iter()
                .any(|&k| self.atoms[k].element == Element::Hydrogen);
            // Proton transfer can accompany addition. Requiring a short
            // hydrogen bond up front competes with the attack direction.
            let weight = if transfer { 0.9 } else { 3. };
            cost += weight * (d - self.target(i, j)).powi(2);
            for (a, dir) in [(i, delta / d), (j, -delta / d)] {
                let alignment = self
                    .direction(x, a, 1.)
                    .dot(dir)
                    .max(self.direction(x, a, -1.).dot(dir));
                let weight = if transfer {
                    0.5
                } else if let Some(o) = self.carbonyl(a) {
                    let cos = unit(x[o] - x[a]).dot(dir);
                    cost += 6. * (cos + 0.292).powi(2);
                    4.
                } else {
                    3.
                };
                cost += weight * (1. - alignment.clamp(-1., 1.));
            }
        }
        for &(i, j, d) in &self.guide {
            cost += 0.15 * ((x[i] - x[j]).magnitude() - d).powi(2);
        }
        for &(i, j, limit) in &self.clearances {
            let d2 = (x[i] - x[j]).magnitude_squared();
            if d2 < limit * limit {
                let overlap = limit - d2.sqrt();
                if overlap > 0.4 {
                    return None;
                }
                cost += 32. * overlap * overlap;
            }
        }

        cost.is_finite().then_some(cost)
    }

    fn candidate(&self, xyz: Vec<Vec3>, penalty: f64, energy: Option<f64>) -> Candidate {
        let distances = self
            .contacts
            .iter()
            .map(|&[a, b]| (xyz[a] - xyz[b]).magnitude())
            .collect();
        let angle = self.contacts.iter().find_map(|&[a, b]| {
            let (i, j) = if self.carbonyl(a).is_some() {
                (a, b)
            } else {
                (b, a)
            };
            let o = self.carbonyl(i)?;

            Some(
                unit(xyz[o] - xyz[i])
                    .dot(unit(xyz[j] - xyz[i]))
                    .clamp(-1., 1.)
                    .acos()
                    .to_degrees(),
            )
        });

        Candidate {
            xyz,
            distances,
            angle,
            penalty,
            energy,
        }
    }

    fn distinct(&self, a: &[Vec3], b: &[Vec3]) -> bool {
        // Poses share the first ligand's frame. Count heavy atoms per ligand
        // so a large fixed molecule cannot mask a small guest's movement.
        self.parts.iter().any(|part| {
            let mut n = 0;
            let mut sum = 0.;
            for i in part.clone() {
                if self.atoms[i].element != Element::Hydrogen {
                    sum += (a[i] - b[i]).magnitude_squared();
                    n += 1;
                }
            }

            sum > n as f64 * 0.75_f64.powi(2)
        })
    }

    fn sample(&self, rng: &mut SmallRng, trial: usize, x: &mut [Vec3]) {
        x.copy_from_slice(&self.original);
        // Include the supplied conformers, then explore acyclic single bonds.
        if !self.rotors.is_empty() && trial % 3 != 0 {
            let h = &self.rotors[rng.random_range(0..self.rotors.len())];
            let [a, b] = h.axis;
            let axis = unit(x[b] - x[a]);

            if axis.magnitude_squared() > 0. {
                let angle = [PI, TAU / 3., -TAU / 3.][rng.random_range(0..3)];
                let q = Quaternion::from_axis_angle(axis, angle);
                for &i in &h.moving {
                    x[i] = x[a] + q.rotate_vec(x[i] - x[a]);
                }
            }
        }

        for &[a, b] in &self.tree {
            let mut approach = |i| {
                let face = if rng.random::<bool>() { 1. } else { -1. };
                let axis = self.direction(x, i, face);
                let z = rng.random_range(-1.0_f64..1.);
                let r = (1. - z * z).sqrt();
                let theta = rng.random_range(0.0..TAU);
                let offset = Vec3::new(r * theta.cos(), r * theta.sin(), z);
                if trial % 5 == 0 || axis.magnitude_squared() < 0.01 {
                    return offset;
                }

                unit(axis + offset * rng.random_range(0.0..0.8))
            };

            let dir = approach(a);
            let other = approach(b);
            let zero = Vec3::new_zero();
            let align = axis_rotation(&[zero, other], &[zero, -dir]);
            let q = Quaternion::from_axis_angle(dir, rng.random_range(0.0..TAU)) * align;
            let origin = x[b];
            let target = x[a] + dir * (self.target(a, b) + rng.random_range(-0.12..0.32));

            for i in self.parts[self.atoms[b].part].clone() {
                x[i] = target + q.rotate_vec(x[i] - origin);
            }
        }
    }

    pub fn search(&self, control: &RunControl) -> Result<Vec<Candidate>, String> {
        let mut rng = SmallRng::seed_from_u64(1904);
        let mut x = self.original.clone();
        let mut best: Vec<Candidate> = Vec::new();
        let trials = (12_000_000 / self.clearances.len().max(1)).clamp(800, 16_000);

        for trial in 0..trials {
            if control.is_abort_requested() {
                return Err("Positioning cancelled.".into());
            }
            self.sample(&mut rng, trial, &mut x);
            let Some(cost) = self.score(&x) else { continue };
            let index = best.partition_point(|p| p.penalty <= cost);
            if index >= KEEP
                || best[..index].iter().any(|p| !self.distinct(&p.xyz, &x))
                || !self.intact(&x)
            {
                continue;
            }

            best.retain(|p| self.distinct(&p.xyz, &x));
            best.insert(index, self.candidate(x.clone(), cost, None));
            best.truncate(KEEP);
        }
        if best.is_empty() {
            return Err(
                "No clash-free approach found. Check the selected pairs and conformers.".into(),
            );
        }

        Ok(best)
    }
}

fn unit(v: Vec3) -> Vec3 {
    if v.magnitude_squared() < 1e-12 {
        return Vec3::new_zero();
    }

    v.to_normalized()
}
