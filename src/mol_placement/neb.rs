//! NEB product placement and initial path geometry.

use std::{cmp::Reverse, ops::Range};

use lin_alg::f64::Vec3;
use na_seq::Element;

use super::{RigidFit, pocket::radius};

fn parts(sizes: &[usize]) -> impl Iterator<Item = Range<usize>> {
    let mut start = 0;

    sizes.iter().map(move |&size| {
        let range = start..start + size;
        start += size;

        range
    })
}

/// Fit on matched sites only, moving all atoms in the same molecule together.
pub(crate) fn fit_parts(positions: &mut [Vec3], targets: &[Option<Vec3>], sizes: &[usize]) {
    for part in parts(sizes) {
        let (mobile, reference): (Vec<_>, Vec<_>) = part
            .clone()
            .filter_map(|i| Some((positions[i], targets[i]?)))
            .unzip();
        if mobile.is_empty() {
            continue;
        }

        let fit = RigidFit::new(&mobile, &reference);
        for p in &mut positions[part] {
            *p = fit.apply(*p);
        }
    }
}

/// Keep larger fragments fixed. For each smaller one, find a short translation
/// that clears all previously placed atoms without changing any internal distances.
pub(crate) fn arrange(
    reactant: &[(Element, Vec3)],
    product: &[(Element, Vec3)],
    sizes: &[usize],
    order: &[usize],
) -> Vec<(Element, Vec3)> {
    let mut positions: Vec<_> = product.iter().map(|a| a.1).collect();
    let mut targets = vec![None; product.len()];
    for (i, &j) in order.iter().enumerate() {
        targets[j] = Some(reactant[i].1);
    }

    fit_parts(&mut positions, &targets, sizes);

    let mut fragments: Vec<_> = parts(sizes).collect();
    fragments.sort_by_key(|part| Reverse(part.len()));
    let mut placed: Vec<usize> = Vec::new();

    for part in fragments {
        let mut contacts = Vec::new();
        for i in part.clone() {
            for &j in &placed {
                let a = product[i].0;
                let b = product[j].0;
                let clearance = (0.77 * (radius(a) + radius(b))).max(bond_cutoff(a, b) + 0.1);

                contacts.push((positions[i] - positions[j], clearance));
            }
        }

        let shift = clear_contacts(&contacts);
        for i in part {
            positions[i] += shift;
            placed.push(i);
        }
    }

    order
        .iter()
        .map(|&j| (product[j].0, positions[j]))
        .collect()
}

/// Each contact excludes a sphere of translations. Find the first gap on each sampled ray.
fn clear_contacts(contacts: &[(Vec3, f64)]) -> Vec3 {
    if contacts.iter().all(|(v, r)| v.magnitude_squared() >= r * r) {
        return Vec3::new_zero();
    }

    let mut best = f64::INFINITY;
    let mut shift = Vec3::new_zero();
    let mut intervals = Vec::new();

    const DIRECTIONS: usize = 96;
    for i in 0..DIRECTIONS {
        let z = 1. - (2 * i + 1) as f64 / DIRECTIONS as f64;
        let r = (1. - z * z).sqrt();
        let (sin, cos) = (i as f64 * 2.399963229728653).sin_cos();
        let dir = Vec3::new(r * cos, r * sin, z);

        intervals.clear();
        for &(v, limit) in contacts {
            let projection = -dir.dot(v);
            let disc = projection * projection + limit * limit - v.magnitude_squared();
            if disc > 0. {
                let half = disc.sqrt();
                if projection + half > 0. && projection - half < best {
                    intervals.push((projection - half, projection + half));
                }
            }
        }

        intervals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut distance: f64 = 0.;
        for &(lo, hi) in &intervals {
            if lo > distance {
                break;
            }

            distance = distance.max(hi + 0.001);
        }

        if distance < best {
            best = distance;
            shift = dir * distance;
        }
    }

    shift
}

/// Distance threshold shared with endpoint matching.
pub(crate) fn bond_cutoff(a: Element, b: Element) -> f64 {
    1.2 * (a.covalent_radius() + b.covalent_radius())
}

/// One connected exchange of partners. Avoid imposing concerted motion on unrelated edits.
fn coupled(edits: &[(usize, usize, bool)]) -> bool {
    if !(2..=4).contains(&edits.len()) || edits.iter().all(|e| e.2 == edits[0].2) {
        return false;
    }

    // Each atom can gain and lose at most one partner.
    let mut forming = Vec::new();
    let mut breaking = Vec::new();
    for &(i, j, form) in edits {
        let group = if form { &mut forming } else { &mut breaking };
        if group.contains(&i) || group.contains(&j) {
            return false;
        }

        group.extend([i, j]);
    }

    let mut connected = vec![edits[0].0];
    let mut pending = edits.to_vec();
    while let Some(k) = pending
        .iter()
        .position(|(i, j, _)| connected.contains(i) || connected.contains(j))
    {
        let (i, j, _) = pending.swap_remove(k);
        connected.extend([i, j]);
    }

    pending.is_empty()
}

/// Signed volume of the four normalized neighbor directions.
pub(crate) fn orientation(center: Vec3, group: [Vec3; 4]) -> f64 {
    let vectors = group.map(|p| p - center);
    if vectors.iter().any(|v| v.magnitude_squared() < 1e-12) {
        return 0.;
    }

    let [a, b, c, d] = vectors.map(|v| v.to_normalized());

    (a - d).cross(b - d).dot(c - d)
}

/// Build an interpolation waypoint in reactant row order. Distance projections keep the
/// scaffold intact while both the incoming and departing partners are in contact.
pub(crate) fn reaction_guide(
    reactant: &[(Element, Vec3)],
    product: &[(Element, Vec3)],
    edits: &[(usize, usize, bool)],
) -> Option<Vec<(Element, Vec3)>> {
    if !coupled(edits)
        || reactant.len() != product.len()
        || reactant.iter().zip(product).any(|(a, b)| a.0 != b.0)
    {
        return None;
    }

    let n = reactant.len();
    let mut neighbors = vec![Vec::new(); n];
    let mut contacts = Vec::new();
    let mut bonds = Vec::new();
    let mut changing = Vec::new();
    let mut angles = Vec::new();

    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = (reactant[i].0, reactant[j].0);
            let dr = (reactant[i].1 - reactant[j].1).magnitude();
            let dp = (product[i].1 - product[j].1).magnitude();
            let cutoff = bond_cutoff(a, b);
            if !dr.is_finite() || !dp.is_finite() || dr.min(dp) < 0.5 * cutoff {
                return None;
            }

            let (before, after) = (dr < cutoff, dp < cutoff);
            if before != after {
                if !edits.contains(&(i, j, after)) {
                    return None;
                }

                // Partial bonds are longer than their bonded endpoint. Allow more
                // stretch for a hydrogen shared between donor and acceptor.
                let stretch = if [a, b].contains(&Element::Hydrogen) {
                    1.25
                } else {
                    1.2
                };
                changing.push((i, j, dr.min(dp) * stretch));
            } else if before {
                bonds.push((i, j, (dr + dp) * 0.5));
                neighbors[i].push(j);
                neighbors[j].push(i);
            } else {
                let limit = (0.68 * (radius(a) + radius(b)))
                    .max(cutoff + 0.08)
                    .min(dr)
                    .min(dp);
                contacts.push((i, j, limit));
            }
        }
    }

    if changing.len() != edits.len() || neighbors.iter().any(|group| group.len() > 6) {
        return None;
    }

    // Preserve angles between unchanged bonds via their 1–3 distances.
    for group in &neighbors {
        for (k, &i) in group.iter().enumerate() {
            for &j in &group[..k] {
                let dr = (reactant[i].1 - reactant[j].1).magnitude();
                let dp = (product[i].1 - product[j].1).magnitude();
                angles.push((i, j, (dr + dp) * 0.5));
            }
        }
    }

    // Project the softer angle and clearance targets first. End each pass by restoring bonds.
    let mut x: Vec<_> = reactant.iter().map(|atom| atom.1).collect();
    for _ in 0..160 {
        let mut project = |(i, j, d): (usize, usize, f64), weight: f64, minimum: bool| {
            let delta = x[i] - x[j];
            let d2 = delta.magnitude_squared();
            if d2 < 1e-12 || (minimum && d2 >= d * d) {
                return;
            }

            let step = delta * (0.5 * weight * (d / d2.sqrt() - 1.)).clamp(-0.1, 0.1);
            x[i] += step;
            x[j] -= step;
        };

        for &pair in &contacts {
            project(pair, 0.6, true);
        }
        for &pair in &angles {
            project(pair, 0.45, false);
        }
        for &pair in &changing {
            project(pair, 0.85, false);
        }
        for &pair in &bonds {
            project(pair, 1., false);
        }
    }

    for (i, group) in neighbors.iter().enumerate() {
        if let &[a, b, c, d] = group.as_slice() {
            let before = orientation(reactant[i].1, [a, b, c, d].map(|j| reactant[j].1));
            let after = orientation(x[i], [a, b, c, d].map(|j| x[j]));
            if before.abs() > 0.1 && before * after <= 0. {
                return None;
            }
        }
    }

    let distance = |i: usize, j: usize| (x[i] - x[j]).magnitude();
    if x.iter().any(|p| !p.magnitude_squared().is_finite())
        || bonds
            .iter()
            .any(|&(i, j, d)| (distance(i, j) - d).abs() > 0.08)
        || angles
            .iter()
            .any(|&(i, j, d)| (distance(i, j) - d).abs() > 0.20)
        || changing
            .iter()
            .any(|&(i, j, d)| (distance(i, j) - d).abs() > 0.15)
        || contacts.iter().any(|&(i, j, d)| {
            distance(i, j) < (d - 0.07).max(bond_cutoff(reactant[i].0, reactant[j].0))
        })
    {
        return None;
    }

    Some(
        reactant
            .iter()
            .zip(x)
            .map(|(atom, p)| (atom.0, p))
            .collect(),
    )
}
