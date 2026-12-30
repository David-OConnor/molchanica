//! Check new and reopened pocket calculations.

use std::{fs, io, path::Path};

use bio_files::orca::output::{
    self,
    hessian::{Hess, atom_map},
};

use super::{
    Atoms, Model, Settings,
    connectivity::{self, Observations, Tracker},
    validate,
};
use crate::quantum_chem::{KCAL_PER_HARTREE, input_geometry, orca};

pub(super) fn geometry(path: &Path, model: &Model) -> io::Result<Atoms> {
    let text = fs::read_to_string(path)
        .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
    let mut lines = text.lines();
    let count = lines.next().and_then(|s| s.trim().parse::<usize>().ok());
    lines.next();
    let body = lines.collect::<Vec<_>>().join("\n");
    let atoms = input_geometry::geometry_atoms(&body)
        .ok_or_else(|| io::Error::other("Invalid XYZ geometry."))?;

    validate(
        count == Some(atoms.len())
            && atoms.len() == model.atoms.len()
            && atoms
                .iter()
                .zip(&model.atoms)
                .all(|((e, p), (expected, _))| e == expected && p.magnitude_squared().is_finite()),
        "Full XYZ geometry has missing, reordered or invalid atoms.",
    )?;

    Ok(atoms)
}

pub(super) fn close(a: &Atoms, b: &Atoms, tolerance: f64) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|((e, p), (f, q))| {
            e == f && (*p - *q).magnitude_squared() <= tolerance * tolerance
        })
}

pub(super) fn energy(text: &str, water: bool, expected: usize) -> io::Result<f64> {
    validate(
        output::terminated_normally(text),
        "ORCA did not terminate normally.",
    )?;
    validate(
        text.matches("THE OPTIMIZATION HAS CONVERGED").count() == expected
            && !text.contains("The optimization did not converge")
            && !text.contains("The TS optimization did not converge"),
        "One or more optimizations did not converge.",
    )?;

    let result = if water {
        output::final_energy(text)
    } else {
        orca::qmmm_energy(text)
    };

    result
        .filter(|e| e.is_finite())
        .ok_or_else(|| io::Error::other("Missing final energy for this model."))
}

/// Checked energies and geometry changes for all frames.
pub(super) struct Profile {
    pub energies: Vec<f64>,
    pub observations: Observations,
}

pub(super) fn scan(
    dir: &Path,
    text: &str,
    model: &Model,
    s: &Settings,
    relaxed: &Atoms,
) -> io::Result<Profile> {
    let rows = output::relaxed_scan(dir, "input", text)
        .ok_or_else(|| io::Error::other("Missing actual scan energies."))?;
    validate(rows.len() == s.steps as usize, "Incomplete energy scan.")?;

    let mut energies = Vec::new();
    let mut previous: Option<Atoms> = None;
    let start = model.distances(relaxed);
    let mut observations = Observations::default();
    let mut tracker = Tracker::default();
    for (i, row) in rows.iter().enumerate() {
        validate(
            row.len() == start.len() + 1 && row.iter().all(|v| v.is_finite()),
            "Malformed scan table.",
        )?;

        let xyz = geometry(&dir.join(format!("input.{:03}.xyz", i + 1)), model)?;
        validate(
            xyz.iter()
                .zip(&model.atoms)
                .enumerate()
                .all(|(i, ((_, p), (_, q)))| {
                    model.active.contains(&i) || (*p - *q).magnitude_squared() < 1e-8
                }),
            "Fixed atoms moved during the scan.",
        )?;

        tracker.observe(
            model,
            previous.as_ref().unwrap_or(relaxed),
            &xyz,
            1,
            Some(i + 1),
            &mut observations,
        );

        for (j, d) in model.distances(&xyz).into_iter().enumerate() {
            let target =
                start[j] + (s.changes[j].end - start[j]) * i as f64 / (rows.len() - 1) as f64;
            validate(
                (d - row[j]).abs() < 0.01 && (target - row[j]).abs() < 0.002,
                "Scan frames disagree with the requested path.",
            )?;
        }
        energies.push(row[start.len()]);
        previous = Some(xyz);
    }

    Ok(Profile {
        energies,
        observations,
    })
}

pub(super) fn peak(energies: &[f64], choice: Option<usize>) -> io::Result<usize> {
    if let Some(frame) = choice {
        validate(
            frame > 1 && frame < energies.len(),
            "Choose an interior scan frame.",
        )?;

        return Ok(frame);
    }

    let i = energies
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    validate(
        i > 0 && i + 1 < energies.len(),
        "Scan peaks at an endpoint. Review the range.",
    )?;
    for j in 1..energies.len() - 1 {
        if i.abs_diff(j) < 2 || energies[j] < energies[j - 1] || energies[j] < energies[j + 1] {
            continue;
        }

        let valley = energies[i.min(j)..=i.max(j)]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        validate(
            (energies[j] - valley) * KCAL_PER_HARTREE < 0.5,
            "Multiple scan peaks. Select a frame after reviewing the profile.",
        )?;
    }

    Ok(i + 1)
}

pub(super) fn displacements(
    dir: &Path,
    text: &str,
    model: &Model,
    s: &Settings,
    ts: &Atoms,
) -> io::Result<(f64, [Atoms; 2])> {
    let hess = Hess::load(&dir.join("input.hess"))?;
    let n = hess.atoms.len();
    validate(
        n >= model.active.len() && n <= ts.len(),
        "Hessian does not cover the movable atoms.",
    )?;

    let map = atom_map(&hess.atoms, ts)?;
    validate(
        model.active.iter().all(|i| map.contains(i)),
        "Incomplete Hessian atom map.",
    )?;

    let imaginary: Vec<_> = hess
        .frequencies
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, frequency)| frequency < -0.01)
        .collect();

    let &[(index, frequency)] = imaginary.as_slice() else {
        return Err(io::Error::other(format!(
            "Found {} imaginary modes. Inspect the TS.",
            imaginary.len()
        )));
    };

    let printed = output::vibrational_modes(text).unwrap_or_default();
    validate(
        printed
            .iter()
            .any(|v| v.mode == index && (v.frequency_cm1 - frequency).abs() < 0.1),
        "Final mode disagrees with the output.",
    )?;
    validate(
        frequency < -30.,
        "Very soft imaginary mode. Inspect the proposed saddle.",
    )?;

    let vector = hess.mode_column(index)?;
    let mut plus = ts.clone();
    let mut minus = ts.clone();
    for (j, &i) in map.iter().enumerate() {
        if model.active.contains(&i) {
            let delta = vector[j] * 0.2;
            plus[i].1 += delta;
            minus[i].1 -= delta;
        }
    }

    let mut direction = 0.;
    for ((a, b), change) in model
        .distances(&plus)
        .iter()
        .zip(model.distances(&minus))
        .zip(&s.changes)
    {
        let motion = if change.forming { b - a } else { a - b };
        validate(
            motion.abs() > 0.005 && motion * direction >= 0.,
            "The imaginary mode does not follow the selected bond changes.",
        )?;
        direction = motion;
    }

    let branches = if direction > 0. {
        [minus, plus]
    } else {
        [plus, minus]
    };

    Ok((frequency, branches))
}

/// Compare distance-based connectivity, without inferring formal bond orders.
pub(super) fn endpoint(model: &Model, s: &Settings, xyz: &Atoms) -> io::Result<bool> {
    let mut product = None;
    for (&[a, b], change) in model.pairs.iter().zip(&s.changes) {
        let r = xyz[a].0.covalent_radius() + xyz[b].0.covalent_radius();
        let present = connectivity::bonded((xyz[a].1 - xyz[b].1).magnitude(), r)
            .ok_or_else(|| io::Error::other("Ambiguous endpoint bond distance."))?;
        let formed = present == change.forming;
        validate(
            product.is_none_or(|p| p == formed),
            "Only some of the requested changes occurred.",
        )?;
        product = Some(formed);
    }

    for (&[a, b], rule) in model.rule_pairs.iter().zip(&s.connectivity) {
        let r = xyz[a].0.covalent_radius() + xyz[b].0.covalent_radius();
        let present =
            connectivity::bonded((xyz[a].1 - xyz[b].1).magnitude(), r).ok_or_else(|| {
                io::Error::other(format!("Ambiguous connectivity at rows {a} and {b}."))
            })?;
        if rule.required && (present == rule.forming) != (product == Some(true)) {
            return Err(io::Error::other(format!(
                "Expected bond change at rows {a} and {b} disagrees with the endpoint. Review connectivity."
            )));
        }
    }

    for a in model.first_ligand..xyz.len() {
        for b in 0..a {
            if model.pairs.contains(&[b, a]) || model.rule_pairs.contains(&[b, a]) {
                continue;
            }

            let r = xyz[a].0.covalent_radius() + xyz[b].0.covalent_radius();
            let initial = (model.atoms[a].1 - model.atoms[b].1).magnitude() / r;
            let final_d = (xyz[a].1 - xyz[b].1).magnitude() / r;
            if (initial < 1.2 && final_d > 1.35) || (initial > 1.35 && final_d < 1.2) {
                return Err(io::Error::other(format!(
                    "Unexpected connectivity change at rows {b} and {a}. Inspect the endpoint."
                )));
            }
        }
    }

    Ok(product == Some(true))
}
