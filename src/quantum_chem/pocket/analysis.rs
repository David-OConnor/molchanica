//! Checks shared by new runs and archive replay.

use std::{fs, io, path::Path};

use bio_files::orca::output;
use lin_alg::f64::Vec3;

use super::{Atoms, Model, Settings, validate};
use crate::quantum_chem::{KCAL_PER_HARTREE, orca};

pub(super) fn geometry(path: &Path, model: &Model) -> io::Result<Atoms> {
    let text = fs::read_to_string(path)
        .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
    let mut lines = text.lines();
    let count = lines.next().and_then(|s| s.trim().parse::<usize>().ok());
    lines.next();
    let body = lines.collect::<Vec<_>>().join("\n");
    let atoms =
        orca::geometry_atoms(&body).ok_or_else(|| io::Error::other("Invalid XYZ geometry."))?;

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

pub(super) struct Profile {
    pub energies: Vec<f64>,
    pub jump: Option<usize>,
}

pub(super) fn scan(
    dir: &Path,
    text: &str,
    model: &Model,
    s: &Settings,
    start: &[f64],
) -> io::Result<Profile> {
    let rows = output::relaxed_scan(dir, "input", text)
        .ok_or_else(|| io::Error::other("Missing actual scan energies."))?;
    validate(rows.len() == s.steps as usize, "Incomplete energy scan.")?;

    let mut energies = Vec::new();
    let mut previous: Option<Atoms> = None;
    let mut jump = None;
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

        if let Some(last) = &previous
            && jump.is_none()
        {
            // Pair distances are invariant to rotation and translation of the solute.
            for a in model.first_ligand..xyz.len() {
                if (model.first_ligand..a).any(|b| {
                    !model.pairs.contains(&[b, a])
                        && ((last[a].1 - last[b].1).magnitude() - (xyz[a].1 - xyz[b].1).magnitude())
                            .abs()
                            > 1.
                }) {
                    jump = Some(i + 1);
                    break;
                }
            }
        }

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

    Ok(Profile { energies, jump })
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

fn section<'a>(hess: &'a str, name: &str) -> io::Result<std::str::Lines<'a>> {
    let (_, rest) = hess
        .split_once(name)
        .ok_or_else(|| io::Error::other(format!("Missing {name}.")))?;

    Ok(rest.split('$').next().unwrap_or_default().trim().lines())
}

fn numbers(line: Option<&str>) -> io::Result<Vec<f64>> {
    line.unwrap_or_default()
        .split_whitespace()
        .map(|v| {
            v.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| io::Error::other("Invalid Hessian value."))
        })
        .collect()
}

/// Read one column of ORCA's block-formatted normal mode matrix.
fn mode_column(hess: &str, dim: usize, index: usize) -> io::Result<Vec<f64>> {
    let mut lines = section(hess, "$normal_modes")?;
    validate(
        numbers(lines.next())? == [dim as f64, dim as f64],
        "Hessian dimensions disagree.",
    )?;

    while let Some(header) = lines.next() {
        let cols = numbers(Some(header))?;
        if let Some(col) = cols.iter().position(|&v| v == index as f64) {
            let mut vector = Vec::with_capacity(dim);
            for i in 0..dim {
                let row = numbers(lines.next())?;
                validate(
                    row.len() == cols.len() + 1 && row[0] == i as f64,
                    "Malformed normal mode.",
                )?;
                vector.push(row[col + 1]);
            }

            return Ok(vector);
        }

        lines.nth(dim - 1);
    }

    Err(io::Error::other("Missing imaginary mode vector."))
}

pub(super) fn displacements(
    dir: &Path,
    text: &str,
    model: &Model,
    s: &Settings,
    ts: &Atoms,
) -> io::Result<(f64, [Atoms; 2])> {
    let hess = fs::read_to_string(dir.join("input.hess"))?;
    let mut rows = section(&hess, "$atoms")?;
    let n = rows
        .next()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or_default();
    validate(
        n >= model.active.len() && n <= ts.len(),
        "Hessian does not cover the movable atoms.",
    )?;

    let mut map = Vec::new();
    let mut seen = vec![false; ts.len()];

    // Partial Hessians also include fixed neighbors. Match the final geometry in bohr.
    for row in rows {
        let mut fields = row.split_whitespace();
        let el = fields.next().unwrap_or_default();
        let coords = numbers(Some(&fields.collect::<Vec<_>>().join(" ")))?;
        validate(coords.len() == 4, "Malformed Hessian atom.")?;
        let pos = Vec3::new(coords[1], coords[2], coords[3]) * 0.529177210903;
        let mut matches = ts.iter().enumerate().filter(|(_, (e, p))| {
            (*p - pos).magnitude_squared() < 1e-8 && e.to_letter().eq_ignore_ascii_case(el)
        });
        let (i, _) = matches
            .next()
            .ok_or_else(|| io::Error::other("Hessian does not match the final TS."))?;
        validate(
            matches.next().is_none() && !seen[i],
            "Ambiguous Hessian atom mapping.",
        )?;
        seen[i] = true;
        map.push(i);
    }

    validate(
        map.len() == n && model.active.iter().all(|&i| seen[i]),
        "Incomplete Hessian atom map.",
    )?;

    let mut frequencies = section(&hess, "$vibrational_frequencies")?;
    validate(
        numbers(frequencies.next())? == [(3 * n) as f64],
        "Unexpected frequency count.",
    )?;
    let mut imaginary = Vec::new();
    for i in 0..3 * n {
        let f = numbers(frequencies.next())?;
        validate(
            f.len() == 2 && f[0] == i as f64,
            "Incomplete frequency list.",
        )?;
        if f[1] < -0.01 {
            imaginary.push((i, f[1]));
        }
    }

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

    let vector = mode_column(&hess, 3 * n, index)?;
    let mut plus = ts.clone();
    let mut minus = ts.clone();
    for (j, &i) in map.iter().enumerate() {
        if model.active.contains(&i) {
            let delta = Vec3::new(vector[j * 3], vector[j * 3 + 1], vector[j * 3 + 2]) * 0.2;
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
        let d = (xyz[a].1 - xyz[b].1).magnitude() / r;
        validate(d < 1.2 || d > 1.35, "Ambiguous endpoint bond distance.")?;
        let formed = (d < 1.2) == change.forming;
        validate(
            product.is_none_or(|p| p == formed),
            "Only some of the requested changes occurred.",
        )?;
        product = Some(formed);
    }

    for a in model.first_ligand..xyz.len() {
        for b in 0..a {
            if model.pairs.contains(&[b, a]) {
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
