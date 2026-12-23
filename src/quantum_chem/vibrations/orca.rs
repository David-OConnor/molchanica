use std::{
    io,
    path::{Path, PathBuf},
};

use bio_files::orca::output::{
    hessian::{Hess, HessAtom, matrix_block},
    index::{Output, Spectrum},
};
use lin_alg::f64::Vec3;

use super::{Analysis, Atom, FullGeometry, Mode, mode, vector};

impl From<&HessAtom> for Atom {
    fn from(a: &HessAtom) -> Self {
        Atom::new(&a.label, a.pos, a.mass)
    }
}

pub(super) fn from_hess(hess: Hess, path: &Path) -> io::Result<Analysis> {
    let ir = hess.intensities();
    let modes = hess
        .normal_modes()?
        .into_iter()
        .enumerate()
        .map(|(i, v)| mode(i, hess.frequencies[i], ir[i], v))
        .collect();
    let atoms = hess.atoms.iter().map(Atom::from).collect();
    let mut analysis = Analysis::new(path, atoms, modes, hess.hessian()?)?;
    analysis.full = FullGeometry::load(path, &hess.atoms).ok().flatten();

    Ok(analysis)
}

fn align(hess: &mut Hess, spec: &Spectrum, atoms: &[Atom]) -> bool {
    let frequencies = hess
        .frequencies
        .iter()
        .enumerate()
        .filter(|(_, f)| f.abs() >= 0.005);
    let mut printed = spec.modes.iter();
    for (i, f) in frequencies {
        let Some(m) = printed.next() else {
            return false;
        };
        if m.data.mode != i || (m.data.frequency_cm1 - f).abs() > 0.006 {
            return false;
        }
    }
    if printed.next().is_some() {
        return false;
    }

    // Partial Hessians can include fixed neighbors absent from the QM coordinates.
    if atoms.is_empty() || (spec.partial && hess.atoms.len() != atoms.len()) {
        return true;
    }

    // Analytic Hessians can be translated to the center of mass.
    let shift = atoms[0].pos - hess.atoms[0].pos;
    if hess.atoms.len() != atoms.len()
        || !hess.atoms.iter().zip(atoms).all(|(a, b)| {
            a.label.eq_ignore_ascii_case(&b.label)
                && (a.pos + shift - b.pos).magnitude_squared() < 1e-8
        })
    {
        return false;
    }

    for atom in &mut hess.atoms {
        atom.pos += shift;
    }

    true
}

fn coordinates(text: &str) -> io::Result<Vec<Atom>> {
    let Some((_, table)) = text.rsplit_once("CARTESIAN COORDINATES (ANG") else {
        return Ok(Vec::new());
    };

    let mut atoms = Vec::new();
    for row in table
        .lines()
        .skip(1)
        .skip_while(|s| s.trim().is_empty() || s.trim().starts_with('-'))
    {
        if row.trim().is_empty() || row.trim().starts_with('-') {
            break;
        }

        let fields: Vec<_> = row.split_whitespace().collect();
        if fields.len() != 4 {
            return Err(io::Error::other("Invalid coordinate table."));
        }
        atoms.push(Atom::new(fields[0], vector(&fields[1..])?, None));
    }

    Ok(atoms)
}

fn printed_modes(out: &Output, spec: &Spectrum, n: usize) -> io::Result<Vec<Mode>> {
    if n == 0 || spec.modes.iter().any(|m| m.data.mode >= 3 * n) {
        return Err(io::Error::other(
            "The printed coordinates do not cover this mode matrix. Open the matching .hess file.",
        ));
    }

    let mut modes = Vec::new();
    for group in spec.modes.chunk_by(|a, b| a.vectors == b.vectors) {
        let header = group[0].vectors.ok_or_else(|| {
            io::Error::other("No displacement columns. Open the matching .hess file.")
        })?;
        let ids: Vec<_> = out
            .line(header)
            .split_whitespace()
            .map(|v| {
                v.parse::<usize>()
                    .map_err(|_| io::Error::other("Invalid mode index."))
            })
            .collect::<io::Result<_>>()?;
        let mut rows = out.raw(header + 1..out.line_count()).lines();
        let columns = matrix_block(&mut rows, ids.len(), 3 * n)?;
        if rows.next().is_some_and(|row| {
            row.split_whitespace()
                .next()
                .and_then(|v| v.parse::<usize>().ok())
                == Some(3 * n)
                && row.contains('.')
        }) {
            return Err(io::Error::other(
                "This mode has more rows than the geometry. Open the matching .hess file.",
            ));
        }

        for m in group {
            let col = ids
                .iter()
                .position(|&id| id == m.data.mode)
                .ok_or_else(|| io::Error::other("Missing mode column."))?;

            modes.push(Mode {
                data: m.data.clone(),
                direction: columns[col]
                    .chunks_exact(3)
                    .map(|v| Vec3::new(v[0], v[1], v[2]))
                    .collect(),
            });
        }
    }

    Ok(modes)
}

const STORED: &str = "Actual Hessian File stored as ";

/// OptTS can write numbered Hessians without printing their modes.
pub(crate) fn companion_files(path: &Path, out: &Output) -> Vec<PathBuf> {
    let end = out.spectra.first().map_or(out.line_count(), |s| s.line);
    let mut files = Vec::new();
    for name in out
        .raw(0..end)
        .lines()
        .filter_map(|s| s.trim().strip_prefix(STORED))
    {
        if let Some(name) = Path::new(name.trim()).file_name()
            && Path::new(name).extension().is_some_and(|ext| ext == "hess")
        {
            let file = path.with_file_name(name);
            if file.is_file() {
                files.push(file);
            }
        }
    }
    if !out.spectra.is_empty() || !files.is_empty() {
        return files;
    }

    // Short logs can lack even the file announcements.
    let mut i = 1;
    loop {
        let file = path.with_extension(format!("{i:03}.hess"));
        if !file.is_file() {
            break;
        }
        files.push(file);
        i += 1;
    }
    if files.is_empty() {
        files.extend(
            ["hess", "g98.out"]
                .map(|ext| path.with_extension(ext))
                .into_iter()
                .filter(|p| p.is_file()),
        );
    }

    let cart = path.with_extension("carthess");
    if files.is_empty() && cart.is_file() {
        files.push(cart);
    }

    files
}

pub(super) fn from_output(path: &Path, out: &Output, i: usize) -> io::Result<Analysis> {
    let spec = &out.spectra[i];
    let start = if i == 0 { 0 } else { out.spectra[i - 1].line };
    let end = out.spectra.get(i + 1).map_or(out.line_count(), |s| s.line);
    let atoms = coordinates(out.raw(start..spec.line));
    let mut candidates = Vec::new();
    if let Some(name) = out
        .raw(spec.line..end)
        .lines()
        .find_map(|line| line.trim().strip_prefix(STORED))
        .and_then(|s| Path::new(s.trim()).file_name())
        && Path::new(name).extension().is_some_and(|e| e == "hess")
    {
        candidates.push(path.with_file_name(name));
    }
    if i + 1 == out.spectra.len() {
        candidates.push(path.with_extension("hess"));
    }
    candidates.push(path.with_extension(format!("{:03}.hess", i + 1)));
    candidates.dedup();

    for file in candidates {
        if let Ok(mut hess) = Hess::load(&file)
            && align(&mut hess, spec, atoms.as_deref().unwrap_or_default())
            && let Ok(mut analysis) = from_hess(hess, &file)
        {
            for mode in &mut analysis.modes {
                if mode.data.ir_intensity_km_mol.is_none()
                    && let Ok(i) = spec
                        .modes
                        .binary_search_by_key(&mode.data.mode, |m| m.data.mode)
                {
                    mode.data.ir_intensity_km_mol = spec.modes[i].data.ir_intensity_km_mol;
                }
            }

            return Ok(analysis);
        }
    }

    let result = atoms.and_then(|atoms| {
        let modes = printed_modes(out, spec, atoms.len())?;

        Analysis::new(path, atoms, modes, None)
    });
    match result {
        Ok(a) => Ok(a),
        Err(e) => {
            let modes = spec
                .modes
                .iter()
                .map(|m| Mode {
                    data: m.data.clone(),
                    direction: Vec::new(),
                })
                .collect();
            let mut analysis = Analysis::new(path, Vec::new(), modes, None)?;
            analysis.warning = Some(e.to_string());

            Ok(analysis)
        }
    }
}
