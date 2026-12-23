//! xTB's Gaussian 98 frequency export.

use std::{io, path::Path};

use hartree::core::Element;

use super::{Analysis, Atom, mode, number, vector};

pub(super) fn parse(path: &Path, text: &str) -> io::Result<Analysis> {
    fn invalid() -> io::Error {
        io::Error::other("Incomplete Gaussian 98 geometry or normal modes.")
    }

    fn values(row: &str) -> io::Result<Vec<f64>> {
        let (_, data) = row.split_once("--").ok_or_else(invalid)?;

        data.split_whitespace().map(number).collect()
    }

    let (_, table) = text.rsplit_once("orientation:").ok_or_else(invalid)?;
    let mut lines = table.lines().skip(1);
    let mut atoms = Vec::new();
    for row in lines.by_ref() {
        let fields: Vec<_> = row.split_whitespace().collect();
        if fields
            .first()
            .and_then(|s| s.parse::<usize>().ok())
            .is_none()
        {
            if !atoms.is_empty() {
                break;
            }
            continue;
        }
        if fields.len() != 6 || fields[0].parse().ok() != Some(atoms.len() + 1) {
            return Err(invalid());
        }

        let el =
            Element::from_z(fields[1].parse().map_err(|_| invalid())?).map_err(|_| invalid())?;
        atoms.push(Atom::new(el.symbol(), vector(&fields[3..])?, None));
    }
    if atoms.is_empty() {
        return Err(invalid());
    }

    let mut modes = Vec::new();
    while let Some(header) = lines.find(|s| s.trim_start().starts_with("Frequencies --")) {
        let freq = values(header)?;
        let mut ir = Vec::new();
        loop {
            let row = lines.next().ok_or_else(invalid)?.trim();
            if row.starts_with("Atom") && row.contains("AN") {
                break;
            }
            if row.starts_with("IR Inten") {
                ir = values(row)?;
            }
            if row.starts_with("Frequencies") {
                return Err(invalid());
            }
        }

        let mut columns = vec![Vec::new(); freq.len()];
        for (i, atom) in atoms.iter().enumerate() {
            let fields: Vec<_> = lines
                .next()
                .ok_or_else(invalid)?
                .split_whitespace()
                .collect();
            if fields.len() != 2 + 3 * freq.len()
                || fields[0].parse().ok() != Some(i + 1)
                || fields[1].parse().ok()
                    != Some(
                        Element::from_symbol(&atom.label)
                            .map_err(|_| invalid())?
                            .z(),
                    )
            {
                return Err(invalid());
            }

            for (col, xyz) in columns.iter_mut().zip(fields[2..].chunks_exact(3)) {
                col.push(vector(xyz)?);
            }
        }

        for (i, col) in columns.into_iter().enumerate() {
            modes.push(mode(modes.len() + 1, freq[i], ir.get(i).copied(), col));
        }
    }

    Analysis::new(path, atoms, modes, None)
}
