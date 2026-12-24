//! Restore full molecules from a QM/MM geometry.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use bio_files::{AtomGeneric, Xyz};
use mol_defs::{
    bond_inference::create_hydrogen_bonds_single_mol,
    molecules::{MolGenericRef, MoleculeGeneric, common::MoleculeCommon, peptide::MoleculePeptide},
};

use crate::{
    project::{self, qc},
    quantum_chem::input_geometry::{self, OrcaGeometry},
    selection::expression,
    state::State,
};

pub(crate) fn ranges(ids: impl IntoIterator<Item = usize>) -> String {
    let mut words = Vec::new();
    let mut it = ids.into_iter().peekable();
    while let Some(start) = it.next() {
        let mut last = start;
        while it.peek() == Some(&(last + 1)) {
            last = it.next().unwrap();
        }
        words.push(if last == start {
            start.to_string()
        } else {
            format!("{start}:{last}")
        });
    }

    words.join(" ")
}

/// Where to find the original molecules when restoring a QM/MM geometry.
pub(crate) enum Templates {
    Saved(usize),
    Open,
    Project(PathBuf),
}

pub(crate) fn visible_indices<'a>(
    common: &'a MoleculeCommon,
    peptide: Option<&'a MoleculePeptide>,
) -> impl Iterator<Item = usize> + 'a {
    (0..common.atoms.len()).filter(move |&i| {
        peptide
            .and_then(|p| common.atoms[i].chain.and_then(|c| p.chains.get(c)))
            .is_none_or(|chain| chain.visible)
    })
}

fn read_xyz(path: &Path) -> io::Result<Xyz> {
    let text = fs::read_to_string(path)
        .map_err(|e| io::Error::new(e.kind(), format!("Couldn't read {}. {e}", path.display())))?;
    let xyz = Xyz::new(&text)?;
    let count = text.lines().next().and_then(|s| s.trim().parse().ok());
    if count != Some(xyz.atoms.len())
        || xyz.atoms.is_empty()
        || xyz
            .atoms
            .iter()
            .any(|a| !a.posit.magnitude_squared().is_finite())
    {
        return Err(io::Error::other(format!(
            "Invalid XYZ geometry in {}",
            path.display()
        )));
    }

    Ok(xyz)
}

// xyz_rows writes six decimals in Å.
fn matches_input(mol: &MoleculeCommon, indices: &[usize], rows: &[AtomGeneric]) -> bool {
    let absolute = mol.atom_posits.len() == mol.atoms.len();

    indices.len() <= rows.len()
        && indices.iter().zip(rows).all(|(&i, row)| {
            let atom = &mol.atoms[i];
            let pos = if absolute {
                mol.atom_posits[i]
            } else {
                atom.posit
            };

            row.element == atom.element && (pos - row.posit).magnitude_squared() <= 1e-12
        })
}

/// Older runs kept only the combined reactant. Match whole molecules at their original positions.
fn match_sources<'a>(
    molecules: impl Iterator<Item = MolGenericRef<'a>>,
    mut rows: &[AtomGeneric],
) -> io::Result<Vec<qc::Source>> {
    let mut candidates = Vec::new();
    for mol in molecules {
        if crate::file_io::is_xyz_geometry(mol.common()) {
            continue;
        }

        let peptide = match mol {
            MolGenericRef::Peptide(p) => Some(p),
            _ => None,
        };
        let indices: Vec<_> = visible_indices(mol.common(), peptide).collect();
        if !indices.is_empty() {
            candidates.push((mol, indices));
        }
    }

    let mut sources = Vec::new();
    while !rows.is_empty() {
        let mut matches = candidates
            .iter()
            .enumerate()
            .filter(|(_, (mol, ids))| matches_input(mol.common(), ids, rows));
        let Some((index, _)) = matches.next() else {
            return Err(io::Error::other(
                "No matching input molecules. Choose the original project with the same positions and visible chains.",
            ));
        };

        if matches.next().is_some() {
            return Err(io::Error::other(
                "Multiple molecules match the input. Close duplicate copies and retry.",
            ));
        }

        let (mol, ids) = candidates.swap_remove(index);
        rows = &rows[ids.len()..];
        sources.push(qc::Source::capture(mol, ids, None));
    }

    Ok(sources)
}

fn sources(
    state: &State,
    dir: &Path,
    geometry: &str,
    templates: Templates,
    input: &Xyz,
) -> io::Result<Vec<qc::Source>> {
    let saved = || match qc::load(dir) {
        Ok(inputs) => Ok(inputs),
        Err(_) if qc::files::present(dir) => qc::files::read(state, dir, geometry, input),
        Err(e) => Err(e),
    };

    match templates {
        Templates::Saved(count) => {
            let inputs = saved()?;
            if inputs.len() != count {
                return Err(io::Error::other(
                    "The number of saved molecules doesn't match this run.",
                ));
            }

            Ok(inputs)
        }
        Templates::Open if dir.join(qc::FILE).is_file() || qc::files::present(dir) => saved(),
        Templates::Open => {
            let open = expression::objects(state)
                .into_iter()
                .map(|(_, _, mol)| mol);

            match_sources(open, &input.atoms)
        }
        Templates::Project(file) => {
            let project = project::read(&file)?;
            let mut sources = match_sources(project.molecules(), &input.atoms)?;
            for source in &mut sources {
                source.parameters = project
                    .parameters
                    .get(&source.molecule.common().ident)
                    .cloned();
            }

            Ok(sources)
        }
    }
}

/// Validate and prepare all copies before adding any to the scene.
pub(crate) fn load(
    state: &State,
    path: &Path,
    templates: Templates,
) -> io::Result<Vec<qc::Source>> {
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::other("Missing run folder"))?;

    load_from(state, path, dir, templates)
}

pub(crate) fn load_from(
    state: &State,
    path: &Path,
    dir: &Path,
    templates: Templates,
) -> io::Result<Vec<qc::Source>> {
    let name = match fs::read_to_string(dir.join("input.inp"))
        .ok()
        .and_then(|text| input_geometry::orca(&text).ok())
    {
        Some(OrcaGeometry::File(file)) if super::is_bare_file_name(&file) => file,
        _ => "reactant.xyz".to_owned(),
    };
    let input = read_xyz(&dir.join(&name))?;
    let result = read_xyz(path)?;
    if input.atoms.len() != result.atoms.len() {
        return Err(io::Error::other(format!(
            "Expected {} atoms in the full geometry, found {}.",
            input.atoms.len(),
            result.atoms.len()
        )));
    }

    if let Some(i) = input
        .atoms
        .iter()
        .zip(&result.atoms)
        .position(|(a, b)| a.element != b.element)
    {
        return Err(io::Error::other(format!(
            "The final geometry has a different element at atom {i}."
        )));
    }

    let mut sources = sources(state, dir, &name, templates, &input)?;
    let mut offset = 0;
    for source in &mut sources {
        let mol = &mut source.molecule;
        let common = mol.common_mut();
        if !matches_input(common, &source.indices, &input.atoms[offset..]) {
            return Err(io::Error::other(
                "The saved molecules don't match this run's input geometry.",
            ));
        }

        if common.atom_posits.len() != common.atoms.len() {
            common.reset_posits();
        }

        for &i in &source.indices {
            common.atom_posits[i] = result.atoms[offset].posit;
            offset += 1;
        }

        // Editors and Mol2 export use atom.posit. Keep the complex in one coordinate frame.
        for (atom, &pos) in common.atoms.iter_mut().zip(&common.atom_posits) {
            atom.posit = pos;
        }
        common.path = None;
        common.filename.clear();
        common.selected_for_md = None;
        common.copy_for_md = None;
        common.entity_i_range = None;
        let name = common.name.as_deref().unwrap_or(&common.ident);
        common.name = Some(format!("{name} (ORCA)"));

        match mol {
            MoleculeGeneric::Peptide(p) => {
                p.bonds_hydrogen = create_hydrogen_bonds_single_mol(
                    &p.common.atoms,
                    &p.common.atom_posits,
                    &p.common.bonds,
                );
                crate::file_io::peptide_cif::update_geometry(p)?;
            }
            MoleculeGeneric::Small(m) => {
                m.common.is_2d = m.common.posits_are_2d();
                m.update_characterization();
            }
            _ => {}
        }
    }

    if offset != input.atoms.len() {
        return Err(io::Error::other(
            "The saved molecules cover only part of the geometry.",
        ));
    }

    Ok(sources)
}
