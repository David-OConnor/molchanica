//! Portable structures and the atom order used by the calculation.

use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use bio_files::{MmCif, Mol2, Pdbqt, Xyz, sdf::Sdf};
use mol_defs::{
    mmcif_edit::CifDoc,
    molecules::{MolGenericRef, MoleculeGeneric},
};
use na_seq::Element;

use super::{Source, invalid};
use crate::{file_io, state::State};

pub(crate) const DIR: &str = "input_molecules";
const MAP: &str = "atom_map.tsv";
const HEADER: &str = "geometry\txyz_index_0based\txyz_row_1based\tprepared_file\tatom_serial\telement\toriginal_file\toriginal_atom_serial\tmolecule\tchain\tresidue_serial\tatom_name\tactive_site\tx_angstrom\ty_angstrom\tz_angstrom";
const EXTENSIONS: &[&str] = &["cif", "mmcif", "mol2", "mol", "sdf", "pdbqt", "xyz"];

pub(crate) fn is_input(path: &Path) -> bool {
    path.parent()
        .and_then(Path::file_name)
        .and_then(|s| s.to_str())
        .is_some_and(|s| {
            s == DIR
                || s.strip_prefix("input_molecules_")
                    .is_some_and(|n| n.parse::<usize>().is_ok())
        })
}

pub(super) fn original_path(dir: &Path, i: usize) -> Option<PathBuf> {
    EXTENSIONS
        .iter()
        .map(|ext| dir.join(format!("{:02}-original.{ext}", i + 1)))
        .find(|p| p.is_file())
}

struct Original {
    ext: String,
    text: String,
    elements: HashMap<u32, Element>,
}

impl Original {
    fn parse(ext: &str, text: String, source: &Source) -> Option<Self> {
        let mut elements = HashMap::new();
        if matches!(ext, "cif" | "mmcif") {
            let MoleculeGeneric::Peptide(p) = &source.molecule else {
                return None;
            };
            let doc = CifDoc::new(&text).ok()?;
            let sites = doc.category("_atom_site")?;
            for (sn, row) in file_io::peptide_cif::source_sites(p, sites).ok()? {
                elements.insert(
                    sn,
                    Element::from_letter(sites.get(row, "type_symbol")?).ok()?,
                );
            }
        } else {
            let atoms = match ext {
                "mol2" => Mol2::new(&text).ok()?.atoms,
                "sdf" | "mol" => Sdf::new(&text).ok()?.atoms,
                "pdbqt" => Pdbqt::new(&text).ok()?.atoms,
                "xyz" => Xyz::new(&text).ok()?.atoms,
                _ => return None,
            };
            for atom in atoms {
                if elements.insert(atom.serial_number, atom.element).is_some() {
                    return None;
                }
            }
        }

        // A path kept in a project can now point at a different structure.
        let current = &source.molecule.common().atoms;
        for atom in current {
            if atom.element == Element::Hydrogen
                || atom
                    .type_in_res
                    .as_ref()
                    .is_some_and(|name| name.to_string() == "OXT")
            {
                continue;
            }

            if elements.get(&atom.serial_number) != Some(&atom.element) {
                return None;
            }
        }

        (!elements.is_empty()).then(|| Self {
            ext: ext.to_owned(),
            text,
            elements,
        })
    }

    fn read(source: &Source) -> Option<Self> {
        let path = source.molecule.common().path.as_deref()?;
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        if !EXTENSIONS.contains(&ext.as_str()) || !path.is_file() {
            return None;
        }

        Self::parse(&ext, fs::read_to_string(path).ok()?, source)
    }
}

fn original(dir: &Path, i: usize, source: &Source) -> io::Result<Option<(String, Original)>> {
    let original = Original::read(source).or_else(|| match &source.molecule {
        MoleculeGeneric::Peptide(p) => Original::parse("cif", p.source_cif.clone()?, source),
        _ => None,
    });
    let Some(original) = original else {
        return Ok(None);
    };

    let name = format!("{:02}-original.{}", i + 1, original.ext);
    fs::write(dir.join(&name), &original.text)?;

    Ok(Some((name, original)))
}

fn prepared(dir: &Path, i: usize, source: &Source) -> io::Result<String> {
    let mol = source.as_ref();
    let common = mol.common();
    let positions = &common.atom_posits;
    if let MolGenericRef::Peptide(p) = mol {
        let name = format!("{:02}-prepared.cif", i + 1);
        let path = dir.join(&name);
        if let Some(text) = file_io::peptide_cif::prepared(p)? {
            fs::write(path, file_io::set_cif_name_notes(&text, common))?;
        } else {
            let cif = MmCif {
                ident: common.ident.clone(),
                metadata: HashMap::from([(file_io::peptide_cif::PREPARED.into(), "yes".into())]),
                atoms: common
                    .atoms
                    .iter()
                    .zip(positions)
                    .map(|(a, &p)| {
                        let mut atom = a.to_generic();
                        atom.posit = p;

                        atom
                    })
                    .collect(),
                chains: p.chains.iter().map(|c| c.to_generic()).collect(),
                residues: p.residues.iter().map(|r| r.to_generic()).collect(),
                ..Default::default()
            };
            cif.save(&path)?;
        }

        return Ok(name);
    }

    let name = format!("{:02}-prepared.mol2", i + 1);
    let mut mol2 = match mol {
        MolGenericRef::NucleicAcid(_) | MolGenericRef::Lipid(_) => {
            file_io::managed_mols::created_mol_to_mol2(&mol)?
        }
        _ => mol.to_mol2()?,
    };
    for (atom, &p) in mol2.atoms.iter_mut().zip(positions) {
        atom.posit = p;
    }
    mol2.save(&dir.join(&name))?;

    Ok(name)
}

fn field(text: &str) -> String {
    text.replace(['\n', '\r', '\t'], " ")
}

pub(crate) fn write(dir: &Path, geometry: &str, sources: &[Source]) -> io::Result<()> {
    fs::create_dir(dir)?;
    let mut table = Vec::new();
    writeln!(table, "{HEADER}")?;
    let geometry = field(geometry);
    let mut index = 0;
    for (i, source) in sources.iter().enumerate() {
        let common = source.molecule.common();
        let name = field(common.name.as_deref().unwrap_or(&common.ident));
        let prepared = prepared(dir, i, source)?;
        let original = original(dir, i, source)?;
        let file = original.as_ref().map_or("", |(name, _)| name);
        let mut serials = HashSet::new();

        for &id in &source.indices {
            let atom = &common.atoms[id];
            let sn = atom.serial_number;
            if !serials.insert(sn) {
                return Err(invalid("Duplicate atom serial in a QC input molecule"));
            }

            let original_sn = original
                .as_ref()
                .filter(|(_, o)| o.ext != "xyz" && o.elements.get(&sn) == Some(&atom.element))
                .map(|_| sn.to_string())
                .unwrap_or_default();
            let element = atom.element.to_letter();
            let label = atom
                .type_in_res
                .as_ref()
                .map(ToString::to_string)
                .or_else(|| atom.type_in_res_general.clone())
                .unwrap_or_else(|| element.clone());
            let (chain, residue) = match &source.molecule {
                MoleculeGeneric::Peptide(p) => (
                    atom.chain
                        .and_then(|c| p.chains.get(c))
                        .map(|c| field(&c.id))
                        .unwrap_or_default(),
                    atom.residue.and_then(|r| p.residues.get(r)),
                ),
                MoleculeGeneric::NucleicAcid(m) => {
                    (String::new(), atom.residue.and_then(|r| m.residues.get(r)))
                }
                MoleculeGeneric::Lipid(m) => {
                    (String::new(), atom.residue.and_then(|r| m.residues.get(r)))
                }
                _ => Default::default(),
            };
            let res = residue
                .map(|r| r.serial_number.to_string())
                .unwrap_or_default();
            let active = residue.is_some_and(|r| r.active_site);
            let row = index + 1;
            let label = field(&label);
            let pos = common.atom_posits[id];
            writeln!(
                table,
                "{geometry}\t{index}\t{row}\t{prepared}\t{sn}\t{element}\t{file}\t{original_sn}\t{name}\t{chain}\t{res}\t{label}\t{active}\t{:.6}\t{:.6}\t{:.6}",
                pos.x, pos.y, pos.z
            )?;
            index += 1;
        }
    }

    fs::write(dir.join(MAP), table)
}

pub(crate) fn present(dir: &Path) -> bool {
    dir.join(DIR).join(MAP).is_file()
}

fn read_prepared(
    state: &State,
    dir: &Path,
    index: usize,
    file: &str,
) -> io::Result<MoleculeGeneric> {
    if file == format!("{index:02}-prepared.cif") {
        let map = state
            .ff_param_set
            .amber()
            .and_then(|p| p.peptide_ff_q_map.as_ref())
            .ok_or_else(|| invalid("Missing protein force field"))?;
        let mut p = file_io::peptide_cif::load(&dir.join(file), map, state.to_save.ph)?;
        for c in &mut p.chains {
            c.visible = false;
        }

        return Ok(MoleculeGeneric::Peptide(p));
    }

    if file != format!("{index:02}-prepared.mol2") {
        return Err(invalid("Unexpected file in QC atom map"));
    }

    let path = dir.join(file);

    file_io::mol_from_mol2(Mol2::load(&path)?, None, &path)
}

/// Recover from the portable files if the Molchanica snapshot is unavailable.
pub(crate) fn read(
    state: &State,
    run: &Path,
    geometry: &str,
    input: &Xyz,
) -> io::Result<Vec<Source>> {
    let dir = run.join(DIR);
    let text = fs::read_to_string(dir.join(MAP))?;
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(invalid("Unsupported QC atom map"));
    }

    let mut sources = Vec::new();
    let mut file = "";
    let mut serials = HashMap::new();
    for (i, row) in input.atoms.iter().enumerate() {
        let fields: Vec<_> = lines.next().unwrap_or_default().split('\t').collect();
        if fields.len() != 16
            || fields[0] != geometry
            || fields[1].parse::<usize>().ok() != Some(i)
            || fields[2].parse::<usize>().ok() != Some(i + 1)
            || fields[5] != row.element.to_letter()
            || fields[13..]
                .iter()
                .zip([row.posit.x, row.posit.y, row.posit.z])
                .any(|(s, v)| s.parse::<f64>().ok() != Some(v))
        {
            return Err(invalid(format!("Invalid QC atom map at XYZ index {i}")));
        }

        if fields[3] != file {
            file = fields[3];
            let mut molecule = read_prepared(state, &dir, sources.len() + 1, file)?;
            let common = molecule.common_mut();
            common.name = Some(fields[8].to_owned());
            common.reset_posits();

            serials.clear();
            for (j, atom) in common.atoms.iter().enumerate() {
                if serials.insert(atom.serial_number, j).is_some() {
                    return Err(invalid("Duplicate prepared atom serial"));
                }
            }

            sources.push(Source {
                molecule,
                indices: Vec::new(),
                parameters: None,
            });
        }

        let source = sources
            .last_mut()
            .ok_or_else(|| invalid("Missing QC molecule"))?;
        let sn = fields[4].parse::<u32>().map_err(invalid)?;
        let j = serials
            .remove(&sn)
            .ok_or_else(|| invalid("Unknown or repeated atom serial"))?;
        let m = source.molecule.common_mut();
        let atom = &m.atoms[j];

        // Standard Mol2 export rounds positions to four decimals.
        let delta = (atom.posit - row.posit).magnitude_squared();
        if atom.element != row.element || !delta.is_finite() || delta > 1e-8 {
            return Err(invalid(format!(
                "Prepared atom {sn} in {file} doesn't match the XYZ"
            )));
        }

        m.atom_posits[j] = row.posit;
        source.indices.push(j);

        if let MoleculeGeneric::Peptide(p) = &mut source.molecule {
            let atom = &p.common.atoms[j];
            if let Some(chain) = atom.chain.and_then(|c| p.chains.get_mut(c)) {
                if chain.id != fields[9] {
                    return Err(invalid(format!("Chain mismatch at XYZ index {i}")));
                }

                chain.visible = true;
            }
            if let Some(res) = atom.residue.and_then(|r| p.residues.get_mut(r)) {
                res.active_site = fields[12].parse().map_err(invalid)?;
            }
        }
    }

    if lines.next().is_some() {
        return Err(invalid("Extra rows in QC atom map"));
    }

    Ok(sources)
}
