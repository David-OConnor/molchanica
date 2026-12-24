//! Molecules and atom order for a saved quantum chemistry run.

pub(crate) mod files;

use std::{
    collections::HashSet,
    fs::File,
    io::{self, Read, Write},
    path::Path,
    sync::Arc,
};

use bincode::{Decode, Encode};
use bio_files::md_params::ForceFieldParams;
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use mol_defs::molecules::{MolGenericRef, MoleculeGeneric, common::PartialChargeType};

use super::{Molecule, active_site, invalid};

pub(crate) const FILE: &str = "molecules.mcqc";
const MAGIC: &[u8] = b"MOLCHANICA-QC\0\x01";

#[derive(Encode, Decode)]
struct Input {
    molecule: Molecule,
    /// Atom index for each exported row, in order.
    indices: Vec<usize>,
    active_site: Vec<usize>,
    hidden: HashSet<usize>,
    alternate: Option<Vec<String>>,
    method: Option<String>,
    charge_type: Option<u8>,
    valences: Vec<Option<u8>>,
    parameters: Option<String>,
}

pub(crate) struct Source {
    pub molecule: MoleculeGeneric,
    pub indices: Vec<usize>,
    pub parameters: Option<ForceFieldParams>,
}

pub(crate) type Inputs = Arc<[Source]>;

pub(crate) fn matches_rows(inputs: &[Source], rows: &str) -> bool {
    if inputs.is_empty() {
        return false;
    }

    let Some(atoms) = crate::quantum_chem::input_geometry::geometry_atoms(rows) else {
        return false;
    };
    let mut atoms = atoms.into_iter();

    inputs.iter().all(|input| {
        let m = input.molecule.common();

        input.indices.iter().all(|&i| {
            atoms.next().is_some_and(|(el, pos)| {
                m.atoms[i].element == el && (m.atom_posits[i] - pos).magnitude_squared() <= 1e-12
            })
        })
    }) && atoms.next().is_none()
}

pub(crate) fn saved_inputs(dir: &Path, rows: &str) -> Inputs {
    load(dir)
        .ok()
        .filter(|inputs| matches_rows(inputs, rows))
        .unwrap_or_default()
        .into()
}

impl Source {
    pub fn capture(
        mol: MolGenericRef<'_>,
        indices: Vec<usize>,
        parameters: Option<ForceFieldParams>,
    ) -> Self {
        let name = mol.name().into_owned();
        let mut molecule = match mol {
            MolGenericRef::Peptide(p) => MoleculeGeneric::Peptide(p.clone()),
            MolGenericRef::Small(m) => MoleculeGeneric::Small(m.clone()),
            MolGenericRef::NucleicAcid(m) => MoleculeGeneric::NucleicAcid(m.clone()),
            MolGenericRef::Lipid(m) => MoleculeGeneric::Lipid(m.clone()),
            MolGenericRef::Pocket(m) => MoleculeGeneric::Pocket(m.clone()),
        };
        let common = molecule.common_mut();
        common.name = Some(name);
        if common.atom_posits.len() != common.atoms.len() {
            common.reset_posits();
        }

        Self {
            molecule,
            indices,
            parameters,
        }
    }

    pub fn as_ref(&self) -> MolGenericRef<'_> {
        match &self.molecule {
            MoleculeGeneric::Peptide(p) => MolGenericRef::Peptide(p),
            MoleculeGeneric::Small(m) => MolGenericRef::Small(m),
            MoleculeGeneric::NucleicAcid(m) => MolGenericRef::NucleicAcid(m),
            MoleculeGeneric::Lipid(m) => MolGenericRef::Lipid(m),
            MoleculeGeneric::Pocket(m) => MolGenericRef::Pocket(m),
        }
    }
}

impl Input {
    fn capture(source: &Source) -> Self {
        let mol = source.as_ref();
        let mut molecule = Molecule::capture(&mol, true);
        let common = &mut molecule.common;
        common.path = None;
        common.filename.clear();
        common.md_copies = None;

        let (hidden, alternate, method) = match mol {
            MolGenericRef::Peptide(p) => (
                p.hidden_residues.clone(),
                p.alternate_conformations.clone(),
                p.experimental_method.map(|m| m.to_string()),
            ),
            _ => Default::default(),
        };

        Self {
            molecule,
            indices: source.indices.clone(),
            active_site: active_site(&mol),
            hidden,
            alternate,
            method,
            charge_type: mol.common().partial_charge_type.map(|t| t as u8),
            valences: mol
                .common()
                .atoms
                .iter()
                .map(|a| a.explicit_valence)
                .collect(),
            parameters: source
                .parameters
                .as_ref()
                .map(|p| p.to_dat("Molchanica QM/MM parameters")),
        }
    }

    pub fn restore(self) -> io::Result<Source> {
        use PartialChargeType::*;

        let mut mol = self
            .molecule
            .into_molecule(&self.active_site, &mut Vec::new())?;
        let common = mol.common_mut();
        if self.indices.is_empty()
            || !self.indices.windows(2).all(|w| w[0] < w[1])
            || self
                .indices
                .last()
                .is_some_and(|&i| i >= common.atoms.len())
            || self.valences.len() != common.atoms.len()
        {
            return Err(invalid("Invalid QC atom mapping"));
        }

        common.partial_charge_type = self
            .charge_type
            .map(|i| {
                [
                    Amber, Charmm, Opls, GfnFF, Gfn2, Mulliken, Lowdin, Other, Surff,
                ]
                .into_iter()
                .find(|t| *t as u8 == i)
                .ok_or_else(|| invalid("Invalid charge type"))
            })
            .transpose()?;
        for (a, v) in common.atoms.iter_mut().zip(self.valences) {
            a.explicit_valence = v;
        }

        if let MoleculeGeneric::Peptide(p) = &mut mol {
            if self.hidden.iter().any(|&i| i >= p.residues.len()) {
                return Err(invalid("Invalid hidden residue"));
            }

            p.hidden_residues = self.hidden;
            p.alternate_conformations = self.alternate;
            p.experimental_method = self.method.map(|s| s.parse()).transpose()?;
        }

        Ok(Source {
            molecule: mol,
            indices: self.indices,
            parameters: self
                .parameters
                .as_deref()
                .map(ForceFieldParams::from_dat)
                .transpose()?,
        })
    }
}

pub(crate) fn save(dir: &Path, geometry: &str, sources: &[Source]) -> io::Result<()> {
    if sources.is_empty() {
        return Ok(());
    }

    files::write(&dir.join(files::DIR), geometry, sources)?;
    let inputs: Vec<_> = sources.iter().map(Input::capture).collect();
    let mut file = File::create(dir.join(FILE))?;
    file.write_all(MAGIC)?;
    let mut encoder = GzEncoder::new(file, Compression::fast());
    bincode::encode_into_std_write(inputs, &mut encoder, bincode::config::standard())
        .map_err(invalid)?;
    encoder.finish()?;

    Ok(())
}

pub(crate) fn load(dir: &Path) -> io::Result<Vec<Source>> {
    let mut file = File::open(dir.join(FILE))?;
    let mut header = [0; MAGIC.len()];
    file.read_exact(&mut header)?;
    if header != MAGIC {
        return Err(invalid("Unsupported QC molecule file"));
    }

    let mut decoder = GzDecoder::new(file);
    let config = bincode::config::standard().with_limit::<{ 256 << 20 }>();
    let inputs: Vec<Input> =
        bincode::decode_from_std_read(&mut decoder, config).map_err(invalid)?;
    if inputs.is_empty() || decoder.read(&mut [0])? != 0 {
        return Err(invalid("Invalid QC molecule file"));
    }

    let mut sources = inputs
        .into_iter()
        .map(Input::restore)
        .collect::<io::Result<Vec<_>>>()?;
    for (i, source) in sources.iter_mut().enumerate() {
        source.molecule.common_mut().path = files::original_path(&dir.join(files::DIR), i);
    }

    Ok(sources)
}
