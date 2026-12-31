//! Molecules and atom order for a saved quantum chemistry run.

pub(crate) mod files;

use std::{
    collections::HashSet,
    fs::File,
    io::{self, Read},
    path::Path,
    sync::Arc,
};

use bincode::Decode;
use bio_files::md_params::ForceFieldParams;
use flate2::read::GzDecoder;
use mol_defs::molecules::{MolGenericRef, MoleculeGeneric, common::PartialChargeType};
use serde::{Deserialize, Serialize};

use super::{
    Molecule, active_site,
    format::{MAX_SIDECAR, legacy_sidecar},
    invalid,
};
use crate::packets::{self, QC, Reader, Tag, Writer};

pub(crate) const FILE: &str = "molecules.mcqc";
const LEGACY_MAGIC: &[u8] = b"MOLCHANICA-QC\0\x01";
const COUNT: Tag = Tag(1, 1);
const MOLECULE: Tag = Tag(2, 1);

#[derive(Decode, Serialize, Deserialize)]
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

    packets::atomic_save(&dir.join(FILE), |file| {
        let mut out = Writer::new(file, QC, MAX_SIDECAR)?;
        out.write(COUNT, &sources.len())?;

        for source in sources {
            out.write(MOLECULE, &Input::capture(source))?;
        }

        out.finish()
    })
}

fn read(mut file: File) -> io::Result<Vec<Source>> {
    let mut header = [0; LEGACY_MAGIC.len()];
    file.read_exact(&mut header)?;
    if header == LEGACY_MAGIC {
        let inputs: Vec<Input> = legacy_sidecar(GzDecoder::new(file))?;

        return inputs.into_iter().map(Input::restore).collect();
    }

    let mut input = Reader::new(file, QC, MAX_SIDECAR)?;
    let mut count = None;
    let mut sources = Vec::new();
    while let Some(packet) = input.next()? {
        match packet.tag {
            COUNT => packet.decode_once(&mut count)?,
            MOLECULE => sources.push(packet.decode::<Input>()?.restore()?),
            _ => packet.skip()?,
        }
    }

    if count != Some(sources.len()) {
        return Err(invalid("QC molecule count mismatch"));
    }

    Ok(sources)
}

pub(crate) fn load(dir: &Path) -> io::Result<Vec<Source>> {
    let mut sources = read(File::open(dir.join(FILE))?)?;
    if sources.is_empty() {
        return Err(invalid("Invalid QC molecule file"));
    }

    for (i, source) in sources.iter_mut().enumerate() {
        source.molecule.common_mut().path = files::original_path(&dir.join(files::DIR), i);
    }

    Ok(sources)
}
