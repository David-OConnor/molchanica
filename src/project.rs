//! A set of molecules opened, and state associated them. These represent a multiple-molecule
//! session which can be saved and restored. Retains all molecule conformations, settings, etc.

pub(crate) mod experiment;
pub(crate) mod qc;

use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

use bincode::{Decode, Encode, impl_borrow_decode};
use bio_files::{BackboneSS, BondType, DensityMap, ResidueEnd, ResidueType, SecondaryStructure};
use dynamics::{SimBox, params::amber::complete_c_termini, snapshot::Snapshot};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use graphics::{EngineUpdates, EntityUpdate, Scene};
use lin_alg::f64::Vec3;
use mol_defs::{
    molecules::{
        Atom, AtomRole, Bond, Chain, MolGenericRef, MolIdent, MolType, MoleculeGeneric,
        PeptideIdent, Residue,
        common::{MolVisibility, MoleculeCommon},
        lipid::MoleculeLipid,
        nucleic_acid::{MoleculeNucleicAcid, NucleicAcidType},
        peptide::MoleculePeptide,
        pocket::Pocket,
        small::{MoleculeSmall, MoleculeSmallTopology},
    },
    screening::pharmacophore::{
        FeatureRelation, Motion, Pharmacophore, PharmacophoreFeatType, PharmacophoreFeature,
    },
};
use na_seq::{
    AminoAcid, AtomTypeInRes, Element, Nucleotide, SeqFeature, SeqRange, SeqTopology, Sequence,
    SequenceData, Strand,
};
use serde::{Deserialize, Serialize};

use crate::{
    inspection::SceneState,
    md::viewer::{ViewerMolSet, ViewerMolecule},
    prefs::OpenType,
    reflection::{DensityDisplay, DensityGrid, DensityMapView},
    selection::expression,
    state::{CamSnapshot, OperatingMode, PickerKind, State, TopologyPicker},
    util::{RedrawFlags, close_mol},
};

const MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x02";
const LEGACY_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x01";
const VOLUME_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x03";
const DENSITY_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x04";
const ORBITAL_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x05";
/// Adds volume and wavefunction display names.
const NAMED_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x06";
/// Adds the project name and sidebar molecule order.
const META_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x07";
/// Adds active-site residues.
const ACTIVE_SITE_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x08";
const CONFORMER_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x09";
const TOPOLOGY_PICKER_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x0a";
const SURFACE_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x0b";
const EXPERIMENT_MAGIC: &[u8] = b"MOLCHANICA-PROJECT\0\x0c";
const TOPOLOGY_KIND: u8 = 6;
const MAX_BYTES: u64 = 1024 * 1024 * 1024;

/// The open project: last opened or saved.
pub struct Project {
    /// User-set. Empty uses the file name.
    pub name: String,
    pub path: PathBuf,
}

impl Project {
    pub fn display_name(&self) -> String {
        if self.name.trim().is_empty() {
            self.file_stem()
        } else {
            self.name.clone()
        }
    }

    pub fn file_stem(&self) -> String {
        self.path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    }
}

/// Follows the other sections, in `META_MAGIC` and later files.
#[derive(Encode, Decode)]
struct SavedMeta {
    name: String,
    /// Sidebar order: (kind byte, index within that kind).
    mol_order: Vec<(u8, usize)>,
}

fn invalid(message: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

/// 0 and 1 match the bool this replaced, so older projects load.
pub(crate) fn vis_to_byte(vis: MolVisibility) -> u8 {
    match vis {
        MolVisibility::Hidden => 0,
        MolVisibility::Visible => 1,
        MolVisibility::Dimmed => 2,
    }
}

pub(crate) fn vis_from_byte(v: u8) -> MolVisibility {
    match v {
        0 => MolVisibility::Hidden,
        2 => MolVisibility::Dimmed,
        _ => MolVisibility::Visible,
    }
}

struct Temporary(PathBuf);

impl Temporary {
    fn new(extension: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "molchanica-{:016x}.{extension}",
            rand::random::<u64>()
        )))
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[derive(Encode, Decode)]
struct SavedAtom {
    serial: u32,
    role: Option<u8>,
    position: Vec3,
    element: String,
    name: Option<(u8, String)>,
    general_name: Option<String>,
    force_field: Option<String>,
    residue: Option<usize>,
    chain: Option<usize>,
    hetero: bool,
    occupancy: Option<f32>,
    charge: Option<f32>,
    alternate: Option<String>,
}

// Keep the old tuple layout for bonds without a fractional order.
struct SavedBond {
    a: usize,
    b: usize,
    kind: u8,
    backbone: bool,
    order: Option<f32>,
}

impl Encode for SavedBond {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> Result<(), bincode::error::EncodeError> {
        (self.a, self.b, self.kind, self.backbone).encode(encoder)?;
        if self.kind == BondType::NonInteger as u8 {
            self.order.unwrap_or(1.).encode(encoder)?;
        }

        Ok(())
    }
}

impl<Context> Decode<Context> for SavedBond {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let (a, b, kind, backbone) = Decode::decode(decoder)?;
        let order = if kind == BondType::NonInteger as u8 {
            Some(f32::decode(decoder)?)
        } else {
            None
        };

        Ok(Self {
            a,
            b,
            kind,
            backbone,
            order,
        })
    }
}

impl_borrow_decode!(SavedBond);

#[derive(Encode, Decode)]
struct Common {
    ident: String,
    name: Option<String>,
    path: Option<PathBuf>,
    filename: String,
    atoms: Vec<SavedAtom>,
    positions: Vec<Vec3>,
    bonds: Vec<SavedBond>,
    metadata: HashMap<String, String>,
    /// See `vis_to_byte`.
    visible: u8,
    md_copies: Option<usize>,
    is_2d: bool,
}

/// Notes ride in the saved metadata, so the layout, and older projects, are unchanged.
const NOTES_KEY: &str = "molchanica_notes";
const ATOM_STATES_KEY: &str = "molchanica_atom_valences_and_charges";

impl Common {
    fn capture(m: &MoleculeCommon) -> Self {
        let mut metadata = m.metadata.clone();
        if !m.notes.is_empty() {
            metadata.insert(NOTES_KEY.to_owned(), m.notes.clone());
        }

        if m.atoms
            .iter()
            .any(|a| a.explicit_valence.is_some() || a.formal_charge.is_some())
        {
            let states: Vec<_> = m
                .atoms
                .iter()
                .map(|a| (a.explicit_valence, a.formal_charge))
                .collect();
            metadata.insert(
                ATOM_STATES_KEY.to_owned(),
                serde_json::to_string(&states).unwrap(),
            );
        }

        Self {
            ident: m.ident.clone(),
            name: m.name.clone(),
            path: m.path.clone(),
            filename: m.filename.clone(),
            positions: m.atom_posits.clone(),
            metadata,
            visible: vis_to_byte(m.visibility),
            md_copies: m.selected_for_md,
            is_2d: m.is_2d,
            atoms: m
                .atoms
                .iter()
                .map(|a| SavedAtom {
                    serial: a.serial_number,
                    role: a.role.map(|r| r as u8),
                    position: a.posit,
                    element: a.element.to_letter().into(),
                    name: a.type_in_res.as_ref().map(|name| match name {
                        AtomTypeInRes::H(v) => (1, v.clone()),
                        AtomTypeInRes::Hetero(v) => (2, v.clone()),
                        _ => (0, name.to_string()),
                    }),
                    general_name: a.type_in_res_general.clone(),
                    force_field: a.force_field_type.clone(),
                    residue: a.residue,
                    chain: a.chain,
                    hetero: a.hetero,
                    occupancy: a.occupancy,
                    charge: a.partial_charge,
                    alternate: a.alt_conformation_id.clone(),
                })
                .collect(),
            bonds: m
                .bonds
                .iter()
                .map(|b| SavedBond {
                    a: b.atom_0,
                    b: b.atom_1,
                    kind: b.bond_type as u8,
                    backbone: b.is_backbone,
                    order: b.non_integer_bond_order,
                })
                .collect(),
        }
    }

    fn restore(self) -> io::Result<MoleculeCommon> {
        let mut serials = HashSet::new();
        if self.positions.len() != self.atoms.len() || self.positions.iter().any(|p| !finite(*p)) {
            return Err(invalid("Invalid atom coordinates"));
        }
        let atoms = self
            .atoms
            .into_iter()
            .map(|a| {
                if !serials.insert(a.serial) || !finite(a.position) {
                    return Err(invalid("Invalid or duplicate atom"));
                }
                let name = a
                    .name
                    .map(|(kind, name)| match kind {
                        0 => name.parse(),
                        1 => Ok(AtomTypeInRes::H(name)),
                        2 => Ok(AtomTypeInRes::Hetero(name)),
                        _ => Err(invalid("Invalid atom name")),
                    })
                    .transpose()?;
                let roles = [
                    AtomRole::C_Alpha,
                    AtomRole::C_Prime,
                    AtomRole::N_Backbone,
                    AtomRole::O_Backbone,
                    AtomRole::H_Backbone,
                    AtomRole::Sidechain,
                    AtomRole::H_Sidechain,
                    AtomRole::Water,
                ];
                let role = a
                    .role
                    .map(|r| {
                        roles
                            .get(r as usize)
                            .copied()
                            .ok_or_else(|| invalid("Invalid atom role"))
                    })
                    .transpose()?;

                Ok(Atom {
                    serial_number: a.serial,
                    posit: a.position,
                    element: Element::from_letter(&a.element)?,
                    explicit_valence: None,
                    formal_charge: None,
                    role,
                    type_in_res: name,
                    type_in_res_general: a.general_name,
                    force_field_type: a.force_field,
                    residue: a.residue,
                    chain: a.chain,
                    hetero: a.hetero,
                    occupancy: a.occupancy,
                    partial_charge: a.charge,
                    alt_conformation_id: a.alternate,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let bonds = self
            .bonds
            .into_iter()
            .map(
                |SavedBond {
                     a,
                     b,
                     kind,
                     backbone,
                     order,
                 }| {
                    let types = [
                        BondType::Single,
                        BondType::Double,
                        BondType::Triple,
                        BondType::Aromatic,
                        BondType::Amide,
                        BondType::Dummy,
                        BondType::Unknown,
                        BondType::NotConnected,
                        BondType::Quadruple,
                        BondType::Delocalized,
                        BondType::PolymericLink,
                        BondType::NonInteger,
                    ];
                    if a >= atoms.len() || b >= atoms.len() || a == b {
                        return Err(invalid("Invalid bond endpoint"));
                    }
                    if order.is_some_and(|value| !value.is_finite()) {
                        return Err(invalid("Invalid bond order"));
                    }

                    Ok(Bond {
                        atom_0: a,
                        atom_1: b,
                        atom_0_sn: atoms[a].serial_number,
                        atom_1_sn: atoms[b].serial_number,
                        bond_type: *types
                            .get(kind as usize)
                            .ok_or_else(|| invalid("Invalid bond type"))?,
                        non_integer_bond_order: order,
                        is_backbone: backbone,
                    })
                },
            )
            .collect::<io::Result<Vec<_>>>()?;
        let mut common = MoleculeCommon::new(self.ident, atoms, bonds, self.metadata, self.path);
        common.name = self.name;
        common.notes = common.metadata.remove(NOTES_KEY).unwrap_or_default();
        if let Some(data) = common.metadata.remove(ATOM_STATES_KEY) {
            let states: Vec<(Option<u8>, Option<i8>)> = serde_json::from_str(&data)
                .map_err(|_| invalid("Invalid atom valences or charges"))?;
            if states.len() != common.atoms.len() {
                return Err(invalid("Inconsistent atom state count"));
            }

            for (atom, (valence, charge)) in common.atoms.iter_mut().zip(states) {
                atom.explicit_valence = valence;
                atom.formal_charge = charge;
            }
        }

        common.filename = self.filename;
        common.atom_posits = self.positions;
        common.visibility = vis_from_byte(self.visible);
        common.selected_for_md = self.md_copies;
        common.is_2d = self.is_2d;
        common.update_next_sn();

        Ok(common)
    }
}

fn finite(p: Vec3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

#[derive(Encode, Decode, Deserialize, Serialize)]
pub(crate) struct SavedResidue {
    serial: u32,
    name: String,
    atoms: Vec<usize>,
    end: u8,
}

impl SavedResidue {
    pub(crate) fn capture(r: &Residue) -> Self {
        Self {
            serial: r.serial_number,
            name: match &r.res_type {
                ResidueType::Water => "HOH".into(),
                ResidueType::AminoAcid(aa) => aa.ccd_code(),
                ResidueType::Other(name) => name.clone(),
            },
            atoms: r.atoms.clone(),
            end: r.end as u8,
        }
    }

    pub(crate) fn restore(self, atoms: &[Atom], kind: MolType) -> io::Result<Residue> {
        let ends = [
            ResidueEnd::Internal,
            ResidueEnd::NTerminus,
            ResidueEnd::CTerminus,
            ResidueEnd::Hetero,
        ];
        let atom_sns = self
            .atoms
            .iter()
            .map(|&a| {
                atoms
                    .get(a)
                    .map(|a| a.serial_number)
                    .ok_or_else(|| invalid("Invalid residue atom"))
            })
            .collect::<io::Result<_>>()?;

        // Older projects used the display form, e.g. "Lys (K)".
        let res_type = if kind == MolType::NucleicAcid
            || (self.name == "CIR" && self.end == ResidueEnd::Hetero as u8)
        {
            ResidueType::Other(self.name)
        } else if kind == MolType::Peptide
            && let Some((code, _)) = self.name.split_once(" (")
            && let Ok(aa) = code.parse::<AminoAcid>()
            && aa.to_string() == self.name
        {
            ResidueType::AminoAcid(aa)
        } else {
            ResidueType::from_str(&self.name)
        };

        Ok(Residue {
            serial_number: self.serial,
            res_type,
            atoms: self.atoms,
            atom_sns,
            dihedral: None,
            end: *ends
                .get(self.end as usize)
                .ok_or_else(|| invalid("Invalid residue end"))?,
            active_site: false,
        })
    }
}

#[derive(Encode, Decode)]
struct SavedChain {
    id: String,
    residues: Vec<usize>,
    atoms: Vec<usize>,
    visible: bool,
}

#[derive(Encode, Decode)]
struct LegacyDensity {
    map: Option<Vec<u8>>,
    points: Option<Vec<(Vec3, f64)>>,
    brick: Option<(Vec3, [f64; 3], [usize; 3], Vec<f32>)>,
}

impl LegacyDensity {
    fn restore(self, peptide: &MoleculePeptide) -> io::Result<Option<DensityMapView>> {
        let Some(bytes) = self.map else {
            return Ok(None);
        };

        let map = DensityMap::open(&mut io::Cursor::new(bytes))?;
        let grid = match self.brick {
            Some((origin, step, dims, mut values)) => {
                if let Some(points) = self.points.filter(|points| points.len() == values.len()) {
                    for (value, (_, density)) in values.iter_mut().zip(points) {
                        *value = density as f32;
                    }
                }

                let grid = DensityGrid {
                    origin,
                    step,
                    dims,
                    values,
                };
                grid.validate()?;

                grid
            }
            None => DensityGrid::from_map(&map)?,
        };

        Ok(Some(DensityMapView::new(
            format!("{} density", peptide.common.ident),
            None,
            map,
            grid,
            DensityDisplay::default(),
        )))
    }
}

#[derive(Encode, Decode)]
struct SavedDensityMap<Grid> {
    name: String,
    path: Option<PathBuf>,
    map: Vec<u8>,
    grid: Grid,
    display: DensityDisplay,
}

impl<'a> SavedDensityMap<&'a DensityGrid> {
    fn capture(view: &'a DensityMapView) -> io::Result<Self> {
        let file = Temporary::new("map");
        view.map.save(&file.0)?;

        Ok(Self {
            name: view.name.clone(),
            path: view.path.clone(),
            map: fs::read(&file.0)?,
            grid: &view.grid,
            display: view.display,
        })
    }
}

impl SavedDensityMap<DensityGrid> {
    fn restore(self) -> io::Result<DensityMapView> {
        self.grid.validate()?;
        if !self.display.contour.is_finite() || !(0.08..=1.).contains(&self.display.opacity) {
            return Err(invalid("Invalid density display settings"));
        }

        let map = DensityMap::open(&mut io::Cursor::new(self.map))?;

        Ok(DensityMapView::new(
            self.name,
            self.path,
            map,
            self.grid,
            self.display,
        ))
    }
}

/// Molecules held until the whole project validates. Not a `State`: building one on the UI thread
/// overflows the stack in debug builds.
#[derive(Default)]
struct RestoredMols {
    legacy_density_maps: Vec<DensityMapView>,
    peptides: Vec<MoleculePeptide>,
    ligands: Vec<MoleculeSmall>,
    nucleic_acids: Vec<MoleculeNucleicAcid>,
    lipids: Vec<MoleculeLipid>,
    pockets: Vec<Pocket>,
}

#[derive(Encode, Decode)]
struct Molecule {
    pharmacophore: Option<SavedPharmacophore>,
    parameterized: (bool, bool),
    kind: u8,
    common: Common,
    residues: Vec<SavedResidue>,
    chains: Vec<SavedChain>,
    secondary: Vec<(u32, u32, u8)>,
    cif: Option<String>,
    density: Option<LegacyDensity>,
    peptide_ids: Vec<PeptideIdent>,
    small_ids: Vec<MolIdent>,
    nucleic: Option<(
        NucleicAcidType,
        Vec<Nucleotide>,
        Vec<(String, (usize, usize))>,
    )>,
    lipid: Option<(String, String, String, String)>,
}

impl Molecule {
    fn capture(mol: &MolGenericRef<'_>, full: bool) -> Self {
        let (residues, chains) = match mol {
            MolGenericRef::Peptide(p) => (&p.residues[..], &p.chains[..]),
            MolGenericRef::NucleicAcid(p) => (&p.residues[..], &[][..]),
            MolGenericRef::Lipid(p) => (&p.residues[..], &[][..]),
            _ => (&[][..], &[][..]),
        };

        Self {
            pharmacophore: match mol {
                MolGenericRef::Small(p) if full => {
                    Some(SavedPharmacophore::capture(&p.pharmacophore))
                }
                _ => None,
            },
            parameterized: match mol {
                MolGenericRef::Small(p) => (p.ff_params_loaded, p.frcmod_loaded),
                _ => (false, false),
            },
            kind: kind_byte(mol.mol_type()),
            common: Common::capture(mol.common()),
            residues: residues.iter().map(SavedResidue::capture).collect(),
            chains: chains
                .iter()
                .map(|c| SavedChain {
                    id: c.id.clone(),
                    residues: c.residues.clone(),
                    atoms: c.atoms.clone(),
                    visible: c.visible,
                })
                .collect(),
            secondary: match mol {
                MolGenericRef::Peptide(p) => p
                    .secondary_structure
                    .iter()
                    .map(|s| (s.start_sn, s.end_sn, s.sec_struct as u8))
                    .collect(),
                _ => Vec::new(),
            },
            cif: match mol {
                MolGenericRef::Peptide(p) if full => p.source_cif.clone(),
                _ => None,
            },
            density: None,
            peptide_ids: match mol {
                MolGenericRef::Peptide(p) => p.idents.clone(),
                _ => Vec::new(),
            },
            small_ids: match mol {
                MolGenericRef::Small(p) => p.idents.clone(),
                _ => Vec::new(),
            },
            nucleic: match mol {
                MolGenericRef::NucleicAcid(p) => {
                    Some((p.na_type, p.seq.clone(), p.features.clone()))
                }
                _ => None,
            },
            lipid: match mol {
                MolGenericRef::Lipid(p) => Some((
                    p.lmsd_id.clone(),
                    p.hmdb_id.clone(),
                    p.kegg_id.clone(),
                    p.common_name.clone(),
                )),
                _ => None,
            },
        }
    }

    /// `active_site` holds the indices of residues to mark as part of the active site.
    fn restore(self, mols: &mut RestoredMols, active_site: &[usize]) -> io::Result<()> {
        match self.into_molecule(active_site, &mut mols.legacy_density_maps)? {
            MoleculeGeneric::Peptide(p) => mols.peptides.push(p),
            MoleculeGeneric::Small(m) => mols.ligands.push(m),
            MoleculeGeneric::NucleicAcid(m) => mols.nucleic_acids.push(m),
            MoleculeGeneric::Lipid(m) => mols.lipids.push(m),
            MoleculeGeneric::Pocket(mut p) => {
                p.mesh_i_rel = mols.pockets.len();
                mols.pockets.push(p);
            }
        }

        Ok(())
    }

    fn into_molecule(
        self,
        active_site: &[usize],
        legacy_density_maps: &mut Vec<DensityMapView>,
    ) -> io::Result<MoleculeGeneric> {
        let kind = kind_from(self.kind)?;
        let common = self.common.restore()?;
        let mut residues = self
            .residues
            .into_iter()
            .map(|r| r.restore(&common.atoms, kind))
            .collect::<io::Result<Vec<_>>>()?;

        for &i in active_site {
            residues
                .get_mut(i)
                .ok_or_else(|| invalid("Invalid active-site residue"))?
                .active_site = true;
        }

        if matches!(
            kind,
            MolType::Peptide | MolType::NucleicAcid | MolType::Lipid
        ) && common
            .atoms
            .iter()
            .any(|a| a.residue.is_some_and(|i| i >= residues.len()))
        {
            return Err(invalid("Invalid atom residue"));
        }
        match kind {
            MolType::Peptide => {
                let chains = self
                    .chains
                    .into_iter()
                    .map(|c| {
                        if c.residues.iter().any(|&i| i >= residues.len())
                            || c.atoms.iter().any(|&i| i >= common.atoms.len())
                        {
                            return Err(invalid("Invalid chain membership"));
                        }
                        let residue_sns = c
                            .residues
                            .iter()
                            .map(|&i| residues[i].serial_number)
                            .collect();
                        let atom_sns = c
                            .atoms
                            .iter()
                            .map(|&i| common.atoms[i].serial_number)
                            .collect();

                        Ok(Chain {
                            id: c.id,
                            residues: c.residues,
                            atoms: c.atoms,
                            visible: c.visible,
                            residue_sns,
                            atom_sns,
                        })
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                if common
                    .atoms
                    .iter()
                    .any(|a| a.chain.is_some_and(|i| i >= chains.len()))
                {
                    return Err(invalid("Invalid atom chain"));
                }
                let mut p = MoleculePeptide::new(
                    common.ident.clone(),
                    common.atoms.clone(),
                    common.bonds.clone(),
                    chains,
                    residues,
                    common.metadata.clone(),
                    common.path.clone(),
                );
                p.common = common;
                p.source_cif = self.cif;
                p.idents = self.peptide_ids;
                p.secondary_structure = self
                    .secondary
                    .into_iter()
                    .map(|(start_sn, end_sn, kind)| {
                        Ok(BackboneSS {
                            start_sn,
                            end_sn,
                            sec_struct: match kind {
                                0 => SecondaryStructure::Helix,
                                1 => SecondaryStructure::Sheet,
                                2 => SecondaryStructure::Coil,
                                _ => return Err(invalid("Invalid secondary structure")),
                            },
                        })
                    })
                    .collect::<io::Result<_>>()?;
                if let Some(density) = self.density
                    && let Some(view) = density.restore(&p)?
                {
                    legacy_density_maps.push(view);
                }

                Ok(MoleculeGeneric::Peptide(p))
            }
            MolType::Ligand => {
                let pharmacophore = self
                    .pharmacophore
                    .map(|p| p.restore(common.atoms.len()))
                    .transpose()?
                    .unwrap_or_default();
                let mut mol = MoleculeSmall {
                    common,
                    idents: self.small_ids,
                    pharmacophore,
                    ff_params_loaded: self.parameterized.0,
                    frcmod_loaded: self.parameterized.1,
                    ..Default::default()
                };
                // Not saved; derived, as on a standalone open.
                mol.update_characterization();

                Ok(MoleculeGeneric::Small(mol))
            }
            MolType::NucleicAcid => {
                let (na_type, seq, features) = self
                    .nucleic
                    .ok_or_else(|| invalid("Missing nucleic acid data"))?;
                Ok(MoleculeGeneric::NucleicAcid(MoleculeNucleicAcid {
                    common,
                    residues,
                    na_type,
                    seq,
                    features,
                }))
            }
            MolType::Lipid => {
                let (lmsd_id, hmdb_id, kegg_id, common_name) =
                    self.lipid.ok_or_else(|| invalid("Missing lipid data"))?;
                Ok(MoleculeGeneric::Lipid(MoleculeLipid {
                    common,
                    residues,
                    lmsd_id,
                    hmdb_id,
                    kegg_id,
                    common_name,
                }))
            }
            MolType::Pocket => Ok(MoleculeGeneric::Pocket(Pocket::from(common))),
            MolType::Water => Err(invalid("Standalone water object")),
        }
    }
}

fn kind_byte(kind: MolType) -> u8 {
    match kind {
        MolType::Peptide => 0,
        MolType::Ligand => 1,
        MolType::NucleicAcid => 2,
        MolType::Lipid => 3,
        MolType::Pocket => 4,
        MolType::Water => 5,
    }
}
fn kind_from(kind: u8) -> io::Result<MolType> {
    match kind {
        0 => Ok(MolType::Peptide),
        1 => Ok(MolType::Ligand),
        2 => Ok(MolType::NucleicAcid),
        3 => Ok(MolType::Lipid),
        4 => Ok(MolType::Pocket),
        5 => Ok(MolType::Water),
        _ => Err(invalid("Invalid molecule type")),
    }
}

#[derive(Encode, Decode)]
struct SavedPharmacophore {
    name: String,
    ident: String,
    features: Vec<SavedPharmacophoreFeature>,
    relations: Vec<(bool, usize, usize)>,
    pocket: Option<Common>,
}

#[derive(Encode, Decode)]
struct SavedPharmacophoreFeature {
    kind: u8,
    position: Vec3,
    projected: Option<Vec3>,
    atoms: Vec<usize>,
    projected_atom: Option<usize>,
    strength: f32,
    tolerance: f32,
    motion: Option<Motion>,
    selected: bool,
}

impl SavedPharmacophore {
    fn capture(p: &Pharmacophore) -> Self {
        Self {
            name: p.name.clone(),
            ident: p.mol_ident.clone(),
            pocket: p.pocket.as_ref().map(|p| Common::capture(&p.common)),
            relations: p
                .feature_relations
                .iter()
                .map(|r| match r {
                    FeatureRelation::And((a, b)) => (false, *a, *b),
                    FeatureRelation::Or((a, b)) => (true, *a, *b),
                })
                .collect(),
            features: p
                .features
                .iter()
                .map(|f| SavedPharmacophoreFeature {
                    kind: f.feature_type as u8,
                    position: f.posit,
                    projected: f.posit_projected,
                    atoms: f.atom_i.clone(),
                    projected_atom: f.atom_i_projected,
                    strength: f.strength,
                    tolerance: f.tolerance,
                    motion: f.oscillation.clone(),
                    selected: f.ui_selected,
                })
                .collect(),
        }
    }

    fn restore(self, atom_count: usize) -> io::Result<Pharmacophore> {
        let features = self
            .features
            .into_iter()
            .map(|f| {
                if f.atoms.iter().any(|&a| a >= atom_count)
                    || f.projected_atom.is_some_and(|a| a >= atom_count)
                    || !finite(f.position)
                    || !f.strength.is_finite()
                    || !f.tolerance.is_finite()
                {
                    return Err(invalid("Invalid pharmacophore feature"));
                }

                Ok(PharmacophoreFeature {
                    feature_type: PharmacophoreFeatType::from_u8(f.kind)
                        .ok_or_else(|| invalid("Invalid pharmacophore type"))?,
                    posit: f.position,
                    posit_projected: f.projected,
                    atom_i: f.atoms,
                    atom_i_projected: f.projected_atom,
                    strength: f.strength,
                    tolerance: f.tolerance,
                    oscillation: f.motion,
                    ui_selected: f.selected,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let feature_relations = self
            .relations
            .into_iter()
            .map(|(or, a, b)| {
                if a >= features.len() || b >= features.len() {
                    return Err(invalid("Invalid pharmacophore relation"));
                }

                Ok(if or {
                    FeatureRelation::Or((a, b))
                } else {
                    FeatureRelation::And((a, b))
                })
            })
            .collect::<io::Result<_>>()?;
        let pocket = self
            .pocket
            .map(|p| p.restore().map(Pocket::from))
            .transpose()?;

        Ok(Pharmacophore {
            name: self.name,
            mol_ident: self.ident,
            features,
            feature_relations,
            pocket,
        })
    }
}

#[derive(Encode, Decode)]
struct Frame {
    time: f64,
    positions: Vec<lin_alg::f32::Vec3>,
    velocities: Option<Vec<lin_alg::f32::Vec3>>,
    cell: Option<SimBox>,
    water: [Vec<lin_alg::f32::Vec3>; 3],
}

impl Frame {
    fn capture(s: &Snapshot) -> Self {
        Self {
            time: s.time,
            positions: s.atom_posits.clone(),
            velocities: s.atom_velocities.clone(),
            cell: s.cell,
            water: [
                s.water_o_posits.clone(),
                s.water_h0_posits.clone(),
                s.water_h1_posits.clone(),
            ],
        }
    }

    fn restore(self) -> io::Result<Snapshot> {
        if !self.time.is_finite()
            || self
                .positions
                .iter()
                .chain(self.water.iter().flatten())
                .any(|p| !finite((*p).into()))
            || self.water[0].len() != self.water[1].len()
            || self.water[0].len() != self.water[2].len()
        {
            return Err(invalid("Invalid trajectory frame"));
        }
        let [water_o_posits, water_h0_posits, water_h1_posits] = self.water;

        Ok(Snapshot {
            time: self.time,
            atom_posits: self.positions,
            atom_velocities: self.velocities,
            cell: self.cell,
            water_o_posits,
            water_h0_posits,
            water_h1_posits,
            ..Default::default()
        })
    }
}

#[derive(Encode, Decode)]
struct MolSet {
    name: String,
    mols: Vec<(u8, Common, (usize, usize))>,
    visibility: Vec<bool>,
}

impl MolSet {
    fn capture(set: &ViewerMolSet) -> Self {
        Self {
            name: set.name.clone(),
            mols: set
                .mols
                .iter()
                .map(|m| (kind_byte(m.mol_type), Common::capture(&m.mol), m.range))
                .collect(),
            visibility: set.groups.iter().map(|g| g.visible).collect(),
        }
    }

    fn restore(self) -> io::Result<ViewerMolSet> {
        let mols = self
            .mols
            .into_iter()
            .map(|(kind, common, range)| {
                let mol = common.restore()?;
                if range.1.checked_sub(range.0) != Some(mol.atoms.len()) {
                    return Err(invalid("Invalid trajectory atom range"));
                }

                Ok(ViewerMolecule {
                    mol_type: kind_from(kind)?,
                    mol,
                    range,
                })
            })
            .collect::<io::Result<_>>()?;
        let mut result = ViewerMolSet::new(None, self.name, mols);
        if result.range_overlaps {
            return Err(invalid("Overlapping trajectory atom ranges"));
        }
        for (g, visible) in result.groups.iter_mut().zip(self.visibility) {
            g.visible = visible;
        }

        Ok(result)
    }
}

pub(crate) const MD_MOLECULE_SET_FILE: &str = "molecules.mcmd";
const MD_MOL_SET_MAGIC: &[u8] = b"MCMS1";

pub(crate) fn save_md_mol_set(path: &Path, set: &ViewerMolSet) -> io::Result<()> {
    let bytes = bincode::encode_to_vec(MolSet::capture(set), bincode::config::standard())
        .map_err(invalid)?;
    let mut file = fs::File::create(path)?;
    file.write_all(MD_MOL_SET_MAGIC)?;
    file.write_all(&bytes)
}

pub(crate) fn load_md_mol_set(path: &Path) -> io::Result<ViewerMolSet> {
    let bytes = fs::read(path)?;
    let payload = bytes
        .strip_prefix(MD_MOL_SET_MAGIC)
        .ok_or_else(|| invalid("Invalid MD molecule set"))?;
    let (set, consumed): (MolSet, usize) = bincode::decode_from_slice(
        payload,
        bincode::config::standard().with_limit::<{ 256 << 20 }>(),
    )
    .map_err(invalid)?;
    if consumed != payload.len() {
        return Err(invalid("Unexpected data in MD molecule set"));
    }

    set.restore()
}

pub(crate) const MD_INPUTS_FILE: &str = "molchanica-md.bin";
const MD_INPUTS_MAGIC: &[u8] = b"MCMD1";

#[derive(Encode, Decode)]
struct SavedMdInputs {
    config: dynamics::MdConfig,
    molecules: Vec<Molecule>,
    viewer: MolSet,
    parameters: Vec<(String, String)>,
    peptide_only_near_ligs: bool,
    peptide_static: bool,
    alchemical: Option<f64>,
    gfnff: Option<(Option<f64>, Option<String>)>,
}

pub(crate) struct MdInputs {
    pub config: dynamics::MdConfig,
    pub viewer: ViewerMolSet,
    mols: RestoredMols,
    parameters: HashMap<String, bio_files::md_params::ForceFieldParams>,
    peptide_only_near_ligs: bool,
    peptide_static: bool,
    alchemical: Option<f64>,
    gfnff: Option<(Option<f64>, Option<String>)>,
}

pub(crate) fn save_md_inputs(
    state: &State,
    set: &ViewerMolSet,
    config: &dynamics::MdConfig,
    dir: &Path,
) -> io::Result<()> {
    let mut molecules = Vec::new();
    let mut parameters = Vec::new();
    for (_, _, mol) in expression::objects(state) {
        let common = mol.common();
        if common.selected_for_md.is_none() || mol.mol_type() == MolType::Pocket {
            continue;
        }
        if let Some(params) = state.mol_specific_params.get(&common.ident) {
            let file = Temporary::new("dat");
            params.save_dat(&file.0, "Molchanica MD parameters")?;
            parameters.push((common.ident.clone(), fs::read_to_string(&file.0)?));
        }
        molecules.push(Molecule::capture(&mol, false));
    }

    let gfnff = state.selected_force_field().gfnff();
    if let Some(path) = gfnff.and_then(|set| set.parameter_file.as_ref()) {
        fs::copy(path, dir.join(".param_gfnff.xtb"))?;
    }
    let saved = SavedMdInputs {
        config: config.clone(),
        molecules,
        viewer: MolSet::capture(set),
        parameters,
        peptide_only_near_ligs: state.ui.md.peptide_only_near_ligs,
        peptide_static: state.ui.md.peptide_static,
        alchemical: state
            .ui
            .md
            .alchemical_enabled
            .then_some(state.ui.md.alchemical_lambda),
        gfnff: gfnff.map(|set| (set.total_charge, set.alpb_solvent.clone())),
    };
    let bytes = bincode::encode_to_vec(&saved, bincode::config::standard()).map_err(invalid)?;
    let mut file = fs::File::create(dir.join(MD_INPUTS_FILE))?;
    file.write_all(MD_INPUTS_MAGIC)?;
    file.write_all(&bytes)
}

impl MdInputs {
    pub(crate) fn load(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let bytes = bytes
            .strip_prefix(MD_INPUTS_MAGIC)
            .ok_or_else(|| invalid("Unsupported Molchanica MD input file"))?;
        let (saved, used): (SavedMdInputs, usize) = bincode::decode_from_slice(
            bytes,
            bincode::config::standard().with_limit::<{ 256 << 20 }>(),
        )
        .map_err(invalid)?;
        if used != bytes.len() {
            return Err(invalid("Unexpected data in Molchanica MD inputs"));
        }

        let mut mols = RestoredMols::default();
        for molecule in saved.molecules {
            molecule.restore(&mut mols, &[])?;
        }
        let parameters = saved
            .parameters
            .into_iter()
            .map(|(name, text)| {
                bio_files::md_params::ForceFieldParams::from_dat(&text).map(|params| (name, params))
            })
            .collect::<io::Result<_>>()?;

        Ok(Self {
            config: saved.config,
            viewer: saved.viewer.restore()?,
            mols,
            parameters,
            peptide_only_near_ligs: saved.peptide_only_near_ligs,
            peptide_static: saved.peptide_static,
            alchemical: saved.alchemical,
            gfnff: saved.gfnff,
        })
    }

    pub(crate) fn apply(self, state: &mut State, dir: &Path) {
        fn select<T>(
            current: &mut Vec<T>,
            saved: Vec<T>,
            common: impl Fn(&mut T) -> &mut MoleculeCommon,
        ) {
            for mol in current.iter_mut() {
                common(mol).selected_for_md = None;
            }
            for mut mol in saved {
                let reference = common(&mut mol);
                let existing = current.iter_mut().map(&common).find(|existing| {
                    existing.selected_for_md.is_none()
                        && existing.ident == reference.ident
                        && existing.atom_posits == reference.atom_posits
                        && existing
                            .atoms
                            .iter()
                            .map(|a| a.element)
                            .eq(reference.atoms.iter().map(|a| a.element))
                });
                if let Some(existing) = existing {
                    existing.selected_for_md = reference.selected_for_md;
                } else {
                    current.push(mol);
                }
            }
        }

        select(&mut state.peptides, self.mols.peptides, |mol| {
            &mut mol.common
        });
        select(&mut state.ligands, self.mols.ligands, |mol| &mut mol.common);
        select(&mut state.lipids, self.mols.lipids, |mol| &mut mol.common);
        select(&mut state.nucleic_acids, self.mols.nucleic_acids, |mol| {
            &mut mol.common
        });
        state.mol_specific_params.extend(self.parameters);
        state.ui.md.peptide_only_near_ligs = self.peptide_only_near_ligs;
        state.ui.md.peptide_static = self.peptide_static;
        state.ui.md.alchemical_enabled = self.alchemical.is_some();
        if let Some(lambda) = self.alchemical {
            state.ui.md.alchemical_lambda = lambda;
            state.ui.md.alchemical_lambda_input = lambda.to_string();
        }
        if let Some((charge, solvent)) = self.gfnff
            && let Some(set) = state
                .force_fields
                .params
                .as_mut()
                .and_then(|p| p.gfnff_mut())
        {
            set.total_charge = charge;
            set.alpb_solvent = solvent;
            let path = dir.join(".param_gfnff.xtb");
            set.parameter_file = path.is_file().then_some(path);
        }
        state.force_fields.invalidate();
        state.refresh_force_fields();
    }
}

#[derive(Encode, Decode)]
enum SequenceResidues {
    Protein(Vec<na_seq::AminoAcid>),
    Dna(Vec<Nucleotide>),
    Rna(Vec<Nucleotide>),
}

#[derive(Encode, Decode)]
struct Feature {
    kind: String,
    label: String,
    ranges: Vec<(usize, usize)>,
    strand: u8,
    color: Option<String>,
    qualifiers: Vec<(String, String)>,
}

#[derive(Encode, Decode)]
struct SavedSequence {
    data: SequenceResidues,
    name: String,
    metadata: HashMap<String, String>,
    topology: Option<SeqTopology>,
    features: Vec<Feature>,
    path: Option<PathBuf>,
}

impl SavedSequence {
    fn capture(s: &Sequence) -> Self {
        Self {
            data: match &s.data {
                SequenceData::AminoAcid(v) => SequenceResidues::Protein(v.clone()),
                SequenceData::Dna(v) => SequenceResidues::Dna(v.clone()),
                SequenceData::Rna(v) => SequenceResidues::Rna(v.clone()),
            },
            name: s.name.clone(),
            metadata: s.metadata.clone(),
            topology: s.topology,
            path: s.path.clone(),
            features: s
                .features
                .iter()
                .map(|f| Feature {
                    kind: f.kind.clone(),
                    label: f.label.clone(),
                    ranges: f.ranges.iter().map(|r| (r.start, r.end)).collect(),
                    strand: f.strand as u8,
                    color: f.color.clone(),
                    qualifiers: f.qualifiers.clone(),
                })
                .collect(),
        }
    }

    fn restore(self) -> io::Result<Sequence> {
        let data = match self.data {
            SequenceResidues::Protein(v) => SequenceData::AminoAcid(v),
            SequenceResidues::Dna(v) => SequenceData::Dna(v),
            SequenceResidues::Rna(v) => SequenceData::Rna(v),
        };
        let features = self
            .features
            .into_iter()
            .map(|f| {
                if f.ranges
                    .iter()
                    .any(|&(a, b)| a == 0 || b == 0 || a > data.len() || b > data.len())
                {
                    return Err(invalid("Invalid sequence feature range"));
                }

                Ok(SeqFeature {
                    kind: f.kind,
                    label: f.label,
                    ranges: f
                        .ranges
                        .into_iter()
                        .map(|(start, end)| SeqRange { start, end })
                        .collect(),
                    strand: match f.strand {
                        0 => Strand::None,
                        1 => Strand::Forward,
                        2 => Strand::Reverse,
                        _ => return Err(invalid("Invalid sequence strand")),
                    },
                    color: f.color,
                    qualifiers: f.qualifiers,
                })
            })
            .collect::<io::Result<_>>()?;

        Ok(Sequence {
            data,
            name: self.name,
            metadata: self.metadata,
            topology: self.topology,
            features,
            path: self.path,
        })
    }
}

/// The main on-disk section. See `Project` for the open project in memory.
#[derive(Encode, Decode)]
struct SavedProject {
    sequences: Vec<SavedSequence>,
    parameters: Vec<(String, String)>,
    molecules: Vec<Molecule>,
    camera: CamSnapshot,
    appearance: SceneState,
    scenes: Vec<CamSnapshot>,
    frames: Vec<Frame>,
    mol_sets: Vec<MolSet>,
    active: Option<(u8, usize)>,
}

impl SavedProject {
    /// Selections and annotations use the molecule path as an object key.
    fn remap_objects(&mut self, paths: &HashMap<String, String>) {
        let key = |s: &mut String| {
            if let Some(new) = paths.get(s) {
                s.clone_from(new);
            }
        };
        let quoted: Vec<_> = paths
            .iter()
            .map(|(from, to)| (expression::quote(from), expression::quote(to)))
            .collect();
        let remap_expression = |s: &mut String| {
            for (from, to) in &quoted {
                if s.contains(from) {
                    *s = s.replace(from, to);
                }
            }
        };

        for view in std::iter::once(&mut self.appearance)
            .chain(self.scenes.iter_mut().filter_map(|s| s.scene.as_mut()))
        {
            if let Some(active) = &mut view.active {
                key(active);
            }
            for (id, _, _) in &mut view.objects {
                key(id);
            }
            for id in &mut view.hidden_defaults {
                key(id);
            }
            remap_expression(&mut view.selection);
            for layer in &mut view.layers {
                remap_expression(&mut layer.expression);
                remap_expression(&mut layer.name);
            }
            for selection in &mut view.selections {
                remap_expression(&mut selection.expression);
            }

            let inspection = &mut view.inspection;
            for atom in inspection
                .measurements
                .iter_mut()
                .flat_map(|m| &mut m.atoms)
                .chain(inspection.labels.iter_mut().flat_map(|l| &mut l.atoms))
            {
                if !atom.trajectory {
                    key(&mut atom.object);
                }
            }
            for color in &mut inspection.colors {
                key(&mut color.object);
            }
            for (mut id, colors) in std::mem::take(&mut inspection.solid_colors) {
                key(&mut id);
                inspection.solid_colors.insert(id, colors);
            }
        }
    }
}

fn active_site(mol: &MolGenericRef<'_>) -> Vec<usize> {
    let MolGenericRef::Peptide(p) = mol else {
        return Vec::new();
    };

    p.residues
        .iter()
        .enumerate()
        .filter(|(_, r)| r.active_site)
        .map(|(i, _)| i)
        .collect()
}

/// Saves, and sets this as the open project.
pub fn save(state: &mut State, scene: &Scene, path: &Path) -> io::Result<()> {
    state.ui.tool_windows.collect_runs(&mut state.experiment);
    state.project = Some(write_snapshot(state, scene, path)?);
    record_history(state, path);

    Ok(())
}

/// Write a project without switching scenes or changing recent files.
pub(crate) fn write_snapshot(state: &State, scene: &Scene, path: &Path) -> io::Result<Project> {
    let temporary = path.with_file_name(format!(".molchanica-{:016x}.tmp", rand::random::<u64>()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| {
        let name = encode_snapshot(state, scene, &mut file, None)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)?;

        Ok(Project {
            name,
            path: path.to_owned(),
        })
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }

    result
}

fn encode_snapshot(
    state: &State,
    scene: &Scene,
    mut file: impl Write,
    portable: Option<&[experiment::Run]>,
) -> io::Result<String> {
    if state.volatile.operating_mode != OperatingMode::Primary {
        return Err(invalid("Finish molecule editing before saving a project"));
    }

    let viewer = &state.volatile.md_local.viewer;
    let mut parameters = Vec::new();
    for (name, params) in &state.mol_specific_params {
        let file = Temporary::new("dat");
        params.save_dat(&file.0, "Molchanica project parameters")?;
        parameters.push((name.clone(), fs::read_to_string(&file.0)?));
    }
    let objects = expression::objects(state);
    // Per molecule saved: indices of its active-site residues.
    let active_sites: Vec<Vec<usize>> = objects.iter().map(|(_, _, m)| active_site(m)).collect();

    let mut project = SavedProject {
        sequences: state.sequences.iter().map(SavedSequence::capture).collect(),
        parameters,
        molecules: objects
            .iter()
            .map(|(_, _, m)| Molecule::capture(m, true))
            .collect(),
        camera: CamSnapshot::from_cam(&scene.camera, "Current view".into()),
        appearance: SceneState::capture(state, scene),
        scenes: state.cam_snapshots.clone(),
        frames: viewer.snapshots.iter().map(|s| Frame::capture(s)).collect(),
        mol_sets: viewer.mol_sets.iter().map(MolSet::capture).collect(),
        active: state.volatile.active_mol.map(|(k, i)| (kind_byte(k), i)),
    };
    let mut originals = HashMap::new();
    let mut paths = HashMap::new();
    for (i, mol) in project.molecules.iter_mut().enumerate() {
        let common = &mut mol.common;
        let source = common
            .path
            .as_ref()
            .and_then(|path| state.experiment.originals.get(path));
        if portable.is_some()
            && let Some(old) = common.path.take()
        {
            common.path = source.map(|_| experiment::archive::original_path(i, &old));
            let new = common
                .path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| common.ident.clone());
            paths.insert(old.to_string_lossy().into_owned(), new);
        }

        if let (Some(path), Some(bytes)) = (&common.path, source) {
            originals.insert(path.clone(), bytes.clone());
        }
    }
    if portable.is_some() {
        project.remap_objects(&paths);
        for seq in &mut project.sequences {
            seq.path = None;
        }
        for set in &mut project.mol_sets {
            for (_, mol, _) in &mut set.mols {
                mol.path = None;
            }
        }
    }
    let runs = portable.unwrap_or(&state.experiment.runs);
    let has_experiment = portable.is_some() || !runs.is_empty() || !originals.is_empty();
    let cfg = bincode::config::standard();
    let mut bytes = bincode::encode_to_vec(project, cfg).map_err(invalid)?;
    let mut volumes: Vec<_> = state.volumes.saved().collect();
    let names = (
        state.volumes.names(),
        state
            .wavefunctions
            .iter()
            .map(|item| item.name.clone())
            .collect::<Vec<_>>(),
    );
    let mut maps = state
        .density_maps
        .items
        .iter()
        .map(SavedDensityMap::capture)
        .collect::<io::Result<Vec<_>>>()?;
    let orbitals: Vec<_> = state
        .wavefunctions
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let path = if portable.is_some() {
                experiment::archive::wavefunction_path(i).into()
            } else {
                item.path.clone()
            };

            (path, item.source.as_ref())
        })
        .collect();
    if portable.is_some() {
        for map in &mut maps {
            map.path = None;
        }
        for volume in &mut volumes {
            // A wavefunction and its orbital preview share a path.
            volume.path = match state
                .wavefunctions
                .iter()
                .position(|w| w.path == volume.path)
            {
                Some(i) => orbitals[i].0.clone(),
                None => volume.path.file_name().unwrap_or_default().into(),
            };
        }
    }

    let meta = SavedMeta {
        name: state
            .project
            .as_ref()
            .map(|p| p.name.clone())
            .unwrap_or_default(),
        mol_order: state
            .ui
            .mol_picker
            .order
            .iter()
            .map(|&(k, i)| {
                (
                    match k {
                        PickerKind::Topology => TOPOLOGY_KIND,
                        PickerKind::Molecule(kind) => kind_byte(kind),
                    },
                    i,
                )
            })
            .collect(),
    };

    bytes.extend(bincode::encode_to_vec((volumes, state.volumes.active), cfg).map_err(invalid)?);
    bytes.extend(bincode::encode_to_vec((maps, state.density_maps.active), cfg).map_err(invalid)?);
    bytes.extend(bincode::encode_to_vec(orbitals, cfg).map_err(invalid)?);
    bytes.extend(bincode::encode_to_vec(names, cfg).map_err(invalid)?);
    bytes.extend(bincode::encode_to_vec(&meta, cfg).map_err(invalid)?);
    bytes.extend(bincode::encode_to_vec(&active_sites, cfg).map_err(invalid)?);

    let mut sets = Vec::new();
    for topology in &state.small_mol_topologies {
        let mut data = Vec::new();
        topology.to_mol2_set()?.write_to(&mut data)?;
        sets.push(String::from_utf8(data).map_err(invalid)?);
    }
    let surfaces = state.volumes.surfaces(&state.wavefunctions);
    let magic = if !has_experiment && sets.is_empty() && surfaces.is_empty() {
        ACTIVE_SITE_MAGIC
    } else {
        bytes.extend(bincode::encode_to_vec(sets, cfg).map_err(invalid)?);
        bytes
            .extend(bincode::encode_to_vec(&state.ui.mol_picker.topologies, cfg).map_err(invalid)?);
        if !has_experiment && surfaces.is_empty() {
            TOPOLOGY_PICKER_MAGIC
        } else {
            bytes.extend(bincode::encode_to_vec(surfaces, cfg).map_err(invalid)?);
            if has_experiment {
                bytes.extend(
                    bincode::encode_to_vec((portable.is_some(), originals, runs), cfg)
                        .map_err(invalid)?,
                );
                EXPERIMENT_MAGIC
            } else {
                SURFACE_MAGIC
            }
        }
    };

    if bytes.len() as u64 > MAX_BYTES {
        return Err(invalid("Project exceeds 1 GiB"));
    }

    file.write_all(magic)?;
    let mut encoder = GzEncoder::new(file, Compression::default());
    encoder.write_all(&bytes)?;
    encoder.finish()?;

    Ok(meta.name)
}

/// Adds the project to recent files, to reopen at startup. Items it holds or replaced won't also
/// reopen.
fn record_history(state: &mut State, path: &Path) {
    for history in &mut state.to_save.open_history {
        if history.type_.replaced_by_project() {
            history.last_session = false;
        }
    }

    let name = state.project.as_ref().map(Project::display_name);
    state.update_history(path, OpenType::Project, name);
    state.update_save_prefs();
}

/// Opens a project, replacing the workspace, and sets it as the open project.
pub fn load(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    path: &Path,
) -> io::Result<()> {
    if !state.volatile.ongoing_computations.list().is_empty() {
        return Err(invalid(
            "Wait for active computations before opening a project",
        ));
    }

    apply(read(path)?, state, scene, updates, path);
    record_history(state, path);

    Ok(())
}

/// A project read and validated, but not applied. Built off the UI thread at startup.
pub(crate) struct Loaded {
    experiment: experiment::Experiment,
    conformer_sets: Vec<MoleculeSmallTopology>,
    topology_picker: TopologyPicker,
    mols: RestoredMols,
    volumes: crate::volume::Volumes,
    wavefunctions: Vec<crate::wavefunction::Item>,
    density_maps: crate::reflection::DensityMaps,
    sequences: Vec<Sequence>,
    pub(crate) parameters: HashMap<String, bio_files::md_params::ForceFieldParams>,
    frames: Vec<std::sync::Arc<Snapshot>>,
    mol_sets: Vec<ViewerMolSet>,
    camera: CamSnapshot,
    appearance: SceneState,
    scenes: Vec<CamSnapshot>,
    active: Option<(u8, usize)>,
    meta: SavedMeta,
}

impl Loaded {
    pub(crate) fn molecules(&self) -> impl Iterator<Item = MolGenericRef<'_>> {
        let m = &self.mols;

        m.peptides
            .iter()
            .map(MolGenericRef::Peptide)
            .chain(m.ligands.iter().map(MolGenericRef::Small))
            .chain(m.nucleic_acids.iter().map(MolGenericRef::NucleicAcid))
            .chain(m.lipids.iter().map(MolGenericRef::Lipid))
            .chain(m.pockets.iter().map(MolGenericRef::Pocket))
    }
}

/// Reads and validates a project, without touching state.
pub(crate) fn read(path: &Path) -> io::Result<Loaded> {
    let mut file = fs::File::open(path)?;
    let mut magic = vec![0; MAGIC.len()];
    file.read_exact(&mut magic)?;
    if ![
        MAGIC,
        LEGACY_MAGIC,
        VOLUME_MAGIC,
        DENSITY_MAGIC,
        ORBITAL_MAGIC,
        NAMED_MAGIC,
        META_MAGIC,
        ACTIVE_SITE_MAGIC,
        CONFORMER_MAGIC,
        TOPOLOGY_PICKER_MAGIC,
        SURFACE_MAGIC,
        EXPERIMENT_MAGIC,
    ]
    .contains(&magic.as_slice())
    {
        return Err(invalid("Unsupported Molchanica project version"));
    }
    let mut bytes = Vec::new();
    GzDecoder::new(file)
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(invalid("Project exceeds 1 GiB"));
    }
    let (mut project, read): (SavedProject, usize) = bincode::decode_from_slice(
        &bytes,
        bincode::config::standard().with_limit::<1073741824>(),
    )
    .map_err(invalid)?;
    let has_surfaces = magic == SURFACE_MAGIC || magic == EXPERIMENT_MAGIC;
    let has_picker = magic == TOPOLOGY_PICKER_MAGIC || has_surfaces;
    let has_conformers = magic == CONFORMER_MAGIC || has_picker;
    let has_active_site = magic == ACTIVE_SITE_MAGIC || has_conformers;
    let has_meta = magic == META_MAGIC || has_active_site;
    let named = magic == NAMED_MAGIC || has_meta;
    let has_orbitals = magic == ORBITAL_MAGIC || named;
    let has_density = magic == DENSITY_MAGIC || has_orbitals;

    let ((mut volumes, active_volume), volume_bytes): (
        (Vec<crate::volume::SavedVolume>, Option<usize>),
        _,
    ) = if magic == VOLUME_MAGIC || has_density {
        bincode::decode_from_slice(
            &bytes[read..],
            bincode::config::standard().with_limit::<1073741824>(),
        )
        .map_err(invalid)?
    } else {
        ((Vec::new(), None), 0)
    };
    let mut density_maps = crate::reflection::DensityMaps::default();
    let density_bytes = if has_density {
        let ((maps, active), consumed): (
            (Vec<SavedDensityMap<DensityGrid>>, Option<usize>),
            usize,
        ) = bincode::decode_from_slice(
            &bytes[read + volume_bytes..],
            bincode::config::standard().with_limit::<1073741824>(),
        )
        .map_err(invalid)?;
        for map in maps {
            density_maps.push(map.restore()?);
        }
        density_maps.active = active.filter(|&i| i < density_maps.items.len());

        consumed
    } else {
        0
    };
    let offset = read + volume_bytes + density_bytes;
    let (mut wavefunctions, orbital_bytes) = if has_orbitals {
        let (saved, consumed): (Vec<(std::path::PathBuf, String)>, usize) =
            bincode::decode_from_slice(
                &bytes[offset..],
                bincode::config::standard().with_limit::<1073741824>(),
            )
            .map_err(invalid)?;
        let items: Vec<_> = saved
            .into_iter()
            .map(|(path, source)| crate::wavefunction::Item::new(path, source))
            .collect::<io::Result<_>>()?;
        (items, consumed)
    } else {
        (Vec::new(), 0)
    };
    let offset = offset + orbital_bytes;

    type Names = Vec<Option<String>>;
    let ((volume_names, wavefunction_names), name_bytes): ((Names, Names), _) = if named {
        bincode::decode_from_slice(
            &bytes[offset..],
            bincode::config::standard().with_limit::<1073741824>(),
        )
        .map_err(invalid)?
    } else {
        Default::default()
    };
    let offset = offset + name_bytes;

    let (meta, meta_bytes): (Option<SavedMeta>, _) = if has_meta {
        let (meta, consumed) = bincode::decode_from_slice(
            &bytes[offset..],
            bincode::config::standard().with_limit::<1073741824>(),
        )
        .map_err(invalid)?;
        (Some(meta), consumed)
    } else {
        (None, 0)
    };
    let offset = offset + meta_bytes;

    // Per molecule: indices of its active-site residues.
    let (active_sites, active_site_bytes): (Vec<Vec<usize>>, _) = if has_active_site {
        bincode::decode_from_slice(
            &bytes[offset..],
            bincode::config::standard().with_limit::<1073741824>(),
        )
        .map_err(invalid)?
    } else {
        (vec![Vec::new(); project.molecules.len()], 0)
    };
    let offset = offset + active_site_bytes;
    let mut conformer_sets = Vec::new();
    let set_bytes = if has_conformers {
        let (files, consumed): (Vec<String>, _) = bincode::decode_from_slice(
            &bytes[offset..],
            bincode::config::standard().with_limit::<1073741824>(),
        )
        .map_err(invalid)?;
        for file in files {
            conformer_sets.push(bio_files::Mol2ConformerSet::new(&file)?.try_into()?);
        }

        consumed
    } else {
        0
    };
    let offset = offset + set_bytes;
    let (topology_picker, picker_bytes): (TopologyPicker, _) = if has_picker {
        bincode::decode_from_slice(
            &bytes[offset..],
            bincode::config::standard().with_limit::<1073741824>(),
        )
        .map_err(invalid)?
    } else {
        Default::default()
    };
    let offset = offset + picker_bytes;
    let (surfaces, surface_bytes): (Vec<crate::volume::SavedSurface>, _) = if has_surfaces {
        bincode::decode_from_slice(
            &bytes[offset..],
            bincode::config::standard().with_limit::<1073741824>(),
        )
        .map_err(invalid)?
    } else {
        Default::default()
    };

    let offset = offset + surface_bytes;
    let (experiment, used) = if magic == EXPERIMENT_MAGIC {
        let ((portable, mut data), used): ((bool, experiment::Experiment), _) =
            bincode::decode_from_slice(
                &bytes[offset..],
                bincode::config::standard().with_limit::<1073741824>(),
            )
            .map_err(invalid)?;
        if portable {
            let root = std::path::absolute(path)?
                .parent()
                .ok_or_else(|| invalid("Missing experiment folder"))?
                .to_owned();
            for run in &mut data.runs {
                run.directory = experiment::resolve(&root, &run.directory)?;
            }
            for volume in &mut volumes {
                if volume.path.starts_with("results") {
                    volume.path = experiment::resolve(&root, &volume.path)?;
                }
            }
            for item in &mut wavefunctions {
                item.path = experiment::resolve(&root, &item.path)?;
            }

            let mut paths = HashMap::new();
            for molecule in &mut project.molecules {
                if let Some(input) = &mut molecule.common.path {
                    let full = experiment::resolve(&root, input)?;
                    paths.insert(
                        input.to_string_lossy().into_owned(),
                        full.to_string_lossy().into_owned(),
                    );
                    let source = data
                        .originals
                        .remove(input)
                        .ok_or_else(|| invalid("Missing experiment input"))?;
                    data.originals.insert(full.clone(), source);
                    *input = full;
                }
            }
            project.remap_objects(&paths);
        }

        (data, used)
    } else {
        Default::default()
    };

    if offset + used != bytes.len() {
        return Err(invalid("Trailing project data"));
    }
    if active_sites.len() != project.molecules.len() {
        return Err(invalid("Invalid active-site residues"));
    }

    let mut volumes = crate::volume::Volumes::restore(volumes, volume_names, active_volume)?;
    if magic == SURFACE_MAGIC || !surfaces.is_empty() {
        volumes.restore_surfaces(surfaces, &mut wavefunctions)?;
    }

    for (item, name) in wavefunctions.iter_mut().zip(wavefunction_names) {
        item.name = name;
    }
    project.appearance.validate().map_err(invalid)?;
    for snapshot in &project.scenes {
        if let Some(appearance) = &snapshot.scene {
            appearance.validate().map_err(invalid)?;
        }
    }
    let mut restored = RestoredMols::default();
    for (molecule, active_site) in project.molecules.into_iter().zip(&active_sites) {
        molecule.restore(&mut restored, active_site)?;
    }
    let mut linked = HashSet::new();
    for (&(set, pose), &ligand) in &topology_picker.ligands {
        if !conformer_sets
            .get(set)
            .is_some_and(|t: &MoleculeSmallTopology| pose < t.conformers().len())
            || ligand >= restored.ligands.len()
            || !linked.insert(ligand)
        {
            return Err(invalid("Invalid conformer scene ligand"));
        }
    }
    if topology_picker
        .active
        .is_some_and(|i| i >= conformer_sets.len())
        || topology_picker
            .collapsed
            .iter()
            .any(|&i| i >= conformer_sets.len())
    {
        return Err(invalid("Invalid sidebar topology index"));
    }

    // Saved trajectories refer to the original atom counts.
    if project.frames.is_empty() {
        for peptide in &mut restored.peptides {
            repair_saved_peptide(peptide)?;
        }
    }

    for mut view in std::mem::take(&mut restored.legacy_density_maps) {
        view.display.surface = !project.appearance.visibility.hide_density_surface;
        view.display.dots = !project.appearance.visibility.hide_density_point_cloud;
        view.display.contour = project.appearance.density_iso;
        let i = density_maps.push(view);
        density_maps.active.get_or_insert(i);
    }
    let sequences = project
        .sequences
        .into_iter()
        .map(SavedSequence::restore)
        .collect::<io::Result<_>>()?;
    let parameters = project
        .parameters
        .into_iter()
        .map(|(name, text)| {
            bio_files::md_params::ForceFieldParams::from_dat(&text).map(|params| (name, params))
        })
        .collect::<io::Result<_>>()?;
    let frames = project
        .frames
        .into_iter()
        .map(|frame| frame.restore().map(std::sync::Arc::new))
        .collect::<io::Result<Vec<_>>>()?;
    let sets = project
        .mol_sets
        .into_iter()
        .map(MolSet::restore)
        .collect::<io::Result<_>>()?;
    if !finite(project.camera.position.into())
        || !project.camera.far.is_finite()
        || project.camera.far <= project.appearance.near
        || !project.appearance.near.is_finite()
        || project.appearance.near <= 0.
        || !project.appearance.fov.is_finite()
        || !(0.01..3.13).contains(&project.appearance.fov)
    {
        return Err(invalid("Invalid project camera"));
    }

    // Empty for older projects; the sidebar fills in the default order.
    let meta = meta.unwrap_or(SavedMeta {
        name: String::new(),
        mol_order: Vec::new(),
    });

    Ok(Loaded {
        experiment,
        mols: restored,
        conformer_sets,
        topology_picker,
        volumes,
        wavefunctions,
        density_maps,
        sequences,
        parameters,
        frames,
        mol_sets: sets,
        camera: project.camera,
        appearance: project.appearance,
        scenes: project.scenes,
        active: project.active,
        meta,
    })
}

/// Complete termini in saved mmCIF proteins without moving or reordering existing atoms.
fn repair_saved_peptide(peptide: &mut MoleculePeptide) -> io::Result<()> {
    if peptide.source_cif.is_none() {
        return Ok(());
    }

    let common = &mut peptide.common;
    let mut residues: Vec<_> = peptide.residues.iter().map(Residue::to_generic).collect();
    let mut ends_changed = false;
    for chain in &peptide.chains {
        let members = chain.atoms.iter().filter_map(|&i| {
            let r = common.atoms[i].residue?;
            matches!(residues[r].res_type, ResidueType::AminoAcid(_)).then_some(r)
        });
        let (Some(first), Some(last)) = (members.clone().min(), members.max()) else {
            continue;
        };
        if first != last {
            ends_changed |= residues[first].end != ResidueEnd::NTerminus
                || residues[last].end != ResidueEnd::CTerminus;
            residues[first].end = ResidueEnd::NTerminus;
            residues[last].end = ResidueEnd::CTerminus;
        }
    }

    let mut atoms: Vec<_> = common.atoms.iter().map(Atom::to_generic).collect();
    let mut chains: Vec<_> = peptide.chains.iter().map(Chain::to_generic).collect();
    // Keep both the reference and displayed conformations.
    let mut displayed = atoms.clone();
    for (atom, &position) in displayed.iter_mut().zip(&common.atom_posits) {
        atom.posit = position;
    }
    let displayed_bonds =
        complete_c_termini(&mut displayed, &mut residues.clone(), &mut chains.clone())
            .map_err(invalid)?;
    let new_bonds = complete_c_termini(&mut atoms, &mut residues, &mut chains).map_err(invalid)?;
    if !ends_changed && new_bonds.is_empty() {
        return Ok(());
    }

    let atom_count = common.atoms.len();
    let by_serial: HashMap<_, _> = common
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| (a.serial_number, i))
        .collect();
    let displayed: HashMap<_, _> = displayed[atom_count..]
        .iter()
        .zip(displayed_bonds)
        .map(|(a, b)| (b.atom_0_sn, a.posit))
        .collect();
    for (residue, repaired) in peptide.residues.iter_mut().zip(residues) {
        residue.end = repaired.end;
        if matches!(residue.res_type, ResidueType::AminoAcid(_)) {
            for &i in &residue.atoms {
                common.atoms[i].force_field_type = None;
                common.atoms[i].partial_charge = None;
            }
        }
    }

    for (oxygen, bond) in atoms[atom_count..].iter().zip(new_bonds) {
        let carbon_i = by_serial[&bond.atom_0_sn];
        let carbon = &common.atoms[carbon_i];
        let (Some(res_i), Some(chain_i)) = (carbon.residue, carbon.chain) else {
            continue;
        };
        let oxygen_i = common.atoms.len();
        let mut atom = Atom::from(oxygen);
        atom.role = Some(AtomRole::O_Backbone);
        atom.residue = Some(res_i);
        atom.chain = Some(chain_i);
        common.atoms.push(atom);
        common.atom_posits.push(
            displayed
                .get(&bond.atom_0_sn)
                .copied()
                .unwrap_or(oxygen.posit),
        );
        common.bonds.push(Bond {
            atom_0: carbon_i,
            atom_1: oxygen_i,
            is_backbone: true,
            ..Bond::new_basic(bond.atom_0_sn, bond.atom_1_sn, bond.bond_type)
        });
        peptide.residues[res_i].atoms.push(oxygen_i);
        peptide.residues[res_i].atom_sns.push(oxygen.serial_number);
        peptide.chains[chain_i].atoms.push(oxygen_i);
        peptide.chains[chain_i].atom_sns.push(oxygen.serial_number);
    }

    common.update_next_sn();
    common.build_adjacency_list();
    if let Some(text) = peptide.source_cif.take() {
        peptide.set_source_cif(text)?;
    }

    Ok(())
}

/// Replaces the workspace with a read project, and sets it as the open project. Doesn't touch
/// recent files.
pub(crate) fn apply(
    project: Loaded,
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    path: &Path,
) {
    let Loaded {
        experiment,
        mols: restored,
        conformer_sets,
        topology_picker,
        volumes,
        wavefunctions,
        density_maps,
        sequences,
        parameters,
        frames,
        mol_sets: sets,
        camera,
        appearance,
        scenes,
        active,
        meta,
    } = project;

    state.experiment = experiment;
    state.ui.project_table = Default::default();
    state.ui.tool_windows.clear_project_runs();
    state.ui.experiment_export.reset();
    state.peptides = restored.peptides;
    state.ligands = restored.ligands;
    state.ui.binding.reset_inputs();
    state.volatile.dialogs.conformer_import = None;
    state.small_mol_topologies = conformer_sets;
    state.ui.mol_picker.topologies = topology_picker;
    state.nucleic_acids = restored.nucleic_acids;
    state.lipids = restored.lipids;
    state.pockets = restored.pockets;
    state.volumes = volumes;
    state.wavefunctions = wavefunctions;
    state.density_maps = density_maps;
    scene.meshes[crate::render::MESH_VOLUME] = graphics::Mesh::default();
    scene.meshes[crate::render::MESH_VOLUME_APART] = graphics::Mesh::default();
    let mesh_start = crate::render::MESH_POCKET_START;
    scene.meshes.resize_with(
        scene
            .meshes
            .len()
            .max(mesh_start + state.pockets.len() + state.ligands.len()),
        graphics::Mesh::default,
    );
    for pocket in &state.pockets {
        scene.meshes[mesh_start + pocket.mesh_i_rel] = pocket.surface_mesh.clone();
    }
    for (i, ligand) in state.ligands.iter_mut().enumerate() {
        // Cached PubChem values override some computed ones, as on a standalone open.
        let cached = ligand
            .idents
            .iter()
            .find_map(|id| state.to_save.pubchem_properties_map.get(id));
        if let Some(props) = cached {
            ligand.update_idents_and_char_from_pubchem(props);
        }

        if let Some(pocket) = &mut ligand.pharmacophore.pocket {
            pocket.mesh_i_rel = state.pockets.len() + i;
            scene.meshes[mesh_start + pocket.mesh_i_rel] = pocket.surface_mesh.clone();
        }
    }
    state.sequences = sequences;
    state.mol_specific_params = parameters;
    state.trajectories.clear();
    if !frames.is_empty() {
        state
            .trajectories
            .push(crate::md::trajectory::Trajectory::new_in_memory(
                frames.clone(),
                "Project trajectory".into(),
                0.,
            ));
        state.trajectories.last_mut().unwrap().ui_active = true;
    }
    state.volatile.thread_receivers = Default::default();
    state.volatile.session_restore_started = true;
    state.volatile.operating_mode = OperatingMode::Primary;
    state.volatile.mol_manip = Default::default();
    state.ui.imd_enabled = false;
    state.volatile.representations = Default::default();
    state.volatile.flags = Default::default();
    state.volatile.md_local = Default::default();
    state.volatile.md_local.viewer.snapshots = frames;
    state.volatile.md_local.viewer.mol_sets = sets;
    state.volatile.active_seq = None;
    state.ui.seq_selection.clear();
    state.volatile.aa_seq_display_cache.dirty = true;
    state.cam_snapshots = scenes;
    state.volatile.active_mol = active.and_then(|(k, i)| {
        kind_from(k)
            .ok()
            .and_then(|k| state.get_mol(k, i).map(|_| (k, i)))
    });
    state.volatile.active_peptide = (!state.peptides.is_empty()).then_some(0);

    let mut order = Vec::new();
    for (k, i) in meta.mol_order {
        let k = if k == TOPOLOGY_KIND && i < state.small_mol_topologies.len() {
            PickerKind::Topology
        } else if let Ok(kind) = kind_from(k)
            && state.get_mol(kind, i).is_some()
        {
            PickerKind::Molecule(kind)
        } else {
            continue;
        };

        if !order.contains(&(k, i)) {
            order.push((k, i));
        }
    }
    state.ui.mol_picker.order = order;
    state.project = Some(Project {
        name: meta.name,
        path: path.to_owned(),
    });

    state.ui.cam_snapshot = None;
    state.ui.inspection.stop_picking();
    scene.entities.clear();
    scene.camera.position = camera.position;
    scene.camera.orientation = camera.orientation;
    scene.camera.far = camera.far;
    appearance.apply_view(state, scene, updates);
    state.ui.inspection.colors = state.to_save.inspection.colors.clone();
    state.ui.inspection.charge_palette = state.to_save.inspection.charge_palette;
    state.ui.inspection.solid_colors = state.to_save.inspection.solid_colors.clone();
    state.volatile.flags.scene_restored = true;
    updates.entities = EntityUpdate::All;
    updates.meshes = true;
    updates.lighting = true;
}

pub(crate) fn close_blocker(state: &State) -> Option<&'static str> {
    if !state.volatile.ongoing_computations.list().is_empty() {
        return Some("Wait for active computations to finish before closing everything.");
    }

    if state.volatile.operating_mode != OperatingMode::Primary {
        return Some("Finish molecule editing before closing everything.");
    }

    None
}

/// Closes everything in the workspace, including the project if open.
pub fn close(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
) -> io::Result<()> {
    if let Some(reason) = close_blocker(state) {
        return Err(invalid(reason));
    }

    state.volatile.dialogs.conformer_import = None;
    state.small_mol_topologies.clear();
    state.ui.mol_picker.topologies = Default::default();
    state
        .ui
        .mol_picker
        .order
        .retain(|(kind, _)| *kind != PickerKind::Topology);

    // Last first, so earlier indices stay valid.
    let mols: Vec<_> = expression::objects(state)
        .iter()
        .map(|(k, i, _)| (*k, *i))
        .collect();
    for (k, i) in mols.into_iter().rev() {
        close_mol(k, i, state, scene, redraw, updates);
    }
    for i in (0..state.trajectories.len()).rev() {
        crate::md::trajectory::close_traj(state, i, scene, redraw, updates);
    }
    for i in (0..state.sequences.len()).rev() {
        state.close_sequence(i);
    }
    for i in (0..state.volumes.names().len()).rev() {
        crate::volume::close(state, scene, i);
    }
    for i in (0..state.wavefunctions.len()).rev() {
        crate::wavefunction::close(state, i);
    }
    for i in (0..state.density_maps.items.len()).rev() {
        state.close_density(i);
    }

    state.mol_specific_params.clear();
    state.experiment = Default::default();
    state.ui.project_table = Default::default();
    state.ui.tool_windows.clear_project_runs();
    state.ui.experiment_export.reset();
    state
        .volatile
        .md_local
        .clear_snaps(&mut scene.entities, redraw);
    state.volatile.md_local = Default::default();

    // Don't reopen it at startup.
    if let Some(project) = state.project.take() {
        for history in &mut state.to_save.open_history {
            if history.type_ == OpenType::Project && history.path == project.path {
                history.last_session = false;
            }
        }
        state.to_save.save_flag = true;
    }

    updates.entities = EntityUpdate::All;
    updates.meshes = true;

    Ok(())
}
