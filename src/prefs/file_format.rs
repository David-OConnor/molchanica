//! For saving and loading `ToSave` to disk. We use a binary format to save disk space and time. It's
//! a simple packet-based format; this makes existing save files robust to changes in the struct. Some parts
//! of it will break, but the parts broken are contained in the packet affected.
//!
//! Packets can be in any order, and there can be any number of packets. Each packet carries its own
//! length, so unknown packets (e.g. from a newer version) can be skipped without losing the rest of the file.
//!
//! Uses the `.mca` file extension.
//!
//! Serialization strategy: all *molchanica* structs are hand-rolled inline here (little-endian via the
//! `copy_le!` / `parse_le!` macros, length-prefixed for variable data). No helper sub-functions. Types
//! from external crates (`dynamics`, `bio_apis`, `lin_alg`, `graphics`) that already implement bincode's
//! `Encode`/`Decode` are stored as length-prefixed bincode blobs.
//!
//! Note: the `parse_le!` macro (and raw slicing) panics on truncated/corrupt payloads rather than
//! returning an error. The file-level framing (`McaHeader`, packet bounds) is still bounds-checked so a
//! missing or short file is reported as an error (and treated as "first run") instead of crashing.

#![allow(unused_assignments)]

use std::{
    collections::HashMap,
    fs, io,
    io::{Cursor, Read},
    path::{Path, PathBuf},
};

use chrono::{TimeZone, Utc};
use graphics::GraphicsSettings;
use mol_defs::{
    copy_le,
    molecules::{
        MolIdent,
        lipid::LipidShape,
        nucleic_acid::{NucleicAcidType, Strands},
    },
    parse_le,
    sfc_mesh::MeshColoring,
};

use crate::{
    docking::DockingSite,
    drawing::{ActiveSiteView, MoleculeView},
    external_tools::{Tool, remote::ComputeTarget},
    md::MdBackend,
    prefs::{
        ControlSchemeType, ControlSettings, DEFAULT_FLOOR_GRID_SPACING, DepthMode, Graphics,
        MdPrefs, OpenHistory, OpenType, PerMolToSave, ToSave, UiPrefs,
    },
    selection::{Selection, ViewSelLevel},
    state::{
        CamSnapshot, DistFilter, LABEL_MAX_DIST_DEFAULT, LABEL_MAX_DIST_MAX, LABEL_MAX_DIST_MIN,
        LabelSizes, LabelVis, LipidUi, MsaaSetting, NucleicAcidUi, ResColoring, ResidueLabel,
        UiVisibility, Visibility,
    },
};

/// A compact single-byte representation, for enums stored in this format.
///
/// This is a trait rather than a set of inherent methods because several of the enums we store
/// (`MeshColoring`, `LipidShape`, ...) are defined in `mol_defs`, and how *this* file format encodes
/// them is our concern, not theirs.
trait PrefsByte: Sized {
    fn to_u8(self) -> u8;
    fn from_u8(v: u8) -> Self;
}

/// As `PrefsByte`, for types needing more than a single byte.
trait PrefsBytes: Sized {
    fn to_bytes(&self) -> Vec<u8>;
    fn from_bytes(data: &[u8]) -> io::Result<Self>;
}

/// A sanity check: The start byte will always be this.
const MCA_START_BYTE: u8 = 0x69;
/// Bumped if we ever need to branch on layout changes at the file level.
const MCA_VERSION: u8 = 1;

const MCA_HEADER_SIZE: usize = 3; // start byte, version, packet count.
const PACKET_HEADER_SIZE: usize = 5; // packet type (1) + payload length (4).

#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
/// The repr is the byte which uniquely identifies the packet type. These
/// loosely correspond to `ToSave` fields, but may diverge as required.
enum PacketType {
    PerMol = 0,
    OpenHistory = 1,
    ControlScheme = 2,
    Graphics = 3,
    ControlSettings = 4,
    Md = 5,
    UiPrefs = 6,
    PubchemProps = 7,
    Lipid = 8,
    NucleicAcid = 9,
    /// Loose scalar fields that don't warrant their own packet.
    Misc = 10,
    SelectionsAndRepresentations = 11,
    Inspection = 12,
    CommandMacros = 13,
    RecentMdRuns = 14,
    RemoteCompute = 15,
    QuantumThreads = 16,
    ExternalExecutables = 17,
    #[cfg(windows)]
    QuantumWsl = 18,
}

impl PacketType {
    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::PerMol,
            1 => Self::OpenHistory,
            2 => Self::ControlScheme,
            3 => Self::Graphics,
            4 => Self::ControlSettings,
            5 => Self::Md,
            6 => Self::UiPrefs,
            7 => Self::PubchemProps,
            8 => Self::Lipid,
            9 => Self::NucleicAcid,
            10 => Self::Misc,
            11 => Self::SelectionsAndRepresentations,
            12 => Self::Inspection,
            13 => Self::CommandMacros,
            14 => Self::RecentMdRuns,
            15 => Self::RemoteCompute,
            16 => Self::QuantumThreads,
            17 => Self::ExternalExecutables,
            #[cfg(windows)]
            18 => Self::QuantumWsl,
            _ => return None,
        })
    }
}

/// One at the top of the file.
pub struct McaHeader {
    /// We don't expect to exceed 255 packets, so u8 is fine.
    pub num_packets: u8,
}

impl McaHeader {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut result = vec![0; MCA_HEADER_SIZE];
        result[0] = MCA_START_BYTE;
        result[1] = MCA_VERSION;
        result[2] = self.num_packets;
        result
    }

    pub fn from_bytes(data: &[u8]) -> io::Result<Self> {
        if data.len() < MCA_HEADER_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "mca: file too short for header",
            ));
        }
        if data[0] != MCA_START_BYTE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "mca: bad start byte",
            ));
        }
        // data[1] is the format version, reserved for future migrations.
        Ok(Self {
            num_packets: data[2],
        })
    }
}

/// One per packet. The type is stored as a raw byte (not a `PacketType`) so unknown
/// packet types from newer versions can still be skipped via `payload_len`.
pub struct PacketHeader {
    pub packet_type: u8,
    pub payload_len: u32,
}

impl PacketHeader {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut result = vec![0; PACKET_HEADER_SIZE];
        result[0] = self.packet_type;
        copy_le!(result, self.payload_len, 1..5);
        result
    }

    pub fn from_bytes(data: &[u8]) -> io::Result<Self> {
        if data.len() < PACKET_HEADER_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "mca: truncated packet header",
            ));
        }
        Ok(Self {
            packet_type: data[0],
            payload_len: parse_le!(data, u32, 1..5),
        })
    }
}

// --- Simple enum <-> u8 mappings for molchanica enums. ---

impl MsaaSetting {
    pub(crate) fn to_u8(self) -> u8 {
        self as u8 // None = 1, Four = 4
    }
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::None,
            4 => Self::Four,
            _ => Self::default(),
        }
    }
}

impl PrefsByte for ComputeTarget {
    fn to_u8(self) -> u8 {
        match self {
            Self::Local => 0,
            Self::Remote => 1,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Remote,
            _ => Self::Local,
        }
    }
}

/// The quantum chemistry backend. 0 is unset.
impl PrefsByte for Option<Tool> {
    fn to_u8(self) -> u8 {
        match self {
            Some(Tool::Psi4) => 1,
            Some(Tool::PyScf) => 2,
            Some(Tool::Orca) => 3,
            Some(Tool::Xtb) => 4,
            #[cfg(feature = "rustiq")]
            Some(Tool::RustIq) => 5,
            Some(Tool::Hartree) => 6,
            Some(Tool::Axtb) => 7,
            Some(Tool::Gxtb) => 8,
            #[cfg(cuest)]
            Some(Tool::Cuest) => 9,
            _ => 0,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Some(Tool::Psi4),
            2 => Some(Tool::PyScf),
            3 => Some(Tool::Orca),
            4 => Some(Tool::Xtb),
            #[cfg(feature = "rustiq")]
            5 => Some(Tool::RustIq),
            6 => Some(Tool::Hartree),
            7 => Some(Tool::Axtb),
            8 => Some(Tool::Gxtb),
            #[cfg(cuest)]
            9 => Some(Tool::Cuest),
            _ => None,
        }
    }
}

impl PrefsByte for DistFilter {
    fn to_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::NearSel => 1,
            Self::NearLig => 2,
            Self::NearSfc => 3,
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::NearSel,
            2 => Self::NearLig,
            3 => Self::NearSfc,
            _ => Self::None,
        }
    }
}

impl ResColoring {
    pub(crate) fn to_u8(self) -> u8 {
        match self {
            Self::AminoAcid => 0,
            Self::Position => 1,
            Self::Hydrophobicity => 2,
            Self::SiftsUniprot => 3,
            Self::Chain => 4,
        }
    }
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::AminoAcid,
            1 => Self::Position,
            2 => Self::Hydrophobicity,
            3 => Self::SiftsUniprot,
            4 => Self::Chain,
            _ => Self::default(),
        }
    }
}

impl PrefsByte for MeshColoring {
    fn to_u8(self) -> u8 {
        match self {
            Self::Solid => 0,
            Self::Element => 1,
            Self::PartialCharge => 2,
            Self::Lipophilicity => 3,
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Solid,
            1 => Self::Element,
            2 => Self::PartialCharge,
            3 => Self::Lipophilicity,
            _ => Self::default(),
        }
    }
}

impl MoleculeView {
    fn to_u8(self) -> u8 {
        match self {
            Self::Backbone => 0,
            Self::Sticks => 1,
            Self::BallAndStick => 2,
            Self::SpaceFill => 3,
            Self::Ribbon => 4,
            Self::Surface => 5,
            Self::Dots => 6,
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Backbone,
            1 => Self::Sticks,
            2 => Self::BallAndStick,
            3 => Self::SpaceFill,
            4 => Self::Ribbon,
            5 => Self::Surface,
            6 => Self::Dots,
            _ => Self::default(),
        }
    }
}

impl ActiveSiteView {
    fn to_u8(self) -> u8 {
        match self {
            Self::SameAsPeptide => 0,
            Self::Sticks => 1,
            Self::SpaceFill => 2,
            Self::BallAndStick => 3,
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::SameAsPeptide,
            1 => Self::Sticks,
            2 => Self::SpaceFill,
            3 => Self::BallAndStick,
            _ => Self::default(),
        }
    }
}

impl ViewSelLevel {
    fn to_u8(self) -> u8 {
        match self {
            Self::AtomBond => 0,
            Self::Residue => 2,
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            // Legacy Atom (0) and Bond (1) modes now share the same behavior.
            0 | 1 => Self::AtomBond,
            2 => Self::Residue,
            _ => Self::default(),
        }
    }
}

impl MdBackend {
    fn to_u8(self) -> u8 {
        match self {
            Self::Dynamics => 0,
            Self::Gromacs => 1,
            Self::Orca => 2,
            Self::xTb => 3,
            Self::Gxtb => 4,
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Dynamics,
            1 => Self::Gromacs,
            2 => Self::Orca,
            3 => Self::xTb,
            4 => Self::Gxtb,
            _ => Self::default(),
        }
    }
}

impl PrefsByte for LipidShape {
    fn to_u8(self) -> u8 {
        match self {
            Self::Free => 0,
            Self::Membrane => 1,
            Self::Liposome => 2,
            Self::Lnp => 3,
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Free,
            1 => Self::Membrane,
            2 => Self::Liposome,
            3 => Self::Lnp,
            _ => Self::default(),
        }
    }
}

impl PrefsByte for NucleicAcidType {
    fn to_u8(self) -> u8 {
        match self {
            Self::Dna => 0,
            Self::Rna => 1,
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Rna,
            _ => Self::Dna,
        }
    }
}

impl PrefsByte for Strands {
    fn to_u8(self) -> u8 {
        match self {
            Self::Single => 0,
            Self::Double => 1,
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Single,
            _ => Self::Double,
        }
    }
}

impl OpenType {
    pub(crate) fn to_u8(self) -> u8 {
        match self {
            Self::Peptide => 0,
            Self::Ligand => 1,
            Self::NucleicAcid => 2,
            Self::Lipid => 3,
            Self::Pocket => 4,
            Self::Map => 5,
            Self::Frcmod => 6,
            Self::Trajectory => 7,
            Self::MdParams => 8,
            Self::ParquetDb => 9,
            Self::MdMols => 10,
            Self::Sequence => 11,
            Self::Cube => 12,
            Self::Wavefunction => 13,
            Self::Project => 14,
        }
    }
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Ligand,
            2 => Self::NucleicAcid,
            3 => Self::Lipid,
            4 => Self::Pocket,
            5 => Self::Map,
            6 => Self::Frcmod,
            7 => Self::Trajectory,
            8 => Self::MdParams,
            9 => Self::ParquetDb,
            10 => Self::MdMols,
            11 => Self::Sequence,
            12 => Self::Cube,
            13 => Self::Wavefunction,
            14 => Self::Project,
            _ => Self::Peptide,
        }
    }
}

impl ControlSchemeType {
    pub(crate) fn to_bytes(self) -> Vec<u8> {
        vec![match self {
            Self::Free => 0,
            Self::Arc => 1,
            Self::ArcLocked => 2,
        }]
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        Ok(match data[0] {
            1 => Self::Arc,
            2 => Self::ArcLocked,
            _ => Self::Free,
        })
    }
}

// --- Leaf molchanica structs. ---

impl LabelVis {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        vec![
            self.mol as u8,
            self.atom_sn as u8,
            self.atom_q as u8,
            self.atom_detailed as u8,
            self.bond as u8,
            self.chain as u8,
            match self.residue {
                None => 0,
                Some(ResidueLabel::OneLetter) => 1,
                Some(ResidueLabel::PeptideResidues) => 2,
                Some(ResidueLabel::ActiveSite) => 3,
            },
            self.bond_order as u8,
            self.measurements as u8,
        ]
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        Ok(Self {
            mol: data[0] != 0,
            atom_sn: data[1] != 0,
            atom_q: data[2] != 0,
            atom_detailed: data[3] != 0,
            bond: data[4] != 0,
            chain: data[5] != 0,
            residue: match data.get(6) {
                Some(1) => Some(ResidueLabel::OneLetter),
                Some(2) => Some(ResidueLabel::PeptideResidues),
                Some(3) => Some(ResidueLabel::ActiveSite),
                _ => None,
            },
            bond_order: data.get(7).is_none_or(|v| *v != 0),
            measurements: data.get(8).is_none_or(|v| *v != 0),
        })
    }
}

impl Visibility {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![
            self.hide_sidechains as u8,
            self.hide_water as u8,
            self.hide_hetero as u8,
            self.hide_protein as u8,
            self.hide_ligand as u8,
            self.hide_nucleic_acids as u8,
            self.hide_lipids as u8,
            self.hide_hydrogen as u8,
            self.hide_pharmacophore as u8,
            self.hide_h_bonds as u8,
            0, // Reserved; formerly `dim_peptide`. Later fields are positional.
            self.hide_density_point_cloud as u8,
            self.hide_density_surface as u8,
            self.hide_pockets as u8,
        ];
        let labels = self.labels.to_bytes();
        out.extend_from_slice(&(labels.len() as u32).to_le_bytes());
        out.extend_from_slice(&labels);
        out
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let labels_len = parse_le!(data, u32, 14..18) as usize;
        let labels = LabelVis::from_bytes(&data[18..18 + labels_len])?;
        Ok(Self {
            hide_sidechains: data[0] != 0,
            hide_water: data[1] != 0,
            hide_hetero: data[2] != 0,
            hide_protein: data[3] != 0,
            hide_ligand: data[4] != 0,
            hide_nucleic_acids: data[5] != 0,
            hide_lipids: data[6] != 0,
            hide_hydrogen: data[7] != 0,
            hide_pharmacophore: data[8] != 0,
            hide_h_bonds: data[9] != 0,
            reserved_0: false,
            hide_density_point_cloud: data[11] != 0,
            hide_density_surface: data[12] != 0,
            hide_pockets: data[13] != 0,
            labels,
        })
    }
}

impl UiVisibility {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        vec![
            self.aa_seq as u8,
            0, // Reserved; formerly `smiles`. Later fields are positional.
            self.selfies as u8,
            self.lipids as u8,
            self.nucleic_acids as u8,
            self.amino_acids as u8,
            self.dynamics as u8,
            0, // Reserved; formerly `orca`.
            self.sidebar_mol_properties as u8,
            self.mol_picker_details as u8,
            self.pharmacophore_list as u8,
            self.sidebar as u8,
            self.aa_selection as u8,
        ]
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        Ok(Self {
            aa_seq: data[0] != 0,
            // `data[1]` is reserved; formerly `smiles`.
            selfies: data[2] != 0,
            lipids: data[3] != 0,
            nucleic_acids: data[4] != 0,
            amino_acids: data[5] != 0,
            dynamics: data[6] != 0,
            // `data[7]` is reserved; formerly `orca`.
            sidebar_mol_properties: data[8] != 0,
            mol_picker_details: data[9] != 0,
            pharmacophore_list: data[10] != 0,
            // Absent from prefs written before the sidebar could be hidden; show it in that case.
            sidebar: data.get(11).is_none_or(|v| *v != 0),
            aa_selection: data.get(12).is_some_and(|v| *v != 0),
        })
    }
}

impl CamSnapshot {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let pos =
            bincode::encode_to_vec(&self.position, bincode::config::standard()).unwrap_or_default();
        out.extend_from_slice(&(pos.len() as u32).to_le_bytes());
        out.extend_from_slice(&pos);
        let ori = bincode::encode_to_vec(&self.orientation, bincode::config::standard())
            .unwrap_or_default();
        out.extend_from_slice(&(ori.len() as u32).to_le_bytes());
        out.extend_from_slice(&ori);
        out.extend_from_slice(&self.far.to_le_bytes());
        out.extend_from_slice(&(self.name.len() as u32).to_le_bytes());
        out.extend_from_slice(self.name.as_bytes());
        out.extend_from_slice(
            &bincode::encode_to_vec(&self.scene, bincode::config::standard()).unwrap_or_default(),
        );
        out
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let mut i = 0;
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let position = bincode::decode_from_slice(&data[i..i + len], bincode::config::standard())
            .unwrap()
            .0;
        i += len;
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let orientation =
            bincode::decode_from_slice(&data[i..i + len], bincode::config::standard())
                .unwrap()
                .0;
        i += len;
        let far = parse_le!(data, f32, i..i + 4);
        i += 4;
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let name = String::from_utf8(data[i..i + len].to_vec()).unwrap();
        i += len;
        let scene = if i < data.len() {
            bincode::decode_from_slice(
                &data[i..],
                bincode::config::standard().with_limit::<268435456>(),
            )
            .map_err(io::Error::other)?
            .0
        } else {
            None
        };
        Ok(Self {
            position,
            orientation,
            far,
            name,
            scene,
        })
    }
}

impl DockingSite {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let center = bincode::encode_to_vec(&self.site_center, bincode::config::standard())
            .unwrap_or_default();
        out.extend_from_slice(&(center.len() as u32).to_le_bytes());
        out.extend_from_slice(&center);
        out.extend_from_slice(&self.site_radius.to_le_bytes());
        out
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let mut i = 0;
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let site_center =
            bincode::decode_from_slice(&data[i..i + len], bincode::config::standard())
                .unwrap()
                .0;
        i += len;
        let site_radius = parse_le!(data, f64, i..i + 8);
        Ok(Self {
            site_center,
            site_radius,
        })
    }
}

impl Selection {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            // Evaluated indices are transient; named expressions are saved separately.
            Selection::None | Selection::Atoms(_) | Selection::ResiduesNucleicAcid(_) => {
                out.push(0)
            }
            Selection::AtomPeptide(i) => {
                out.push(1);
                out.extend_from_slice(&(*i as u64).to_le_bytes());
            }
            Selection::Residue(i) => {
                out.push(2);
                out.extend_from_slice(&(*i as u64).to_le_bytes());
            }
            Selection::Residues(v) => {
                out.push(3);
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for x in v {
                    out.extend_from_slice(&(*x as u64).to_le_bytes());
                }
            }
            Selection::AtomsPeptide(v) => {
                out.push(4);
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for x in v {
                    out.extend_from_slice(&(*x as u64).to_le_bytes());
                }
            }
            Selection::AtomLig((a, b)) => {
                out.push(5);
                out.extend_from_slice(&(*a as u64).to_le_bytes());
                out.extend_from_slice(&(*b as u64).to_le_bytes());
            }
            Selection::AtomsLig((a, v)) => {
                out.push(6);
                out.extend_from_slice(&(*a as u64).to_le_bytes());
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for x in v {
                    out.extend_from_slice(&(*x as u64).to_le_bytes());
                }
            }
            Selection::AtomNucleicAcid((a, b)) => {
                out.push(7);
                out.extend_from_slice(&(*a as u64).to_le_bytes());
                out.extend_from_slice(&(*b as u64).to_le_bytes());
            }
            Selection::AtomLipid((a, b)) => {
                out.push(8);
                out.extend_from_slice(&(*a as u64).to_le_bytes());
                out.extend_from_slice(&(*b as u64).to_le_bytes());
            }
            Selection::AtomPocket((a, b)) => {
                out.push(9);
                out.extend_from_slice(&(*a as u64).to_le_bytes());
                out.extend_from_slice(&(*b as u64).to_le_bytes());
            }
            Selection::BondPeptide(i) => {
                out.push(10);
                out.extend_from_slice(&(*i as u64).to_le_bytes());
            }
            Selection::BondLig((a, b)) => {
                out.push(11);
                out.extend_from_slice(&(*a as u64).to_le_bytes());
                out.extend_from_slice(&(*b as u64).to_le_bytes());
            }
            Selection::BondsLig((a, v)) => {
                out.push(12);
                out.extend_from_slice(&(*a as u64).to_le_bytes());
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for x in v {
                    out.extend_from_slice(&(*x as u64).to_le_bytes());
                }
            }
            Selection::BondNucleicAcid((a, b)) => {
                out.push(13);
                out.extend_from_slice(&(*a as u64).to_le_bytes());
                out.extend_from_slice(&(*b as u64).to_le_bytes());
            }
            Selection::BondLipid((a, b)) => {
                out.push(14);
                out.extend_from_slice(&(*a as u64).to_le_bytes());
                out.extend_from_slice(&(*b as u64).to_le_bytes());
            }
            Selection::BondPocket((a, b)) => {
                out.push(15);
                out.extend_from_slice(&(*a as u64).to_le_bytes());
                out.extend_from_slice(&(*b as u64).to_le_bytes());
            }
            Selection::ComponentEditor(i) => {
                out.push(16);
                out.extend_from_slice(&(*i as u64).to_le_bytes());
            }
        }
        out
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let mut i = 1;
        Ok(match data[0] {
            1 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                Selection::AtomPeptide(a)
            }
            2 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                Selection::Residue(a)
            }
            3 => {
                let n = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(parse_le!(data, u64, i..i + 8) as usize);
                    i += 8;
                }
                Selection::Residues(v)
            }
            4 => {
                let n = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(parse_le!(data, u64, i..i + 8) as usize);
                    i += 8;
                }
                Selection::AtomsPeptide(v)
            }
            5 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                i += 8;
                let b = parse_le!(data, u64, i..i + 8) as usize;
                Selection::AtomLig((a, b))
            }
            6 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                i += 8;
                let n = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(parse_le!(data, u64, i..i + 8) as usize);
                    i += 8;
                }
                Selection::AtomsLig((a, v))
            }
            7 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                i += 8;
                let b = parse_le!(data, u64, i..i + 8) as usize;
                Selection::AtomNucleicAcid((a, b))
            }
            8 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                i += 8;
                let b = parse_le!(data, u64, i..i + 8) as usize;
                Selection::AtomLipid((a, b))
            }
            9 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                i += 8;
                let b = parse_le!(data, u64, i..i + 8) as usize;
                Selection::AtomPocket((a, b))
            }
            10 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                Selection::BondPeptide(a)
            }
            11 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                i += 8;
                let b = parse_le!(data, u64, i..i + 8) as usize;
                Selection::BondLig((a, b))
            }
            12 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                i += 8;
                let n = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(parse_le!(data, u64, i..i + 8) as usize);
                    i += 8;
                }
                Selection::BondsLig((a, v))
            }
            13 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                i += 8;
                let b = parse_le!(data, u64, i..i + 8) as usize;
                Selection::BondNucleicAcid((a, b))
            }
            14 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                i += 8;
                let b = parse_le!(data, u64, i..i + 8) as usize;
                Selection::BondLipid((a, b))
            }
            15 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                i += 8;
                let b = parse_le!(data, u64, i..i + 8) as usize;
                Selection::BondPocket((a, b))
            }
            16 => {
                let a = parse_le!(data, u64, i..i + 8) as usize;
                Selection::ComponentEditor(a)
            }
            _ => Selection::None,
        })
    }
}

impl PrefsBytes for MolIdent {
    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            MolIdent::PubChem(n) => {
                out.push(0);
                out.extend_from_slice(&n.to_le_bytes());
            }
            MolIdent::DrugBank(s) => {
                out.push(1);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            MolIdent::PdbeAmber(s) => {
                out.push(2);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            MolIdent::Smiles(s) => {
                out.push(3);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            MolIdent::InchI(s) => {
                out.push(4);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            MolIdent::InchIKey(s) => {
                out.push(5);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            MolIdent::IupacName(s) => {
                out.push(6);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            MolIdent::PubchemTitle(s) => {
                out.push(7);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            MolIdent::Chebi(n) => {
                out.push(8);
                out.extend_from_slice(&n.to_le_bytes());
            }
            MolIdent::Hmdb(n) => {
                out.push(9);
                out.extend_from_slice(&n.to_le_bytes());
            }
            MolIdent::Kegg(s) => {
                out.push(10);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
        }
        out
    }
    fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let mut i = 1;
        Ok(match data[0] {
            0 => MolIdent::PubChem(parse_le!(data, u32, i..i + 4)),
            1 => {
                let len = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                MolIdent::DrugBank(String::from_utf8(data[i..i + len].to_vec()).unwrap())
            }
            2 => {
                let len = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                MolIdent::PdbeAmber(String::from_utf8(data[i..i + len].to_vec()).unwrap())
            }
            3 => {
                let len = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                MolIdent::Smiles(String::from_utf8(data[i..i + len].to_vec()).unwrap())
            }
            4 => {
                let len = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                MolIdent::InchI(String::from_utf8(data[i..i + len].to_vec()).unwrap())
            }
            5 => {
                let len = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                MolIdent::InchIKey(String::from_utf8(data[i..i + len].to_vec()).unwrap())
            }
            6 => {
                let len = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                MolIdent::IupacName(String::from_utf8(data[i..i + len].to_vec()).unwrap())
            }
            7 => {
                let len = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                MolIdent::PubchemTitle(String::from_utf8(data[i..i + len].to_vec()).unwrap())
            }
            8 => MolIdent::Chebi(parse_le!(data, u32, i..i + 4)),
            9 => MolIdent::Hmdb(parse_le!(data, u32, i..i + 4)),
            10 => {
                let len = parse_le!(data, u32, i..i + 4) as usize;
                i += 4;
                MolIdent::Kegg(String::from_utf8(data[i..i + len].to_vec()).unwrap())
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("mca: unknown MolIdent tag {other}"),
                ));
            }
        })
    }
}

impl LipidUi {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0; 11];
        copy_le!(out, self.lipid_to_add as u64, 0..8);
        out[8] = self.shape.to_u8();
        copy_le!(out, self.mol_count, 9..11);
        out
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        Ok(Self {
            lipid_to_add: parse_le!(data, u64, 0..8) as usize,
            shape: LipidShape::from_u8(data[8]),
            mol_count: parse_le!(data, u16, 9..11),
        })
    }
}

impl NucleicAcidUi {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.seq_to_create.len() as u32).to_le_bytes());
        out.extend_from_slice(self.seq_to_create.as_bytes());
        out.push(self.na_type.to_u8());
        out.push(self.strands.to_u8());
        out
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let mut i = 0;
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let seq_to_create = String::from_utf8(data[i..i + len].to_vec()).unwrap();
        i += len;
        let na_type = NucleicAcidType::from_u8(data[i]);
        i += 1;
        let strands = Strands::from_u8(data[i]);
        Ok(Self {
            seq_to_create,
            na_type,
            strands,
        })
    }
}

impl OpenHistory {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.timestamp.timestamp().to_le_bytes());
        let path = self.path.to_string_lossy();
        out.extend_from_slice(&(path.len() as u32).to_le_bytes());
        out.extend_from_slice(path.as_bytes());
        out.push(self.type_.to_u8());
        match &self.ident {
            Some(s) => {
                out.push(1);
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            None => out.push(0),
        }
        match &self.position {
            Some(p) => {
                out.push(1);
                let b = bincode::encode_to_vec(p, bincode::config::standard()).unwrap_or_default();
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(&b);
            }
            None => out.push(0),
        }
        out.push(self.last_session as u8);
        // After `last_session`, so prefs written before orientation was added still parse.
        match &self.orientation {
            Some(o) => {
                out.push(1);
                let b = bincode::encode_to_vec(o, bincode::config::standard()).unwrap_or_default();
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(&b);
            }
            None => out.push(0),
        }
        if let Some(path) = &self.density_peptide {
            out.extend_from_slice(path.to_string_lossy().as_bytes());
        }

        out
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let mut i = 0;
        let secs = parse_le!(data, i64, i..i + 8);
        i += 8;
        let timestamp = Utc.timestamp_opt(secs, 0).single().unwrap_or_else(Utc::now);
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let path = PathBuf::from(String::from_utf8(data[i..i + len].to_vec()).unwrap());
        i += len;
        let type_ = OpenType::from_u8(data[i]);
        i += 1;
        let has_ident = data[i] != 0;
        i += 1;
        let ident = if has_ident {
            let len = parse_le!(data, u32, i..i + 4) as usize;
            i += 4;
            let s = String::from_utf8(data[i..i + len].to_vec()).unwrap();
            i += len;
            Some(s)
        } else {
            None
        };
        let has_pos = data[i] != 0;
        i += 1;
        let position = if has_pos {
            let len = parse_le!(data, u32, i..i + 4) as usize;
            i += 4;
            let p = bincode::decode_from_slice(&data[i..i + len], bincode::config::standard())
                .unwrap()
                .0;
            i += len;
            Some(p)
        } else {
            None
        };
        let last_session = data[i] != 0;
        i += 1;

        // Absent from prefs written before orientation was added.
        let has_orientation = data.get(i).is_some_and(|v| *v != 0);
        i += 1;
        let orientation = if has_orientation {
            let len = parse_le!(data, u32, i..i + 4) as usize;
            i += 4;
            let o = bincode::decode_from_slice(&data[i..i + len], bincode::config::standard())
                .unwrap()
                .0;
            i += len;
            Some(o)
        } else {
            None
        };
        let density_peptide = if type_ == OpenType::Map && i < data.len() {
            Some(PathBuf::from(
                String::from_utf8_lossy(&data[i..]).into_owned(),
            ))
        } else {
            None
        };

        Ok(Self {
            timestamp,
            path,
            type_,
            ident,
            position,
            orientation,
            density_peptide,
            last_session,
        })
    }
}

// --- Direct `ToSave` substructs (one packet each). ---

impl Graphics {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.msaa.to_u8());
        let ao = bincode::encode_to_vec(&self.ambient_occlusion, bincode::config::standard())
            .unwrap_or_default();
        out.extend_from_slice(&(ao.len() as u32).to_le_bytes());
        out.extend_from_slice(&ao);
        match self.edge_cueing {
            Some(v) => {
                out.push(1);
                out.extend_from_slice(&v.to_le_bytes());
            }
            None => out.push(0),
        }
        match self.depth_aware_halos {
            Some(v) => {
                out.push(1);
                out.extend_from_slice(&v.to_le_bytes());
            }
            None => out.push(0),
        }
        // These were appended after the fields above shipped, so they must stay last, in this
        // order: `from_bytes` treats their absence as "prefs written before this setting existed".
        out.extend_from_slice(&self.ssao_radius.to_le_bytes());
        out.push(self.msaa_user_set as u8);
        out.extend_from_slice(&self.floor_shadow_strength.to_le_bytes());
        out
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let mut i = 0;
        let msaa = MsaaSetting::from_u8(data[i]);
        i += 1;
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let ambient_occlusion =
            bincode::decode_from_slice(&data[i..i + len], bincode::config::standard())
                .unwrap()
                .0;
        i += len;
        let has = data[i] != 0;
        i += 1;
        let edge_cueing = if has {
            let v = parse_le!(data, f32, i..i + 4);
            i += 4;
            Some(v)
        } else {
            None
        };
        let has = data[i] != 0;
        i += 1;
        let depth_aware_halos = if has {
            let v = parse_le!(data, f32, i..i + 4);
            i += 4;
            Some(v)
        } else {
            None
        };
        // Absent in prefs files written before this setting was added; fall back to the
        // engine default rather than failing to load them.
        let ssao_radius = if i + 4 <= data.len() {
            let v = parse_le!(data, f32, i..i + 4);
            i += 4;
            v
        } else {
            GraphicsSettings::default().ssao_radius
        };
        // Absent in older prefs files: treat their MSAA value as the default, not a user choice,
        // so it can follow the GPU.
        let msaa_user_set = i < data.len() && data[i] != 0;
        i += 1;
        let floor_shadow_strength = if i + 4 <= data.len() {
            parse_le!(data, f32, i..i + 4)
        } else {
            Self::default().floor_shadow_strength
        };

        Ok(Self {
            msaa,
            msaa_user_set,
            ambient_occlusion,
            ssao_radius,
            edge_cueing,
            depth_aware_halos,
            floor_shadow_strength,
        })
    }
}

impl ControlSettings {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        vec![self.movement_speed, self.rotation_sens, self.mol_move_sens]
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        Ok(Self {
            movement_speed: data[0],
            rotation_sens: data[1],
            mol_move_sens: data[2],
        })
    }
}

impl MdPrefs {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let cfg =
            bincode::encode_to_vec(&self.config, bincode::config::standard()).unwrap_or_default();
        out.extend_from_slice(&(cfg.len() as u32).to_le_bytes());
        out.extend_from_slice(&cfg);
        out.extend_from_slice(&self.num_steps.to_le_bytes());
        out.extend_from_slice(&self.dt.to_le_bytes());
        out.push(self.backend.to_u8());
        out.extend_from_slice(&self.max_traj_auto_load_gb.to_le_bytes());
        out.extend_from_slice(&self.quick_traj_target_mb.to_le_bytes());
        out.push(self.quick_traj_span);
        out
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let mut i = 0;
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        // The saved config won't decode if `MdConfig`'s fields have changed since it was saved; use
        // the default in that case, instead of losing the rest of the prefs.
        let config =
            match bincode::decode_from_slice(&data[i..i + len], bincode::config::standard()) {
                Ok((config, read)) if read == len => config,
                _ => {
                    eprintln!("Unable to load the saved MD config; using the default.");
                    Default::default()
                }
            };
        i += len;
        let num_steps = parse_le!(data, u32, i..i + 4);
        i += 4;
        let dt = parse_le!(data, f32, i..i + 4);
        i += 4;
        let backend = MdBackend::from_u8(data[i]);
        i += 1;

        // Older files end before this; keep the default.
        let mut max_traj_auto_load_gb = crate::md::trajectory::MAX_AUTO_LOAD_GB_DEFAULT;
        if data.len() >= i + 4 {
            let v = parse_le!(data, f32, i..i + 4);
            if v.is_finite() && v > 0. {
                max_traj_auto_load_gb = v;
            }
        }
        i += 4;

        let mut quick_traj_target_mb = crate::md::mdposit::QUICK_TARGET_MB_DEFAULT;
        let mut quick_traj_span = crate::md::mdposit::QUICK_SPAN_DEFAULT;
        if data.len() >= i + 5 {
            let v = parse_le!(data, u32, i..i + 4);
            if v > 0 {
                quick_traj_target_mb = v;
            }
            quick_traj_span = data[i + 4].min(100);
        }

        Ok(Self {
            config,
            num_steps,
            dt,
            backend,
            max_traj_auto_load_gb,
            quick_traj_target_mb,
            quick_traj_span,
        })
    }
}

impl UiPrefs {
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let sel = self.selection.to_bytes();
        out.extend_from_slice(&(sel.len() as u32).to_le_bytes());
        out.extend_from_slice(&sel);
        out.extend_from_slice(&(self.cam_snapshots.len() as u32).to_le_bytes());
        for cs in &self.cam_snapshots {
            let b = cs.to_bytes();
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(&b);
        }
        out.push(self.mol_view.to_u8());
        out.push(self.view_sel_level.to_u8());
        let vis = self.visibility.to_bytes();
        out.extend_from_slice(&(vis.len() as u32).to_le_bytes());
        out.extend_from_slice(&vis);
        let uvis = self.ui_visibility.to_bytes();
        out.extend_from_slice(&(uvis.len() as u32).to_le_bytes());
        out.extend_from_slice(&uvis);
        out.push(self.dist_filter.to_u8());
        // Formerly the "near lig only" flag; kept so the layout matches older files.
        out.push(0);
        out.extend_from_slice(&self.nearby_dist_thresh.to_le_bytes());
        out.push(self.mol_view_peptide.to_u8());

        let sizes = &self.label_sizes;
        for size in [
            sizes.mol,
            sizes.protein,
            sizes.chain,
            sizes.residue,
            sizes.atom_sn,
        ] {
            out.extend_from_slice(&size.to_le_bytes());
        }
        out.push(self.floor_visible as u8);
        out.push(self.floor_grid_spacing);
        out.push(self.mol_view_active_site.to_u8());
        out.extend_from_slice(&self.label_max_dist.to_le_bytes());

        out
    }
    pub(crate) fn from_bytes(data: &[u8]) -> io::Result<Self> {
        let mut i = 0;
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let selection = Selection::from_bytes(&data[i..i + len])?;
        i += len;
        let n = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let mut cam_snapshots = Vec::with_capacity(n);
        for _ in 0..n {
            let len = parse_le!(data, u32, i..i + 4) as usize;
            i += 4;
            cam_snapshots.push(CamSnapshot::from_bytes(&data[i..i + len])?);
            i += len;
        }
        let mol_view = MoleculeView::from_u8(data[i]);
        i += 1;
        let view_sel_level = ViewSelLevel::from_u8(data[i]);
        i += 1;
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let visibility = Visibility::from_bytes(&data[i..i + len])?;
        i += len;
        let len = parse_le!(data, u32, i..i + 4) as usize;
        i += 4;
        let ui_visibility = UiVisibility::from_bytes(&data[i..i + len])?;
        i += len;
        // Older files store "near sel only" and "near lig only" bools in these two bytes. The first
        // maps directly to `DistFilter::NearSel`; newer files always write 0 to the second.
        let dist_filter = if data[i] == 0 && data[i + 1] != 0 {
            DistFilter::NearLig
        } else {
            DistFilter::from_u8(data[i])
        };
        i += 2;
        let nearby_dist_thresh = parse_le!(data, u16, i..i + 2);
        i += 2;
        let mol_view_peptide = if i < data.len() {
            MoleculeView::from_u8(data[i])
        } else {
            mol_view
        };
        i += 1;

        // Absent in prefs files written before label sizes were configurable; keep the defaults.
        let mut label_sizes = LabelSizes::default();
        let mut floor_visible = false;
        let mut floor_grid_spacing = DEFAULT_FLOOR_GRID_SPACING;
        // Absent in prefs files written before active-site residues had their own view.
        let mut mol_view_active_site = ActiveSiteView::default();
        // Absent in prefs files written before the label distance cutoff.
        let mut label_max_dist = LABEL_MAX_DIST_DEFAULT;
        if i + 20 <= data.len() {
            let sizes = &mut label_sizes;
            for size in [
                &mut sizes.mol,
                &mut sizes.protein,
                &mut sizes.chain,
                &mut sizes.residue,
                &mut sizes.atom_sn,
            ] {
                let v = parse_le!(data, f32, i..i + 4);
                i += 4;

                if v.is_finite() {
                    *size = v.clamp(LabelSizes::MIN, LabelSizes::MAX);
                }
            }

            floor_visible = data.get(i).is_some_and(|&v| v != 0);
            floor_grid_spacing = data
                .get(i + 1)
                .copied()
                .filter(|&spacing| spacing != 0)
                .unwrap_or(DEFAULT_FLOOR_GRID_SPACING);

            if let Some(&v) = data.get(i + 2) {
                mol_view_active_site = ActiveSiteView::from_u8(v);
            }

            if data.len() >= i + 7 {
                let v = parse_le!(data, f32, i + 3..i + 7);
                if v.is_finite() {
                    label_max_dist = v.clamp(LABEL_MAX_DIST_MIN, LABEL_MAX_DIST_MAX);
                }
            }
        }

        Ok(Self {
            selection,
            cam_snapshots,
            mol_view: mol_view.non_peptide_or_default(),
            mol_view_peptide,
            mol_view_active_site,
            view_sel_level,
            visibility,
            ui_visibility,
            dist_filter,
            nearby_dist_thresh,
            label_sizes,
            label_max_dist,
            floor_visible,
            floor_grid_spacing,
        })
    }
}

// --- Top-level save / load. ---

// Append only. Older packets end after GROMACS.
const EXECUTABLE_SLOTS: [Tool; 5] = [
    Tool::Orca,
    Tool::Gromacs,
    Tool::Xtb,
    Tool::Gxtb,
    Tool::Gemmi,
];

impl ToSave {
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut packets: Vec<(PacketType, Vec<u8>)> = Vec::new();
        packets.push((
            PacketType::CommandMacros,
            bincode::encode_to_vec(&self.command_macros, bincode::config::standard())
                .map_err(io::Error::other)?,
        ));
        packets.push((
            PacketType::Inspection,
            bincode::encode_to_vec(&self.inspection, bincode::config::standard())
                .map_err(io::Error::other)?,
        ));

        // PerMol: u32 count, then (u32 key len, key, u32 val len, val) per entry.
        {
            let mut out = Vec::new();
            out.extend_from_slice(&(self.per_mol.len() as u32).to_le_bytes());
            for (k, v) in &self.per_mol {
                out.extend_from_slice(&(k.len() as u32).to_le_bytes());
                out.extend_from_slice(k.as_bytes());
                let b = v.to_bytes();
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(&b);
            }
            packets.push((PacketType::PerMol, out));
        }

        // OpenHistory: u32 count, then (u32 len, item) per entry.
        {
            let mut out = Vec::new();
            out.extend_from_slice(&(self.open_history.len() as u32).to_le_bytes());
            for oh in &self.open_history {
                let b = oh.to_bytes();
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(&b);
            }
            packets.push((PacketType::OpenHistory, out));
        }

        packets.push((PacketType::ControlScheme, self.control_scheme.to_bytes()));
        packets.push((PacketType::Graphics, self.graphics.to_bytes()));
        packets.push((
            PacketType::ControlSettings,
            self.control_settings.to_bytes(),
        ));
        packets.push((PacketType::Md, self.md.to_bytes()));
        if !self.recent_md_runs.is_empty() {
            packets.push((
                PacketType::RecentMdRuns,
                bincode::encode_to_vec(&self.recent_md_runs, bincode::config::standard())
                    .map_err(io::Error::other)?,
            ));
        }
        packets.push((PacketType::UiPrefs, self.ui_prefs.to_bytes()));

        // PubchemProps: u32 count, then (u32 key len, key, u32 val len, val-bincode) per entry.
        {
            let mut out = Vec::new();
            out.extend_from_slice(&(self.pubchem_properties_map.len() as u32).to_le_bytes());
            for (k, v) in &self.pubchem_properties_map {
                let kb = k.to_bytes();
                out.extend_from_slice(&(kb.len() as u32).to_le_bytes());
                out.extend_from_slice(&kb);
                let vb = bincode::encode_to_vec(v, bincode::config::standard()).unwrap_or_default();
                out.extend_from_slice(&(vb.len() as u32).to_le_bytes());
                out.extend_from_slice(&vb);
            }
            packets.push((PacketType::PubchemProps, out));
        }

        packets.push((PacketType::Lipid, self.lipid.to_bytes()));
        packets.push((PacketType::NucleicAcid, self.nucleic_acid.to_bytes()));

        // Misc: loose scalar fields.
        {
            let mut out = Vec::new();
            out.extend_from_slice(&self.sa_surface_precision.to_le_bytes());
            out.extend_from_slice(&self.ph.to_le_bytes());
            out.push(self.mesh_coloring.to_u8());
            out.push(match self.depth_mode {
                DepthMode::Disabled => 2,
                DepthMode::Auto => 1,
                DepthMode::Manual(_) => 3,
            });
            let (near, far) = self.manual_depth();
            out.extend_from_slice(&near.to_le_bytes());
            out.extend_from_slice(&far.to_le_bytes());
            out.extend_from_slice(&self.reaction_diagram_scale.to_le_bytes());
            out.push(self.synthesis_show_safety as u8);
            out.push(self.quantum_backend.to_u8());
            packets.push((PacketType::Misc, out));
        }

        // Selection expressions and layers are independent of the transient picked indices.
        {
            let mut out = Vec::new();
            out.extend_from_slice(&(self.named_selections.len() as u32).to_le_bytes());
            for selection in &self.named_selections {
                for value in [&selection.name, &selection.expression] {
                    out.extend_from_slice(&(value.len() as u32).to_le_bytes());
                    out.extend_from_slice(value.as_bytes());
                }
            }
            out.extend_from_slice(&(self.representations.len() as u32).to_le_bytes());
            for layer in &self.representations {
                for value in [&layer.name, &layer.expression] {
                    out.extend_from_slice(&(value.len() as u32).to_le_bytes());
                    out.extend_from_slice(value.as_bytes());
                }
                out.push(layer.view.to_u8());
                out.push(layer.visible as u8);
                out.push(layer.color.is_some() as u8);
                if let Some(color) = layer.color {
                    for value in color {
                        out.extend_from_slice(&value.to_le_bytes());
                    }
                }
                out.extend_from_slice(&layer.opacity.to_le_bytes());
                out.extend_from_slice(&layer.size.to_le_bytes());
            }
            out.extend_from_slice(&(self.hidden_default_objects.len() as u32).to_le_bytes());
            for key in &self.hidden_default_objects {
                out.extend_from_slice(&(key.len() as u32).to_le_bytes());
                out.extend_from_slice(key.as_bytes());
            }
            packets.push((PacketType::SelectionsAndRepresentations, out));
        }

        // RemoteCompute: protein target, u32 token length, token, quantum target.
        {
            let mut out = vec![self.compute_target.to_u8()];
            out.extend_from_slice(&(self.athanor_api_token.len() as u32).to_le_bytes());
            out.extend_from_slice(self.athanor_api_token.as_bytes());
            out.push(self.quantum_compute_target.to_u8());
            packets.push((PacketType::RemoteCompute, out));
        }

        // QuantumThreads: per backend, its code, then u32 threads.
        {
            let mut out = Vec::new();
            for (&tool, &threads) in &self.quantum_threads {
                out.push(Some(tool).to_u8());
                out.extend_from_slice(&threads.to_le_bytes());
            }
            packets.push((PacketType::QuantumThreads, out));
        }

        #[cfg(windows)]
        packets.push((
            PacketType::QuantumWsl,
            bincode::encode_to_vec(&self.quantum_wsl, bincode::config::standard())
                .map_err(io::Error::other)?,
        ));

        if !self.external_executables.is_empty() {
            let paths = EXECUTABLE_SLOTS.map(|tool| self.external_executables.get(&tool));
            packets.push((
                PacketType::ExternalExecutables,
                bincode::encode_to_vec(paths, bincode::config::standard())
                    .map_err(io::Error::other)?,
            ));
        }

        let mut out = McaHeader {
            num_packets: packets.len() as u8,
        }
        .to_bytes();

        for (packet_type, payload) in &packets {
            out.extend_from_slice(
                &PacketHeader {
                    packet_type: *packet_type as u8,
                    payload_len: payload.len() as u32,
                }
                .to_bytes(),
            );
            out.extend_from_slice(payload);
        }

        fs::write(path, out)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let data = fs::read(path)?;
        let header = McaHeader::from_bytes(&data)?;

        // Start from defaults; each packet present overrides its field(s). A truncated frame or an
        // unknown packet type is skipped; the rest of the file still loads.
        let mut to_save = ToSave::default();
        let mut i = MCA_HEADER_SIZE;

        for _ in 0..header.num_packets {
            if i + PACKET_HEADER_SIZE > data.len() {
                break; // Truncated packet header.
            }
            let ph = PacketHeader::from_bytes(&data[i..i + PACKET_HEADER_SIZE])?;
            i += PACKET_HEADER_SIZE;

            let len = ph.payload_len as usize;
            if i + len > data.len() {
                break; // Truncated payload.
            }
            let payload = &data[i..i + len];
            i += len;

            let Some(packet_type) = PacketType::from_u8(ph.packet_type) else {
                continue; // Unknown packet type from a newer version; skip.
            };

            match packet_type {
                #[cfg(windows)]
                PacketType::QuantumWsl => {
                    if let Ok((settings, _)) = bincode::decode_from_slice(
                        payload,
                        bincode::config::standard().with_limit::<65536>(),
                    ) {
                        to_save.quantum_wsl = settings;
                    }
                }
                PacketType::ExternalExecutables => {
                    let mut rest = payload;
                    for tool in EXECUTABLE_SLOTS {
                        let Ok((path, used)) = bincode::decode_from_slice::<Option<PathBuf>, _>(
                            rest,
                            bincode::config::standard().with_limit::<65536>(),
                        ) else {
                            break;
                        };

                        if let Some(path) = path {
                            to_save.external_executables.insert(tool, path);
                        }
                        rest = &rest[used..];
                    }
                }
                PacketType::QuantumThreads => {
                    for entry in payload.chunks_exact(5) {
                        if let Some(tool) = Option::<Tool>::from_u8(entry[0]) {
                            let threads = parse_le!(entry, u32, 1..5);
                            to_save.quantum_threads.insert(tool, threads.max(1));
                        }
                    }
                }
                PacketType::RemoteCompute => {
                    if let Some(&target) = payload.first() {
                        to_save.compute_target = ComputeTarget::from_u8(target);
                    }
                    if let Some(rest) = payload.get(5..) {
                        let token_len = parse_le!(payload, u32, 1..5) as usize;
                        if let Some((token, options)) = rest.split_at_checked(token_len) {
                            to_save.athanor_api_token = String::from_utf8_lossy(token).into_owned();
                            if let Some(&target) = options.first() {
                                to_save.quantum_compute_target = ComputeTarget::from_u8(target);
                            }
                        }
                    }
                }
                PacketType::CommandMacros => {
                    to_save.command_macros = bincode::decode_from_slice(
                        payload,
                        bincode::config::standard().with_limit::<16777216>(),
                    )
                    .map_err(io::Error::other)?
                    .0;
                }
                PacketType::Inspection => {
                    to_save.inspection = bincode::decode_from_slice(
                        payload,
                        bincode::config::standard().with_limit::<268435456>(),
                    )
                    .map_err(io::Error::other)?
                    .0;
                    to_save.inspection.validate().map_err(io::Error::other)?;
                }
                PacketType::PerMol => {
                    let mut j = 0;
                    let n = parse_le!(payload, u32, j..j + 4) as usize;
                    j += 4;
                    let mut map = HashMap::with_capacity(n);
                    for _ in 0..n {
                        let klen = parse_le!(payload, u32, j..j + 4) as usize;
                        j += 4;
                        let k = String::from_utf8(payload[j..j + klen].to_vec()).unwrap();
                        j += klen;
                        let vlen = parse_le!(payload, u32, j..j + 4) as usize;
                        j += 4;
                        let v = PerMolToSave::from_bytes(&payload[j..j + vlen])?;
                        j += vlen;
                        map.insert(k, v);
                    }
                    to_save.per_mol = map;
                }
                PacketType::OpenHistory => {
                    let mut j = 0;
                    let n = parse_le!(payload, u32, j..j + 4) as usize;
                    j += 4;
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        let len = parse_le!(payload, u32, j..j + 4) as usize;
                        j += 4;
                        v.push(OpenHistory::from_bytes(&payload[j..j + len])?);
                        j += len;
                    }
                    to_save.open_history = v;
                }
                PacketType::ControlScheme => {
                    to_save.control_scheme = ControlSchemeType::from_bytes(payload)?;
                }
                PacketType::Graphics => {
                    to_save.graphics = Graphics::from_bytes(payload)?;
                }
                PacketType::ControlSettings => {
                    to_save.control_settings = ControlSettings::from_bytes(payload)?;
                }
                PacketType::Md => {
                    to_save.md = MdPrefs::from_bytes(payload)?;
                }
                PacketType::RecentMdRuns => {
                    to_save.recent_md_runs = bincode::decode_from_slice(
                        payload,
                        bincode::config::standard().with_limit::<{ 1 << 20 }>(),
                    )
                    .map_err(io::Error::other)?
                    .0;
                }
                PacketType::UiPrefs => {
                    to_save.ui_prefs = UiPrefs::from_bytes(payload)?;
                }
                PacketType::PubchemProps => {
                    let mut j = 0;
                    let n = parse_le!(payload, u32, j..j + 4) as usize;
                    j += 4;
                    let mut map = HashMap::with_capacity(n);
                    for _ in 0..n {
                        let klen = parse_le!(payload, u32, j..j + 4) as usize;
                        j += 4;
                        let k = MolIdent::from_bytes(&payload[j..j + klen])?;
                        j += klen;
                        let vlen = parse_le!(payload, u32, j..j + 4) as usize;
                        j += 4;
                        let v = bincode::decode_from_slice(
                            &payload[j..j + vlen],
                            bincode::config::standard(),
                        )
                        .unwrap()
                        .0;
                        j += vlen;
                        map.insert(k, v);
                    }
                    to_save.pubchem_properties_map = map;
                }
                PacketType::Lipid => {
                    to_save.lipid = LipidUi::from_bytes(payload)?;
                }
                PacketType::NucleicAcid => {
                    to_save.nucleic_acid = NucleicAcidUi::from_bytes(payload)?;
                }
                PacketType::SelectionsAndRepresentations => {
                    let mut reader = Cursor::new(payload);
                    let read_u32 = |reader: &mut Cursor<&[u8]>| -> io::Result<u32> {
                        let mut bytes = [0; 4];
                        reader.read_exact(&mut bytes)?;
                        Ok(u32::from_le_bytes(bytes))
                    };
                    let read_string = |reader: &mut Cursor<&[u8]>| -> io::Result<String> {
                        let len = read_u32(reader)? as usize;
                        if len > payload.len().saturating_sub(reader.position() as usize) {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "Truncated selection string",
                            ));
                        }
                        let mut bytes = vec![0; len];
                        reader.read_exact(&mut bytes)?;
                        String::from_utf8(bytes)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
                    };
                    let read_float = |reader: &mut Cursor<&[u8]>| -> io::Result<f32> {
                        let value = f32::from_bits(read_u32(reader)?);
                        if !value.is_finite() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "Nonfinite layer style",
                            ));
                        }
                        Ok(value)
                    };
                    let n = read_u32(&mut reader)?;
                    for _ in 0..n {
                        to_save.named_selections.push(
                            crate::selection::expression::NamedSelection {
                                name: read_string(&mut reader)?,
                                expression: read_string(&mut reader)?,
                            },
                        );
                    }
                    let n = read_u32(&mut reader)?;
                    for _ in 0..n {
                        let name = read_string(&mut reader)?;
                        let expression = read_string(&mut reader)?;
                        let mut flags = [0; 3];
                        reader.read_exact(&mut flags)?;
                        let mut layer = crate::drawing::representations::Representation::new(
                            expression,
                            MoleculeView::from_u8(flags[0]),
                        );
                        layer.name = name;
                        layer.visible = flags[1] != 0;
                        if flags[2] != 0 {
                            layer.color = Some([
                                read_float(&mut reader)?.clamp(0., 1.),
                                read_float(&mut reader)?.clamp(0., 1.),
                                read_float(&mut reader)?.clamp(0., 1.),
                            ]);
                        }
                        layer.opacity = read_float(&mut reader)?.clamp(0., 1.);
                        layer.size = read_float(&mut reader)?.clamp(0.1, 3.);
                        to_save.representations.push(layer);
                    }
                    let n = read_u32(&mut reader)?;
                    for _ in 0..n {
                        to_save
                            .hidden_default_objects
                            .push(read_string(&mut reader)?);
                    }
                }
                PacketType::Misc => {
                    let mut j = 0;
                    to_save.sa_surface_precision = parse_le!(payload, f32, j..j + 4);
                    j += 4;
                    to_save.ph = parse_le!(payload, f32, j..j + 4);
                    j += 4;
                    to_save.mesh_coloring = MeshColoring::from_u8(payload[j]);
                    j += 1;
                    // Older files only saved the mode, or saved values for Manual.
                    // New files include the manual values for every mode.
                    let manual_depth = if payload.len() >= j + 5 {
                        (
                            parse_le!(payload, u16, j + 1..j + 3),
                            parse_le!(payload, u16, j + 3..j + 5),
                        )
                    } else {
                        to_save.manual_depth_cache
                    };
                    to_save.manual_depth_cache = manual_depth;
                    to_save.depth_mode = match payload[j] {
                        0 => DepthMode::default(),
                        1 => DepthMode::Auto,
                        2 => DepthMode::Disabled,
                        3 if payload.len() >= j + 5 => DepthMode::Manual(manual_depth),
                        _ => DepthMode::default(),
                    };

                    // Older files end before the diagram scale; keep the default.
                    if payload.len() >= j + 9 {
                        let scale = parse_le!(payload, f32, j + 5..j + 9);
                        if scale.is_finite() {
                            to_save.reaction_diagram_scale = scale.clamp(
                                crate::mol_diagrams::DIAGRAM_SCALE_MIN,
                                crate::mol_diagrams::DIAGRAM_SCALE_MAX,
                            );
                        }
                    }

                    // Older files end before the safety toggle; keep the default (off).
                    if payload.len() >= j + 10 {
                        to_save.synthesis_show_safety = payload[j + 9] != 0;
                    }

                    // Older files end before the quantum chemistry backend; keep it unset.
                    if payload.len() >= j + 11 {
                        to_save.quantum_backend = Option::<Tool>::from_u8(payload[j + 10]);
                    }
                }
            }
        }

        Ok(to_save)
    }
}
