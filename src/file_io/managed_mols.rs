//! Persistent, application-managed source files for molecules that do not originate on disk.
//!
//! `OpenHistory` is deliberately path-based. Downloaded and generated molecules therefore get a
//! durable source file under the preferences directory and use that path just like a user-opened
//! molecule. Keeping the source payload outside the preferences file also avoids making that file
//! large and lets the normal molecule parsers handle session restoration.

use std::{
    fs, io,
    path::{Component, Path, PathBuf},
};

use bio_files::{MmCif, Mol2, Sdf, SdfFormat, fasta::Fasta, mol2};
use chrono::Utc;
use mol_defs::molecules::{
    MolGenericRef, MolIdent, MolType, POCKET_METADATA_KEY,
    common::MoleculeCommon,
    nucleic_acid::{MoleculeNucleicAcid, NucleicAcidType},
    small::MoleculeSmall,
};
use na_seq::Sequence;
use serde::{Deserialize, Serialize};

use crate::{
    nucleic_acid_creation::{base_letter, nucleotide},
    project::SavedResidue,
};

const MANAGED_MOLS_DIR: &str = "managed_molecules";
const MANIFEST_FILE: &str = "manifest.json";
const NUCLEIC_ACID_RESIDUES: &str = "nucleic_acid_residues";
/// Mol2 metadata marking a nucleic acid and its subtype.
pub(super) const NUCLEIC_ACID_TYPE_KEY: &str = "nucleic_acid_type";
pub(super) const MOL_TYPE_KEY: &str = "mol_type";
pub(super) const MOL_TYPE_LIPID: &str = "lipid";
pub(super) const MOL_TYPE_SMALL: &str = "small";

pub(crate) fn reset_mol2_type_metadata(common: &mut MoleculeCommon, mol_type: MolType) {
    common.metadata.remove(NUCLEIC_ACID_TYPE_KEY);
    common.metadata.remove(NUCLEIC_ACID_RESIDUES);
    common.metadata.remove(POCKET_METADATA_KEY);
    if matches!(
        common.metadata.get(MOL_TYPE_KEY).map(String::as_str),
        Some(MOL_TYPE_LIPID | MOL_TYPE_SMALL)
    ) {
        common.metadata.remove(MOL_TYPE_KEY);
    }

    if mol_type == MolType::Ligand {
        // An older managed manifest can still mark this file as a lipid or nucleic acid.
        common
            .metadata
            .insert(MOL_TYPE_KEY.to_owned(), MOL_TYPE_SMALL.to_owned());
    }
}

#[derive(Deserialize, Serialize)]
struct NucleicAcidResidues {
    residues: Vec<SavedResidue>,
    second_strand_start: Option<usize>,
    /// The first strand, 5′→3′. Absent from older managed files; their manifest query holds it.
    #[serde(default)]
    seq: Option<String>,
}

pub(super) fn restore_nucleic_acid_residues(mol: &mut MoleculeNucleicAcid) -> io::Result<()> {
    let Some(data) = mol.common.metadata.remove(NUCLEIC_ACID_RESIDUES) else {
        return Ok(());
    };

    let stored: NucleicAcidResidues = serde_json::from_str(&data)?;
    if let Some(seq) = &stored.seq {
        mol.seq = seq
            .chars()
            .filter_map(|ch| nucleotide(ch, mol.na_type))
            .collect();
    }

    let atoms = &mut mol.common.atoms;
    mol.residues = stored
        .residues
        .into_iter()
        .map(|r| r.restore(atoms, MolType::NucleicAcid))
        .collect::<io::Result<_>>()?;

    for (i, residue) in mol.residues.iter().enumerate() {
        for &a in &residue.atoms {
            atoms[a].residue = Some(i);
            atoms[a].chain = Some(usize::from(
                stored.second_strand_start.is_some_and(|s| a >= s),
            ));
            atoms[a].hetero = false;
        }
    }

    Ok(())
}

/// Mol2 for a nucleic acid or lipid. Keeps atom names, FF types, and charges. Metadata marks the
/// type; for nucleic acids, it also holds residues and sequence. Loads back via `mol_from_mol2`.
pub(crate) fn created_mol_to_mol2(mol: &MolGenericRef) -> io::Result<Mol2> {
    // As `MolGenericRef::to_mol2` does for pockets.
    let mut mol2 = MoleculeSmall {
        common: mol.common().clone(),
        ..Default::default()
    }
    .to_mol2();

    match mol {
        MolGenericRef::NucleicAcid(m) => {
            mol2.mol_type = mol2::MolType::NucleicAcid;
            let na_type = match m.na_type {
                NucleicAcidType::Dna => "dna",
                NucleicAcidType::Rna => "rna",
            };
            mol2.metadata
                .insert(NUCLEIC_ACID_TYPE_KEY.to_owned(), na_type.to_owned());

            let stored = NucleicAcidResidues {
                residues: m.residues.iter().map(SavedResidue::capture).collect(),
                second_strand_start: m.common.atoms.iter().position(|a| a.chain == Some(1)),
                seq: Some(m.seq.iter().map(|&nt| base_letter(nt, m.na_type)).collect()),
            };
            mol2.metadata.insert(
                NUCLEIC_ACID_RESIDUES.to_owned(),
                serde_json::to_string(&stored)?,
            );
        }
        MolGenericRef::Lipid(_) => {
            mol2.metadata
                .insert(MOL_TYPE_KEY.to_owned(), MOL_TYPE_LIPID.to_owned());
        }
        _ => (),
    }

    Ok(mol2)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ManagedMolProvider {
    Rcsb,
    Pdbe,
    AlphaFold,
    Pubchem,
    Drugbank,
    Chebi,
    Geostd,
    Smiles,
    BuiltIn,
    /// Made or changed in the molecule editor.
    Editor,
    /// Made in the creation panels (AA, NA, Lipid).
    Peptide,
    NucleicAcid,
    Lipid,
    Sequence,
}

impl ManagedMolProvider {
    fn as_str(self) -> &'static str {
        match self {
            Self::Rcsb => "rcsb",
            Self::Pdbe => "pdbe",
            Self::AlphaFold => "alphafold",
            Self::Pubchem => "pubchem",
            Self::Drugbank => "drugbank",
            Self::Chebi => "chebi",
            Self::Geostd => "geostd",
            Self::Smiles => "smiles",
            Self::BuiltIn => "built-in",
            Self::Editor => "editor",
            Self::Peptide => "peptide",
            Self::NucleicAcid => "nucleic-acid",
            Self::Lipid => "lipid",
            Self::Sequence => "sequence",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct ManagedMolManifest {
    pub provider: String,
    pub query: String,
    pub main_file: String,
    #[serde(default)]
    pub pubchem_cid: Option<u32>,
    pub frcmod_file: Option<String>,
    pub lib_file: Option<String>,
    /// A display name the file formats don't hold, e.g. "Editor | 1123 | Taurine" for a molecule
    /// from the editor. Applied to the molecule on load.
    #[serde(default)]
    pub name: Option<String>,
}

impl ManagedMolManifest {
    /// For entries whose file would otherwise load as a small molecule: Mol2s of nucleic acids and
    /// lipids from the creation panels.
    pub(crate) fn created_mol_type(&self) -> Option<MolType> {
        if self.provider == ManagedMolProvider::NucleicAcid.as_str() {
            Some(MolType::NucleicAcid)
        } else if self.provider == ManagedMolProvider::Lipid.as_str() {
            Some(MolType::Lipid)
        } else {
            None
        }
    }
}

pub(crate) fn managed_mols_dir(prefs_dir: &Path) -> PathBuf {
    prefs_dir.join(MANAGED_MOLS_DIR)
}

/// A compact key for generated structures whose full input is unsuitable for a filename.
pub(crate) fn text_key(text: &str) -> String {
    // FNV-1a is small and deterministic across Rust versions. This is a cache key, not a security
    // boundary; path confinement is enforced independently below.
    let mut hash = 0xcbf29ce484222325_u64;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

fn safe_segment(value: &str) -> String {
    let mut result = String::with_capacity(value.len().min(64));

    for ch in value.chars().take(64) {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_') {
            result.push(ch.to_ascii_lowercase());
        } else {
            result.push('_');
        }
    }

    if result.is_empty() {
        "molecule".to_owned()
    } else {
        result
    }
}

fn entry_paths(
    prefs_dir: &Path,
    provider: ManagedMolProvider,
    key: &str,
    extension: &str,
) -> (PathBuf, PathBuf, String) {
    let stem = format!("{}-{}", provider.as_str(), safe_segment(key));
    let entry_dir = managed_mols_dir(prefs_dir).join(&stem);
    let main_file = format!("{stem}.{extension}");
    let main_path = entry_dir.join(&main_file);
    (entry_dir, main_path, main_file)
}

/// A key for a new entry with no natural one, e.g. from the editor: when it was stored.
fn new_entry_key(prefs_dir: &Path, provider: ManagedMolProvider) -> String {
    let stamp = Utc::now().format("%Y%m%d-%H%M%S-%3f").to_string();

    let mut key = stamp.clone();
    let mut i = 1;
    // The entry dir doesn't depend on the extension.
    while entry_paths(prefs_dir, provider, &key, "").0.exists() {
        key = format!("{stamp}-{i}");
        i += 1;
    }

    key
}

fn managed_entry_dir(prefs_dir: &Path, path: &Path) -> Option<PathBuf> {
    let root = managed_mols_dir(prefs_dir);
    let relative = path.strip_prefix(&root).ok()?;
    let mut components = relative.components();
    let Some(Component::Normal(entry_name)) = components.next() else {
        return None;
    };
    let Some(Component::Normal(_file_name)) = components.next() else {
        return None;
    };

    if components.next().is_some() {
        return None;
    }

    Some(root.join(entry_name))
}

fn temp_path(path: &Path) -> io::Result<PathBuf> {
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid filename"))?;

    Ok(path.with_file_name(format!(".{filename}.{}.tmp", std::process::id())))
}

/// Write via a temporary file beside `path`, so a failed write leaves the old file intact.
pub(crate) fn write_atomically(
    path: &Path,
    write: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Path has no parent"))?;
    fs::create_dir_all(parent)?;

    let temp = temp_path(path)?;
    if let Err(error) = write(&temp) {
        let _ = fs::remove_file(temp);
        return Err(error);
    }

    match fs::rename(&temp, path) {
        Ok(()) => Ok(()),
        // Windows does not replace an existing destination with `rename`. Keep the old file in
        // place until the new payload has been completely written, then update it in-place.
        Err(_) if path.exists() => {
            let data = fs::read(&temp)?;
            fs::write(path, data)?;
            let _ = fs::remove_file(temp);
            Ok(())
        }
        Err(error) => {
            let _ = fs::remove_file(temp);
            Err(error)
        }
    }
}

fn write_manifest(entry_dir: &Path, manifest: &ManagedMolManifest) -> io::Result<()> {
    let bytes = serde_json::to_vec_pretty(manifest)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    write_atomically(&entry_dir.join(MANIFEST_FILE), |path| {
        fs::write(path, bytes)
    })
}

pub(crate) fn store_text(
    prefs_dir: &Path,
    provider: ManagedMolProvider,
    key: &str,
    query: &str,
    extension: &str,
    contents: &str,
) -> io::Result<PathBuf> {
    let (entry_dir, main_path, main_file) = entry_paths(prefs_dir, provider, key, extension);

    write_atomically(&main_path, |path| fs::write(path, contents))?;
    write_manifest(
        &entry_dir,
        &ManagedMolManifest {
            provider: provider.as_str().to_owned(),
            query: query.to_owned(),
            main_file,
            pubchem_cid: None,
            frcmod_file: None,
            lib_file: None,
            name: None,
        },
    )?;

    Ok(main_path)
}

pub(crate) fn store_sdf(
    prefs_dir: &Path,
    provider: ManagedMolProvider,
    key: &str,
    query: &str,
    sdf: &Sdf,
) -> io::Result<PathBuf> {
    let (entry_dir, main_path, main_file) = entry_paths(prefs_dir, provider, key, "sdf");

    write_atomically(&main_path, |path| sdf.save(path, SdfFormat::V2000))?;
    write_manifest(
        &entry_dir,
        &ManagedMolManifest {
            provider: provider.as_str().to_owned(),
            query: query.to_owned(),
            main_file,
            pubchem_cid: None,
            frcmod_file: None,
            lib_file: None,
            name: None,
        },
    )?;

    Ok(main_path)
}

pub(crate) fn store_geostd(
    prefs_dir: &Path,
    ident: &str,
    mol2: &str,
    pubchem_cid: Option<u32>,
    frcmod: Option<&str>,
    lib: Option<&str>,
) -> io::Result<PathBuf> {
    let provider = ManagedMolProvider::Geostd;
    let (entry_dir, main_path, main_file) = entry_paths(prefs_dir, provider, ident, "mol2");
    let stem = main_path
        .file_stem()
        .and_then(|name| name.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid GeoStd filename"))?;

    write_atomically(&main_path, |path| fs::write(path, mol2))?;

    let frcmod_file = if let Some(contents) = frcmod {
        let filename = format!("{stem}.frcmod");
        write_atomically(&entry_dir.join(&filename), |path| fs::write(path, contents))?;
        Some(filename)
    } else {
        None
    };

    let lib_file = if let Some(contents) = lib {
        let filename = format!("{stem}.lib");
        write_atomically(&entry_dir.join(&filename), |path| fs::write(path, contents))?;
        Some(filename)
    } else {
        None
    };

    write_manifest(
        &entry_dir,
        &ManagedMolManifest {
            provider: provider.as_str().to_owned(),
            query: ident.to_owned(),
            main_file,
            pubchem_cid,
            frcmod_file,
            lib_file,
            name: None,
        },
    )?;

    Ok(main_path)
}

/// Store a molecule made or changed in the molecule editor, so it reopens next session, and is in
/// the recent-files list, without the user saving it. Unlike a download, it has no natural key;
/// each gets its own entry, keyed by when it was stored.
///
/// `path_prev` is the file the molecule was loaded into the editor from, if any. If that's an
/// editor entry, we rewrite it in place rather than add another: it holds an earlier version of
/// this molecule. Any other file is left alone.
pub(crate) fn store_edited(
    prefs_dir: &Path,
    mol: &MoleculeSmall,
    path_prev: Option<&Path>,
) -> io::Result<PathBuf> {
    let provider = ManagedMolProvider::Editor;

    let prev_entry = path_prev
        .filter(|path| is_provider_path(prefs_dir, path, provider))
        .and_then(|path| {
            let entry_dir = managed_entry_dir(prefs_dir, path)?;
            let main_file = path.file_name()?.to_str()?.to_owned();
            Some((entry_dir, path.to_owned(), main_file))
        });

    let (entry_dir, main_path, main_file) = prev_entry.unwrap_or_else(|| {
        let key = new_entry_key(prefs_dir, provider);
        entry_paths(prefs_dir, provider, &key, "sdf")
    });

    // There's no query that produced this molecule; its structure is the closest equivalent.
    let query = mol
        .idents
        .iter()
        .find_map(|ident| match ident {
            MolIdent::Smiles(smiles) => Some(smiles.clone()),
            _ => None,
        })
        .unwrap_or_default();

    let sdf = mol.to_sdf();
    write_atomically(&main_path, |path| sdf.save(path, SdfFormat::V2000))?;
    write_manifest(
        &entry_dir,
        &ManagedMolManifest {
            provider: provider.as_str().to_owned(),
            query,
            main_file,
            pubchem_cid: None,
            frcmod_file: None,
            lib_file: None,
            name: mol.common.name.clone(),
        },
    )?;

    Ok(main_path)
}

/// Store a molecule made in a creation panel, so it reopens next session, and is in the
/// recent-files list, without the user saving it. Peptides are stored as mmCIF; nucleic acids and
/// lipids as Mol2, which keeps their atom names, FF types, and charges. Like editor molecules,
/// each gets its own entry. `query` is what it was made from, e.g. its sequence.
pub(crate) fn store_created(
    prefs_dir: &Path,
    mol: MolGenericRef,
    query: &str,
) -> io::Result<PathBuf> {
    let (provider, extension) = match mol {
        MolGenericRef::Peptide(_) => (ManagedMolProvider::Peptide, "cif"),
        MolGenericRef::NucleicAcid(_) => (ManagedMolProvider::NucleicAcid, "mol2"),
        MolGenericRef::Lipid(_) => (ManagedMolProvider::Lipid, "mol2"),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Only peptides, nucleic acids, and lipids are made in the creation panels",
            ));
        }
    };

    let key = new_entry_key(prefs_dir, provider);
    let (entry_dir, main_path, main_file) = entry_paths(prefs_dir, provider, &key, extension);

    match mol {
        MolGenericRef::Peptide(m) => {
            let cif = MmCif {
                ident: m.common.ident.clone(),
                atoms: m.common.atoms.iter().map(|a| a.to_generic()).collect(),
                residues: m.residues.iter().map(|r| r.to_generic()).collect(),
                chains: m.chains.iter().map(|c| c.to_generic()).collect(),
                ..Default::default()
            };
            write_atomically(&main_path, |path| cif.save(path))?;
        }
        _ => {
            let mol2 = created_mol_to_mol2(&mol)?;
            write_atomically(&main_path, |path| mol2.save(path))?;
        }
    }

    write_manifest(
        &entry_dir,
        &ManagedMolManifest {
            provider: provider.as_str().to_owned(),
            query: query.to_owned(),
            main_file,
            pubchem_cid: None,
            frcmod_file: None,
            lib_file: None,
            name: None,
        },
    )?;

    Ok(main_path)
}

/// As `store_created`, for an amino acid sequence from the AA panel. Stored as `faa`, protein
/// FASTA, so one of only A, C, G, and T isn't read back as DNA.
pub(crate) fn store_created_seq(prefs_dir: &Path, seq: &Sequence) -> io::Result<PathBuf> {
    let provider = ManagedMolProvider::Sequence;

    let text = Fasta {
        records: vec![seq.clone()],
        ..Default::default()
    }
    .to_text();

    store_text(
        prefs_dir,
        provider,
        &new_entry_key(prefs_dir, provider),
        &seq.data.to_letters(),
        "faa",
        &text,
    )
}

/// Rewrite a managed molecule's source file from the molecule we hold in memory, so data gained
/// after the download — e.g. the ChEBI and PDBe accessions "Load all idents" resolves — is still
/// present on the next run. Identifiers ride along in the file's metadata; see
/// `MoleculeSmall::metadata_with_ids_pocket`.
///
/// These files are our own cached copies rather than files the user chose, so updating one in
/// place is safe. Molecules the user has saved themselves, and managed files in formats we don't
/// write back (e.g. RCSB CIFs), are left alone; both return `false`.
pub(crate) fn update_managed_mol(prefs_dir: &Path, mol: &MoleculeSmall) -> io::Result<bool> {
    let Some(path) = &mol.common.path else {
        return Ok(false);
    };

    if !is_managed_path(prefs_dir, path) {
        return Ok(false);
    }

    let extension = path.extension().unwrap_or_default().to_ascii_lowercase();
    match extension.to_str().unwrap_or_default() {
        "sdf" | "mol" => {
            let sdf = mol.to_sdf();
            write_atomically(path, |temp| sdf.save(temp, SdfFormat::V2000))?;
        }
        "mol2" => {
            let mol2 = mol.to_mol2();
            write_atomically(path, |temp| mol2.save(temp))?;
        }
        _ => return Ok(false),
    }

    // The display name isn't in the file formats; keep it in the manifest. E.g. an edited
    // molecule's, once PubChem identifies it.
    if let Some(mut manifest) = read_manifest(prefs_dir, path)?
        && manifest.name != mol.common.name
        && let Some(entry_dir) = managed_entry_dir(prefs_dir, path)
    {
        manifest.name = mol.common.name.clone();
        write_manifest(&entry_dir, &manifest)?;
    }

    Ok(true)
}

pub(crate) fn is_managed_path(prefs_dir: &Path, path: &Path) -> bool {
    managed_entry_dir(prefs_dir, path).is_some()
}

/// Whether `path` is a managed file stored for `provider`.
fn is_provider_path(prefs_dir: &Path, path: &Path, provider: ManagedMolProvider) -> bool {
    let prefix = format!("{}-", provider.as_str());

    managed_entry_dir(prefs_dir, path)
        .and_then(|dir| {
            dir.file_name()
                .and_then(|name| name.to_str())
                .map(|name| name.starts_with(&prefix))
        })
        .unwrap_or(false)
}

fn is_single_filename(value: &str) -> bool {
    let mut components = Path::new(value).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

pub(crate) fn read_manifest(
    prefs_dir: &Path,
    main_path: &Path,
) -> io::Result<Option<ManagedMolManifest>> {
    let root = managed_mols_dir(prefs_dir);
    if !main_path.starts_with(&root) {
        return Ok(None);
    }

    let Some(entry_dir) = managed_entry_dir(prefs_dir, main_path) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid managed molecule path",
        ));
    };
    let manifest_path = entry_dir.join(MANIFEST_FILE);
    let data = fs::read(&manifest_path)?;
    let manifest: ManagedMolManifest = serde_json::from_slice(&data)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;

    if !is_single_filename(&manifest.main_file)
        || manifest
            .frcmod_file
            .as_deref()
            .is_some_and(|value| !is_single_filename(value))
        || manifest
            .lib_file
            .as_deref()
            .is_some_and(|value| !is_single_filename(value))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Managed molecule manifest contains an invalid filename",
        ));
    }

    if main_path.file_name().and_then(|name| name.to_str()) != Some(manifest.main_file.as_str()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Managed molecule manifest does not match its source file",
        ));
    }

    Ok(Some(manifest))
}

pub(crate) fn remove_entry(prefs_dir: &Path, main_path: &Path) -> io::Result<()> {
    let root = managed_mols_dir(prefs_dir);
    if !main_path.starts_with(&root) {
        return Ok(());
    }

    let Some(entry_dir) = managed_entry_dir(prefs_dir, main_path) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Refusing to remove an invalid managed molecule directory",
        ));
    };

    match fs::remove_dir_all(entry_dir) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

pub(crate) fn cleanup_orphans(prefs_dir: &Path, referenced: &[PathBuf]) -> io::Result<()> {
    let root = managed_mols_dir(prefs_dir);
    let entries = match fs::read_dir(&root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };

    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let entry_path = entry.path();
        if referenced.iter().any(|path| path.starts_with(&entry_path)) {
            continue;
        }
        fs::remove_dir_all(entry_path)?;
    }

    Ok(())
}
