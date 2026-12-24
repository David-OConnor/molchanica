//! Retain the prepared atom set and coordinates in QM/MM exports.

use std::{
    collections::{HashMap, HashSet},
    fs, io,
    path::Path,
};

use bio_files::MmCif;
use dynamics::params::amber::ProtFfChargeMapSet;
use mol_defs::{
    bond_inference::create_hydrogen_bonds_single_mol,
    mmcif_edit::{CifCategory, CifDoc, CifRow},
    molecules::{Atom, peptide::MoleculePeptide},
};
use na_seq::Element;

pub(crate) const PREPARED: &str = "_molchanica.prepared_geometry";

pub(crate) fn load(
    path: &Path,
    ff_map: &ProtFfChargeMapSet,
    ph: f32,
) -> io::Result<MoleculePeptide> {
    let text = fs::read_to_string(path)?;
    let cif = MmCif::new(&text)?;
    let prepared = cif.metadata.get(PREPARED).is_some_and(|v| v == "yes");
    let serials = prepared.then(|| {
        cif.atoms
            .iter()
            .map(|a| a.serial_number)
            .collect::<HashSet<_>>()
    });
    let mut mol = MoleculePeptide::from_mmcif(cif, ff_map, Some(path.to_owned()), ph)?;

    // Preparation appends missing hydrogens and terminal oxygens. A QC export is already prepared.
    if let Some(serials) = serials
        && let Some(end) = mol
            .common
            .atoms
            .iter()
            .position(|a| !serials.contains(&a.serial_number))
    {
        for res in &mut mol.residues {
            res.atoms.retain(|&i| i < end);
            res.atom_sns.retain(|sn| serials.contains(sn));
        }
        for chain in &mut mol.chains {
            chain.atoms.retain(|&i| i < end);
            chain.atom_sns.retain(|sn| serials.contains(sn));
        }

        let extra: Vec<_> = (end..mol.common.atoms.len()).collect();
        mol.common.remove_atoms(&extra);
        mol.common.update_next_sn();
        mol.update_het_residues();
        mol.bonds_hydrogen = create_hydrogen_bonds_single_mol(
            &mol.common.atoms,
            &mol.common.atom_posits,
            &mol.common.bonds,
        );
    }
    mol.set_source_cif(text)?;

    Ok(mol)
}

/// A substituted protein has no experimental atom table of its own.
pub(crate) fn variant_source(p: &MoleculePeptide) -> io::Result<String> {
    let cif = MmCif {
        ident: p.common.ident.clone(),
        metadata: HashMap::from([(PREPARED.into(), "yes".into())]),
        atoms: p.common.atoms.iter().map(Atom::to_generic).collect(),
        chains: p.chains.iter().map(|c| c.to_generic()).collect(),
        residues: p.residues.iter().map(|r| r.to_generic()).collect(),
        ..Default::default()
    };
    let mut bytes = Vec::new();
    cif.write(&mut bytes)?;

    String::from_utf8(bytes).map_err(io::Error::other)
}

fn site_name(sites: &CifCategory, row: usize, name: &str) -> String {
    if sites.get(row, "label_comp_id") == Some("CIR") {
        return bio_files::cir_atom_name(name, true).to_owned();
    }

    name.to_owned()
}

/// New sites inherit their residue's identifiers.
fn add_site(sites: &mut CifCategory, atom: &Atom, template: usize) -> io::Result<usize> {
    let name = atom
        .type_in_res
        .as_ref()
        .ok_or_else(|| io::Error::other("Missing mmCIF atom name"))?
        .to_string();
    let values = sites
        .tags()
        .iter()
        .map(|tag| match tag.as_str() {
            "id" => atom.serial_number.to_string(),
            "type_symbol" => atom.element.to_letter().to_owned(),
            "label_atom_id" | "auth_atom_id" => site_name(sites, template, &name),
            "label_alt_id" => atom
                .alt_conformation_id
                .clone()
                .unwrap_or_else(|| ".".into()),
            "occupancy" => atom.occupancy.unwrap_or(1.).to_string(),
            "group_PDB" | "label_comp_id" | "label_asym_id" | "label_entity_id"
            | "label_seq_id" | "pdbx_PDB_ins_code" | "auth_seq_id" | "auth_comp_id"
            | "auth_asym_id" | "pdbx_PDB_model_num" => {
                sites.get(template, tag).unwrap_or("?").to_owned()
            }
            _ => "?".to_owned(),
        })
        .collect();
    sites.push_row(CifRow::new(values));

    Ok(sites.len() - 1)
}

pub(crate) fn update_geometry(protein: &mut MoleculePeptide) -> io::Result<()> {
    protein.source_cif = prepared(protein)?;

    Ok(())
}

/// Preparation may reuse a discarded water hydrogen's serial for another residue.
pub(crate) fn source_sites(
    protein: &MoleculePeptide,
    sites: &CifCategory,
) -> io::Result<HashMap<u32, usize>> {
    let atoms: HashMap<_, _> = protein
        .common
        .atoms
        .iter()
        .map(|a| (a.serial_number, a))
        .collect();
    let mut by_id = HashMap::new();
    for row in 0..sites.len() {
        let sn = sites
            .get(row, "id")
            .and_then(|id| id.parse::<u32>().ok())
            .ok_or_else(|| io::Error::other("Invalid mmCIF atom ID"))?;
        let Some(atom) = atoms.get(&sn) else {
            continue;
        };

        if sites.get(row, "type_symbol") == Some("H") {
            let chain = atom.chain.and_then(|c| protein.chains.get(c));
            let residue = atom.residue.and_then(|r| protein.residues.get(r));
            let seq = sites
                .get(row, "label_seq_id")
                .and_then(|n| n.parse::<u32>().ok());
            if atom.element != Element::Hydrogen
                || chain.is_some_and(|c| sites.get(row, "label_asym_id") != Some(&c.id))
                || residue.zip(seq).is_some_and(|(r, n)| r.serial_number != n)
                || atom.type_in_res.as_ref().is_some_and(|name| {
                    sites.get(row, "label_atom_id")
                        != Some(&site_name(sites, row, &name.to_string()))
                })
            {
                continue;
            }
        }

        if by_id.insert(sn, row).is_some() {
            return Err(io::Error::other("Duplicate mmCIF atom ID"));
        }
    }

    Ok(by_id)
}

pub(crate) fn prepared(protein: &MoleculePeptide) -> io::Result<Option<String>> {
    let Some(text) = &protein.source_cif else {
        return Ok(None);
    };

    let mut doc = CifDoc::new(text)?;
    let sites = doc
        .category_mut("_atom_site")
        .ok_or_else(|| io::Error::other("Missing mmCIF atom sites"))?;
    let by_id = source_sites(protein, sites)?;
    let retained: HashSet<_> = by_id.values().copied().collect();
    let removed: Vec<_> = (0..sites.len())
        .filter(|&row| !retained.contains(&row) && sites.get(row, "type_symbol") == Some("H"))
        .collect();

    for (atom, pos) in protein.common.atoms.iter().zip(&protein.common.atom_posits) {
        let row = if let Some(&row) = by_id.get(&atom.serial_number) {
            if sites
                .get(row, "type_symbol")
                .and_then(|s| Element::from_letter(s).ok())
                != Some(atom.element)
            {
                return Err(io::Error::other(format!(
                    "mmCIF atom {} has a different element.",
                    atom.serial_number
                )));
            }

            row
        } else {
            // Hydrogens and terminal oxygens added during preparation have no source rows.
            let template = atom
                .residue
                .and_then(|i| protein.residues.get(i))
                .and_then(|r| r.atom_sns.iter().find_map(|sn| by_id.get(sn)))
                .ok_or_else(|| io::Error::other("Missing mmCIF residue for an added atom"))?;

            add_site(sites, atom, *template)?
        };

        for (tag, value) in [("Cartn_x", pos.x), ("Cartn_y", pos.y), ("Cartn_z", pos.z)] {
            sites.set(row, tag, &format!("{value:.8}"));
        }
    }
    sites.remove_rows(&removed);

    Ok(Some(bio_files::set_cif_item(
        &doc.to_text(),
        PREPARED,
        "yes",
    )))
}
