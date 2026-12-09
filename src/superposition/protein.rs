//! Protein fitting sites (one Cα per residue, in one chain) and residue correspondence.

use std::collections::{BTreeMap, HashMap, HashSet};

use bio_files::ResidueType;
use mol_defs::molecules::{AtomRole, MolGenericRef, MolType, peptide::MoleculePeptide};
use na_seq::{AaIdent, AtomTypeInRes};

use super::{Comparison, Correspondence, Kind, Site, Source, check_coords, topology};
use crate::{
    selection::{MoleculeAtoms, expression},
    state::State,
};

/// Bounds memory and time for long chains.
const MAX_ALIGNMENT_CELLS: usize = 4_000_000;

const SCORE_IDENTITY: i32 = 3;
const SCORE_SUBSTITUTION: i32 = -1;
const GAP_OPEN: i32 = -5;
const GAP_EXTEND: i32 = -1;

fn is_ca(atom: &mol_defs::molecules::Atom) -> bool {
    atom.role == Some(AtomRole::C_Alpha) || atom.type_in_res == Some(AtomTypeInRes::CA)
}

pub fn chains(mol: &MoleculePeptide) -> Vec<(Option<usize>, String)> {
    let mut result = BTreeMap::new();
    for atom in &mol.common.atoms {
        if is_ca(atom) {
            result.entry(atom.chain).or_insert_with(|| {
                atom.chain
                    .and_then(|c| mol.chains.get(c))
                    .map(|c| c.id.clone())
                    .unwrap_or_else(|| "Unassigned".into())
            });
        }
    }

    result.into_iter().collect()
}

/// One chain and one optional expression define the fitting region. All coordinates of the
/// mobile object are transformed later, including hetero residues attached to that object.
pub fn source(
    state: &State,
    i: usize,
    chain: Option<usize>,
    selection: &str,
) -> Result<Source, String> {
    let mol = state
        .peptides
        .get(i)
        .ok_or("A compared protein is no longer open")?;
    check_coords(&mol.common)?;

    let atoms = super::selected_atoms(state, Kind::Protein, i, selection, "protein")?;

    let mut by_residue: BTreeMap<usize, usize> = BTreeMap::new();
    for a in atoms {
        let atom = &mol.common.atoms[a];
        if !is_ca(atom) || atom.chain != chain {
            continue;
        }
        let Some(r) = atom.residue else {
            continue;
        };
        if !mol
            .residues
            .get(r)
            .is_some_and(|r| matches!(r.res_type, ResidueType::AminoAcid(_)))
        {
            continue;
        }

        // Use one alternate per residue: unlabelled/A first, then highest occupancy.
        let rank = |a: usize| {
            let a = &mol.common.atoms[a];
            let alt = a.alt_conformation_id.as_deref().unwrap_or("");
            (
                if alt.is_empty() {
                    2
                } else if alt == "A" {
                    1
                } else {
                    0
                },
                a.occupancy.unwrap_or(0.),
            )
        };

        if by_residue.get(&r).is_none_or(|&old| rank(a) > rank(old)) {
            by_residue.insert(r, a);
        }
    }

    let sites: Vec<_> = by_residue
        .into_iter()
        .map(|(r, a)| {
            let residue = &mol.residues[r];
            let ResidueType::AminoAcid(aa) = residue.res_type else {
                unreachable!()
            };
            Site {
                atom: a,
                residue: Some(r),
                number: residue.serial_number,
                code: aa.to_str(AaIdent::OneLetter),
                position: mol.common.atom_posits[a],
            }
        })
        .collect();
    if sites.len() < 3 {
        return Err("Select at least three Cα residues in each chain".into());
    }

    let mol_ref = MolGenericRef::Peptide(mol);

    Ok(Source {
        kind: Kind::Protein,
        index: i,
        key: expression::object_key(&mol_ref),
        label: mol_ref.name().into_owned(),
        chain: chain
            .and_then(|c| mol.chains.get(c))
            .map(|c| c.id.clone())
            .unwrap_or_else(|| "Unassigned".into()),
        positions: mol.common.atom_posits.clone(),
        topology: topology(&mol_ref),
        sites,
        graph: None,
    })
}

pub(super) fn source_expression(
    state: &State,
    selection: &str,
    selected: &[MoleculeAtoms],
) -> Result<Source, String> {
    let mut target = None;
    for s in selected {
        if s.mol_type != MolType::Peptide {
            continue;
        }
        for &a in &s.atoms {
            let atom = &state.peptides[s.mol_i].common.atoms[a];
            if !is_ca(atom) {
                continue;
            }
            let candidate = (s.mol_i, atom.chain);
            if target.is_some_and(|old| old != candidate) {
                return Err(
                    "Each alignment expression must select Cα atoms from one protein chain".into(),
                );
            }
            target = Some(candidate);
        }
    }

    let Some((i, chain)) = target else {
        return Err("No protein Cα atoms match the expression".into());
    };
    source(state, i, chain, selection)
}

/// Global sequence alignment with affine gaps. Traceback is bounded to keep long-chain requests
/// predictable.
fn sequence_pairs(reference: &[Site], mobile: &[Site]) -> Result<Vec<(usize, usize)>, String> {
    let (n, m) = (reference.len(), mobile.len());
    let cells = (n + 1)
        .checked_mul(m + 1)
        .filter(|&n| n <= MAX_ALIGNMENT_CELLS)
        .ok_or("Sequence alignment exceeds four million cells; restrict the fitting regions")?;

    let mut trace = vec![[0u8; 3]; cells];
    let neg = i32::MIN / 4;
    let mut previous = vec![[neg; 3]; m + 1];
    previous[0][0] = 0;
    for j in 1..=m {
        previous[j][2] = GAP_OPEN + GAP_EXTEND * (j as i32 - 1);
        trace[j][2] = if j == 1 { 0 } else { 2 };
    }

    let best = |scores: [i32; 3]| -> (i32, u8) {
        let mut index = 0;
        for i in 1..3 {
            if scores[i] > scores[index] {
                index = i;
            }
        }
        (scores[index], index as u8)
    };

    for i in 1..=n {
        let mut current = vec![[neg; 3]; m + 1];
        current[0][1] = GAP_OPEN + GAP_EXTEND * (i as i32 - 1);
        trace[i * (m + 1)][1] = if i == 1 { 0 } else { 1 };

        for j in 1..=m {
            let at = i * (m + 1) + j;

            let (score, from) = best(previous[j - 1]);
            current[j][0] = score
                + if reference[i - 1].code == mobile[j - 1].code {
                    SCORE_IDENTITY
                } else {
                    SCORE_SUBSTITUTION
                };
            trace[at][0] = from;

            let (score, from) = best([
                previous[j][0] + GAP_OPEN,
                previous[j][1] + GAP_EXTEND,
                previous[j][2] + GAP_OPEN,
            ]);
            current[j][1] = score;
            trace[at][1] = from;

            let (score, from) = best([
                current[j - 1][0] + GAP_OPEN,
                current[j - 1][1] + GAP_OPEN,
                current[j - 1][2] + GAP_EXTEND,
            ]);
            current[j][2] = score;
            trace[at][2] = from;
        }
        previous = current;
    }

    let (mut i, mut j, mut state) = (n, m, best(previous[m]).1);
    let mut pairs = Vec::new();
    while i > 0 || j > 0 {
        let next = trace[i * (m + 1) + j][state as usize];
        match state {
            0 => {
                pairs.push((i - 1, j - 1));
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            _ => j -= 1,
        }
        state = next;
    }
    pairs.reverse();

    Ok(pairs)
}

pub(super) fn correspondence(
    reference: &[Site],
    mobile: &[Site],
    method: Correspondence,
) -> Result<Vec<(usize, usize)>, String> {
    let duplicate = || "Duplicate residue numbers; use sequence alignment or residue order".into();

    match method {
        Correspondence::ResidueOrder => {
            if reference.len() != mobile.len() {
                return Err("Residue-order fitting requires equal Cα counts".into());
            }
            Ok((0..reference.len()).map(|i| (i, i)).collect())
        }
        Correspondence::ResidueNumber => {
            let mut lookup = HashMap::new();
            for (j, a) in mobile.iter().enumerate() {
                if lookup.insert(a.number, j).is_some() {
                    return Err(duplicate());
                }
            }

            let mut seen = HashSet::new();
            let mut pairs = Vec::new();
            for (i, a) in reference.iter().enumerate() {
                if !seen.insert(a.number) {
                    return Err(duplicate());
                }
                if let Some(&j) = lookup.get(&a.number) {
                    pairs.push((i, j));
                }
            }
            Ok(pairs)
        }
        _ => sequence_pairs(reference, mobile),
    }
}

/// Every mobile atom at its fitted coordinate, as an mmCIF coordinate document. This deliberately
/// doesn't reuse untransformed source CIF text, or imply a transformed map.
pub(super) fn aligned_cif(c: &Comparison, state: &State) -> Result<String, String> {
    use mol_defs::mmcif_edit::{CifCategory, CifDoc, CifRow};

    let (_, m) = c.validate(state)?;
    let mol = &state.peptides[m];

    let mut doc = CifDoc::new("data_molchanica_aligned\n#\n").map_err(|e| e.to_string())?;
    let mut atoms = CifCategory::new_loop(
        "_atom_site",
        [
            "group_PDB",
            "id",
            "type_symbol",
            "label_atom_id",
            "label_alt_id",
            "label_comp_id",
            "label_asym_id",
            "label_seq_id",
            "auth_asym_id",
            "auth_seq_id",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
            "occupancy",
            "pdbx_PDB_model_num",
        ]
        .map(str::to_owned)
        .to_vec(),
    );

    for (i, (atom, position)) in mol.common.atoms.iter().zip(&c.transformed).enumerate() {
        let residue = atom.residue.and_then(|r| mol.residues.get(r));
        let res_name = residue
            .map(|r| match &r.res_type {
                ResidueType::AminoAcid(aa) => aa.to_str(AaIdent::ThreeLetters).to_owned(),
                ResidueType::Water => "HOH".into(),
                ResidueType::Other(name) => name.clone(),
            })
            .unwrap_or_else(|| "UNK".into());
        let chain = atom
            .chain
            .and_then(|c| mol.chains.get(c))
            .map(|c| c.id.clone())
            .unwrap_or_else(|| "A".into());
        let number = residue
            .map(|r| r.serial_number.to_string())
            .unwrap_or_else(|| "0".into());
        let name = atom
            .type_in_res_general
            .clone()
            .or_else(|| atom.type_in_res.as_ref().map(ToString::to_string))
            .unwrap_or_else(|| format!("{}{}", atom.element.to_letter(), i + 1));

        atoms.push_row(CifRow::new(vec![
            if atom.hetero { "HETATM" } else { "ATOM" }.into(),
            (i + 1).to_string(),
            atom.element.to_letter(),
            name,
            atom.alt_conformation_id
                .clone()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| ".".into()),
            res_name,
            chain.clone(),
            number.clone(),
            chain,
            number,
            format!("{:.6}", position.x),
            format!("{:.6}", position.y),
            format!("{:.6}", position.z),
            atom.occupancy
                .map(|o| o.to_string())
                .unwrap_or_else(|| "1.0".into()),
            "1".into(),
        ]));
    }
    doc.insert_category(None, atoms);

    Ok(doc.to_text())
}
