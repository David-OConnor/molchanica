//! Charge estimates for complete, explicitly hydrogenated structures.

use bio_files::{BondType, ResidueType};
use mol_defs::molecules::{common::MoleculeCommon, peptide::MoleculePeptide};
use na_seq::{AminoAcid::*, Element};

use crate::quantum_chem::pocket::Residue;

/// Estimated net charge and total nuclear charge used to suggest a spin multiplicity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Estimate {
    pub charge: i32,
    pub nuclear: i64,
}

impl Estimate {
    pub fn add(self, other: Self) -> Self {
        Self {
            charge: self.charge + other.charge,
            nuclear: self.nuclear + other.nuclear,
        }
    }

    pub fn lowest_spin(self, charge: i32) -> u32 {
        1 + (self.nuclear - i64::from(charge)).rem_euclid(2) as u32
    }

    pub fn values(self) -> (i32, u32) {
        (self.charge, self.lowest_spin(self.charge))
    }
}

pub(super) fn ligands<'a>(mut mols: impl Iterator<Item = &'a MoleculeCommon>) -> Option<Estimate> {
    let first = ligand(mols.next()?)?;

    mols.try_fold(first, |sum, m| Some(sum.add(ligand(m)?)))
}

/// Ordinary closed-shell valences. Reject missing H, ambiguous orders and unsupported elements.
pub(super) fn ligand(m: &MoleculeCommon) -> Option<Estimate> {
    if !m.atoms.iter().any(|a| a.element == Element::Hydrogen) {
        return None;
    }

    let mut valence = vec![0u16; m.atoms.len()];
    let mut degree = vec![0u16; m.atoms.len()];
    let mut carbonyl = vec![false; m.atoms.len()];
    let mut neighbor = vec![0; m.atoms.len()];
    for b in &m.bonds {
        let (a, b_idx) = (b.atom_0, b.atom_1);
        if a == b_idx || a >= m.atoms.len() || b_idx >= m.atoms.len() {
            return None;
        }

        // Twice the bond order. Only use fractional QC orders close to a single integer.
        let order = match b.bond_type {
            BondType::Single | BondType::Amide => 2,
            BondType::Aromatic => 3,
            BondType::Double => 4,
            BondType::Triple => 6,
            BondType::NonInteger => {
                let v = b.non_integer_bond_order?;
                if !(0.6..=3.4).contains(&v) || (v - v.round()).abs() > 0.4 {
                    return None;
                }

                2 * v.round() as u16
            }
            _ => return None,
        };

        for (i, j) in [(a, b_idx), (b_idx, a)] {
            degree[i] += 1;
            if degree[i] > 6 {
                return None;
            }

            neighbor[i] = j;
            valence[i] += order;
            if order == 4 && m.atoms[j].element == Element::Oxygen {
                carbonyl[i] = true;
            }
        }
    }

    let mut result = Estimate::default();
    for (i, atom) in m.atoms.iter().enumerate() {
        let z = atom.element.atomic_number();
        result.nuclear += i64::from(z);
        result.charge += match (z, valence[i], degree[i]) {
            (1 | 9 | 17 | 35 | 53, 2, 1)
            | (6, 8, _)
            | (7, 6, _)
            | (8, 4, _)
            | (16, 4 | 8 | 12, _) => 0,
            (7, 8, 4) => 1,
            // A terminal single-bonded oxygen on a carboxylate.
            (8, 2, 1)
                if m.atoms[neighbor[i]].element == Element::Carbon
                    && carbonyl[neighbor[i]]
                    && degree[neighbor[i]] == 3 =>
            {
                -1
            }
            _ => return None,
        };
    }

    (result.lowest_spin(result.charge) == 1).then_some(result)
}

/// Standard side chains with one C–C cut. Include the link H for electron counting.
pub(super) fn side_chain(p: &MoleculePeptide, ids: &[usize], r: &Residue) -> Option<Estimate> {
    let ResidueType::AminoAcid(aa) = p.residues.get(r.index)?.res_type else {
        return None;
    };

    let mut counts = [0usize; 5];
    let mut nuclear = 1;
    let mut cuts = 0;
    for &row in &r.side {
        let i = *ids.get(row)?;
        let el = p.common.atoms.get(i)?.element;
        let z = el.atomic_number();
        let index = match z {
            6 => 0,
            7 => 1,
            8 => 2,
            16 => 3,
            1 => 4,
            _ => return None,
        };
        counts[index] += 1;
        nuclear += i64::from(z);

        for &j in p.common.adjacency_list.get(i)? {
            if r.side.iter().any(|&a| ids[a] == j) {
                continue;
            }

            let other = p.common.atoms.get(j)?;
            if el != Element::Carbon || other.element != Element::Carbon || !other.is_backbone() {
                return None;
            }
            cuts += 1;
        }
    }

    if cuts != 1 {
        return None;
    }

    // C, N, O, S, H. Check the observed hydrogens before assigning an ionization state.
    let charge = match (aa, counts) {
        (Arg, [4, 3, 0, 0, h @ (10 | 11)]) | (Lys, [4, 1, 0, 0, h @ (10 | 11)]) => h as i32 - 10,
        (His, [4, 2, 0, 0, h @ (5 | 6)]) => h as i32 - 5,
        (Asp, [2, 0, 2, 0, h @ (2 | 3)]) | (Cys, [1, 0, 0, 1, h @ (2 | 3)]) => h as i32 - 3,
        (Glu, [3, 0, 2, 0, h @ (4 | 5)]) => h as i32 - 5,
        (Tyr, [7, 0, 1, 0, h @ (6 | 7)]) => h as i32 - 7,
        (Ala, [1, 0, 0, 0, 3])
        | (Ser, [1, 0, 1, 0, 3])
        | (Thr, [2, 0, 1, 0, 5])
        | (Val, [3, 0, 0, 0, 7])
        | (Ile | Leu, [4, 0, 0, 0, 9])
        | (Asn, [2, 1, 1, 0, 4])
        | (Cit, [4, 2, 1, 0, 9])
        | (Gln, [3, 1, 1, 0, 6])
        | (Met, [3, 0, 0, 1, 7])
        | (Phe, [7, 0, 0, 0, 7])
        | (Trp, [9, 1, 0, 0, 8]) => 0,
        _ => return None,
    };

    Some(Estimate { charge, nuclear })
}
