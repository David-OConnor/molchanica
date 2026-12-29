//! Preserve atom correspondence between an editable ligand and a SMILES snapshot.

use std::collections::HashMap;

use bio_files::BondType;
use chematic::{
    chem,
    core::{self, AtomIdx, BondOrder, Molecule, MoleculeBuilder},
    perception, smiles,
};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{Atom, Bond, MolIdent, common::MoleculeCommon, small::MoleculeSmall};

use super::{MAX_ATOMS, Structure, parse};

#[derive(Clone, PartialEq)]
pub struct Graph {
    atoms: Vec<(u32, u8, Option<i8>)>,
    edges: Vec<(usize, usize, BondOrder)>,
    original: Option<String>,
}

pub struct Source {
    pub graph: Graph,
    pub smiles: String,
    pub indices: Vec<usize>,
}

impl Graph {
    pub fn snapshot(ligand: &MoleculeSmall) -> Result<Self, String> {
        let m = &ligand.common;
        if !(1..=MAX_ATOMS).contains(&m.atoms.len()) {
            return Err(format!(
                "Select a small molecule with 1 to {MAX_ATOMS} atoms."
            ));
        }

        let atoms = m
            .atoms
            .iter()
            .map(|a| (a.serial_number, a.element.atomic_number(), a.formal_charge))
            .collect();
        let mut edges = Vec::new();
        for b in &m.bonds {
            let order = match b.discrete_type() {
                BondType::NotConnected => continue,
                BondType::Aromatic => BondOrder::Aromatic,
                BondType::Double => BondOrder::Double,
                BondType::Triple => BondOrder::Triple,
                BondType::Quadruple => BondOrder::Quadruple,
                BondType::Single | BondType::Amide => BondOrder::Single,
                _ => {
                    return Err(
                        "Assign discrete bond orders before analyzing this molecule.".into(),
                    );
                }
            };
            if b.atom_0 >= m.atoms.len() || b.atom_1 >= m.atoms.len() {
                return Err("Invalid bond endpoint.".into());
            }

            edges.push((b.atom_0, b.atom_1, order));
        }
        let original = ligand.idents.iter().find_map(|id| match id {
            MolIdent::Smiles(s) => Some(s.clone()),
            _ => None,
        });

        Ok(Self {
            atoms,
            edges,
            original,
        })
    }

    fn corresponds(&self, m: &Molecule) -> bool {
        // Molchanica appends explicit H atoms on load. Other additions invalidate the SMILES.
        let n = m.atom_count();
        if self.atoms.len() < n
            || self.atoms[n..]
                .iter()
                .any(|&(_, z, q)| z != 1 || q.unwrap_or(0) != 0)
        {
            return false;
        }

        if !m.atoms().all(|(i, a)| {
            let (_, z, charge) = self.atoms[i.0 as usize];
            z == a.element.atomic_number() && charge.is_none_or(|q| q == a.charge)
        }) {
            return false;
        }

        let mut attached = vec![0usize; n];
        let mut matched = 0;
        for &(a, b, order) in &self.edges {
            if a.max(b) >= n {
                if a.min(b) >= n || order != BondOrder::Single {
                    return false;
                }

                attached[a.min(b)] += 1;
                continue;
            }

            let Some((_, bond)) = m.bond_between(AtomIdx(a as u32), AtomIdx(b as u32)) else {
                return false;
            };

            if bond.order != order
                && !(order == BondOrder::Single
                    && matches!(bond.order, BondOrder::Up | BondOrder::Down))
            {
                return false;
            }

            matched += 1;
        }

        matched == m.bond_count()
            && (n == self.atoms.len()
                || m.atoms()
                    .all(|(i, _)| attached[i.0 as usize] == core::implicit_hcount(m, i) as usize))
    }

    fn molecule(&self) -> Result<Molecule, String> {
        if let Some(s) = &self.original
            && let Ok(m) = parse(s)
            && self.corresponds(&m)
        {
            return Ok(m);
        }

        let mut builder = MoleculeBuilder::new();
        for (i, &(_, z, charge)) in self.atoms.iter().enumerate() {
            let el = core::Element::from_atomic_number(z).ok_or("Unknown element.")?;
            let mut a = core::Atom::organic(el);
            a.aromatic = self
                .edges
                .iter()
                .any(|&(u, v, b)| (u == i || v == i) && b == BondOrder::Aromatic);
            a.charge = charge.unwrap_or_default();
            builder.add_atom(a);
        }
        for &(a, b, order) in &self.edges {
            builder
                .add_bond(AtomIdx(a as u32), AtomIdx(b as u32), order)
                .map_err(|e| e.to_string())?;
        }

        Ok(perception::apply_aromaticity(&builder.build()))
    }

    pub fn source(self) -> Result<Source, String> {
        let mol = self.molecule()?;
        let heavy: Vec<_> = mol
            .atoms()
            .filter(|(_, a)| a.element.atomic_number() != 1)
            .map(|(i, _)| i.0 as usize)
            .collect();
        let stripped = chem::remove_hydrogens(&mol);
        let (smiles, indices) = if !heavy.is_empty() && stripped.atom_count() == heavy.len() {
            let (s, order) = smiles::write_with_atom_order(&stripped);
            (s, order.into_iter().map(|i| heavy[i.0 as usize]).collect())
        } else {
            let (s, order) = smiles::write_with_atom_order(&mol);
            (s, order.into_iter().map(|i| i.0 as usize).collect())
        };

        Ok(Source {
            graph: self,
            smiles,
            indices,
        })
    }
}

/// Recover bracket H counts and formal charge before the loader completes hydrogens.
pub fn annotate(ligand: &mut MoleculeSmall) {
    let Ok(graph) = Graph::snapshot(ligand) else {
        return;
    };
    let Some(s) = &graph.original else { return };
    let Ok(m) = parse(s) else { return };
    if !graph.corresponds(&m) {
        return;
    }

    for (idx, a) in m.atoms() {
        let atom = &mut ligand.common.atoms[idx.0 as usize];
        if a.charge != 0 {
            atom.formal_charge = Some(a.charge);
        }
        if let Some(h) = a.hydrogen_count {
            let order: u16 = m
                .neighbors(idx)
                .map(|(_, b)| match m.bond(b).order {
                    BondOrder::Double => 4,
                    BondOrder::Triple => 6,
                    BondOrder::Aromatic => 3,
                    _ => 2,
                })
                .sum();
            atom.explicit_valence = Some((order.div_ceil(2) as u8).saturating_add(h));
        }
    }
}

pub fn ligand(item: &Structure) -> Result<MoleculeSmall, String> {
    let mol = &item.mol;
    if mol.atoms().any(|(_, a)| a.wildcard) {
        return Err("Replace attachment points before opening a fragment.".into());
    }

    let mut atoms = Vec::new();
    for (i, a) in mol.atoms() {
        let [x, y] = item.xy[i.0 as usize];
        if !x.is_finite() || !y.is_finite() {
            return Err("Could not lay out this molecule.".into());
        }

        // Depiction coordinates are pixels. Use the usual 1.5 Å drawing scale.
        let scale = 1.5 / chematic::depict::BOND_LEN;
        atoms.push(Atom {
            serial_number: i.0 + 1,
            posit: Vec3::new(x as f64 * scale, -(y as f64) * scale, 0.),
            element: na_seq::Element::from_atomic_number(a.element.atomic_number())
                .map_err(|e| e.to_string())?,
            formal_charge: Some(a.charge),
            ..Default::default()
        });
    }

    let mut bonds = Vec::new();
    for (_, b) in mol.bonds() {
        let bond_type = match b.order {
            BondOrder::Single | BondOrder::Down | BondOrder::Up => BondType::Single,
            BondOrder::Double => BondType::Double,
            BondOrder::Triple => BondType::Triple,
            BondOrder::Quadruple => BondType::Quadruple,
            BondOrder::Aromatic => BondType::Aromatic,
            _ => return Err("Unsupported bond type in result.".into()),
        };
        bonds.push(Bond {
            bond_type,
            atom_0: b.atom1.0 as usize,
            atom_1: b.atom2.0 as usize,
            atom_0_sn: b.atom1.0 + 1,
            atom_1_sn: b.atom2.0 + 1,
            non_integer_bond_order: None,
            is_backbone: false,
        });
    }

    // Keep the stored SMILES in the same order as the new ligand.
    let (_, order) = smiles::write_with_atom_order(mol);
    let mut remap = vec![0; atoms.len()];
    let atoms = order
        .iter()
        .enumerate()
        .map(|(new, i)| {
            remap[i.0 as usize] = new;
            let mut a = atoms[i.0 as usize].clone();
            a.serial_number = new as u32 + 1;
            a
        })
        .collect();
    for b in &mut bonds {
        b.atom_0 = remap[b.atom_0];
        b.atom_1 = remap[b.atom_1];
        b.atom_0_sn = b.atom_0 as u32 + 1;
        b.atom_1_sn = b.atom_1 as u32 + 1;
    }

    let mut common = MoleculeCommon::new(item.title.clone(), atoms, bonds, HashMap::new(), None);
    common.filename = "From SMILES".into();
    common.is_2d = true;
    common.update_next_sn();

    let mut ligand = MoleculeSmall {
        common,
        idents: vec![MolIdent::Smiles(item.smiles.clone())],
        ..Default::default()
    };
    annotate(&mut ligand);

    Ok(ligand)
}
