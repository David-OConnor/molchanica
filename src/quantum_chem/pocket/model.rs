//! Resolve a reaction on the captured molecules, before writing any jobs.

use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    ops::Range,
};

use bio_files::ResidueType;
use lin_alg::f64::Vec3;
use mol_defs::molecules::{MoleculeGeneric, peptide::MoleculePeptide};
use na_seq::{AaIdent, Element};
use serde::{Deserialize, Serialize};

use super::{Atoms, validate};
use crate::{
    project::qc,
    quantum_chem::orca::{self, AuxBasis, Dispersion, FreqKind, OrcaParams},
};

/// Identifies a reactant atom by ligand and atom serial number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Site {
    pub ligand: usize,
    pub serial: u32,
}

/// A bond to form or break and its target distance at the end of the scan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Change {
    pub pair: [Site; 2],
    pub forming: bool,
    pub end: f64,
}

/// Additional connectivity checked at the endpoints, never an ORCA restraint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BondRule {
    pub pair: [Site; 2],
    pub forming: bool,
    pub required: bool,
}

/// How to choose which protein residues may move during the reaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Shell {
    Marked,
    Nearby,
    Union,
    Manual,
}

/// ORCA method, basis, dispersion and frequency settings shared by the reaction stages.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Method {
    pub(super) keyword: String,
    basis: String,
    aux_basis: AuxBasis,
    dispersion: Dispersion,
    freq: FreqKind,
}

impl Method {
    fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub fn from_params(p: &OrcaParams) -> Self {
        let mut method = Self {
            keyword: p.method().to_owned(),
            freq: p.freq,
            ..Default::default()
        };

        if p.uses_basis() {
            method.basis = p.basis();
            method.aux_basis = p.aux_basis;
            method.dispersion = p.dispersion;
        }

        method
    }

    pub fn params(&self) -> OrcaParams {
        OrcaParams {
            aux_basis: self.aux_basis,
            dispersion: self.dispersion,
            freq: self.freq,
            ..OrcaParams::with_method(&self.keyword, &self.basis)
        }
    }

    pub fn label(&self) -> String {
        let name = orca::METHODS
            .iter()
            .find(|m| m.value.eq_ignore_ascii_case(&self.keyword))
            .map_or(self.keyword.as_str(), |m| m.label);

        [
            name,
            &self.basis,
            self.aux_basis.keyword(),
            self.dispersion.keyword(),
        ]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
    }

    pub(super) fn matches(&self, other: &Self) -> bool {
        self.keyword.eq_ignore_ascii_case(&other.keyword)
            && self.basis.eq_ignore_ascii_case(&other.basis)
            && self.aux_basis == other.aux_basis
            && self.dispersion == other.dispersion
    }
}

/// Defines the reaction, movable and quantum regions, electronic state and calculation options.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Settings {
    pub changes: Vec<Change>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub connectivity: Vec<BondRule>,
    pub shell: Shell,
    pub radius: f64,
    pub include: BTreeSet<String>,
    pub exclude: BTreeSet<String>,
    pub quantum: BTreeSet<String>,
    pub charge: i32,
    pub ligand_charge: i32,
    pub multiplicity: u32,
    pub steps: u32,
    pub cores: u32,
    pub water: bool,
    // Preserve the original bytes when verifying version 1 fingerprints.
    #[serde(rename = "dft", default, skip_serializing_if = "Option::is_none")]
    pub legacy_dft: Option<bool>,
    #[serde(default, skip_serializing_if = "Method::is_empty")]
    pub method: Method,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub included_hetero: BTreeSet<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            changes: Vec::new(),
            connectivity: Vec::new(),
            shell: Shell::Marked,
            radius: 5.,
            include: BTreeSet::new(),
            exclude: BTreeSet::new(),
            quantum: BTreeSet::new(),
            included_hetero: BTreeSet::new(),
            charge: 0,
            ligand_charge: 0,
            multiplicity: 1,
            steps: 25,
            cores: crate::quantum_chem::default_threads(),
            water: false,
            legacy_dft: None,
            method: Method {
                keyword: "XTB2".into(),
                ..Default::default()
            },
        }
    }
}

/// Protein or pocket residue with atom indices and distances used to select calculation regions.
pub(crate) struct Residue {
    pub index: usize,
    pub key: String,
    pub name: String,
    pub distance: f64,
    pub side_distance: f64,
    pub marked: bool,
    pub protein: bool,
    pub whole: Vec<usize>,
    pub side: Vec<usize>,
}

impl Residue {
    pub fn catalytic(&self) -> bool {
        self.protein && self.marked
    }

    pub fn has_side_chain(&self) -> bool {
        !self.side.is_empty() && self.side.len() < self.whole.len()
    }
}

impl Settings {
    pub fn in_shell(&self, r: &Residue) -> bool {
        let near = r.distance <= self.radius;

        match self.shell {
            Shell::Marked => r.catalytic(),
            Shell::Nearby => near,
            Shell::Union => near || r.catalytic(),
            Shell::Manual => false,
        }
    }

    pub fn movable(&self, r: &Residue) -> bool {
        self.quantum.contains(&r.key)
            || self.include.contains(&r.key)
            || (self.in_shell(r) && !self.exclude.contains(&r.key))
    }

    /// Zero-based QM and active rows in the prepared geometry.
    pub fn region_atoms(
        &self,
        list: &[Residue],
        ligands: Range<usize>,
    ) -> (BTreeSet<usize>, BTreeSet<usize>) {
        let mut qm: BTreeSet<_> = ligands.collect();
        let mut active = qm.clone();

        for r in list {
            if self.movable(r) {
                active.extend(&r.whole);
            }
            if self.quantum.contains(&r.key) {
                qm.extend(&r.side);
            }
        }

        (qm, active)
    }

    pub fn qm_charge(&self) -> i32 {
        if self.water || self.quantum.is_empty() {
            self.ligand_charge
        } else {
            self.charge
        }
    }
}

pub(crate) fn residues(p: &MoleculePeptide, ids: &[usize], ligands: &[Vec3]) -> Vec<Residue> {
    let mut groups = std::collections::BTreeMap::new();
    let common = &p.common;

    for (j, &i) in ids.iter().enumerate() {
        let atom = &common.atoms[i];
        let (Some(c), Some(r)) = (atom.chain, atom.residue) else {
            continue;
        };

        let group = groups.entry((c, r)).or_insert_with(|| {
            let res = &p.residues[r];
            let code = match &res.res_type {
                ResidueType::AminoAcid(aa) => aa.to_str(AaIdent::ThreeLetters),
                other => other.to_string(),
            };

            let chain = &p.chains[c].id;
            let num = res.serial_number;

            Residue {
                index: r,
                key: format!("{chain}:{num}"),
                name: format!("{chain}:{code}{num}"),
                distance: f64::INFINITY,
                side_distance: f64::INFINITY,
                marked: res.active_site,
                protein: false,
                whole: Vec::new(),
                side: Vec::new(),
            }
        });
        group.protein |=
            !atom.hetero && matches!(p.residues[r].res_type, ResidueType::AminoAcid(_));
        group.whole.push(j);

        let hydrogen = atom.element == Element::Hydrogen;
        let backbone_h = hydrogen
            && common
                .adjacency_list
                .get(i)
                .is_some_and(|ns| ns.iter().any(|&n| common.atoms[n].is_backbone()));
        let side = !atom.is_backbone() && !backbone_h;
        if side {
            group.side.push(j);
        }

        if !hydrogen {
            let pos = common.atom_posits.get(i).copied().unwrap_or(atom.posit);
            for &q in ligands {
                let d2 = (pos - q).magnitude_squared();
                group.distance = group.distance.min(d2);
                if side {
                    group.side_distance = group.side_distance.min(d2);
                }
            }
        }
    }

    let mut list: Vec<_> = groups.into_values().collect();
    for r in &mut list {
        r.distance = r.distance.sqrt();
        r.side_distance = r.side_distance.sqrt();
    }

    list.sort_by(|a, b| a.distance.total_cmp(&b.distance));

    list
}

/// Identifies ligands, bonds and regions so runs can be compared and geometries reused.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Signature {
    #[serde(default)]
    pub residue_names: BTreeMap<String, String>,
    pub ligands: Vec<Vec<(u32, u8)>>,
    pub bonds: Vec<[usize; 2]>,
    pub movable: Vec<String>,
    pub quantum: Vec<String>,
}

/// Maps the chosen reaction and regions to atom indices in the geometry sent to ORCA.
pub(crate) struct Model {
    pub atoms: Atoms,
    pub qm: BTreeSet<usize>,
    pub active: BTreeSet<usize>,
    pub pairs: Vec<[usize; 2]>,
    pub rule_pairs: Vec<[usize; 2]>,
    pub links: usize,
    pub first_ligand: usize,
    pub signature: Signature,
}

pub(crate) fn sorted(a: usize, b: usize) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

impl Model {
    pub fn partial_charge(&self, ff: &str) -> io::Result<f64> {
        let mut rows = ff.lines().skip_while(|l| l.trim() != "$atoms").skip(1);
        let count = rows
            .next()
            .and_then(|l| l.split_whitespace().next()?.parse::<usize>().ok());
        validate(
            count == Some(self.atoms.len()),
            "Force field atom count differs from the model.",
        )?;

        let mut sum = 0.;
        for (i, (el, _)) in self.atoms.iter().enumerate() {
            let mut fields = rows.next().unwrap_or_default().split_whitespace();
            let serial = fields.next().and_then(|s| s.parse::<usize>().ok());
            let element = fields.next().unwrap_or_default();
            validate(
                serial == Some(i + 1) && element.eq_ignore_ascii_case(&el.to_letter()),
                "Force field atom order differs from the model.",
            )?;
            let q = fields
                .next()
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|q| q.is_finite())
                .ok_or_else(|| io::Error::other("Missing MM partial charge."))?;
            if i >= self.first_ligand {
                sum += q;
            }
        }

        Ok(sum)
    }

    pub fn build(inputs: &[qc::Source], s: &Settings) -> io::Result<Self> {
        validate(
            !s.method.keyword.trim().is_empty()
                && !s.method.keyword.contains(char::is_control)
                && !s.method.basis.contains(char::is_control),
            "Enter the ORCA method and basis as single-line keywords.",
        )?;

        validate(
            (1..=orca::MAX_SCAN_COORDS).contains(&s.changes.len()),
            "Choose one to three Scan coordinates. Expected and Permitted rows do not count.",
        )?;
        validate(
            (3..=200).contains(&s.steps)
                && (1..=1024).contains(&s.cores)
                && (1..=30).contains(&s.multiplicity)
                && (1.0..=20.).contains(&s.radius)
                && s.qm_charge().unsigned_abs() <= 100,
            "Check the scan, core count, radius, charge and spin settings.",
        )?;

        let first = usize::from(!s.water);
        validate(inputs.len() > first, "Choose at least one reactant.")?;

        let mut atoms = Vec::new();
        let mut ligands = Vec::new();
        let mut bonds = Vec::new();
        let mut protein_bonds = Vec::new();
        let mut offsets = Vec::new();
        let mut first_ligand = 0;

        for (index, src) in inputs.iter().enumerate() {
            let m = src.molecule.common();
            let ligand = index >= first;
            validate(
                !src.indices.is_empty() && m.atoms.len() == m.atom_posits.len(),
                "Missing 3D coordinates.",
            )?;
            let mut rows = vec![None; m.atoms.len()];
            let mut sites = Vec::new();
            if ligand {
                validate(
                    matches!(src.molecule, MoleculeGeneric::Small(_))
                        && m.atoms.len() == src.indices.len(),
                    "Use complete small molecules as reactants.",
                )?;
                offsets.push(atoms.len());
            }

            for &i in &src.indices {
                let el = m.atoms[i].element;
                let pos = m.atom_posits[i];
                validate(
                    el != Element::Other && pos.magnitude_squared().is_finite(),
                    "Invalid element or coordinates.",
                )?;
                rows[i] = Some(atoms.len());
                atoms.push((el, pos));
                if ligand {
                    sites.push((m.atoms[i].serial_number, el.atomic_number()));
                }
            }

            if ligand {
                ligands.push(sites);
            } else {
                first_ligand = atoms.len();
            }

            for bond in &m.bonds {
                if let (Some(&Some(a)), Some(&Some(b))) =
                    (rows.get(bond.atom_0), rows.get(bond.atom_1))
                {
                    if ligand {
                        bonds.push(sorted(a - first_ligand, b - first_ligand));
                    } else {
                        protein_bonds.push([a, b]);
                    }
                }
            }
        }

        bonds.sort_unstable();

        let mut list = Vec::new();
        let mut residue_names = BTreeMap::new();
        let mut movable = Vec::new();
        let mut quantum = Vec::new();
        let mut side_chains = Vec::new();

        if !s.water {
            let MoleculeGeneric::Peptide(p) = &inputs[0].molecule else {
                return Err(io::Error::other("Choose a protein first."));
            };

            let heavy: Vec<_> = atoms[first_ligand..]
                .iter()
                .filter(|a| a.0 != Element::Hydrogen)
                .map(|a| a.1)
                .collect();
            list = residues(p, &inputs[0].indices, &heavy);
            validate(
                s.shell != Shell::Marked
                    || list.iter().any(Residue::catalytic)
                    || !s.include.is_empty(),
                "Select catalytic residues in section 2 or choose a different Active atoms preset.",
            )?;
            let keys: BTreeSet<_> = list.iter().map(|r| &r.key).collect();
            validate(
                keys.len() == list.len(),
                "Ambiguous chain and residue numbers.",
            )?;
            validate(
                s.include
                    .iter()
                    .chain(&s.exclude)
                    .chain(&s.quantum)
                    .all(|key| keys.contains(key)),
                "A chosen residue is missing. Review the assembly.",
            )?;
            check_contacts(&atoms, &offsets)?;

            for r in &list {
                if s.movable(r) {
                    residue_names.insert(r.key.clone(), r.name.clone());
                    movable.push(r.key.clone());
                }

                if s.quantum.contains(&r.key) {
                    validate(
                        r.has_side_chain(),
                        "Cannot identify a separate side chain for this QM residue.",
                    )?;
                    side_chains.push(&r.side);
                    quantum.push(r.key.clone());
                }
            }

            movable.sort();
            quantum.sort();
        }

        let (qm, active) = s.region_atoms(&list, first_ligand..atoms.len());
        let mut cuts = Vec::new();
        for [a, b] in protein_bonds {
            if qm.contains(&a) != qm.contains(&b) {
                validate(
                    atoms[a].0 == Element::Carbon && atoms[b].0 == Element::Carbon,
                    "Unsupported QM boundary. Check the selected side chains.",
                )?;
                cuts.push(if qm.contains(&a) { a } else { b });
            }
        }

        let links = cuts.len();
        validate(
            links == quantum.len()
                && side_chains
                    .iter()
                    .all(|chain| cuts.iter().filter(|i| chain.contains(i)).count() == 1),
            "Each QM side chain needs one C–C boundary.",
        )?;

        let electrons = qm
            .iter()
            .map(|&i| i64::from(atoms[i].0.atomic_number()))
            .sum::<i64>()
            + links as i64
            - i64::from(s.qm_charge());
        validate(
            electrons >= i64::from(s.multiplicity) - 1
                && (electrons + i64::from(s.multiplicity)) % 2 == 1,
            "QM charge and multiplicity disagree with the electron count including link atoms.",
        )?;

        let resolve = |site: Site| -> io::Result<usize> {
            let Some(mol) = ligands.get(site.ligand) else {
                return Err(io::Error::other("A reacting molecule is missing."));
            };

            let mut found = mol.iter().enumerate().filter(|(_, a)| a.0 == site.serial);
            let (i, _) = found.next().ok_or_else(|| {
                io::Error::other(format!(
                    "Reactant {} lacks atom #{}.",
                    site.ligand + 1,
                    site.serial
                ))
            })?;
            validate(found.next().is_none(), "Ambiguous reactant atom serial.")?;

            Ok(offsets[site.ligand] + i)
        };

        let mut seen = BTreeSet::new();
        let mut resolve_pair = |pair: [Site; 2], forming: bool| -> io::Result<[usize; 2]> {
            let [a, b] = sorted(resolve(pair[0])?, resolve(pair[1])?);
            validate(
                a != b && seen.insert([a, b]),
                "Choose distinct atoms and assign each pair only one role.",
            )?;
            let bonded = bonds
                .binary_search(&[a - first_ligand, b - first_ligand])
                .is_ok();
            validate(
                forming != bonded,
                "Bond change conflicts with the reactant topology. Review atom serials and bond direction.",
            )?;

            Ok([a, b])
        };

        let mut pairs = Vec::new();
        for change in &s.changes {
            validate(
                (0.4..=10.).contains(&change.end),
                "Invalid target distance.",
            )?;
            pairs.push(resolve_pair(change.pair, change.forming)?);
        }

        let mut rule_pairs = Vec::new();
        for rule in &s.connectivity {
            let pair = resolve_pair(rule.pair, rule.forming)?;
            let [a, b] = pair;
            let distance = (atoms[a].1 - atoms[b].1).magnitude();
            let radius = atoms[a].0.covalent_radius() + atoms[b].0.covalent_radius();
            validate(
                super::connectivity::bonded(distance, radius) == Some(!rule.forming),
                "An endpoint rule conflicts with the initial geometry or has an ambiguous distance.",
            )?;
            rule_pairs.push(pair);
        }

        let result = Self {
            atoms,
            qm,
            active,
            links,
            pairs,
            rule_pairs,
            first_ligand,
            signature: Signature {
                residue_names,
                ligands,
                bonds,
                movable,
                quantum,
            },
        };

        validate(
            !super::analysis::endpoint(&result, s, &result.atoms)?,
            "The starting geometry is on the product side.",
        )?;

        Ok(result)
    }

    pub fn distances(&self, x: &Atoms) -> Vec<f64> {
        self.pairs
            .iter()
            .map(|&[a, b]| (x[a].1 - x[b].1).magnitude())
            .collect()
    }
}

fn check_contacts(atoms: &Atoms, offsets: &[usize]) -> io::Result<()> {
    for (j, &start) in offsets.iter().enumerate() {
        let end = offsets.get(j + 1).copied().unwrap_or(atoms.len());
        let mut closest = f64::INFINITY;

        for &(el, p) in &atoms[start..end] {
            if el == Element::Hydrogen {
                continue;
            }

            for (i, &(other, q)) in atoms[..start].iter().enumerate() {
                if other == Element::Hydrogen {
                    continue;
                }

                let d = (p - q).magnitude_squared();
                validate(
                    d >= 0.9 * 0.9,
                    "Overlapping heavy atoms. Review the reactant poses.",
                )?;
                if i < offsets[0] {
                    closest = closest.min(d);
                }
            }
        }

        validate(
            closest <= 8. * 8.,
            &format!(
                "Reactant {} has no heavy atom within 8 Å of the protein. Check its pose.",
                j + 1
            ),
        )?;
    }

    Ok(())
}
