//! Build the Amber MM parameters and region indices in the selected geometry's order.

use std::{fmt::Write, sync::Arc};

use dynamics::{
    FfMolType, ForceFieldFamily, LjCombiningRule, MolDynamics, Scale14,
    params::{ChargePolicy, ParameterizationOptions},
};
use mol_defs::molecules::{MolGenericRef, MolType};

use super::{GeometryFrom, MolRef, electronic, geometry_mols, mol_name, visible_indices};
use crate::{
    quantum_chem::{orca::qmmm::ranges, pocket::residues},
    state::State,
};

pub(super) fn prepare(state: &State, from: GeometryFrom) -> Result<Arc<str>, String> {
    let mols = geometry_mols(state, from)
        .into_iter()
        .map(|entry @ (kind, i, _)| {
            let mol = state.get_mol(kind, i)?;
            let ids = visible_indices(state, entry).collect::<Vec<_>>();

            Some((mol, ids))
        })
        .collect::<Option<Vec<_>>>()
        .ok_or("Missing input molecule.")?;

    prepare_molecules(state, mols.into_iter())
}

pub(super) fn prepare_molecules<'a, I: AsRef<[usize]>>(
    state: &State,
    mols: impl Iterator<Item = (MolGenericRef<'a>, I)>,
) -> Result<Arc<str>, String> {
    let set = state.selected_force_field();
    if set.family != ForceFieldFamily::Amber {
        return Err("Automatic ORCA force-field export requires Amber. You can also choose a matching ORCA force field.".into());
    }

    let mut atoms = String::new();
    let mut bonds = String::new();
    let mut angles = String::new();
    let mut torsions = String::new();
    let mut offset = 0;

    for (entry, ids) in mols {
        let (ff_mol_type, peptide) = match &entry {
            MolGenericRef::Peptide(p) => (FfMolType::Peptide, Some(*p)),
            MolGenericRef::Small(_) => (FfMolType::SmallOrganic, None),
            _ => {
                return Err(
                    "Automatic QM/MM export currently supports proteins and ligands.".into(),
                );
            }
        };

        let mol = entry.common();
        let ids = ids.as_ref();
        if ids.is_empty() {
            continue;
        }

        let input_atoms: Vec<_> = ids.iter().map(|&i| mol.atoms[i].to_generic()).collect();
        let input = MolDynamics {
            ff_mol_type,
            bonds: crate::md::filter_peptide_bonds(mol, &input_atoms),
            atoms: input_atoms,
            residues: peptide.map(|p| {
                let mut included = vec![false; mol.atoms.len()];
                for &i in ids {
                    included[i] = true;
                }

                p.residues
                    .iter()
                    .filter(|r| r.atoms.iter().all(|&i| included[i]))
                    .map(|r| r.to_generic())
                    .collect()
            }),
            mol_specific_params: state.mol_specific_params.get(&mol.ident).cloned(),
            ..Default::default()
        };
        let mut options = ParameterizationOptions::local_only();
        if input.atoms.iter().all(|a| a.partial_charge.is_some()) {
            options.charge_policy = ChargePolicy::Supplied;
        }
        let resolved = set
            .parameterize_with_options(&input, &options)
            .map_err(|e| format!("{}: {e}", mol.ident))?;
        let p = resolved
            .explicit_params
            .as_ref()
            .ok_or("Missing classical parameters")?;
        p.validate(ids.len()).map_err(|e| e.to_string())?;
        if p.lj_combining != LjCombiningRule::LorentzBerthelot
            || !p.nbfix.is_empty()
            || !set.nonbonded_rules.nbfix.is_empty()
            || !p.cmaps.is_empty()
            || !p.urey_bradley.is_empty()
            || !p.harmonic_impropers.is_empty()
            || p.pairs_14
                .iter()
                .any(|(_, pair)| pair.lj.is_some() || pair.scale != Scale14::AMBER)
        {
            return Err(format!(
                "{} uses terms outside the Amber ORCA exporter.",
                mol.ident
            ));
        }
        for (i, (a, &(sigma, epsilon))) in resolved.atoms.iter().zip(&p.lj).enumerate() {
            let serial = offset + i + 1;
            let element = a.element.to_letter();
            let q = a.partial_charge.ok_or("Missing MM partial charge")?;
            let radius = sigma * 2.0_f32.powf(1.0 / 6.0);
            writeln!(
                atoms,
                "{serial} {element} {q} {} {radius} {} {radius}",
                -epsilon,
                -epsilon * Scale14::AMBER.lj
            )
            .unwrap();
        }
        let id = |i| offset + 1 + i;
        for &((a, b), ref v) in &p.bonds {
            writeln!(bonds, "{} {} {} {}", id(a), id(b), v.r_0, v.k_b).unwrap();
        }
        for &((a, b, c), ref v) in &p.angles {
            writeln!(
                angles,
                "{} {} {} {} {}",
                id(a),
                id(b),
                id(c),
                v.theta_0.to_degrees(),
                v.k
            )
            .unwrap();
        }
        for &((a, b, c, d), ref v) in p.dihedrals.iter().chain(&p.impropers) {
            writeln!(
                torsions,
                "{} {} {} {} {} {} {}",
                id(a),
                id(b),
                id(c),
                id(d),
                v.phase.to_degrees(),
                v.barrier_height,
                v.periodicity
            )
            .unwrap();
        }
        offset += ids.len();
    }
    if offset == 0 {
        return Err("Select a molecule with visible atoms.".into());
    }
    let mut ff = String::from("$fftype\nAMBER\n");
    for (section, shape, data) in [
        ("atoms", "1 4", atoms),
        ("bonds", "2 2", bonds),
        ("angles", "3 2", angles),
        ("dihedrals", "4 3", torsions),
    ] {
        writeln!(ff, "${section}\n{} {shape}", data.lines().count()).unwrap();
        ff.push_str(&data);
    }

    Ok(Arc::from(ff))
}

/// Atom ranges for the QM/MM region pickers, in the geometry's order. E.g. `0:23 31`.
#[derive(Default)]
pub(super) struct Regions {
    /// A standalone XYZ may be an entire system with its own force field.
    pub standalone_xyz: bool,
    /// Molecules, residues and side chains: name, ranges.
    pub picks: Vec<(String, String)>,
    charge_parts: Vec<(Vec<usize>, electronic::Estimate)>,
    /// Each protein's active site, and each other molecule.
    pub shortcuts: Vec<Shortcut>,
}

impl Regions {
    /// Only complete ligands and whole side chains with a supported boundary.
    pub fn estimate(&self, selected: &[bool]) -> Option<electronic::Estimate> {
        let mut remaining = selected.iter().filter(|&&on| on).count();
        if remaining == 0 {
            return None;
        }

        let mut result = electronic::Estimate::default();
        for (rows, part) in &self.charge_parts {
            if rows.iter().all(|&i| selected.get(i) == Some(&true)) {
                remaining = remaining.checked_sub(rows.len())?;
                result = result.add(*part);
            }
        }

        (remaining == 0).then_some(result)
    }
}

/// A common pick, with its own button.
pub(super) struct Shortcut {
    pub button: String,
    /// Labels the region once added.
    pub name: String,
    pub hover: String,
    pub atoms: String,
}

pub(super) fn regions(state: &State, from: GeometryFrom) -> Regions {
    let mols = geometry_mols(state, from);
    let mut regions = Regions {
        standalone_xyz: matches!(
            mols.as_slice(),
            [(_, _, mol)] if crate::file_io::is_xyz_geometry(mol)
        ),
        ..Default::default()
    };

    let mut offset = 0;
    for entry in mols {
        let ids: Vec<_> = visible_indices(state, entry).collect();
        if !ids.is_empty() {
            append_regions(state, entry, &ids, offset, &mut regions);
            offset += ids.len();
        }
    }

    regions
}

fn append_regions(
    state: &State,
    entry @ (kind, index, mol): MolRef<'_>,
    ids: &[usize],
    offset: usize,
    regions: &mut Regions,
) {
    let name = mol_name(state, &entry);
    if kind != MolType::Peptide {
        if kind == MolType::Ligand
            && let Some(estimate) = electronic::ligand(mol)
        {
            regions
                .charge_parts
                .push(((offset..offset + ids.len()).collect(), estimate));
        }

        let atoms = format!("{}:{}", offset, offset + ids.len() - 1);
        regions.shortcuts.push(Shortcut {
            button: format!("Add {name}"),
            name: name.clone(),
            hover: format!("{} atoms", ids.len()),
            atoms: atoms.clone(),
        });
        regions.picks.push((name, atoms));
        return;
    }

    let protein = &state.peptides[index];
    let mut site_atoms = Vec::new();
    let mut site_residues = Vec::new();
    for residue in residues(protein, ids, &[]) {
        if let Some(estimate) = electronic::side_chain(protein, ids, &residue) {
            let rows = residue.side.iter().map(|&i| offset + i).collect();
            regions.charge_parts.push((rows, estimate));
        }

        let label = format!("{name} {}", residue.name);
        let whole = residue.whole.iter().map(|i| offset + i);

        if residue.marked {
            site_atoms.extend(whole.clone());
            site_residues.push(residue.name);
        }

        regions.picks.push((label.clone(), ranges(whole)));
        if !residue.side.is_empty() && residue.side.len() != residue.whole.len() {
            let side = residue.side.iter().map(|i| offset + i);
            regions
                .picks
                .push((format!("{label} side chain"), ranges(side)));
        }
    }

    if site_residues.is_empty() {
        return;
    }

    site_atoms.sort_unstable();
    let n = site_residues.len();
    let plural = if n == 1 { "" } else { "s" };
    regions.shortcuts.push(Shortcut {
        button: format!("{}: Add {n} active site residue{plural}", mol.ident),
        name: format!("{}: {n} active site residue{plural}", mol.ident),
        hover: site_residues.join(", "),
        atoms: ranges(site_atoms),
    });
}
