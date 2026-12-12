//! Build the Amber MM parameters and region indices in the selected geometry's order.

use std::{collections::BTreeMap, fmt::Write, sync::Arc};

use dynamics::{
    FfMolType, ForceFieldFamily, LjCombiningRule, MolDynamics, Scale14,
    params::{ChargePolicy, ParameterizationOptions},
};
use mol_defs::molecules::MolType;
use na_seq::Element;

use super::{GeometryFrom, MolRef, geometry_mols, mol_name, visible_indices};
use crate::state::State;

pub(super) fn prepare(state: &State, from: GeometryFrom) -> Result<Arc<str>, String> {
    let set = state.selected_force_field();
    if set.family != ForceFieldFamily::Amber {
        return Err("Automatic ORCA force-field export requires Amber. You can also choose a matching ORCA force field.".into());
    }

    let mut atoms = String::new();
    let mut bonds = String::new();
    let mut angles = String::new();
    let mut torsions = String::new();
    let mut offset = 0;

    for entry @ (kind, index, mol) in geometry_mols(state, from) {
        let ff_mol_type = match kind {
            MolType::Peptide => FfMolType::Peptide,
            MolType::Ligand => FfMolType::SmallOrganic,
            _ => {
                return Err(
                    "Automatic QM/MM export currently supports proteins and ligands.".into(),
                );
            }
        };
        let ids: Vec<_> = visible_indices(state, entry).collect();
        if ids.is_empty() {
            continue;
        }

        let input_atoms: Vec<_> = ids.iter().map(|&i| mol.atoms[i].to_generic()).collect();
        let input = MolDynamics {
            ff_mol_type,
            bonds: crate::md::filter_peptide_bonds(mol, &input_atoms),
            atoms: input_atoms,
            residues: (kind == MolType::Peptide)
                .then(|| crate::md::PeptideMdResidues::new(&state.peptides[index]).residues),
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
    /// Each protein's active site, and each other molecule.
    pub shortcuts: Vec<Shortcut>,
}

/// A common pick, with its own button.
pub(super) struct Shortcut {
    /// E.g. "2CHT: Add 5 active site residues".
    pub button: String,
    /// Labels the region once added. E.g. "2CHT: 5 active site residues".
    pub name: String,
    /// E.g. "A:Arg7, A:Glu78".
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
    let mut groups = BTreeMap::<(usize, usize), (Vec<usize>, Vec<usize>)>::new();
    for (j, &i) in ids.iter().enumerate() {
        let atom = &mol.atoms[i];
        let (Some(c), Some(r)) = (atom.chain, atom.residue) else {
            continue;
        };
        let group = groups.entry((c, r)).or_default();
        group.0.push(offset + j);
        let backbone = atom.is_backbone()
            || (atom.element == Element::Hydrogen
                && mol.adjacency_list.get(i).is_some_and(|neighbors| {
                    neighbors.iter().any(|&n| mol.atoms[n].is_backbone())
                }));
        if !backbone {
            group.1.push(offset + j);
        }
    }
    let mut site_atoms = Vec::new();
    let mut site_residues = Vec::new();
    for ((c, r), (whole, side)) in groups {
        let residue = &protein.residues[r];
        let code = match &residue.res_type {
            bio_files::ResidueType::AminoAcid(aa) => aa.to_str(na_seq::AaIdent::ThreeLetters),
            other => other.to_string(),
        };
        let res_label = format!("{}:{code}{}", protein.chains[c].id, residue.serial_number);
        let label = format!("{name} {res_label}");

        if residue.active_site {
            site_atoms.extend_from_slice(&whole);
            site_residues.push(res_label);
        }

        regions.picks.push((label.clone(), ranges(&whole)));
        if !side.is_empty() && side.len() != whole.len() {
            regions
                .picks
                .push((format!("{label} side chain"), ranges(&side)));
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
        atoms: ranges(&site_atoms),
    });
}

fn ranges(ids: &[usize]) -> String {
    let mut words = Vec::new();
    let mut slice = ids;
    while let Some((&start, rest)) = slice.split_first() {
        let n = rest
            .iter()
            .enumerate()
            .take_while(|(j, id)| **id == start + j + 1)
            .count();
        words.push(if n == 0 {
            start.to_string()
        } else {
            format!("{start}:{}", start + n)
        });
        slice = &rest[n..];
    }

    words.join(" ")
}
