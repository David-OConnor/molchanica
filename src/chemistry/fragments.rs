use std::collections::BTreeSet;

use chematic::{
    chem,
    core::{self, BondIdx, Molecule},
    smiles,
};

use super::{Report, Structure, check_pattern, matches};

// RECAP-style single-bond families. The first two atoms bracket the cut.
const CLEAVAGES: &[&str] = &[
    "[C]-!@[N]-[C]",
    "[C]-!@[O]-[C,c]",
    "[N]-!@[C](=O)",
    "[O;H0;X2]-!@[C](=O)",
    "[N]-!@[S](=O)=O",
    "[n]-!@[C]",
    "[c]-!@[c]",
    "[N+]-!@[C]",
    "[N;R]-!@[c]",
];

fn split(
    parent: &mut Structure,
    label: &str,
    mut cuts: Vec<BondIdx>,
    out: &mut Vec<Structure>,
) -> Result<(), String> {
    cuts.sort_unstable_by_key(|b| b.0);
    cuts.dedup();
    if cuts.is_empty() {
        parent.notes.push(format!("{label} — no cuts"));
        return Ok(());
    }

    let m = &parent.mol;
    let labels: Vec<_> = (1..=cuts.len() as u16).map(|i| (i, i)).collect();
    let split = chem::bond_fragment::fragment_single_bonds_checked(m, &cuts, Some(&labels))
        .map_err(|e| e.to_string())?;
    let pieces = split.molecule.fragments_with_source_atoms();
    parent.notes.push(format!(
        "{label} — {} cuts, {} pieces",
        cuts.len(),
        pieces.len()
    ));
    for (i, &b) in cuts.iter().enumerate() {
        let bond = parent.mol.bond(b);
        let pair = [bond.atom1, bond.atom2];
        parent.mark(format!("{label} cut {}", i + 1), pair);
    }
    let n = parent.mol.atom_count();
    for (i, (part, indices)) in pieces.into_iter().enumerate() {
        let name = format!("{label} fragment {}", i + 1);
        parent.mark(&name, indices.into_iter().filter(|a| (a.0 as usize) < n));

        let mut capped = part.clone();
        for (idx, a) in part.atoms() {
            if a.wildcard {
                capped = capped
                    .with_atom_replaced(
                        idx,
                        core::Atom::new(core::Element::from_atomic_number(1).unwrap()),
                    )
                    .map_err(|e| e.to_string())?;
            }
        }
        let mut piece = Structure::new(name, &chem::remove_hydrogens(&capped));
        piece.attachment = Some(smiles::write(&part));
        out.push(piece);
    }

    Ok(())
}

pub fn analyze(mols: &[Molecule], core: &str) -> Result<Report, String> {
    let mut report = Report::default();
    let m = &mols[0];
    let mut parent = Structure::input("Scaffold and cleavage sites", m, 0);
    let scaffold = chem::murcko_scaffold(m);
    if scaffold.atom_count() > 0 {
        report
            .structures
            .push(Structure::new("Bemis–Murcko scaffold", &scaffold));
        report.structures.push(Structure::new(
            "Generic carbon scaffold",
            &chem::generic_murcko_scaffold(m),
        ));
    } else {
        parent
            .notes
            .push("Acyclic molecule — empty ring scaffold.".into());
    }

    let brics = chem::brics_bonds(m)
        .into_iter()
        .filter_map(|(a, b)| m.bond_between(a, b).map(|(i, _)| i))
        .collect();
    split(&mut parent, "BRICS", brics, &mut report.structures)?;
    let mut recap = Vec::new();
    for pattern in CLEAVAGES {
        for hit in matches(pattern, m)? {
            if let [a, b, ..] = hit.as_slice()
                && let Some((idx, _)) = m.bond_between(*a, *b)
            {
                recap.push(idx);
            }
        }
    }
    split(&mut parent, "RECAP-style", recap, &mut report.structures)?;
    report.notes.push("Matching [1*], [2*] etc. identify paired ends within each method. Opened pieces are H-capped.".into());

    let inferred = smiles::write(&scaffold);
    let query = if core.is_empty() {
        inferred.as_str()
    } else {
        core
    };
    if mols.len() > 1 && query.is_empty() {
        return Err("Enter a shared SMARTS core for this acyclic series.".into());
    }
    if !core.is_empty() || mols.len() > 1 {
        check_pattern(query)?;
        let refs: Vec<_> = mols.iter().collect();
        let rows = chem::rgroup_decompose_labeled(query, &refs).map_err(|e| e.to_string())?;
        let labels: BTreeSet<_> = rows
            .iter()
            .flatten()
            .flat_map(|r| r.r_groups.keys().copied())
            .collect();
        let mut header = vec!["Input".into(), "Core".into()];
        header.extend(labels.iter().map(|i| format!("R{i}")));
        report.table.push(header);
        for (i, row) in rows.into_iter().enumerate() {
            let mut cells = vec![(i + 1).to_string()];
            if let Some(r) = row {
                cells.push(r.core_smiles);
                cells.extend(
                    labels
                        .iter()
                        .map(|k| r.r_groups.get(k).cloned().unwrap_or_else(|| "—".into())),
                );
            } else {
                cells.push("No match".into());
                cells.resize(labels.len() + 2, String::new());
            }
            report.table.push(cells);
        }
        report
            .notes
            .push(format!("R-group decomposition    {query}"));
    }
    report.structures.insert(0, parent);

    Ok(report)
}
