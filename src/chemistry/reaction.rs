//! Finite, ordered hypotheses. Products omit auxiliaries and by-products.

use std::collections::{BTreeMap, BTreeSet};

use chematic::{
    core::{AtomIdx, Molecule},
    rxn::{PreparedReaction, ReactionTransformLimits, TracedProduct},
    smiles,
};

use super::{Report, Request, Structure, Tool, check_pattern};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Family {
    Coupling,
    Substitution,
    Hydrolysis,
    Oxidation,
    Reduction,
}

pub struct Rule {
    pub family: Family,
    pub name: &'static str,
    pub forward: &'static str,
    pub reverse: &'static str,
    pub assumption: &'static str,
}

pub const RULES: &[Rule] = &[
    Rule {
        family: Family::Coupling,
        name: "Amide coupling",
        forward: "[C:1](=[O:2])[OH].[N;H1,H2;+0;!$(N-C=O):3]>>[C:1](=[O:2])[N:3]",
        reverse: "[C:1](=[O:2])-[N:3]>>[C:1](=[O:2])O.[N:3]",
        assumption: "Carboxylic acid and amine, assumes activation",
    },
    Rule {
        family: Family::Coupling,
        name: "Acylation of an amine",
        forward: "[C:1](=[O:2])Cl.[N;H1,H2;+0;!$(N-C=O):3]>>[C:1](=[O:2])[N:3]",
        reverse: "[C:1](=[O:2])-[N:3]>>[C:1](=[O:2])Cl.[N:3]",
        assumption: "Acyl chloride and amine",
    },
    Rule {
        family: Family::Coupling,
        name: "Esterification",
        forward: "[C:1](=[O:2])[OH].[O;H1;!$(O-C=O):3]>>[C:1](=[O:2])[O:3]",
        reverse: "[C:1](=[O:2])-[O;H0:3]-[#6:4]>>[C:1](=[O:2])O.[O:3]-[#6:4]",
        assumption: "Acid and alcohol, assumes esterifying conditions",
    },
    Rule {
        family: Family::Coupling,
        name: "Sulfonamide formation",
        forward: "[S:1](=[O:2])(=[O:3])Cl.[N;H1,H2;+0:4]>>[S:1](=[O:2])(=[O:3])[N:4]",
        reverse: "[S:1](=[O:2])(=[O:3])-[N:4]>>[S:1](=[O:2])(=[O:3])Cl.[N:4]",
        assumption: "Sulfonyl chloride and amine",
    },
    Rule {
        family: Family::Substitution,
        name: "N-alkylation",
        forward: "[C;H2,H3:1]-[Cl,Br,I].[N;H1,H2;+0;!$(N-C=O):2]>>[C:1]-[N:2]",
        reverse: "[C;H2,H3:1]-[N;+0:2]>>[C:1]Br.[N:2]",
        assumption: "Methyl or primary halide and amine",
    },
    Rule {
        family: Family::Substitution,
        name: "Ether formation",
        forward: "[C;H2,H3:1]-[Cl,Br,I].[O;H1;!$(O-C=O):2]>>[C:1]-[O:2]",
        reverse: "[C;H2,H3:1]-[O;H0:2]-[#6:3]>>[C:1]Br.[O:2]-[#6:3]",
        assumption: "Methyl or primary halide and alcohol, assumes base",
    },
    Rule {
        family: Family::Coupling,
        name: "Biaryl coupling",
        forward: "[c:1]-[Br,I].[c:2]-B(O)O>>[c:1]-[c:2]",
        reverse: "[c:1]-[c:2]>>[c:1]Br.[c:2]B(O)O",
        assumption: "Aryl halide and boronic acid, assumes suitable catalyst",
    },
    Rule {
        family: Family::Coupling,
        name: "Imine formation",
        forward: "[C;H1,$(C(-[#6])(-[#6])=O):1]=[O].[N;H2;+0:2]>>[C:1]=[N:2]",
        reverse: "[C:1]=[N:2]>>[C:1]=O.[N:2]",
        assumption: "Aldehyde or ketone with a primary amine",
    },
    Rule {
        family: Family::Hydrolysis,
        name: "Ester hydrolysis",
        forward: "[C:1](=[O:2])-[O;H0:3]-[#6:4]>>[C:1](=[O:2])O.[O:3]-[#6:4]",
        reverse: "",
        assumption: "Assumes hydrolytic conditions",
    },
    Rule {
        family: Family::Oxidation,
        name: "Alcohol oxidation",
        forward: "[C;X4;H1,H2:1]-[OH:2]>>[C:1]=[O:2]",
        reverse: "[C;H1,$(C(-[#6])(-[#6])=O):1]=[O:2]>>[C:1]-[O:2]",
        assumption: "Primary or secondary alcohol, assumes oxidant",
    },
    Rule {
        family: Family::Reduction,
        name: "Carbonyl reduction",
        forward: "[C;H1,$(C(-[#6])(-[#6])=O):1]=[O:2]>>[C:1]-[O:2]",
        reverse: "[C;X4;H1,H2:1]-[OH:2]>>[C:1]=[O:2]",
        assumption: "Aldehyde or ketone, assumes reductant",
    },
    Rule {
        family: Family::Reduction,
        name: "Alkene hydrogenation",
        forward: "[C:1]=[C:2]>>[C:1]-[C:2]",
        reverse: "",
        assumption: "Assumes hydrogenating conditions",
    },
];

fn trace(
    item: &mut Structure,
    product: &TracedProduct,
    inputs: &[&Molecule],
    ids: &[usize],
    sites: &mut [BTreeSet<u32>],
) {
    let mut origins = BTreeMap::new();
    let mut changed = BTreeSet::new();
    for (j, source) in product.atom_sources.iter().enumerate() {
        let Some(s) = source else {
            item.atom_info.push(format!("{} ← new atom", j + 1));
            changed.insert(j);
            continue;
        };

        let old = inputs[s.reactant].atom(s.atom);
        let new = product.molecule.atom(AtomIdx(j as u32));
        if old.charge != new.charge || old.element != new.element {
            changed.insert(j);
        }

        origins.insert((s.reactant, s.atom.0), j);
        item.atom_info.push(format!(
            "{} ← input {} atom {}",
            j + 1,
            ids[s.reactant] + 1,
            s.atom.0 + 1
        ));
    }
    for (_, bond) in product.molecule.bonds() {
        let (a, b) = (bond.atom1.0 as usize, bond.atom2.0 as usize);
        let old = match (&product.atom_sources[a], &product.atom_sources[b]) {
            (Some(x), Some(y)) if x.reactant == y.reactant => inputs[x.reactant]
                .bond_between(x.atom, y.atom)
                .map(|(_, b)| b.order),
            _ => None,
        };
        if old != Some(bond.order) {
            changed.extend([a, b]);
            let from = old
                .map(|order| format!("{order:?}"))
                .unwrap_or_else(|| "new bond".into());
            item.mark(
                format!("{}–{} · {from} → {:?}", a + 1, b + 1, bond.order),
                [bond.atom1, bond.atom2],
            );
        }
    }
    for (r, mol) in inputs.iter().enumerate() {
        for (_, bond) in mol.bonds() {
            let a = origins.get(&(r, bond.atom1.0)).copied();
            let b = origins.get(&(r, bond.atom2.0)).copied();
            match (a, b) {
                (None, None) => continue,
                (Some(x), Some(y))
                    if item
                        .mol
                        .bond_between(AtomIdx(x as u32), AtomIdx(y as u32))
                        .is_some() =>
                {
                    continue;
                }
                _ => (),
            }

            sites[r].extend([bond.atom1.0, bond.atom2.0]);
            changed.extend(a);
            changed.extend(b);
            item.mark(
                format!(
                    "Broken · input {} atoms {}–{}",
                    ids[r] + 1,
                    bond.atom1.0 + 1,
                    bond.atom2.0 + 1
                ),
                [a, b].into_iter().flatten().map(|i| AtomIdx(i as u32)),
            );
        }
    }
    for &j in &changed {
        if let Some(s) = &product.atom_sources[j] {
            sites[s.reactant].insert(s.atom.0);
        }
    }

    item.focus = changed.into_iter().collect();
    item.mark(
        "Reaction center",
        item.focus.clone().into_iter().map(|i| AtomIdx(i as u32)),
    );
}

pub fn products(mols: &[Molecule], req: &Request) -> Result<Report, String> {
    let custom = Rule {
        family: Family::Coupling,
        name: "Custom transform",
        forward: "",
        reverse: "",
        assumption: "Mapped reaction SMARTS",
    };
    let predict = req.tool == Tool::Predict;
    let rules = if predict {
        RULES
    } else {
        std::slice::from_ref(&custom)
    };
    let mut report = Report::default();
    let mut seen = BTreeSet::new();
    let mut rejected = 0;
    let mut truncated = false;
    let mut originals: Vec<_> = mols
        .iter()
        .enumerate()
        .map(|(i, m)| Structure::input(format!("Input {}", i + 1), m, i))
        .collect();

    'rules: for rule in rules {
        if predict && req.family.is_some_and(|family| family != rule.family) {
            continue;
        }

        let pattern = if predict {
            rule.forward
        } else {
            req.transform.trim()
        };
        check_pattern(pattern)?;
        let rx = PreparedReaction::new(pattern).map_err(|e| format!("{} — {e}", rule.name))?;
        let mut orders = Vec::new();
        if !predict {
            orders.push((0..mols.len()).collect::<Vec<_>>());
        } else if pattern
            .split_once(">>")
            .is_some_and(|(lhs, _)| lhs.contains('.'))
        {
            // Either template position can match the active ligand.
            for j in 1..mols.len() {
                orders.extend([vec![0, j], vec![j, 0]]);
            }
        } else {
            orders.push(vec![0]);
        }

        for ids in orders {
            let inputs: Vec<_> = ids.iter().map(|&i| &mols[i]).collect();
            if predict && !rx.could_match(&inputs) {
                continue;
            }

            let result = rx
                .run_reactants_traced_with_diagnostics(
                    &inputs,
                    &ReactionTransformLimits { max_matches: 64 },
                )
                .map_err(|e| e.to_string())?;
            rejected += result.diagnostics.valence_rejected_matches;
            truncated |= result.diagnostics.truncated_matches;

            for set in result.products {
                let mut keys: Vec<_> = set
                    .iter()
                    .map(|p| smiles::canonical_smiles(&p.molecule))
                    .collect();
                keys.sort();
                if set.is_empty() || !seen.insert(keys) {
                    continue;
                }

                let mapped = mapped_smiles(&inputs, &set)?;
                let mut sites = vec![BTreeSet::new(); inputs.len()];
                for p in set {
                    let mut item =
                        Structure::new(format!("{}. {}", seen.len(), rule.name), &p.molecule);
                    item.notes.push(rule.assumption.into());
                    item.notes.push(format!(
                        "Inputs {}    •    {pattern}",
                        ids.iter()
                            .map(|i| (i + 1).to_string())
                            .collect::<Vec<_>>()
                            .join(" + ")
                    ));
                    item.reaction = Some(mapped.clone());
                    trace(&mut item, &p, &inputs, &ids, &mut sites);
                    report.structures.push(item);
                }

                for (&i, site) in ids.iter().zip(sites) {
                    originals[i].mark(
                        format!("Product set {} · {}", seen.len(), rule.name),
                        site.into_iter().map(AtomIdx),
                    );
                }

                if seen.len() >= 32 {
                    truncated = true;
                    break 'rules;
                }
            }
        }
    }
    report.notes.push(format!(
        "{} unique product sets, {rejected} valence rejections{}",
        seen.len(),
        if truncated {
            " · search limit reached"
        } else {
            ""
        }
    ));
    if predict {
        let count = RULES
            .iter()
            .filter(|r| req.family.is_none_or(|f| f == r.family))
            .count();
        report.notes.push(format!(
            "{count} rules in priority order. Conditions, selectivity and yields require review."
        ));
    }
    if seen.is_empty() {
        report.notes.push(
            "No matching transformation. Check reactant order, protonation and bond types.".into(),
        );
    }
    report.structures.extend(originals);

    Ok(report)
}

fn mapped_smiles(inputs: &[&Molecule], set: &[TracedProduct]) -> Result<String, String> {
    fn encode(m: &Molecule, number: impl Fn(usize) -> Option<u16>) -> Result<String, String> {
        let mut mapped = m.clone();
        for (idx, atom) in m.atoms() {
            let mut a = atom.clone();
            a.atom_map = number(idx.0 as usize);
            mapped = mapped
                .with_atom_replaced(idx, a)
                .map_err(|e| e.to_string())?;
        }

        Ok(smiles::write(&mapped))
    }

    // Preserve template numbers so the original mapped pattern also finds the export.
    let mut used = BTreeSet::new();
    let mut maps = BTreeMap::new();
    for p in set {
        for (source, id) in p.atom_sources.iter().zip(&p.template_maps) {
            if let Some(id) = id {
                used.insert(*id);
                if let Some(s) = source {
                    maps.insert((s.reactant, s.atom.0 as usize), *id);
                }
            }
        }
    }
    let mut remaining = (1..=u16::MAX).filter(|i| !used.contains(i));
    let mut left = Vec::new();
    for (r, m) in inputs.iter().enumerate() {
        for i in 0..m.atom_count() {
            if let std::collections::btree_map::Entry::Vacant(slot) = maps.entry((r, i)) {
                slot.insert(remaining.next().ok_or("Too many mapped atoms.")?);
            }
        }
        left.push(encode(m, |i| maps.get(&(r, i)).copied())?);
    }
    let mut right = Vec::new();
    for p in set {
        right.push(encode(&p.molecule, |i| {
            p.template_maps[i].or_else(|| {
                p.atom_sources[i]
                    .as_ref()
                    .and_then(|s| maps.get(&(s.reactant, s.atom.0 as usize)).copied())
            })
        })?);
    }

    Ok(format!("{}>>{}", left.join("."), right.join(".")))
}

pub fn query(input: &str, pattern: &str) -> Result<Report, String> {
    use chematic::rxn;

    check_pattern(input)?;
    check_pattern(pattern)?;
    let rxn = rxn::parse_reaction_with_limits(
        input,
        &rxn::ReactionParseLimits {
            max_atoms_per_molecule: super::MAX_ATOMS,
            max_components_per_side: 12,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let result = rxn::query_reaction(&rxn, pattern).map_err(|e| e.to_string())?;
    let mut report = Report::default();
    report.notes.push(
        if result.is_complete_match {
            "Reaction SMARTS matched."
        } else {
            "No complete match. Partial component hits are shown below."
        }
        .into(),
    );
    report.notes.push("Mapped queries require matching map numbers on mapped targets. Remove map labels for a structural search.".into());

    for (label, parts, hits) in [
        (
            "Reactant",
            rxn.reactants,
            result.reactant_matches.pattern_matches,
        ),
        ("Agent", rxn.agents, result.agent_matches.pattern_matches),
        (
            "Product",
            rxn.products,
            result.product_matches.pattern_matches,
        ),
    ] {
        for (i, m) in parts.iter().enumerate() {
            let mut item = Structure::new(format!("{label} {}", i + 1), m);
            for hit in hits.iter().flatten().filter(|h| h.molecule_index == i) {
                item.mark(
                    format!("Pattern {}", hit.pattern_index + 1),
                    hit.atom_indices.iter().map(|&j| AtomIdx(j as u32)),
                );
            }
            report.structures.push(item);
        }
    }

    Ok(report)
}
