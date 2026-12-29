//! Breadth-first retrosynthesis with exact stock membership and forward checks.

use std::collections::{BTreeSet, VecDeque};

use chematic::{
    core::Molecule,
    rxn::{PreparedReaction, ReactionTransformLimits},
    smiles::canonical_smiles,
};

use super::{Report, Structure, reaction::RULES};

#[derive(Clone)]
struct Step {
    rule: &'static str,
    product: Molecule,
    precursors: Vec<String>,
}

#[derive(Clone, Default)]
struct Path {
    pending: Vec<Molecule>,
    steps: Vec<Step>,
}

pub fn search(target: &Molecule, stock: &[Molecule], depth: usize) -> Result<Report, String> {
    if stock.is_empty() {
        return Err("Choose at least one starting material for the active target.".into());
    }

    let available: BTreeSet<_> = stock.iter().map(canonical_smiles).collect();
    let goal = canonical_smiles(target);
    let mut report = Report::default();
    if available.contains(&goal) {
        report.notes.push("Target already in stock.".into());
        report
            .structures
            .push(Structure::input("Target", target, 0));
        return Ok(report);
    }

    let mut templates = Vec::new();
    for r in RULES.iter().filter(|r| !r.reverse.is_empty()) {
        let retro = PreparedReaction::new(r.reverse).map_err(|e| e.to_string())?;
        let forward = PreparedReaction::new(r.forward).map_err(|e| e.to_string())?;
        templates.push((r.name, retro, forward));
    }
    let limits = ReactionTransformLimits { max_matches: 16 };
    let mut seen = BTreeSet::from([vec![goal]]);
    let mut queue = VecDeque::from([Path {
        pending: vec![target.clone()],
        steps: Vec::new(),
    }]);
    let mut expanded = 0;
    let mut solutions = 0;
    let mut suggested = BTreeSet::new();

    'search: while let Some(path) = queue.pop_front() {
        if expanded >= 200 || solutions >= 3 {
            break;
        }

        expanded += 1;
        let mut rest = path.pending;
        let product = rest.pop().unwrap();
        let key = canonical_smiles(&product);
        for (name, retro, forward) in &templates {
            if !retro.could_match(&[&product]) {
                continue;
            }

            let sets = retro
                .run_reactants_with_limits(&[&product], &limits)
                .map_err(|e| e.to_string())?;
            for precursors in sets {
                let refs: Vec<_> = precursors.iter().collect();
                if refs.is_empty() || !forward.could_match(&refs) {
                    continue;
                }

                let check = forward
                    .run_reactants_with_limits(&refs, &limits)
                    .map_err(|e| e.to_string())?;
                if !check
                    .iter()
                    .any(|products| products.iter().any(|m| canonical_smiles(m) == key))
                {
                    continue;
                }

                let keys: Vec<_> = refs.iter().map(|m| canonical_smiles(m)).collect();
                let mut pending = rest.clone();
                for (m, k) in precursors.into_iter().zip(&keys) {
                    if !available.contains(k) {
                        if path.steps.is_empty() {
                            suggested.insert(k.clone());
                        }
                        pending.push(m);
                    }
                }

                let mut steps = path.steps.clone();
                steps.push(Step {
                    rule: name,
                    product: product.clone(),
                    precursors: keys,
                });
                if pending.is_empty() {
                    solutions += 1;
                    for (i, step) in steps.iter().rev().enumerate() {
                        let mut result = Structure::new(
                            format!("Route {solutions} · step {} · {}", i + 1, step.rule),
                            &step.product,
                        );
                        result.notes.push(format!(
                            "{} → {}",
                            step.precursors.join(" + "),
                            canonical_smiles(&step.product)
                        ));
                        report.structures.push(result);
                    }
                    if solutions >= 3 {
                        break 'search;
                    }
                } else if steps.len() + pending.len() <= depth && seen.len() < 1024 {
                    let mut unresolved: Vec<_> = pending.iter().map(canonical_smiles).collect();
                    unresolved.sort();
                    if seen.insert(unresolved) {
                        queue.push_back(Path { pending, steps });
                    }
                }
            }
        }
    }
    report.notes.push(format!("{solutions} routes · {expanded} states explored · up to {depth} transformations, 200 expansions, 16 matches per rule."));
    report.notes.push("Every step regenerates its product with a forward rule. Assumes reusable stock and implicit auxiliaries. Feasibility is unverified.".into());
    if solutions == 0 {
        report
            .notes
            .push("No route found within the rules and limits.".into());
        if !suggested.is_empty() {
            report.notes.push(format!(
                "Missing first-step precursors across alternatives    {}",
                suggested
                    .into_iter()
                    .take(12)
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }

    Ok(report)
}
