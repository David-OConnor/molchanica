//! Review distance-based changes without changing the selected scan or endpoint rules.

use egui::{CollapsingHeader, ScrollArea, Ui};

use super::Report;
use crate::{
    quantum_chem::pocket::{ObservedBond, STAGES},
    ui::{COLOR_ACTIVE, COLOR_AMBER},
};

fn role(r: &Report, change: &ObservedBond) -> &'static str {
    if r.pairs.contains(&change.pair) {
        return "Scan";
    }

    if let Some(index) = r.rule_pairs.iter().position(|&p| p == change.pair) {
        if r.settings.connectivity[index].required {
            return "Expected";
        }

        return "Permitted";
    }

    "Unlisted"
}

fn describe_bond(ui: &mut Ui, r: &Report, c: &ObservedBond) {
    let action = if c.forming { "Form" } else { "Break" };
    let label = format!("{} · {action} {}", role(r, c), r.pair_label(c.pair));
    ui.label(label);
    ui.weak(format!("{:.2} → {:.2} Å", c.before, c.after));
}

// Pair only unique changes of the same hydrogen in the same step.
fn transfer(r: &Report, group: &[ObservedBond], i: usize) -> Option<(usize, usize, usize, usize)> {
    let c = &group[i];
    let [a, b] = c.pair;
    let (h, donor) = match (r.hydrogen(a), r.hydrogen(b)) {
        (true, false) => (a, b),
        (false, true) => (b, a),
        _ => return None,
    };
    let mut partners = group
        .iter()
        .enumerate()
        .filter(|(j, e)| *j != i && e.pair.contains(&h));
    let (j, partner) = partners.next()?;
    let acceptor = partner.pair.into_iter().find(|&atom| atom != h)?;

    if partners.next().is_some() || c.forming == partner.forming || r.hydrogen(acceptor) {
        return None;
    }

    Some((j, h, donor, acceptor))
}

fn changes(ui: &mut Ui, r: &Report, selected: &mut usize) {
    let list = &r.observations.changes;
    if list.is_empty() {
        ui.weak("No changes detected in the available structures.");
    }

    for group in list.chunk_by(|a, b| (a.stage, a.frame) == (b.stage, b.frame)) {
        ui.horizontal_wrapped(|ui| {
            if let Some(n) = group[0].frame {
                if ui
                    .selectable_label(*selected == n, format!("Frame {n}"))
                    .clicked()
                {
                    *selected = n;
                }

                let prev = n - 1;
                if prev > 0 {
                    let delta = (r.energies[prev] - r.energies[prev - 1])
                        * crate::quantum_chem::KCAL_PER_HARTREE;
                    ui.weak(format!("ΔE {delta:+.2} kcal/mol from frame {prev}"));
                }
            } else {
                ui.strong(STAGES[group[0].stage]);
                ui.weak("vs. prepared reactants");
            }
        });

        for (i, c) in group.iter().enumerate() {
            if let Some((j, h, from, to)) = transfer(r, group, i) {
                if c.forming {
                    continue;
                }

                let labels = &r.atom_labels;
                let text = format!(
                    "H transfer · {}   {} → {}",
                    labels[h], labels[from], labels[to]
                );
                ui.colored_label(COLOR_ACTIVE, text);

                for change in [c, &group[j]] {
                    ui.horizontal_wrapped(|ui| describe_bond(ui, r, change));
                }
            } else {
                ui.horizontal_wrapped(|ui| describe_bond(ui, r, c));
            }
        }
        ui.separator();
    }
}

pub(super) fn show(ui: &mut Ui, r: &Report, selected: &mut usize) {
    ui.add_space(6.);
    if !r.rule_pairs.is_empty() {
        ui.strong("Endpoint rules · unrestrained");
        for (rule, &pair) in r.settings.connectivity.iter().zip(&r.rule_pairs) {
            let role = if rule.required {
                "Expected"
            } else {
                "Permitted"
            };
            let action = if rule.forming { "Form" } else { "Break" };
            ui.label(format!("{role} · {action} {}", r.pair_label(pair)));
        }
    }

    let obs = &r.observations;
    let count = obs.changes.len();
    let unit = if count == 1 {
        "bond change"
    } else {
        "bond changes"
    };
    CollapsingHeader::new(format!("Observed connectivity · {count} {unit}"))
        .id_salt(("observations", &r.root))
        .default_open(count > 0)
        .show(ui, |ui| {
            ui.weak("Inferred from distances using the original atom labels.")
                .on_hover_text(
                    "Pairs involving reactant atoms. Below 1.20 × summed covalent radii counts as \
                     bonded, above 1.35 × counts as separate. Intermediate distances retain the \
                     previous state. Bond orders are not inferred.",
                );
            if !r.energies.is_empty() {
                ui.weak("Select a frame to inspect changes since the previous frame or initial relaxation.");
            }

            ScrollArea::vertical()
                .id_salt("observed_bonds")
                .max_height(294.)
                .auto_shrink([false, true])
                .show(ui, |ui| changes(ui, r, selected));
        });

    if !obs.jumps.is_empty() {
        let count = obs.jumps.len();
        let unit = if count == 1 { "frame" } else { "frames" };
        CollapsingHeader::new(format!(
            "Unscanned distance jumps over 1 Å · {count} {unit}"
        ))
        .id_salt(("distance_jumps", &r.root))
        .show(ui, |ui| {
            ui.weak(
                "Largest unscanned jump at each step. Reorientation alone can change distances.",
            );
            ScrollArea::vertical()
                .id_salt("jumps")
                .max_height(160.)
                .show(ui, |ui| {
                    for jump in &obs.jumps {
                        ui.horizontal_wrapped(|ui| {
                            let n = jump.frame;
                            if ui
                                .selectable_label(*selected == n, format!("Frame {n}"))
                                .clicked()
                            {
                                *selected = n;
                            }

                            ui.label(r.pair_label(jump.pair));
                            ui.colored_label(
                                COLOR_AMBER,
                                format!("{:.2} → {:.2} Å", jump.before, jump.after),
                            );
                            ui.weak(format!("{} total", jump.count));
                        });
                    }
                });
        });
    }
}
