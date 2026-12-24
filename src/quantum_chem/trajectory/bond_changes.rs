use egui::{DragValue, RichText, ScrollArea, Ui};

use super::{Pair, Results, Row};
use crate::ui::COLOR_ACTION;

/// Frames bracketing a bond formation or break inferred from bond order thresholds.
struct Change {
    pair: Pair,
    start: usize,
    end: usize,
    forming: bool,
}

fn transitions(rows: &[Row], pairs: &[Pair], low: f64, high: f64, cutoff: f64) -> Vec<Change> {
    let mut changes = Vec::new();
    for &pair in pairs {
        let mut previous = None;
        for (i, row) in rows.iter().enumerate() {
            let bonded = match row.orders.get(&pair) {
                Some(&order) if order >= high => true,
                Some(&order) if order <= low => false,
                None if cutoff <= low => false,
                _ => continue,
            };

            if let Some((prior, start)) = previous
                && prior != bonded
            {
                changes.push(Change {
                    pair,
                    start,
                    end: i,
                    forming: bonded,
                });
            }
            previous = Some((bonded, i));
        }
    }
    changes.sort_by_key(|c| (c.end, c.start, c.pair));

    changes
}

/// Tracks where two selected bond lengths are closest and where each exceeds the other most.
struct Comparison {
    pairs: [Pair; 2],
    // Row indices for maximum A-B, maximum B-A, and closest lengths.
    extrema: [usize; 3],
}

impl Comparison {
    fn new(rows: &[Row], pairs: [Pair; 2]) -> Self {
        let mut extrema = [0; 3];
        let mut best = [f64::NEG_INFINITY; 3];
        for (i, row) in rows.iter().enumerate() {
            let delta = row.length(pairs[0]) - row.length(pairs[1]);
            for (j, score) in [delta, -delta, -delta.abs()].into_iter().enumerate() {
                if score > best[j] {
                    best[j] = score;
                    extrema[j] = i;
                }
            }
        }

        Self { pairs, extrema }
    }
}

/// Thresholds and cached results for detecting bond changes and comparing bond lengths.
pub(super) struct BondAnalysis {
    low: f64,
    high: f64,
    cutoff: f64,
    changes: Option<Vec<Change>>,
    comparison: Option<Comparison>,
}

impl BondAnalysis {
    pub(super) fn new(rows: &[Row], pairs: &[Pair], cutoff: f64) -> Self {
        let (low, high) = (0.2, 0.8);

        Self {
            low,
            high,
            cutoff,
            changes: Some(transitions(rows, pairs, low, high, cutoff)),
            comparison: None,
        }
    }
}

impl Results {
    pub(super) fn bond_analysis_ui(&mut self, ui: &mut Ui) -> Option<(Pair, usize)> {
        let mut jump = None;
        ui.separator();
        let analysis = &mut self.analysis;
        ui.horizontal_wrapped(|ui| {
            ui.label("Bond order thresholds");
            let low = ui.add(
                DragValue::new(&mut analysis.low)
                    .range(0.0..=4.0)
                    .speed(0.01)
                    .prefix("Low ≤ "),
            );
            let high = ui.add(
                DragValue::new(&mut analysis.high)
                    .range(0.0..=4.0)
                    .speed(0.01)
                    .prefix("High ≥ "),
            );
            if low.changed() || high.changed() {
                analysis.changes = None;
            }
            if ui
                .add_enabled(
                    analysis.low < analysis.high && self.rows.len() > 1,
                    egui::Button::new(
                        RichText::new("Check for bond creation or breaks").color(COLOR_ACTION),
                    ),
                )
                .clicked()
            {
                analysis.changes = Some(transitions(
                    &self.rows,
                    &self.pairs,
                    analysis.low,
                    analysis.high,
                    analysis.cutoff,
                ));
            }
        });

        if self.rows.len() < 2 {
            ui.label("At least two sampled frames are needed to check for bond changes.");
        } else if analysis.low >= analysis.high {
            ui.label("Set the low threshold below the high threshold.");
        } else if let Some(changes) = &self.analysis.changes {
            if changes.is_empty() {
                ui.label("No candidate bond changes crossed both thresholds.");
            } else {
                ui.strong(format!("Candidate bond changes ({})", changes.len()));
                let cutoff = self.analysis.cutoff;
                ScrollArea::vertical()
                    .id_salt("bond_changes")
                    .max_height(150.)
                    .show_rows(
                        ui,
                        ui.text_style_height(&egui::TextStyle::Body),
                        changes.len(),
                        |ui, visible| {
                            for change in &changes[visible] {
                                let pair = change.pair;
                                let start = &self.rows[change.start];
                                let end = &self.rows[change.end];
                                let order = |row: &Row| {
                                    row.orders.get(&pair).map_or_else(
                                        || format!("≤{cutoff:.2}"),
                                        |v| format!("{v:.3}"),
                                    )
                                };
                                let kind = if change.forming { "Formation" } else { "Break" };
                                let text = format!(
                                    "{kind} · {} · {} → {} · order {} → {} · {:.3} → {:.3} Å",
                                    self.label(pair),
                                    start.location(),
                                    end.location(),
                                    order(start),
                                    order(end),
                                    start.length(pair),
                                    end.length(pair)
                                );
                                if ui
                                    .add(
                                        egui::Label::new(&text)
                                            .truncate()
                                            .sense(egui::Sense::click()),
                                    )
                                    .on_hover_text(format!(
                                        "{text}\nClick to show the bond at the ending frame."
                                    ))
                                    .clicked()
                                {
                                    jump = Some((pair, change.end));
                                }
                            }
                        },
                    );
            }
            ui.small(format!(
                "All bonds checked. An omitted index supplies only an upper bound (≤{:.2}).",
                self.analysis.cutoff
            ));
        } else {
            ui.label("Run the check to apply the new thresholds.");
        }

        if let &[a, b] = self.shown.as_slice() {
            let pairs = [a, b];
            if self
                .analysis
                .comparison
                .as_ref()
                .is_none_or(|c| c.pairs != pairs)
            {
                self.analysis.comparison = Some(Comparison::new(&self.rows, pairs));
            }
            let [max_ab, max_ba, closest] = self.analysis.comparison.as_ref().unwrap().extrema;
            let (label_a, label_b) = (self.label(a), self.label(b));
            ui.strong("Bond length comparison");
            for (index, sign, label) in [
                (
                    max_ab,
                    Some(1.),
                    format!("Maximum {label_a} minus {label_b}"),
                ),
                (
                    max_ba,
                    Some(-1.),
                    format!("Maximum {label_b} minus {label_a}"),
                ),
                (closest, None, "Closest lengths".to_owned()),
            ] {
                let row = &self.rows[index];
                let difference = row.length(a) - row.length(b);
                let delta = sign.map_or(difference.abs(), |sign| sign * difference);
                ui.label(format!(
                    "{label} · {delta:.4} Å · {} · {label_a} {:.4} Å, {label_b} {:.4} Å",
                    row.location(),
                    row.length(a),
                    row.length(b)
                ));
            }
        }
        ui.separator();

        jump
    }
}
