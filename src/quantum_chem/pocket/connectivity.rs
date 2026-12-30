//! Distance-based changes relative to the prepared complex or the preceding scan frame.

use std::collections::HashMap;

use na_seq::Element;

use super::{Atoms, Model, Report, Site};
use crate::project::qc;

#[derive(Default)]
pub(crate) struct Observations {
    pub changes: Vec<ObservedBond>,
    pub jumps: Vec<Jump>,
}

pub(crate) struct ObservedBond {
    pub stage: usize,
    pub frame: Option<usize>,
    pub pair: [usize; 2],
    pub forming: bool,
    pub before: f64,
    pub after: f64,
}

/// Largest unscanned displacement of a ligand pair for one step.
pub(crate) struct Jump {
    pub frame: usize,
    pub pair: [usize; 2],
    pub before: f64,
    pub after: f64,
    pub count: usize,
}

pub(super) fn bonded(distance: f64, radius: f64) -> Option<bool> {
    if radius <= 0. {
        return None;
    }

    if distance < 1.2 * radius {
        Some(true)
    } else if distance > 1.35 * radius {
        Some(false)
    } else {
        None
    }
}

impl Site {
    pub fn label(self, name: &str, element: &str) -> String {
        let name = name
            .split_once(", ")
            .map_or(name, |(short, _)| short)
            .trim();
        let slot = self.ligand + 1;
        let serial = self.serial;

        if name.is_empty() {
            return format!("{slot} · {element}{serial}");
        }

        if let Some((end, _)) = name.char_indices().nth(16) {
            return format!("{slot} · {}… · {element}{serial}", &name[..end]);
        }

        format!("{slot} · {name} · {element}{serial}")
    }
}

/// Use the captured input order, independent of the current scene.
pub(super) fn labels(inputs: &[qc::Source], water: bool) -> Vec<String> {
    let mut labels = Vec::new();
    for (i, input) in inputs.iter().enumerate() {
        let m = input.molecule.common();
        let name = m.name(None);
        for &index in &input.indices {
            let a = &m.atoms[index];
            let serial = a.serial_number;
            let el = a.element.to_letter();
            let label = if let Some(ligand) = i.checked_sub(usize::from(!water)) {
                Site { ligand, serial }.label(&name, &el)
            } else {
                format!("Protein · {el}{serial} (row {})", labels.len())
            };
            labels.push(label);
        }
    }

    labels
}

#[derive(Default)]
pub(super) struct Tracker {
    // Remember only pairs passing through the gap between the two thresholds.
    uncertain: HashMap<[usize; 2], bool>,
}

impl Tracker {
    pub fn observe(
        &mut self,
        model: &Model,
        before: &Atoms,
        after: &Atoms,
        stage: usize,
        frame: Option<usize>,
        observations: &mut Observations,
    ) {
        let mut jump: Option<Jump> = None;
        for a in model.first_ligand..after.len() {
            for b in 0..a {
                let pair = [b, a];
                let r = after[a].0.covalent_radius() + after[b].0.covalent_radius();
                let old = (before[a].1 - before[b].1).magnitude();
                let new = (after[a].1 - after[b].1).magnitude();

                if let Some(n) = frame
                    && n > 1
                    && b >= model.first_ligand
                    && (new - old).abs() > 1.
                    && !model.pairs.contains(&pair)
                {
                    let item = jump.get_or_insert(Jump {
                        frame: n,
                        pair,
                        before: old,
                        after: new,
                        count: 0,
                    });
                    item.count += 1;
                    if (new - old).abs() > (item.after - item.before).abs() {
                        item.pair = pair;
                        item.before = old;
                        item.after = new;
                    }
                }

                if old > 1.35 * r && new > 1.35 * r {
                    continue;
                }

                let prior = bonded(old, r).or_else(|| self.uncertain.remove(&pair));
                let Some(prior) = prior else {
                    continue;
                };
                let Some(present) = bonded(new, r) else {
                    self.uncertain.insert(pair, prior);
                    continue;
                };

                if prior != present {
                    observations.changes.push(ObservedBond {
                        stage,
                        frame,
                        pair,
                        forming: present,
                        before: old,
                        after: new,
                    });
                }
            }
        }

        if let Some(item) = jump {
            observations.jumps.push(item);
        }
    }
}

impl Report {
    pub fn pair_label(&self, [a, b]: [usize; 2]) -> String {
        format!("{} – {}", self.atom_labels[a], self.atom_labels[b])
    }

    /// Actual changes from the prepared graph. The two downhill branches are independent.
    pub fn stage_changes(&self, stage: usize, through: Option<usize>) -> Vec<([usize; 2], bool)> {
        let offset =
            self.elements.len() - self.signature.ligands.iter().map(Vec::len).sum::<usize>();

        self.observations
            .changes
            .iter()
            .filter(|c| c.stage == stage && c.pair[0] >= offset && c.frame <= through)
            .map(|c| (c.pair.map(|i| i - offset), c.forming))
            .collect()
    }

    pub(super) fn endpoint_graphs(&self) -> Vec<Vec<([usize; 2], bool)>> {
        [false, true]
            .into_iter()
            .map(|product| {
                let index = if self.points[3].as_ref().and_then(|p| p.product) == Some(product) {
                    3
                } else {
                    4
                };

                self.stage_changes(index, None)
            })
            .collect()
    }

    pub fn hydrogen(&self, i: usize) -> bool {
        self.elements[i] == Element::Hydrogen
    }
}
