//! Hetero residues in a pocket calculation. Placement still uses the full scene.

use std::sync::Arc;

use bio_files::{ResidueEnd, ResidueType};
use egui::{ComboBox, PopupCloseBehavior, TextEdit, Ui};
use mol_defs::molecules::{Atom, AtomRole, MoleculeGeneric, Residue, peptide::MoleculePeptide};

use super::{Settings, Window};
use crate::{
    project::qc,
    quantum_chem::orca::qmmm,
    ui::popup::protein_res_management::{res_chain_id, res_matches_search},
};

fn hetero_atom(a: &Atom) -> bool {
    a.hetero || a.role == Some(AtomRole::Water)
}

fn hetero(p: &MoleculePeptide, r: &Residue) -> bool {
    r.end == ResidueEnd::Hetero
        || r.res_type == ResidueType::Water
        || r.atoms.iter().any(|&i| hetero_atom(&p.common.atoms[i]))
}

fn visible(p: &MoleculePeptide, i: usize) -> bool {
    p.common.atoms[i]
        .chain
        .and_then(|c| p.chains.get(c))
        .is_none_or(|c| c.visible)
}

fn selectable(p: &MoleculePeptide, r: &Residue) -> bool {
    hetero(p, r) && r.atoms.iter().any(|&i| visible(p, i))
}

fn key(p: &MoleculePeptide, r: &Residue) -> String {
    let chain = res_chain_id(p, r);
    if r.serial_number == 0
        && let Some(sn) = r.atom_sns.first()
    {
        return format!("{chain}:{} (atom {sn})", r.res_type);
    }

    format!("{chain}:{} {}", r.res_type, r.serial_number)
}

/// Keep each residue together, including hydrogens added during preparation.
pub(super) fn indices<'a>(
    p: &'a MoleculePeptide,
    s: &Settings,
) -> impl Iterator<Item = usize> + 'a {
    let keep: Vec<_> = p
        .residues
        .iter()
        .map(|r| {
            !hetero(p, r)
                || (!s.included_hetero.is_empty() && s.included_hetero.contains(&key(p, r)))
        })
        .collect();

    qmmm::visible_indices(&p.common, Some(p)).filter(move |&i| {
        let atom = &p.common.atoms[i];

        atom.residue
            .and_then(|r| keep.get(r))
            .copied()
            .unwrap_or_else(|| !hetero_atom(atom))
    })
}

/// The snapshot retains the full template. Only mapped atoms go to ORCA.
pub(super) fn apply(s: &mut Settings, inputs: &mut qc::Inputs) -> Result<(), String> {
    let source = Arc::get_mut(inputs)
        .and_then(|sources| sources.first_mut())
        .ok_or("Missing protein snapshot.")?;
    let MoleculeGeneric::Peptide(p) = &mut source.molecule else {
        return Err("Choose a protein with visible atoms.".into());
    };

    source.indices = indices(p, s).collect();
    let mut included = vec![false; p.common.atoms.len()];
    for &i in &source.indices {
        included[i] = true;
    }

    for b in &p.common.bonds {
        if included[b.atom_0] == included[b.atom_1] {
            continue;
        }

        let i = if included[b.atom_0] {
            b.atom_1
        } else {
            b.atom_0
        };
        if !visible(p, i) {
            continue;
        }

        let a = &p.common.atoms[i];
        let name = a
            .residue
            .map(|r| key(p, &p.residues[r]))
            .unwrap_or_else(|| format!("atom {}", a.serial_number));

        return Err(format!(
            "Omitting {name} would split a bond. Review hetero residues in Complex."
        ));
    }

    s.included_hetero.clear();
    for (i, r) in p.residues.iter().enumerate() {
        if !selectable(p, r) {
            continue;
        }

        if r.atoms.iter().any(|&a| included[a]) {
            s.included_hetero.insert(key(p, r));
        } else {
            p.hidden_residues.insert(i);
        }
    }

    Ok(())
}

impl Window {
    fn omit_hetero(&mut self, p: &MoleculePeptide, r: &Residue) {
        if !self.settings.included_hetero.remove(&key(p, r)) {
            return;
        }

        let id = format!("{}:{}", res_chain_id(p, r), r.serial_number);
        self.settings.include.remove(&id);
        self.settings.exclude.remove(&id);
        self.settings.quantum.remove(&id);
        self.seed = None;
    }

    pub(super) fn hetero_controls(&mut self, p: &MoleculePeptide, ui: &mut Ui) {
        let choices: Vec<_> = p.residues.iter().filter(|r| selectable(p, r)).collect();
        if choices.is_empty() {
            return;
        }

        let kept = &self.settings.included_hetero;
        let count = choices
            .iter()
            .filter(|r| !kept.is_empty() && kept.contains(&key(p, r)))
            .count();
        let summary = if count == 0 {
            "Exclude all".to_owned()
        } else {
            format!("{count} of {} included", choices.len())
        };

        ui.horizontal_wrapped(|ui| {
            ui.label("Hetero residues:");
            ComboBox::from_id_salt("pocket_hetero")
                .width(195.)
                .height(280.)
                .selected_text(summary)
                .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
                .show_ui(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui.button("Exclude all").clicked() {
                            for r in p.residues.iter().filter(|r| hetero(p, r)) {
                                self.omit_hetero(p, r);
                            }
                            self.settings.included_hetero.clear();
                        }
                        if ui.button("Include all").clicked() {
                            self.settings.included_hetero.extend(choices.iter().map(|r| key(p, r)));
                            self.seed = None;
                        }
                    });
                    ui.add(TextEdit::singleline(&mut self.hetero_search)
                        .hint_text("Name, number or chain")
                        .desired_width(195.));

                    let query = self.hetero_search.trim().to_lowercase();
                    let mut found = false;
                    for r in choices {
                        if !query.is_empty() && !res_matches_search(&query, r, res_chain_id(p, r)) {
                            continue;
                        }

                        found = true;
                        let k = key(p, r);
                        let mut include = self.settings.included_hetero.contains(&k);
                        if ui.checkbox(&mut include, &k).changed() {
                            if include {
                                self.settings.included_hetero.insert(k);
                                self.seed = None;
                            } else {
                                self.omit_hetero(p, r);
                            }
                        }
                    }

                    if !found {
                        ui.weak("No matching residues.");
                    }
                })
                .response
                .on_hover_text(
                    "Include selected cofactors, ions or waters in clash checks and QM/MM. \
                     Included residues need Amber parameters. Excluded residues remain available for placement.",
                );
        });
    }

    pub(super) fn reference_control(&mut self, p: &MoleculePeptide, ui: &mut Ui) {
        let Some(i) = self.placement.target.as_ref().and_then(|t| t.residue) else {
            return;
        };

        let r = &p.residues[i];
        if selectable(p, r) && self.settings.included_hetero.contains(&key(p, r)) {
            ui.horizontal_wrapped(|ui| {
                if ui.button("Omit reference from QM/MM").clicked() {
                    self.omit_hetero(p, r);
                }
                ui.weak("Omit a placeholder if the ligand replaces it.");
            });
        }
    }
}

pub(super) fn review(s: &Settings, ui: &mut Ui) {
    let names = || {
        s.included_hetero
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    };

    match s.included_hetero.len() {
        0 => ui.label("Hetero residues excluded"),
        1..=4 => ui.label(format!("Included in QM/MM   {}", names())),
        n => ui
            .label(format!("{n} hetero residues included"))
            .on_hover_ui(|ui| {
                ui.label(names());
            }),
    };
}
