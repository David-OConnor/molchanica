//! Select the protein atoms added to the ligand QM and active regions.

use std::collections::BTreeSet;

use egui::{Checkbox, CollapsingHeader, DragValue, Frame, ScrollArea, TextEdit, Ui};
use mol_defs::molecules::MolType;

use super::{Window, mol_name, section_header};
use crate::{
    quantum_chem::{
        orca::qmmm::ranges,
        pocket::{Residue, Settings, Shell},
    },
    state::State,
    ui::{COLOR_ACTIVE, COLOR_AMBER},
};

/// Residues, atom indices and catalytic evidence used to choose the QM and movable regions.
#[derive(Default)]
pub(super) struct RegionData {
    pub list: Vec<Residue>,
    pub indices: Vec<usize>,
    pub evidence: BTreeSet<usize>,
}

impl Window {
    pub(super) fn regions(&mut self, state: &State, data: &RegionData, ui: &mut Ui) {
        let s = &mut self.settings;
        let list = &data.list;
        let mut ligand_count = 0;
        let mut names = Vec::new();
        for &i in &self.ligands {
            let Some(m) = state.ligands.get(i) else {
                continue;
            };

            ligand_count += m.common.atoms.len();
            names.push(mol_name(state, &(MolType::Ligand, i, &m.common)));
        }

        let valid = names.len() == self.ligands.len();
        let open = section_header(
            ui,
            "4   Moveable residues: Mark as QM and Active (classical FFs)",
            |ui, open| {
                if open
                    && let Some(base) = &self.reference
                    && !base.settings.water
                    && ui
                        .button("Match reference regions")
                        .on_hover_text("Match by chain and number. Check identities and charge.")
                        .clicked()
                {
                    s.shell = Shell::Manual;
                    s.include = base.signature.movable.iter().cloned().collect();
                    s.exclude.clear();
                    s.quantum = base.signature.quantum.iter().cloned().collect();
                    self.manual_electronic.qm = false;
                }

                if !valid {
                    ui.colored_label(COLOR_AMBER, "Choose the reactants again in Complex.");
                } else if !list.is_empty() && ligand_count > 0 {
                    let ligands = names.join(" + ");
                    ui.vertical(|ui| {
                        let qm: Vec<_> =
                            list.iter().filter(|r| s.quantum.contains(&r.key)).collect();
                        let atoms = ligand_count + qm.iter().map(|r| r.side.len()).sum::<usize>();
                        summary("QM", &ligands, &qm, atoms, "side chain", ui);

                        let active: Vec<_> = list.iter().filter(|r| s.movable(r)).collect();
                        let atoms =
                            ligand_count + active.iter().map(|r| r.whole.len()).sum::<usize>();
                        summary("Active", &ligands, &active, atoms, "residue", ui);
                    });
                }
            },
        );

        if !open || !valid {
            return;
        }

        ui.label(
            "All reactant ligands are in both regions. Active atoms can move during optimization. \
             A QM side chain keeps its whole residue active.",
        );

        let missing = s
            .include
            .iter()
            .chain(&s.exclude)
            .chain(&s.quantum)
            .filter(|key| !list.iter().any(|r| &r.key == *key))
            .cloned()
            .collect::<BTreeSet<_>>();
        if !missing.is_empty() {
            ui.horizontal_wrapped(|ui| {
                let names = missing
                    .iter()
                    .map(|k| k.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                ui.colored_label(COLOR_AMBER, format!("Hidden or missing residues: {names}"));
                if ui.button("Remove from selection").clicked() {
                    s.include.retain(|k| !missing.contains(k));
                    s.exclude.retain(|k| !missing.contains(k));
                    s.quantum.retain(|k| !missing.contains(k));
                }
            });
        }

        if list.is_empty() || ligand_count == 0 {
            ui.weak("Choose a ligand and show a protein chain in Complex.");
            return;
        }

        let catalytic = list.iter().filter(|r| r.catalytic()).count();

        Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.strong("QM atoms")
                    .on_hover_text("Atoms treated quantum mechanically.");
                if ui
                    .selectable_label(s.quantum.is_empty(), "Ligands only")
                    .on_hover_text("Remove all side chains from the QM region.")
                    .clicked()
                {
                    s.quantum.clear();
                }

                if catalytic > 0 || !s.quantum.is_empty() {
                    ui.label("Side chains");
                }

                for r in list {
                    if r.catalytic() || s.quantum.contains(&r.key) {
                        qm_toggle(s, r, true, ui);
                    }
                }
            });
        });

        let mut show_editor = false;
        Frame::group(ui.style()).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            show_editor = active_controls(s, catalytic, ui);
        });

        CollapsingHeader::new("Edit individual residues")
            .open(show_editor.then_some(true))
            .show(ui, |ui| edit_residues(s, data, &mut self.filter, ui));

        ui.collapsing("ORCA atom ranges", |ui| {
            if !missing.is_empty() {
                ui.colored_label(
                    COLOR_AMBER,
                    "Resolve missing residues to preview the atom ranges.",
                );
                return;
            }

            let first = data.indices.len();
            let (qm, active) = s.region_atoms(list, first..first + ligand_count);
            ui.weak("Indices start at 0 in the prepared geometry.");
            ui.monospace(format!("QMAtoms {{{}}} end", ranges(qm)));
            ui.monospace(format!("ActiveAtoms {{{}}} end", ranges(active)));
        });
    }
}

fn active_controls(s: &mut Settings, catalytic: usize, ui: &mut Ui) -> bool {
    let mut show_editor = false;
    ui.horizontal_wrapped(|ui| {
        ui.strong("Active atoms")
            .on_hover_text("Atoms allowed to move during optimization.");
        let catalytic_label = format!("Catalytic ({catalytic})");
        for (shell, label, hint) in [
            (
                Shell::Marked,
                catalytic_label.as_str(),
                "Use the catalytic residues selected in section 2.",
            ),
            (
                Shell::Union,
                "Catalytic + nearby",
                "Include catalytic residues and residues within the cutoff.",
            ),
            (
                Shell::Nearby,
                "Nearby",
                "Include residues within the cutoff and any QM residues.",
            ),
            (
                Shell::Manual,
                "Manual",
                "Choose individual residues below. QM residues stay active.",
            ),
        ] {
            let response = ui
                .selectable_value(&mut s.shell, shell, label)
                .on_hover_text(hint);
            if response.changed() {
                s.include.clear();
                s.exclude.clear();
            }
            if shell == Shell::Manual && response.clicked() {
                show_editor = true;
            }
        }

        if matches!(s.shell, Shell::Nearby | Shell::Union) {
            ui.add(
                DragValue::new(&mut s.radius)
                    .speed(0.1)
                    .range(1.0..=20.)
                    .suffix(" Å"),
            )
            .on_hover_text(
                "Closest distance between a residue heavy atom and a reactant heavy atom.",
            );
        }
    });

    if s.shell == Shell::Marked && catalytic == 0 && s.include.is_empty() {
        ui.colored_label(
            COLOR_AMBER,
            "Select catalytic residues in section 2 or choose another preset.",
        );
    }

    if !s.include.is_empty() || !s.exclude.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.weak("Changing the preset clears manual active selections.");
            if ui.small_button("Reset active edits").clicked() {
                s.include.clear();
                s.exclude.clear();
            }
        });
    }

    show_editor
}

fn summary(
    region: &str,
    ligands: &str,
    residues: &[&Residue],
    atoms: usize,
    unit: &str,
    ui: &mut Ui,
) {
    let count = residues.len();
    let mut text = format!("{region}: {atoms} atoms · {ligands}");
    if count > 0 {
        let plural = if count == 1 { "" } else { "s" };
        text.push_str(&format!(" + {count} {unit}{plural}"));
    }

    let names = residues
        .iter()
        .map(|r| r.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    if count > 0 && count <= 8 {
        text.push_str(&format!(" ({names})"));
    }

    let label = ui.colored_label(COLOR_ACTIVE, text);
    if count > 8 {
        label.on_hover_text(names);
    }
}

fn qm_toggle(s: &mut Settings, r: &Residue, shortcut: bool, ui: &mut Ui) {
    let mut selected = s.quantum.contains(&r.key);
    let enabled = selected || r.has_side_chain();
    let response = ui
        .add_enabled(enabled, |ui: &mut Ui| {
            if shortcut {
                ui.toggle_value(&mut selected, &r.name)
            } else {
                ui.checkbox(&mut selected, "QM side chain")
            }
        })
        .on_hover_text(format!(
            "Toggle {} side chain ({} atoms) in the QM region.",
            r.name,
            r.side.len()
        ))
        .on_disabled_hover_text("This residue has no separate side chain.");

    if response.changed() {
        if selected {
            s.quantum.insert(r.key.clone());
        } else {
            s.quantum.remove(&r.key);
        }
    }
}

fn active_toggle(s: &mut Settings, r: &Residue, ui: &mut Ui) {
    let mut active = s.movable(r);
    let response = ui
        .add_enabled(
            !s.quantum.contains(&r.key),
            Checkbox::new(&mut active, "Active"),
        )
        .on_disabled_hover_text("Remove the QM side chain before fixing this residue.");
    if !response.changed() {
        return;
    }

    s.include.remove(&r.key);
    s.exclude.remove(&r.key);
    if active != s.in_shell(r) {
        if active {
            s.include.insert(r.key.clone());
        } else {
            s.exclude.insert(r.key.clone());
        }
    }
}

fn edit_residues(s: &mut Settings, data: &RegionData, filter: &mut String, ui: &mut Ui) {
    ui.add(TextEdit::singleline(filter).hint_text("Filter by chain or residue"));

    let filter = filter.trim().to_lowercase();
    let rows = data
        .list
        .iter()
        .filter(|r| r.name.to_lowercase().contains(&filter))
        .collect::<Vec<_>>();
    ScrollArea::vertical()
        .id_salt("residues")
        .max_height(186.)
        .show_rows(ui, 23., rows.len(), |ui, range| {
            for r in &rows[range] {
                ui.push_id(&r.key, |ui| {
                    ui.horizontal(|ui| {
                        active_toggle(s, r, ui);
                        qm_toggle(s, r, false, ui);

                        ui.label(format!("{}   {:.2} Å", r.name, r.distance));
                        if r.catalytic() {
                            ui.label("Catalytic");
                        }
                        if data.evidence.contains(&r.index) {
                            ui.label("M-CSA")
                                .on_hover_text("Matches the selected entry and distance cutoff.");
                        }
                    });
                });
            }
        });
}
