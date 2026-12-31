//! Shared atom-pair controls for Move to and the pocket workflow.

use std::hash::{DefaultHasher, Hash, Hasher};

use egui::{ComboBox, PopupCloseBehavior, ScrollArea, TextEdit, Ui};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{MolType, common::MoleculeCommon};

use super::move_to::{Object, Target};
use crate::{
    mol_placement::{self, Placement, anchors},
    selection::{Selection, expression::atom_name},
    state::State,
    ui::COLOR_AMBER,
};

pub(super) type Overlay = (Object, Vec<Vec3>);

#[derive(Debug)]
pub(super) struct Editor {
    pub enabled: bool,
    source: Option<Object>,
    context: u64,
    coordinates: u64,
    rows: Vec<[Option<usize>; 2]>,
    infer: bool,
    flexible: bool,
    preview: Option<anchors::Fit>,
    error: String,
}

impl Default for Editor {
    fn default() -> Self {
        Self {
            enabled: false,
            source: None,
            context: 0,
            coordinates: 0,
            rows: vec![[None; 2]],
            infer: true,
            flexible: true,
            preview: None,
            error: String::new(),
        }
    }
}

struct Side<'a> {
    object: Object,
    mol: &'a MoleculeCommon,
    subset: Option<&'a [usize]>,
}

impl Side<'_> {
    fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.subset.map_or(self.mol.atoms.len(), |ids| ids.len()))
            .map(|k| self.subset.map_or(k, |ids| ids[k]))
    }

    fn label(&self, i: usize) -> String {
        let a = &self.mol.atoms[i];
        let name = atom_name(a);
        let name = name.trim_matches('"');
        let el = a.element.to_letter();

        if name.is_empty() {
            format!("{el}{}", a.serial_number)
        } else {
            format!("{name} · {el} #{}", a.serial_number)
        }
    }

    fn selected(&self, state: &State) -> Option<usize> {
        let (kind, i) = self.object;
        let selection = &state.ui.selection;
        let indices = match selection {
            Selection::Atoms(groups) => {
                &groups
                    .iter()
                    .find(|g| (g.mol_type, g.mol_i) == self.object)?
                    .atoms[..]
            }
            Selection::AtomPeptide(j)
                if kind == MolType::Peptide && state.volatile.active_peptide == Some(i) =>
            {
                std::slice::from_ref(j)
            }
            _ => selection.selected_atoms(kind, i),
        };
        let &[j] = indices else { return None };

        self.indices().any(|k| k == j).then_some(j)
    }

    fn picker(&self, ui: &mut Ui, current: &mut Option<usize>, used: &[usize]) {
        let label = current.map_or_else(|| "Choose atom".into(), |i| self.label(i));
        ComboBox::from_id_salt("atom")
            .width(142.)
            .height(245.)
            .truncate()
            .selected_text(label)
            .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
            .show_ui(ui, |ui| {
                let key = ui.scope_id().with("search");
                let mut search = ui.data(|d| d.get_temp::<String>(key)).unwrap_or_default();
                ui.add(
                    TextEdit::singleline(&mut search)
                        .hint_text("Name or serial")
                        .desired_width(156.),
                );
                let query = search.trim().to_ascii_lowercase();
                for i in self.indices() {
                    let label = self.label(i);
                    if !query.is_empty() && !label.to_ascii_lowercase().contains(&query) {
                        continue;
                    }
                    if ui
                        .add_enabled(
                            *current == Some(i) || !used.contains(&i),
                            egui::Button::selectable(*current == Some(i), label),
                        )
                        .clicked()
                    {
                        *current = Some(i);
                        search.clear();
                        ui.close();
                    }
                }
                ui.data_mut(|d| d.insert_temp(key, search));
            });
    }
}

impl Editor {
    pub fn ready(&self) -> bool {
        !self.enabled
            || (self.error.is_empty() && self.rows.iter().all(|r| r[0].is_some() && r[1].is_some()))
    }

    pub fn has_preview(&self) -> bool {
        self.preview.is_some()
    }

    pub fn overlay(&self) -> Option<Overlay> {
        Some((
            self.source?,
            self.preview.as_ref()?.placement.positions.clone(),
        ))
    }

    pub fn restraints(&self) -> mol_placement::pocket::Restraints {
        if !self.enabled {
            return Default::default();
        }

        mol_placement::pocket::Restraints {
            fixed: self.rows.iter().filter_map(|row| row[0]).collect(),
            rigid: !self.flexible,
        }
    }

    fn pairs(&self) -> Result<Vec<(usize, usize)>, String> {
        self.rows
            .iter()
            .map(|&[a, b]| {
                a.zip(b)
                    .ok_or_else(|| "Complete or remove each atom pair.".into())
            })
            .collect()
    }

    fn fit(
        &self,
        mobile: &MoleculeCommon,
        fixed: &MoleculeCommon,
        subset: Option<&[usize]>,
    ) -> Result<anchors::Fit, String> {
        anchors::fit(
            mobile,
            fixed,
            subset,
            &self.pairs()?,
            self.infer,
            self.flexible,
        )
    }

    pub fn place(
        &self,
        mobile: &MoleculeCommon,
        fixed: &MoleculeCommon,
        subset: Option<&[usize]>,
    ) -> Result<Placement, String> {
        if self.enabled {
            Ok(self.fit(mobile, fixed, subset)?.placement)
        } else {
            mol_placement::place(mobile, fixed, subset)
        }
    }

    pub fn dismiss_preview(&mut self) {
        self.preview = None;
        self.error.clear();
    }

    pub fn show(
        &mut self,
        state: &State,
        source: Object,
        target: Option<&Target>,
        ui: &mut Ui,
    ) -> bool {
        let Some(target) = target else {
            *self = Self::default();
            return false;
        };
        let Some(mobile) = state.get_mol(source.0, source.1) else {
            *self = Self::default();
            return false;
        };
        let Ok((fixed, subset)) = target.resolve(state) else {
            *self = Self::default();
            return false;
        };
        let sides = [
            Side {
                object: source,
                mol: mobile.common(),
                subset: None,
            },
            Side {
                object: target.object,
                mol: fixed.common(),
                subset,
            },
        ];

        ui.horizontal_wrapped(|ui| {
            ui.label("Alignment");
            ui.selectable_value(&mut self.enabled, false, "Automatic");
            ui.selectable_value(&mut self.enabled, true, "Atom pairs")
                .on_hover_text("Choose corresponding atoms, even across elements. Only the moving molecule changes.");
        });
        if !self.enabled {
            self.dismiss_preview();
            return true;
        }

        self.update_context(source, target, &sides);
        self.edit_pairs(state, &sides, ui);

        self.preview_controls(&sides, ui)
    }

    /// Changing a pose invalidates only the preview. Changing either molecule clears the pairs.
    fn update_context(&mut self, source: Object, target: &Target, sides: &[Side<'_>; 2]) {
        let mut hash = DefaultHasher::new();
        let mut pose = DefaultHasher::new();
        target.residue.hash(&mut hash);
        for side in sides {
            (side.object.0 as u8, side.object.1).hash(&mut hash);
            side.mol.ident.hash(&mut hash);
            side.mol.path.hash(&mut hash);
            side.mol.name.hash(&mut hash);
            side.mol.is_2d.hash(&mut pose);
            for i in side.indices() {
                let a = &side.mol.atoms[i];
                (i, a.serial_number, a.element).hash(&mut hash);
                side.mol.adjacency_list.get(i).hash(&mut pose);
                if let Some(v) = side.mol.atom_posits.get(i) {
                    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()].hash(&mut pose);
                }
            }
        }
        let context = hash.finish();
        if self.context != context {
            *self = Self {
                context,
                source: Some(source),
                enabled: self.enabled,
                infer: self.infer,
                flexible: self.flexible,
                ..Default::default()
            };
        }

        let coordinates = pose.finish();
        if self.coordinates != coordinates {
            self.coordinates = coordinates;
            self.dismiss_preview();
        }
    }

    fn edit_pairs(&mut self, state: &State, sides: &[Side<'_>; 2], ui: &mut Ui) {
        let old = (self.rows.clone(), self.infer, self.flexible);
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.infer, "Infer more pairs")
                .on_hover_text(
                    "Follow matching bonds from your anchors. Leave ambiguous branches unmatched.",
                );
            ui.checkbox(&mut self.flexible, "Adjust rotatable bonds")
                .on_hover_text("Turn bonds while fitting. Clear for a rigid transformation.");
        });

        let mut remove = None;
        let used = [0, 1].map(|c| self.rows.iter().filter_map(|r| r[c]).collect::<Vec<_>>());
        ScrollArea::vertical()
            .id_salt("pairs")
            .max_height(160.)
            .show(ui, |ui| {
                egui::Grid::new(ui.scope_id().with("pair_table")).show(ui, |ui| {
                    ui.label("Moving atom");
                    ui.label("Reference atom");
                    ui.label("Error");
                    ui.end_row();
                    for (k, row) in self.rows.iter_mut().enumerate() {
                        for c in 0..2 {
                            ui.push_id((self.context, k, c), |ui| {
                                sides[c].picker(ui, &mut row[c], &used[c])
                            });
                        }
                        if let (Some(f), [Some(i), Some(j)]) = (&self.preview, old.0[k]) {
                            let d = (f.placement.positions[i] - sides[1].mol.atom_posits[j])
                                .magnitude();
                            ui.label(format!("{d:.3} Å"));
                        } else {
                            ui.label("—");
                        }
                        if ui.small_button("×").on_hover_text("Remove pair").clicked() {
                            remove = Some(k);
                        }
                        ui.end_row();
                    }
                });
            });
        if let Some(i) = remove {
            self.rows.remove(i);
            if self.rows.is_empty() {
                self.rows.push([None; 2]);
            }
        }

        ui.horizontal_wrapped(|ui| {
            if ui.button("+ Add pair").clicked() {
                self.rows.push([None; 2]);
            }
            for (c, side) in sides.iter().enumerate() {
                if let Some(i) = side.selected(state)
                    && !self.rows.iter().any(|r| r[c] == Some(i))
                    && ui
                        .button(format!("Use selected {}", side.label(i)))
                        .clicked()
                {
                    if let Some(row) = self.rows.iter_mut().find(|r| r[c].is_none()) {
                        row[c] = Some(i);
                    } else {
                        let mut row = [None; 2];
                        row[c] = Some(i);
                        self.rows.push(row);
                    }
                }
            }
            if ui.button("Clear pairs").clicked() {
                self.rows = vec![[None; 2]];
            }
        });

        if old.0 != self.rows || old.1 != self.infer || old.2 != self.flexible {
            self.dismiss_preview();
        }
    }

    fn preview_controls(&mut self, sides: &[Side<'_>; 2], ui: &mut Ui) -> bool {
        let complete = self.ready();
        let mut pin = None;
        ui.horizontal_wrapped(|ui| {
            if self.preview.is_some() {
                if ui.button("Hide preview").clicked() {
                    self.dismiss_preview();
                }
            } else if ui
                .add_enabled(complete, egui::Button::new("Preview fit"))
                .clicked()
            {
                match self.fit(sides[0].mol, sides[1].mol, sides[1].subset) {
                    Ok(f) => {
                        self.error.clear();
                        self.preview = Some(f);
                    }
                    Err(e) => self.error = e,
                }
            }
            if let Some(f) = &self.preview {
                ui.label(format!(
                    "Anchor RMSD {:.3} Å · {} inferred",
                    f.placement.rmsd,
                    f.inferred.len()
                ));
            } else if !complete && self.error.is_empty() {
                ui.label("Pick an atom on each side.");
            }
        });
        if !self.error.is_empty() {
            ui.colored_label(COLOR_AMBER, &self.error);
        }
        if let Some(f) = &self.preview {
            ui.label("Cyan fit over orange reference. Move applies the fit.");
            if !f.inferred.is_empty() {
                ui.collapsing("Inferred pairs", |ui| {
                    ScrollArea::vertical()
                        .id_salt("inferred")
                        .max_height(126.)
                        .show(ui, |ui| {
                            for &(i, j) in &f.inferred {
                                let d = (f.placement.positions[i] - sides[1].mol.atom_posits[j])
                                    .magnitude();
                                ui.horizontal(|ui| {
                                    if ui
                                        .small_button("Pin")
                                        .on_hover_text("Make this pair an explicit anchor.")
                                        .clicked()
                                    {
                                        pin = Some([Some(i), Some(j)]);
                                    }
                                    ui.label(format!(
                                        "{} → {}    {d:.2} Å",
                                        sides[0].label(i),
                                        sides[1].label(j)
                                    ));
                                });
                            }
                        });
                });
            }
        }
        if let Some(pair) = pin {
            self.rows.push(pair);
            self.dismiss_preview();
        }
        if self.rows.len() + self.preview.as_ref().map_or(0, |f| f.inferred.len()) < 3 {
            ui.label("Three noncollinear pairs determine the orientation.");
        }

        self.ready()
    }
}
