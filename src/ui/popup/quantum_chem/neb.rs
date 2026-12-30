//! Product assembly for the NEB input. The scene remains unchanged.

use std::collections::BTreeMap;

use egui::{Button, Color32, RichText, ScrollArea, TextEdit, Ui};
use na_seq::Element;

use super::{
    GeometryFrom,
    forms::{GeometrySources, code_rows_height, geometry_buttons},
    orca::{FormEvent, GeometrySlot},
};
use crate::{
    mol_placement::neb,
    project::qc,
    quantum_chem::{
        atom_order::{AtomOrder, MAX_ATOMS, match_products},
        input_geometry::{geometry_atoms, geometry_elements, reorder_rows, xyz_rows},
        orca::{NebGuide, OrcaParams, OrcaTask},
    },
    ui::{COLOR_ACTION, COLOR_AMBER, misc::corner_resizable_text_edit},
};

/// Isolated water template. Its origin is arbitrary until Arrange is applied.
const WATER: &str = "O 0 0 0\nH 0.9572 0 0\nH -0.239987 0.926627 0";

struct Part {
    name: String,
    rows: String,
    count: usize,
    inputs: qc::Inputs,
    template: bool,
}

#[derive(Default)]
pub(super) struct Products {
    parts: Vec<Part>,
    /// Rows before matching. Restored when changing the selection.
    original: String,
    /// Rows last checked, including any manual edits.
    checked: Option<(String, String)>,
    order: Option<AtomOrder>,
    /// Whether the current order was applied, and whether fragments were moved.
    applied: Option<bool>,
    counts: String,
    difference: String,
    missing_water: bool,
    pub(super) error: Option<&'static str>,
}

impl Products {
    pub(super) fn set(
        &mut self,
        params: &mut OrcaParams,
        rows: String,
        name: String,
        inputs: qc::Inputs,
        append: bool,
    ) {
        if !append {
            self.parts.clear();
        } else if self.parts.is_empty() && !params.neb_product.trim().is_empty() {
            self.parts.push(Part {
                name: "Current XYZ".into(),
                count: geometry_elements(&params.neb_product).len(),
                rows: params.neb_product.clone(),
                inputs: Default::default(),
                template: false,
            });
        }

        self.parts.push(Part {
            name,
            count: geometry_elements(&rows).len(),
            rows,
            inputs,
            template: false,
        });
        self.combine(params);
    }

    fn add_water(&mut self, params: &mut OrcaParams) {
        self.set(
            params,
            WATER.into(),
            "Water".into(),
            Default::default(),
            true,
        );
        if let Some(water) = self.parts.last_mut() {
            water.template = true;
        }
    }

    fn combine(&mut self, params: &mut OrcaParams) {
        self.original = self
            .parts
            .iter()
            .map(|p| p.rows.trim())
            .collect::<Vec<_>>()
            .join("\n");
        params.neb_product.clone_from(&self.original);
        self.applied = None;
        self.checked = None;
    }

    pub(super) fn pending_match(&self) -> bool {
        self.applied.is_none() && self.order.as_ref().is_some_and(|order| order.reorder)
    }

    pub(super) fn name(&self) -> Option<String> {
        if self.parts.is_empty() {
            return None;
        }

        Some(
            self.parts
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>()
                .join(" + "),
        )
    }

    /// The existing source format describes consecutive, unmodified rows only.
    pub(super) fn inputs(&self, rows: &str) -> qc::Inputs {
        match self.parts.as_slice() {
            [p] if p.rows.split_whitespace().eq(rows.split_whitespace()) => p.inputs.clone(),
            _ => Default::default(),
        }
    }

    fn sizes(&self) -> Vec<usize> {
        let mut sizes = Vec::new();
        for p in &self.parts {
            if p.inputs.is_empty() {
                sizes.push(p.count);
            } else {
                sizes.extend(p.inputs.iter().map(|s| s.indices.len()));
            }
        }

        sizes
    }

    pub(super) fn refresh(&mut self, params: &mut OrcaParams, reactant: &[Option<Element>]) {
        if params.task != OrcaTask::Neb {
            return;
        }

        if let Some((r, p)) = &self.checked {
            if r == &params.geometry && p == &params.neb_product {
                return;
            }

            if p != &params.neb_product {
                // Free text overrides the selection, including its fragment boundaries.
                self.parts.clear();
                self.applied = None;
            } else if r != &params.geometry && self.applied.take().is_some() {
                // A new reactant needs its own match from the original product rows.
                params.neb_product.clone_from(&self.original);
            }
        }

        let rows = &params.neb_product;
        if self.applied.is_none() {
            self.original.clone_from(rows);
        }

        self.checked = Some((params.geometry.clone(), rows.clone()));
        self.error = params.neb_error(reactant);
        let product = geometry_elements(rows);
        self.counts = format!(
            "{} reactant atoms · {} product atoms",
            reactant.len(),
            product.len()
        );
        (self.difference, self.missing_water) = difference(reactant, &product);
        params.neb_guide = None;
        if self.applied.is_none() {
            self.order = None;
        }

        if rows.trim().is_empty() || !self.difference.is_empty() {
            return;
        }

        let Some((r, p)) = geometry_atoms(&params.geometry).zip(geometry_atoms(rows)) else {
            // ORCA can accept manually ordered atoms outside our element table.
            return;
        };
        if r.iter()
            .chain(&p)
            .any(|(_, v)| !v.magnitude_squared().is_finite())
        {
            self.error = Some("Both endpoints need finite coordinates.");
            return;
        }

        if self.applied.is_none() {
            let sizes = self.sizes();
            self.order = match_products(&r, &p, &sizes);
            if sizes.len() > 1 && self.order.is_some() && self.error.is_none() {
                self.error = Some("Arrange products or confirm their current positions.");
            }
        }

        // Only use edits for rows that are already paired, including a restored product.xyz.
        if self.error.is_none()
            && let Some(order) = &self.order
            && order.proven
            && (self.applied.is_some() || !order.reorder)
            && let Some(atoms) = neb::reaction_guide(&r, &p, &order.edits)
        {
            params.neb_guide = Some(NebGuide {
                reactant: params.geometry.clone(),
                product: rows.clone(),
                rows: xyz_rows(&atoms),
            });
        }
    }

    fn prepare(&mut self, params: &mut OrcaParams, arrange: bool) {
        let Some(order) = &self.order else {
            return;
        };

        if !self
            .checked
            .as_ref()
            .is_some_and(|(r, p)| r == &params.geometry && p == &params.neb_product)
        {
            return;
        }

        if arrange {
            let Some((r, p)) = geometry_atoms(&params.geometry).zip(geometry_atoms(&self.original))
            else {
                return;
            };
            let atoms = neb::arrange(&r, &p, &self.sizes(), &order.order);
            params.neb_product = xyz_rows(&atoms);
        } else {
            params.neb_product = reorder_rows(&self.original, &order.order);
        }

        self.applied = Some(arrange);
        self.checked = None;
    }

    pub(super) fn ui(
        &mut self,
        params: &mut OrcaParams,
        sources: &GeometrySources,
        event: &mut FormEvent,
        ui: &mut Ui,
    ) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Product geometry").on_hover_text(
                "Include every product, including byproducts. Each row in product.xyz must correspond to the same reactant atom.",
            );
            ui.menu_button(RichText::new("+ Product").color(COLOR_ACTION), |ui| {
                ScrollArea::vertical().max_height(300.).show(ui, |ui| {
                    for (i, mol) in sources.ligands.iter().enumerate() {
                        let label = part_label(&mol.name, mol.atom_count);
                        if ui.button(label).clicked() {
                            event.use_atoms = Some((GeometrySlot::AddProduct, GeometryFrom::Ligand(i)));
                            ui.close();
                        }
                    }

                    if let Some(mol) = &sources.active {
                        if ui.button(format!("Active · {}", mol.name)).clicked() {
                            event.use_atoms = Some((GeometrySlot::AddProduct, GeometryFrom::Active));
                            ui.close();
                        }
                    }
                    if ui.button("Add XYZ file").clicked() {
                        event.pick_from_disk = Some(GeometrySlot::AddProduct);
                        ui.close();
                    }
                });
            });
            ui.menu_button("Replace from", |ui| {
                ui.vertical(|ui| {
                    if let Some(from) = geometry_buttons(sources, ui) {
                        event.use_atoms = Some((GeometrySlot::Product, from));
                        ui.close();
                    }
                });
            });
            if ui
                .button("Choose XYZ")
                .on_hover_text("Replace all products with one XYZ file.")
                .clicked()
            {
                event.pick_from_disk = Some(GeometrySlot::Product);
            }
        });

        let mut remove = None;
        for (i, part) in self.parts.iter().enumerate() {
            ui.push_id(i, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("Remove").clicked() {
                        remove = Some(i);
                    }
                    ui.label(part_label(&part.name, part.count));
                });
            });
        }
        if let Some(i) = remove {
            self.parts.remove(i);
            self.combine(params);
            return;
        }

        if params.neb_product.trim().is_empty() {
            ui.label("Add every product, including any byproducts.");
        } else {
            ui.small(&self.counts);
            if !self.difference.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(COLOR_AMBER, &self.difference);
                    if self.missing_water
                        && ui
                            .button(RichText::new("Add water").color(COLOR_ACTION))
                            .on_hover_text("Include one water molecule in the product XYZ only.")
                            .clicked()
                    {
                        self.add_water(params);
                    }
                });
            } else {
                self.actions(params, ui);
                if let Some(order) = &self.order {
                    ui.collapsing("Review atom mapping", |ui| self.review(params, order, ui));
                }
            }
        }

        let editor = TextEdit::multiline(&mut params.neb_product)
            .code_editor()
            .hint_text("Element, then x, y, z in Å, one atom per row")
            .desired_rows(3)
            .desired_width(f32::INFINITY);
        let id = ui.make_persistent_id("orca_neb_product");
        let shrink = matches!(
            event.use_atoms,
            Some((GeometrySlot::Product | GeometrySlot::AddProduct, _))
        )
        .then(|| code_rows_height(2, ui));
        corner_resizable_text_edit(ui, id, editor, 150., shrink);
    }

    fn review(&self, params: &OrcaParams, order: &AtomOrder, ui: &mut Ui) {
        let elements = geometry_elements(&params.geometry);
        if elements.len() != order.order.len() {
            return;
        }

        let guide = params.guide_rows().and_then(geometry_atoms);
        ui.small("XYZ rows start at 1. Bonds are inferred from distances.");
        for &(i, j, form) in &order.edits {
            let action = if form { "Form" } else { "Break" };
            let mut description = format!(
                "{action}  {} – {}",
                atom_label(&elements, i),
                atom_label(&elements, j)
            );
            if let Some(atoms) = &guide {
                let distance = (atoms[i].1 - atoms[j].1).magnitude();
                description.push_str(&format!(" · guide {distance:.2} Å"));
            }

            ui.label(description);
        }

        ui.separator();
        ScrollArea::vertical().max_height(155.).show(ui, |ui| {
            for (i, &row) in order.order.iter().enumerate() {
                let mut j = row;
                let mut source = format!("Product row {}", row + 1);
                for part in &self.parts {
                    if j < part.count {
                        source = format!("{} · row {}", part.name, j + 1);
                        break;
                    }
                    j -= part.count;
                }

                ui.label(format!("{} ← {source}", atom_label(&elements, i)));
            }
        });
    }

    fn actions(&mut self, params: &mut OrcaParams, ui: &mut Ui) {
        if self.order.as_ref().is_some_and(|order| !order.proven) {
            ui.colored_label(
                COLOR_AMBER,
                "Matching stopped at the search limit. Review the proposed order.",
            );
        }

        if let Some(arranged) = self.applied {
            ui.horizontal_wrapped(|ui| {
                let status = if arranged {
                    "Arranged and matched"
                } else {
                    "Atom order matched"
                };
                ui.colored_label(Color32::GREEN, status);
                if ui.button("Undo").clicked() {
                    params.neb_product.clone_from(&self.original);
                    self.applied = None;
                    self.checked = None;
                }
            });
            if arranged && !params.neb_preopt {
                ui.small("Rigid placement only. Pre-optimize ends to relax both geometries.");
            }

            return;
        }

        let Some(order) = &self.order else {
            if let Some(message) = self.error {
                ui.colored_label(COLOR_AMBER, message);
            }
            if geometry_elements(&params.neb_product).len() > MAX_ATOMS {
                ui.label(format!(
                    "Automatic matching supports up to {MAX_ATOMS} atoms. Check the row order manually."
                ));
            } else if self.error.is_none() {
                ui.colored_label(COLOR_AMBER, "Automatic matching needs known elements and Cartesian coordinates. Check the row order manually.");
            }

            return;
        };

        let multiple = self.sizes().len() > 1;
        let label = format!("{} bonds form or break", order.changes);
        if order.reorder || multiple {
            ui.label(format!("Proposed match · {label}"));
            if !order.reversed_sites.is_empty() {
                let elements = geometry_elements(&params.geometry);
                let rows = order
                    .reversed_sites
                    .iter()
                    .map(|&i| atom_label(&elements, i))
                    .collect::<Vec<_>>()
                    .join(", ");
                ui.colored_label(
                    COLOR_AMBER,
                    format!("Hydrogens switch sides at {rows}. Apply the proposed match to correct this."),
                );
            }
            if let Some(n) = order.listed_changes.filter(|&n| n > order.changes) {
                ui.colored_label(COLOR_AMBER, format!("Current rows imply {n} bond changes."));
            }
            let mut action = None;
            ui.horizontal_wrapped(|ui| {
                if multiple
                    && ui
                        .button(RichText::new("Arrange and match atoms").color(COLOR_ACTION))
                        .on_hover_text(
                            "Fit each product to the reactant and move fragments clear of clashes. \
                             Only the calculation's XYZ rows and positions change.",
                        )
                        .clicked()
                {
                    action = Some(true);
                }

                let text = if multiple {
                    "Keep positions and match"
                } else {
                    "Reorder product atoms"
                };
                if !self.parts.iter().any(|p| p.template)
                    && ui
                        .add(Button::new(text))
                        .on_hover_text(
                            "Reorder XYZ rows only. Coordinates and molecule serial numbers stay the same.",
                        )
                        .clicked()
                {
                    action = Some(false);
                }
            });

            if let Some(arrange) = action {
                self.prepare(params, arrange);
            }
        } else {
            ui.label(format!("Matching rows · {label}"));
        }
    }
}

fn atom_label(elements: &[Option<Element>], i: usize) -> String {
    let symbol = elements
        .get(i)
        .copied()
        .flatten()
        .map_or_else(|| "?".to_owned(), Element::to_letter);

    format!("{symbol}{}", i + 1)
}

fn part_label(name: &str, count: usize) -> String {
    let unit = if count == 1 { "atom" } else { "atoms" };

    format!("{name} · {count} {unit}")
}

/// Positive counts are missing from the product. Negative counts are extra.
fn difference(reactant: &[Option<Element>], product: &[Option<Element>]) -> (String, bool) {
    let mut delta = BTreeMap::new();
    for (atoms, sign) in [(reactant, 1_i32), (product, -1)] {
        for el in atoms {
            let symbol = el.map_or_else(|| "?".to_owned(), Element::to_letter);
            *delta.entry(symbol).or_insert(0_i32) += sign;
        }
    }

    delta.retain(|_, n| *n != 0);
    let missing_water = reactant.len() <= MAX_ATOMS
        && reactant.iter().all(Option::is_some)
        && delta.len() == 2
        && delta.get("H") == Some(&2)
        && delta.get("O") == Some(&1);

    let mut messages = Vec::new();
    for (label, sign) in [("Missing", 1), ("Extra", -1)] {
        let mut formula = String::new();
        for (el, n) in &delta {
            let count = n * sign;
            if count > 0 {
                formula.push_str(el);
                if count > 1 {
                    formula.push_str(&count.to_string());
                }
            }
        }
        if !formula.is_empty() {
            messages.push(format!("{label} {formula}"));
        }
    }

    (messages.join(" · "), missing_water)
}
