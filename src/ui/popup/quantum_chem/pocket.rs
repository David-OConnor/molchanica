//! Guided setup and review of a local pocket reaction.

mod catalytic;
mod complex;
mod hetero;
pub(in crate::ui::popup) mod progress;
mod reactants;
mod regions;
mod results;
mod sterics;

use std::{
    collections::{BTreeSet, HashMap},
    path::PathBuf,
    sync::Arc,
};

use egui::{
    ComboBox, DragValue, Label, RichText, Sense, Ui,
    collapsing_header::{CollapsingState, paint_default_icon},
};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::MolType;
use na_seq::Element;

use super::{MolRef, capture_geometry, electronic, mol_name, orca, qmmm};
use crate::{
    external_tools::Tool,
    file_io::FileDialog,
    quantum_chem::{
        atom_order,
        orca::{MAX_SCAN_COORDS, OrcaParams},
        pocket::{
            self, BondRule, Change, Method, Model, Prepared, Report, Request, Settings, Site, Until,
        },
    },
    selection::Selection,
    state::State,
    ui::{COLOR_ACTION, COLOR_ACTIVE, COLOR_AMBER, COLOR_HIGHLIGHT, ROW_SPACING},
    util::RedrawFlags,
};

fn section_header(ui: &mut Ui, title: &str, row: impl FnOnce(&mut Ui, bool)) -> bool {
    let id = ui.make_persistent_id(("pocket_section", title));
    let mut section = CollapsingState::load_with_default_open(ui.ctx(), id, true);

    ui.horizontal_wrapped(|ui| {
        section.show_toggle_button(ui, paint_default_icon);

        let label = Label::new(RichText::new(title).strong()).sense(Sense::click());
        if ui.add(label).clicked() {
            section.toggle(ui);
        }

        row(ui, section.is_open());
    });

    section.store(ui.ctx());

    section.is_open()
}

/// Prepared reaction, atom mapping and input preview for review before a run.
struct Review {
    prepared: Prepared,
    model: Model,
    preview: String,
    mm_charge: Option<f64>,
}

/// Outcome of comparing reactants and products to identify bond changes.
enum Comparison {
    Applied(usize),
    Choose(Vec<Suggestion>),
    Error(String),
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Role {
    #[default]
    Scan,
    Expected,
    Permitted,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Self::Scan => "Scan",
            Self::Expected => "Expected",
            Self::Permitted => "Permitted",
        }
    }

    fn picker(&mut self, ui: &mut Ui, can_scan: bool) {
        ComboBox::from_id_salt("bond_role")
            .width(88.)
            .selected_text(self.name())
            .show_ui(ui, |ui| {
                for role in [Self::Scan, Self::Expected, Self::Permitted] {
                    ui.add_enabled_ui(role != Self::Scan || can_scan || *self == role, |ui| {
                        ui.selectable_value(self, role, role.name());
                    })
                    .response
                    .on_disabled_hover_text("Three distances are already scanned.");
                }
            });
    }
}

/// A proposed bond change with matching atoms and distances in the reactants and products.
struct Suggestion {
    reactant: [Site; 2],
    product: [Site; 2],
    forming: bool,
    start: f64,
    product_distance: Option<f64>,
    selected: bool,
    role: Role,
}

impl Suggestion {
    fn into_draft(self, state: &State, reactants: &[usize], coupled: bool) -> ChangeDraft {
        let mut target = self.product_distance;

        // Limit distant heavy-atom contacts only when the chosen step also forms a bond.
        if coupled
            && !self.forming
            && let Some(d) = target
            && let [Some(x), Some(y)] = self.reactant.map(|s| site_element(state, reactants, s))
            && [x, y]
                .iter()
                .all(|e| *e != Element::Hydrogen && e.covalent_radius() > 0.)
        {
            let limit = 2. * (x.covalent_radius() + y.covalent_radius());
            if d > limit {
                target = Some(crate::quantum_chem::orca::round_to(limit, 2));
            }
        }

        ChangeDraft {
            pair: self.reactant.map(Some),
            role: self.role,
            forming: self.forming,
            end: target.map(|d| d.to_string()).unwrap_or_default(),
            product_distance: self.product_distance,
        }
    }
}

/// Atom picks and distances can be incomplete until review.
#[derive(Default)]
struct ChangeDraft {
    role: Role,
    pair: [Option<Site>; 2],
    forming: bool,
    end: String,
    product_distance: Option<f64>,
}

impl From<Change> for ChangeDraft {
    fn from(change: Change) -> Self {
        Self {
            role: Role::Scan,
            pair: change.pair.map(Some),
            forming: change.forming,
            end: change.end.to_string(),
            product_distance: None,
        }
    }
}

impl From<BondRule> for ChangeDraft {
    fn from(rule: BondRule) -> Self {
        Self {
            role: if rule.required {
                Role::Expected
            } else {
                Role::Permitted
            },
            pair: rule.pair.map(Some),
            forming: rule.forming,
            ..Default::default()
        }
    }
}

impl ChangeDraft {
    fn estimate(&self, state: &State, ligands: &[usize]) -> Option<f64> {
        let [Some(a), Some(b)] = self.pair else {
            return None;
        };

        if a == b {
            return None;
        }

        let radius = |site| {
            let el = site_element(state, ligands, site)?;
            let r = if self.forming {
                el.covalent_radius()
            } else {
                f64::from(el.vdw_radius())
            };

            (r > 0.).then_some(r)
        };

        Some(crate::quantum_chem::orca::round_to(
            radius(a)? + radius(b)?,
            2,
        ))
    }

    fn scan_target(&mut self, state: &State, ligands: &[usize], ui: &mut Ui) {
        ui.label("Scan to");
        ui.add(
            egui::TextEdit::singleline(&mut self.end)
                .desired_width(58.)
                .hint_text("Target"),
        );
        ui.label("Å");
        if let Some(d) = self.product_distance
            && self.end.parse::<f64>().ok() != Some(d)
            && ui.small_button(format!("Use product {d:.3} Å"))
                .on_hover_text("Use the measured product distance. Coupled scans initially limit heavy-atom breaking distances to twice the sum of covalent radii.")
                .clicked()
        {
            self.end = d.to_string();
        }

        if self.end.is_empty()
            && let Some(d) = self.estimate(state, ligands)
        {
            let source = if self.forming {
                "Sum of covalent radii. Review the target."
            } else {
                "Sum of van der Waals radii. Review the target."
            };
            if ui
                .small_button(format!("Use {d:.2} Å"))
                .on_hover_text(source)
                .clicked()
            {
                self.end = d.to_string();
            }
        }
    }

    fn sites(&self) -> Result<[Site; 2], String> {
        let [Some(a), Some(b)] = self.pair else {
            return Err("Choose both atoms for each bond change.".into());
        };

        Ok([a, b])
    }

    fn resolve(&self) -> Result<Change, String> {
        let [a, b] = self.sites()?;
        let end = self
            .end
            .trim()
            .parse()
            .map_err(|_| "Enter a target distance in Å for each change.")?;

        Ok(Change {
            pair: [a, b],
            forming: self.forming,
            end,
        })
    }
}

/// Tracks charge and spin values entered by hand so automatic estimates preserve them.
#[derive(Default)]
struct ManualFields {
    reactants: bool,
    qm: bool,
    spin: bool,
}

/// State for setting up a pocket reaction, reviewing inputs and comparing results.
#[derive(Default)]
pub(in crate::ui::popup) struct Window {
    pub visible: bool,
    run_name: String,
    protein: usize,
    ligands: Vec<usize>,
    products: Vec<usize>,
    comparison: Option<Comparison>,
    placement: complex::Placement,
    positioning: reactants::Controls,
    hetero_search: String,
    sterics: crate::ui::popup::sterics::Panel,
    catalytic: catalytic::Controls,
    initialized: bool,
    settings: Settings,
    method_form: Option<Box<OrcaParams>>,
    manual_electronic: ManualFields,
    changes: Vec<ChangeDraft>,
    seed: Option<PathBuf>,
    use_reference: bool,
    review: Option<Review>,
    report: Option<Arc<Report>>,
    reference: Option<Arc<Report>>,
    results: results::Controls,
    frame: usize,
    dialog: Option<FileDialog>,
    picking_seed: bool,
    message: String,
    filter: String,
    stepwise: bool,
    animate: bool,
    rotation: f32,
    recent: Option<Vec<(PathBuf, String)>>,
}

impl Window {
    fn clear_reaction(&mut self) {
        self.settings = Settings {
            cores: self.settings.cores,
            water: self.settings.water,
            included_hetero: std::mem::take(&mut self.settings.included_hetero),
            ..Default::default()
        };
        self.method_form = None;
        self.manual_electronic = ManualFields::default();
        self.changes.clear();
        self.positioning = Default::default();
        self.products.clear();
        self.comparison = None;
        self.seed = None;
        self.use_reference = false;
        self.message.clear();
    }

    /// Keep the draft's chain/number keys. Saved runs and their geometries stay independent.
    pub(in crate::ui::popup) fn substitution(&mut self, source: usize, copy: usize) {
        if !self.initialized
            || self.protein != source
            || self.report.is_some()
            || self.settings.water
        {
            return;
        }

        self.protein = copy;
        self.review = None;
        self.seed = None;
        self.use_reference = false;
        self.picking_seed = false;
        self.dialog = None;
        self.manual_electronic.qm = false;
        self.catalytic = Default::default();
        self.placement.clear_target();
        self.sterics = Default::default();
        self.message.clear();
    }

    pub fn use_scene(&mut self) {
        self.run_name.clear();
        self.catalytic.search.clear();
        self.hetero_search.clear();
        self.settings.included_hetero.clear();
        self.placement = complex::Placement::default();
        self.sterics = Default::default();
        self.visible = true;
        self.report = None;
        self.review = None;
        self.initialized = false;
        self.clear_reaction();
    }

    pub fn open_from_design(&mut self, pair: Option<(usize, usize)>, threads: &HashMap<Tool, u32>) {
        self.visible = true;
        let Some((protein, ligand)) = pair else {
            return;
        };

        if self.initialized
            && !self.settings.water
            && self.protein == protein
            && self.ligands == [ligand]
        {
            return;
        }

        self.use_scene();
        self.settings.water = false;
        self.protein = protein;
        self.ligands = vec![ligand];
        self.filter.clear();
        self.init_threads(threads);
        self.initialized = true;
    }

    pub fn finished(&mut self, report: Box<Report>) {
        self.review = None;
        self.frame = report
            .frame
            .or_else(|| report.observations.jumps.first().map(|j| j.frame))
            .unwrap_or(2);
        self.animate = false;
        self.report = Some(report.into());
        self.results.export = None;
        self.message.clear();
    }

    fn init(&mut self, state: &State) {
        if self.initialized {
            return;
        }

        if let Some((MolType::Peptide, i)) = state.volatile.active_mol {
            self.protein = i;
        }

        if let Some((MolType::Ligand, i)) = state.volatile.active_mol {
            self.ligands = vec![i];
        } else if self.ligands.is_empty() && state.ligands.len() == 1 {
            self.ligands.push(0);
        }

        self.init_threads(&state.to_save.quantum_threads);
        self.initialized = true;
    }

    fn init_threads(&mut self, threads: &HashMap<Tool, u32>) {
        self.settings.cores = threads
            .get(&Tool::Orca)
            .copied()
            .unwrap_or_else(crate::quantum_chem::default_threads);
    }

    fn mols<'a>(&self, state: &'a State) -> Result<Vec<MolRef<'a>>, String> {
        let mut mols = Vec::new();
        if !self.settings.water {
            let p = state
                .peptides
                .get(self.protein)
                .ok_or("Choose a protein.")?;
            if !complex::has_visible_protein(p) {
                return Err("Show at least one protein chain.".into());
            }

            mols.push((MolType::Peptide, self.protein, &p.common));
        }

        if self.ligands.is_empty() {
            return Err("Choose a posed reactant.".into());
        }

        for &i in &self.ligands {
            let mol = &state
                .ligands
                .get(i)
                .ok_or("Choose the reactants again.")?
                .common;
            if mol.is_2d
                || mol.atoms.is_empty()
                || mol.atom_posits.len() != mol.atoms.len()
                || mol
                    .atom_posits
                    .iter()
                    .any(|p| !p.magnitude_squared().is_finite())
            {
                return Err(format!("{} needs a complete 3D pose.", mol.ident));
            }

            mols.push((MolType::Ligand, i, mol));
        }

        Ok(mols)
    }

    fn prepare(&self, state: &State) -> Result<Review, String> {
        let mols = self.mols(state)?;
        let mut settings = self.settings.clone();
        settings.changes.clear();
        settings.connectivity.clear();
        for c in &self.changes {
            if c.role == Role::Scan {
                settings.changes.push(c.resolve()?);
            } else {
                settings.connectivity.push(BondRule {
                    pair: c.sites()?,
                    forming: c.forming,
                    required: c.role == Role::Expected,
                });
            }
        }

        let mut g = capture_geometry(state, mols)?;
        if settings.water {
            settings.included_hetero.clear();
        } else {
            hetero::apply(&mut settings, &mut g.inputs)?;
        }

        let model = Model::build(&g.inputs, &settings).map_err(|e| e.to_string())?;
        let force_field = if self.settings.water {
            None
        } else {
            Some(qmmm::prepare_molecules(
                state,
                g.inputs.iter().map(|src| (src.as_ref(), &src.indices)),
            )?)
        };

        let mm_charge = force_field
            .as_deref()
            .map(|ff| model.partial_charge(ff))
            .transpose()
            .map_err(|e| e.to_string())?;

        let seed = if self.use_reference {
            Some(
                self.reference
                    .as_ref()
                    .ok_or("Select a reference first.")?
                    .ligand_seed(&model, &settings)?,
            )
        } else {
            self.seed.clone().map(pocket::Seed::Full)
        };

        let prepared = Prepared {
            inputs: g.inputs,
            settings,
            force_field,
            name: match self.run_name.trim() {
                "" => g.name,
                name => format!("{name} · {}", g.name),
            },
            seed,
        };

        let preview = pocket::preview(&prepared, &model).map_err(|e| e.to_string())?;

        Ok(Review {
            prepared,
            model,
            preview,
            mm_charge,
        })
    }

    fn suggest_changes(&mut self, state: &State, ui: &mut Ui) {
        if self.ligands.is_empty() {
            ui.weak("Choose the reactants in Complex first.");
            return;
        }

        let previous = self.products.clone();
        ligand_list(ui, state, &mut self.products);
        if previous != self.products {
            self.comparison = None;
            for change in &mut self.changes {
                change.product_distance = None;
            }
        }

        if self.products.is_empty() {
            ui.weak("Select one or more products to suggest Break and Form rows.");
            return;
        }

        let mut counts = std::collections::HashMap::<Element, [usize; 2]>::new();
        for (side, molecules) in [&self.ligands, &self.products].into_iter().enumerate() {
            for &i in molecules {
                for a in &state.ligands[i].common.atoms {
                    counts.entry(a.element).or_default()[side] += 1;
                }
            }
        }

        let [reactant_h, product_h] = counts.remove(&Element::Hydrogen).unwrap_or_default();
        let mut mismatches = counts
            .iter()
            .filter(|(_, [r, p])| r != p)
            .map(|(el, [r, p])| format!("{} {r} -> {p}", el.to_letter()))
            .collect::<Vec<_>>();

        if !mismatches.is_empty() {
            mismatches.sort();
            ui.colored_label(COLOR_AMBER, format!(
                "Element counts differ (reactants -> products): {}. Check the selected molecules.",
                mismatches.join(", ")
            ));
            return;
        }

        let heavy_only = reactant_h != product_h;
        let label = if heavy_only {
            ui.colored_label(COLOR_AMBER, format!(
                "Explicit hydrogens differ ({reactant_h} in reactants, {product_h} in products). \
                 Check protonation. Heavy-atom comparison skips H transfers."
            ));

            "Compare heavy atoms only"
        } else {
            "Infer bonds from product"
        };

        if ui
            .button(RichText::new(label).color(COLOR_HIGHLIGHT))
            .on_hover_text(
                "Match atoms and suggest scan rows. If there are too many, choose a subset first.",
            )
            .clicked()
        {
            self.message.clear();

            match propose(state, &self.ligands, &self.products, heavy_only) {
                Ok(changes) if changes.len() > MAX_SCAN_COORDS => {
                    self.comparison = Some(Comparison::Choose(changes));
                }
                Ok(changes) => self.apply_suggestions(state, changes),
                Err(message) => self.comparison = Some(Comparison::Error(message)),
            }
        }

        match &self.comparison {
            Some(Comparison::Applied(n)) => {
                let noun = if *n == 1 { "change" } else { "changes" };
                ui.colored_label(COLOR_ACTIVE, format!(
                    "Suggested {n} bond {noun}. Review the atom pairs and target distances below."
                ));
            }
            Some(Comparison::Error(message)) => {
                ui.colored_label(COLOR_AMBER, message);
            }
            _ => (),
        }
    }

    fn apply_suggestions(&mut self, state: &State, changes: Vec<Suggestion>) {
        let coupled = changes.iter().any(|c| c.forming && c.role == Role::Scan);

        self.changes = changes
            .into_iter()
            .map(|c| c.into_draft(state, &self.ligands, coupled))
            .collect();
        self.comparison = Some(Comparison::Applied(self.changes.len()));
    }

    fn choose_changes(&mut self, state: &State, ui: &mut Ui) {
        let Some(Comparison::Choose(changes)) = &mut self.comparison else {
            return;
        };

        ui.label(format!(
            "Found {} changes. Select 1–{MAX_SCAN_COORDS} distances to scan and any additional endpoint rules.",
            changes.len()
        ));

        let pair = |sites: [Site; 2], molecules: &[usize]| {
            let [a, b] = sites.map(|site| site_name(state, molecules, site, molecules.len() > 1));

            format!("{a} – {b}")
        };

        let mut count = changes
            .iter()
            .filter(|c| c.selected && c.role == Role::Scan)
            .count();
        egui::ScrollArea::both()
            .id_salt("bond_suggestions")
            .max_height(240.)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                egui::Grid::new("bond_choices")
                    .striped(true)
                    .show(ui, |ui| {
                        ui.strong("Change");
                        ui.strong("Role");
                        ui.strong("Reactant atoms");
                        ui.strong("Start").on_hover_text(
                            "Distance when the atoms were matched, before relaxation.",
                        );
                        ui.strong("Product atoms").on_hover_text(
                            "The number before · is the product number shown above.",
                        );
                        ui.strong("Product distance");
                        ui.end_row();

                        for (i, c) in changes.iter_mut().enumerate() {
                            let action = if c.forming { "Form" } else { "Break" };
                            let used_scan = c.selected && c.role == Role::Scan;
                            if ui.checkbox(&mut c.selected, action).changed()
                                && c.selected
                                && c.role == Role::Scan
                                && count == MAX_SCAN_COORDS
                            {
                                c.role = Role::Expected;
                            }
                            ui.push_id(i, |ui| {
                                c.role.picker(ui, count < MAX_SCAN_COORDS);
                            });

                            count -= usize::from(used_scan);
                            count += usize::from(c.selected && c.role == Role::Scan);

                            ui.label(pair(c.reactant, &self.ligands));
                            ui.label(format!("{:.3} Å", c.start));
                            ui.label(pair(c.product, &self.products));
                            if let Some(d) = c.product_distance {
                                ui.label(format!("{d:.3} Å"));
                            } else if c.product[0].ligand != c.product[1].ligand {
                                ui.weak("Separate products");
                            } else {
                                ui.weak("Unavailable");
                            }
                            ui.end_row();
                        }
                    });
            });

        let picks = changes
            .iter()
            .filter(|c| c.selected && c.role != Role::Permitted)
            .map(|c| (c.forming, c.reactant.map(Some)));
        if let Some([released, attached]) = different_hydrogens(state, &self.ligands, picks) {
            let name = |site| site_name(state, &self.ligands, site, self.ligands.len() > 1);
            ui.colored_label(
                COLOR_AMBER,
                format!(
                    "Break uses {} and Form uses {}. For one H transfer, match them in the editor.",
                    name(released),
                    name(attached)
                ),
            );
        }

        let (apply, cancel) = ui
            .horizontal_wrapped(|ui| {
                ui.label(format!("{count} / {MAX_SCAN_COORDS} scan coordinates"));
                let label = if self.changes.is_empty() {
                    "Use selected changes"
                } else {
                    "Replace rows with selection"
                };

                let apply = ui
                    .add_enabled(
                        count > 0,
                        egui::Button::new(RichText::new(label).color(COLOR_ACTION)),
                    )
                    .clicked();

                (apply, ui.button("Cancel").clicked())
            })
            .inner;

        if apply {
            changes.retain(|c| c.selected);
            let selected = std::mem::take(changes);
            self.apply_suggestions(state, selected);
        } else if cancel {
            self.comparison = None;
        }
    }

    fn check_hydrogen_transfer(&mut self, state: &State, ui: &mut Ui) {
        let pairs = self
            .changes
            .iter()
            .filter(|c| c.role != Role::Permitted)
            .map(|c| (c.forming, c.pair));
        let Some([released, attached]) = different_hydrogens(state, &self.ligands, pairs) else {
            return;
        };

        let name = |site| site_name(state, &self.ligands, site, self.ligands.len() > 1);
        let use_released = ui
            .horizontal_wrapped(|ui| {
                ui.colored_label(
                    COLOR_AMBER,
                    format!(
                        "Break uses {} and Form uses {}. Transferring one hydrogen?",
                        name(released),
                        name(attached)
                    ),
                );

                ui.small_button(format!("Use {} for Form", name(released)))
                    .on_hover_text(
                        "Use the released H in both rows. Clears both H targets for review.",
                    )
                    .clicked()
            })
            .inner;

        if use_released {
            for c in self
                .changes
                .iter_mut()
                .filter(|c| c.role != Role::Permitted)
            {
                if let Some(i) = c.pair.iter().position(|&s| s == Some(attached)) {
                    c.pair[i] = Some(released);
                }

                if c.pair.contains(&Some(released)) {
                    c.product_distance = None;
                    c.end.clear();
                }
            }

            self.comparison = None;
        }
    }

    fn changes(&mut self, state: &State, ui: &mut Ui) {
        if !section_header(ui, "3   Bonds: Breaking and forming", |ui, open| {
            if open && ui.button("Clear").clicked() {
                self.clear_reaction();
            }

            if matches!(self.comparison, Some(Comparison::Choose(_))) {
                ui.colored_label(COLOR_AMBER, "Choose bond changes for this step");
                return;
            }

            let mut bonds = Vec::new();
            for change in &self.changes {
                let [Some(a), Some(b)] = change.pair else {
                    continue;
                };

                let name = |site| site_name(state, &self.ligands, site, self.ligands.len() > 1);
                let action = if change.forming { "Form" } else { "Break" };
                bonds.push(format!(
                    "{} – {} ({} · {action})",
                    name(a),
                    name(b),
                    change.role.name()
                ));
            }

            let count = bonds.len();
            if count > 0 {
                let unit = if count == 1 { "bond" } else { "bonds" };
                ui.colored_label(
                    COLOR_ACTIVE,
                    format!("{count} {unit}: {}", bonds.join(", ")),
                );
            }

            if count < self.changes.len() {
                ui.colored_label(COLOR_AMBER, "Incomplete atom selection");
            }
        }) {
            return;
        }

        ui.label("Scan drives up to three distances together. Other rows only check connectivity.");
        ui.weak("Expected changes must occur only on the product side. Permitted changes are optional on either side.");
        egui::CollapsingHeader::new("Suggest changes from product molecules")
            .default_open(true)
            .show(ui, |ui| self.suggest_changes(state, ui));
        ui.add_space(ROW_SPACING);

        if matches!(self.comparison, Some(Comparison::Choose(_))) {
            self.choose_changes(state, ui);
            return;
        }

        let mut scans = self.changes.iter().filter(|c| c.role == Role::Scan).count();
        let picked = selected_sites(state, &self.ligands);
        let mut remove = None;
        for (i, c) in self.changes.iter_mut().enumerate() {
            ui.push_id(i, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let previous = (c.pair, c.forming);
                    let was_scan = c.role == Role::Scan;
                    c.role.picker(ui, scans < MAX_SCAN_COORDS);
                    scans -= usize::from(was_scan);
                    scans += usize::from(c.role == Role::Scan);
                    ui.selectable_value(&mut c.forming, false, "Break");
                    ui.selectable_value(&mut c.forming, true, "Form");
                    for (j, site) in c.pair.iter_mut().enumerate() {
                        ui.push_id(j, |ui| {
                            atom_picker(ui, state, &self.ligands, site);

                            if picked.len() == 1
                                && ui
                                    .small_button("Pick")
                                    .on_hover_text("Use the selected scene atom.")
                                    .clicked()
                            {
                                *site = Some(picked[0]);
                            }
                        });
                    }

                    if previous != (c.pair, c.forming) {
                        c.end.clear();
                        c.product_distance = None;
                        self.comparison = None;
                    }

                    if c.role == Role::Scan {
                        c.scan_target(state, &self.ligands, ui);
                    }

                    if ui.small_button("Remove").clicked() {
                        remove = Some(i);
                    }
                });
            });
        }

        if let Some(i) = remove {
            self.changes.remove(i);
            self.comparison = None;
        }

        self.check_hydrogen_transfer(state, ui);

        ui.horizontal_wrapped(|ui| {
            ui.weak(format!("{scans}/{MAX_SCAN_COORDS} scanned"));
            for (forming, label) in [(false, "+ Break bond"), (true, "+ Form bond")] {
                if ui.button(label).clicked() {
                    self.comparison = None;
                    let pair = match picked.as_slice() {
                        [a, b] => [Some(*a), Some(*b)],
                        [a] => [Some(*a), None],
                        _ => [None, None],
                    };

                    self.changes.push(ChangeDraft {
                        role: if scans < MAX_SCAN_COORDS {
                            Role::Scan
                        } else {
                            Role::Expected
                        },
                        pair,
                        forming,
                        ..Default::default()
                    });
                }
            }

            ui.weak("Select a bond or two atoms first, or use the atom menus.");
        });

        ui.horizontal_wrapped(|ui| {
            if self.reference.is_some()
                && ui
                    .selectable_label(self.use_reference, "Fit reference TS")
                    .on_hover_text("Fit the reference ligand to the relaxed pose and refine.")
                    .clicked()
            {
                self.use_reference = !self.use_reference;
                self.seed = None;
            }

            if ui
                .button("Use TS guess…")
                .on_hover_text("Full XYZ with matching order and fixed atoms.")
                .clicked()
            {
                self.picking_seed = true;
                self.dialog.get_or_insert_with(FileDialog::new).pick_file();
            }

            if self.use_reference {
                ui.weak("Skip scan");
            } else if let Some(path) = &self.seed {
                ui.label(path.display().to_string());
                if ui.button("Use scan").clicked() {
                    self.seed = None;
                }
            } else {
                ui.add(
                    DragValue::new(&mut self.settings.steps)
                        .range(3..=200)
                        .suffix(" scan points"),
                ).on_hover_text("Total number of optimized geometries, including both endpoints. More points give a finer scan and take longer.");
            }
        });
    }

    fn electronic_state(&mut self, state: &State, site: Option<&regions::RegionData>, ui: &mut Ui) {
        let s = &mut self.settings;
        let ligand = electronic::ligands(self.ligands.iter().map(|&i| &state.ligands[i].common));
        let has_side = !s.water && !s.quantum.is_empty();
        let side = if has_side {
            site.and_then(|data| {
                let p = state.peptides.get(self.protein)?;
                s.quantum
                    .iter()
                    .try_fold(electronic::Estimate::default(), |sum, key| {
                        let r = data.list.iter().find(|r| &r.key == key)?;

                        Some(sum.add(electronic::side_chain(p, &data.indices, r)?))
                    })
            })
        } else {
            Some(electronic::Estimate::default())
        };
        let qm = ligand.zip(side).map(|(l, r)| l.add(r));
        let manual = &mut self.manual_electronic;

        ui.horizontal_wrapped(|ui| {
            if !manual.reactants {
                s.ligand_charge = ligand.map_or(0, |l| l.charge);
            }

            ui.label("Reactants’ total charge")
                .on_hover_text("Sum of the reactant ligands’ formal charges. Excludes the protein.");
            manual.reactants |= ui.add(DragValue::new(&mut s.ligand_charge).range(-100..=100)).changed();
            if has_side {
                if !manual.qm {
                    s.charge = if ligand.is_some() || manual.reactants {
                        side.map_or(0, |r| s.ligand_charge + r.charge)
                    } else {
                        0
                    };
                }

                ui.label("QM charge").on_hover_text("ORCA uses this charge for the ligands and selected QM side chains together.");
                manual.qm |= ui.add(DragValue::new(&mut s.charge).range(-100..=100)).changed();
            }

            if !manual.spin {
                s.multiplicity = qm.map_or(1, |q| q.lowest_spin(s.qm_charge()));
            }

            ui.label("Spin multiplicity").on_hover_text("Lowest multiplicity consistent with the electron count, including link hydrogens. Check open shells.");
            manual.spin |= ui.add(DragValue::new(&mut s.multiplicity).range(1..=30)).changed();

            if qm.is_some() && (manual.reactants || manual.qm || manual.spin)
                && ui.small_button("Use estimates").clicked() {
                *manual = ManualFields::default();
            }
        });

        if self.ligands.is_empty() {
            return;
        }

        if let (Some(l), Some(r), Some(q)) = (ligand, side, qm) {
            let mut text = format!("Estimated reactants {:+}", l.charge);
            if has_side {
                text.push_str(&format!(
                    " · QM side chains {:+} · QM {:+}",
                    r.charge, q.charge
                ));
            }
            text.push_str(&format!(
                " · lowest multiplicity {}",
                q.lowest_spin(q.charge)
            ));

            let mismatch = s.ligand_charge != l.charge
                || s.qm_charge() != q.charge
                || s.multiplicity % 2 != q.lowest_spin(s.qm_charge()) % 2;
            if mismatch {
                ui.colored_label(COLOR_AMBER, text);
            } else {
                ui.weak(text).on_hover_text("Estimated from the current bonds and explicit hydrogens. Check protonation and open-shell states.");
            }
        } else {
            ui.colored_label(COLOR_AMBER, "Incomplete or unsupported structure. Check hydrogens and set charge and spin manually.");
        }
    }

    fn orca_controls(&mut self, ui: &mut Ui) {
        let s = &mut self.settings;
        let params = self
            .method_form
            .get_or_insert_with(|| Box::new(s.method.params()));

        ui.horizontal_wrapped(|ui| {
            ui.label("Local ORCA method").on_hover_text(
                "Choose a method or type its ORCA keyword. Check that it supports optimizations and frequencies for this model.",
            );
            orca::method_ui(params, ui);
            ui.add(
                DragValue::new(&mut s.cores)
                    .range(1..=1024)
                    .suffix(" cores"),
            );
        });

        if params.uses_basis() {
            orca::basis_ui(params, true, ui);
            orca::aux_basis_ui(params, ui);
        }

        if s.water && !params.numeric_frequencies_required() {
            orca::freq_ui(params, ui);
        }
    }

    fn setup(
        &mut self,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        redraw: &mut RedrawFlags,
        ui: &mut Ui,
    ) {
        self.init(state);

        ui.horizontal(|ui| {
            let label = ui.label("Run name");
            ui.add(
                egui::TextEdit::singleline(&mut self.run_name)
                    .hint_text("Optional")
                    .desired_width(300.),
            )
            .labelled_by(label.id);
        });
        ui.add_space(ROW_SPACING);
        self.participants(state, scene, updates, redraw, ui);

        let site = if self.settings.water {
            None
        } else {
            ui.add_space(ROW_SPACING);
            ui.separator();
            Some(self.catalytic_residues(state, redraw, ui))
        };

        ui.add_space(ROW_SPACING);
        ui.separator();
        self.changes(state, ui);

        if let Some(data) = &site {
            ui.add_space(ROW_SPACING);
            ui.separator();
            self.regions(state, data, ui);

            if state.peptides.get(self.protein).is_some_and(|p| {
                data.list.iter().any(|r| {
                    p.residues[r.index].res_type
                        == bio_files::ResidueType::AminoAcid(na_seq::AminoAcid::Cit)
                })
            }) {
                ui.colored_label(
                    COLOR_AMBER,
                    "Cit uses experimental Amber parameters. Verify urea orientation and QM charge.",
                );
            }
        }

        ui.separator();
        self.orca_controls(ui);
        self.electronic_state(state, site.as_ref(), ui);
        self.position_controls(state, redraw, ui);

        if ui
            .add_enabled(
                !matches!(self.comparison, Some(Comparison::Choose(_)))
                    && !self.positioning.busy(),
                egui::Button::new(RichText::new("Prepare and review").color(COLOR_ACTION)),
            )
            .on_disabled_hover_text("Finish positioning or resolving bond suggestions first.")
            .clicked()
        {
            self.message.clear();
            if let Some(params) = &self.method_form {
                self.settings.method = Method::from_params(params);
            }

            if !self.settings.water {
                self.check_clashes(state, true);
            }

            match self.prepare(state) {
                Ok(review) => self.review = Some(review),
                Err(e) => self.message = e,
            }
        }
    }

    fn review(&mut self, ui: &mut Ui) -> Option<Request> {
        let review = self.review.as_ref()?;
        let m = &review.model;
        let p = &review.prepared;
        let s = &p.settings;
        ui.heading("Review prepared coordinates");
        ui.label(&p.name);
        if !s.water {
            hetero::review(s, ui);
            self.sterics.summary(ui);
        }
        ui.label(format!(
            "{} total atoms  ·  {} movable  ·  {} QM  ·  {} link atoms",
            m.atoms.len(),
            m.active.len(),
            m.qm.len(),
            m.links
        ));
        ui.label(format!(
            "{}  ·  QM charge {:+}  ·  multiplicity {}  ·  {} cores",
            s.method.label(),
            s.qm_charge(),
            s.multiplicity,
            s.cores
        ));
        let hydrogens = m.atoms[m.first_ligand..]
            .iter()
            .filter(|a| a.0 == Element::Hydrogen)
            .count();
        ui.label(format!(
            "Reactants   {} explicit H  ·  formal charge {:+}",
            hydrogens, s.ligand_charge
        ));
        if hydrogens == 0 {
            ui.colored_label(
                COLOR_AMBER,
                "No explicit reactant hydrogens. Check protonation before running.",
            );
        }

        if let Some(q) = review.mm_charge {
            ui.label(format!(
                "Amber partial charges on the reactants sum to {q:+.3} e"
            ));
            if (q - f64::from(s.ligand_charge)).abs() > 0.05 {
                ui.colored_label(
                    COLOR_AMBER,
                    "Check partial charges and protonation. ORCA uses the chosen QM charge.",
                );
            }
        }

        if !s.water {
            ui.label(format!(
                "Movable residues   {}",
                m.signature.movable.join(", ")
            ));
            ui.label(format!(
                "QM side chains   {}",
                if m.signature.quantum.is_empty() {
                    "None".to_owned()
                } else {
                    m.signature.quantum.join(", ")
                }
            ));
        }

        let label = |site: Site| {
            let ligand = p.inputs[site.ligand + usize::from(!s.water)]
                .molecule
                .common();
            let atom = ligand
                .atoms
                .iter()
                .find(|a| a.serial_number == site.serial)
                .unwrap();

            site.label(&ligand.name(None), &atom.element.to_letter())
        };
        ui.strong("Scan coordinates");
        for ((c, &[a, b]), d) in s.changes.iter().zip(&m.pairs).zip(m.distances(&m.atoms)) {
            let [left, right] = c.pair.map(label);
            ui.label(format!(
                "{} {left} – {right}    {d:.3} Å  ->  {:.3} Å    (ORCA rows {a}, {b})",
                if c.forming { "Form" } else { "Break" },
                c.end
            ));
        }

        if !s.connectivity.is_empty() {
            ui.strong("Endpoint rules · unrestrained");
            for rule in &s.connectivity {
                let [a, b] = rule.pair.map(label);
                let role = if rule.required {
                    "Expected"
                } else {
                    "Permitted"
                };
                let action = if rule.forming { "Form" } else { "Break" };
                ui.label(format!("{role} · {action} {a} – {b}"));
            }
        }

        ui.weak(
            "The starting pose and parameters are frozen. Return to setup to capture scene edits.",
        );

        ui.collapsing("First ORCA input", |ui| {
            ui.monospace(&review.preview);
        });
        if p.seed.is_some() {
            ui.label(
                "Relax -> supplied guess -> OptTS + frequencies -> two downhill optimizations",
            );
        } else {
            ui.label(format!(
                "Relax -> {} scan points -> OptTS + frequencies -> two downhill optimizations",
                s.steps
            ));
        }

        ui.checkbox(&mut self.stepwise, "Pause after each job");
        let mut action = None;
        let mut back = false;
        ui.horizontal_wrapped(|ui| {
            back = ui.button("Back to setup").clicked();
            if p.seed.is_none() && !self.stepwise && ui.button("Run through scan").clicked() {
                action = Some(Until::Scan);
            }

            if ui
                .button(
                    RichText::new(if self.stepwise {
                        "Run relaxation"
                    } else {
                        "Find and check TS"
                    })
                    .color(COLOR_ACTION),
                )
                .clicked()
            {
                action = Some(if self.stepwise {
                    Until::Next
                } else {
                    Until::End
                });
            }
        });
        if back {
            self.review = None;
        }

        let until = action?;

        Some(Request::Start(self.review.take()?.prepared, until))
    }
}

fn ligand_list(ui: &mut Ui, state: &State, list: &mut Vec<usize>) {
    list.retain(|&i| i < state.ligands.len());
    ui.horizontal_wrapped(|ui| {
        ui.label("Products:");
        if state.ligands.is_empty() {
            ui.weak("Open a small molecule to choose it here.");
        }

        for (i, m) in state.ligands.iter().enumerate() {
            let name = mol_name(state, &(MolType::Ligand, i, &m.common));
            let pos = list.iter().position(|v| *v == i);
            let label = pos.map_or_else(|| name.clone(), |k| format!("{} · {name}", k + 1));
            if ui.selectable_label(pos.is_some(), label).clicked() {
                if let Some(k) = pos {
                    list.remove(k);
                } else {
                    list.push(i);
                }
            }
        }
    });
}

fn site_element(state: &State, ligands: &[usize], site: Site) -> Option<Element> {
    let mol = state.ligands.get(*ligands.get(site.ligand)?)?;

    mol.common
        .atoms
        .iter()
        .find(|a| a.serial_number == site.serial)
        .map(|a| a.element)
}

fn site_name(state: &State, ligands: &[usize], site: Site, show_ligand: bool) -> String {
    let el = site_element(state, ligands, site)
        .map(|el| el.to_letter())
        .unwrap_or_else(|| "?".into());

    if !show_ligand {
        return format!("{el}{}", site.serial);
    }

    let name = ligands
        .get(site.ligand)
        .and_then(|&i| state.ligands.get(i))
        .map(|m| m.common.name(Some(&m.idents)))
        .unwrap_or_default();

    site.label(&name, &el)
}

fn atom_column(ui: &mut Ui, state: &State, i: usize, slot: usize, site: &mut Option<Site>) {
    let Some(mol) = state.ligands.get(i) else {
        return;
    };

    let name = mol.common.name(Some(&mol.idents));
    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
    ui.strong(format!("{} · {name}", slot + 1));

    for atom in &mol.common.atoms {
        let candidate = Site {
            ligand: slot,
            serial: atom.serial_number,
        };
        let label = candidate.label(&name, &atom.element.to_letter());

        ui.selectable_value(site, Some(candidate), label);
    }
}

fn atom_picker(ui: &mut Ui, state: &State, ligands: &[usize], site: &mut Option<Site>) {
    let text = site.map_or_else(
        || "Choose atom".into(),
        |s| site_name(state, ligands, s, true),
    );

    let picker = ComboBox::from_id_salt("site")
        .width(138.)
        .wrap_mode(egui::TextWrapMode::Extend)
        .selected_text(text)
        .show_ui(ui, |ui| {
            let columns = if ligands.len() > 1 && ui.ctx().content_rect().width() >= 480. {
                2
            } else {
                1
            };
            ui.set_width(216. * columns as f32);

            for (row, group) in ligands.chunks(columns).enumerate() {
                if row > 0 {
                    ui.separator();
                }

                ui.columns(columns, |cols| {
                    for (col, &i) in group.iter().enumerate() {
                        atom_column(&mut cols[col], state, i, row * columns + col, site);
                    }
                });
            }
        });

    if let Some(s) = site
        && let Some(&i) = ligands.get(s.ligand)
        && let Some(mol) = state.ligands.get(i)
    {
        picker
            .response
            .on_hover_text(mol.common.name(Some(&mol.idents)).as_ref());
    }
}

/// A single H transfer must break and form bonds to the same atom.
fn different_hydrogens(
    state: &State,
    ligands: &[usize],
    pairs: impl Iterator<Item = (bool, [Option<Site>; 2])>,
) -> Option<[Site; 2]> {
    let mut hydrogens = [None; 2];
    for (forming, pair) in pairs {
        for site in pair {
            let site = site?;
            if site_element(state, ligands, site)? != Element::Hydrogen {
                continue;
            }

            if hydrogens[usize::from(forming)].replace(site).is_some() {
                return None;
            }
        }
    }

    let [Some(released), Some(attached)] = hydrogens else {
        return None;
    };

    (released != attached).then_some([released, attached])
}

fn selected_sites(state: &State, ligands: &[usize]) -> Vec<Site> {
    let mut sites = Vec::new();
    let mut add = |i: usize, a: usize| {
        if let Some(ligand) = ligands.iter().position(|v| *v == i)
            && let Some(atom) = state.ligands.get(i).and_then(|m| m.common.atoms.get(a))
        {
            sites.push(Site {
                ligand,
                serial: atom.serial_number,
            });
        }
    };

    match &state.ui.selection {
        Selection::AtomLig((i, a)) => add(*i, *a),
        Selection::AtomsLig((i, atoms)) => {
            for &a in atoms {
                add(*i, a)
            }
        }
        Selection::BondLig((i, b)) => {
            if let Some(bond) = state.ligands.get(*i).and_then(|l| l.common.bonds.get(*b)) {
                add(*i, bond.atom_0);
                add(*i, bond.atom_1);
            }
        }
        Selection::Atoms(groups) => {
            for g in groups.iter().filter(|g| g.mol_type == MolType::Ligand) {
                for &a in &g.atoms {
                    add(g.mol_i, a);
                }
            }
        }
        _ => {}
    }

    sites
}

fn propose(
    state: &State,
    reactants: &[usize],
    products: &[usize],
    heavy_only: bool,
) -> Result<Vec<Suggestion>, String> {
    let collect = |indices: &[usize]| -> Result<_, String> {
        let mut atoms = Vec::new();
        let mut sites = Vec::new();
        let mut bonds = BTreeSet::new();
        for (ligand, &i) in indices.iter().enumerate() {
            let m = &state.ligands[i].common;
            let mut rows = vec![None; m.atoms.len()];
            for (j, a) in m.atoms.iter().enumerate() {
                if heavy_only && a.element == Element::Hydrogen {
                    continue;
                }

                let pos = m.atom_posits.get(j).copied().unwrap_or(a.posit);
                if !pos.magnitude_squared().is_finite() {
                    return Err(format!("{} has invalid atom coordinates.", m.ident));
                }

                rows[j] = Some(atoms.len());
                sites.push(Site {
                    ligand,
                    serial: a.serial_number,
                });
                atoms.push((a.element, pos));
            }

            for b in &m.bonds {
                let (Some(&a), Some(&b)) = (rows.get(b.atom_0), rows.get(b.atom_1)) else {
                    return Err(format!("{} has a bond with a missing atom.", m.ident));
                };

                if let (Some(a), Some(b)) = (a, b) {
                    bonds.insert([a.min(b), a.max(b)]);
                }
            }
        }

        Ok((atoms, sites, bonds))
    };

    let (r, sites, bonds) = collect(reactants)?;
    let (p, product_sites, other) = collect(products)?;
    let mapping = atom_order::match_atoms(&r, &p)
        .ok_or("Match requires the same elements and 1–250 compared atoms on each side.")?;
    if !mapping.proven {
        return Err("Atom mapping search was incomplete. Select the changes manually.".into());
    }

    let mut changes = Vec::new();
    for a in 0..r.len() {
        for b in a + 1..r.len() {
            let (i, j) = (mapping.order[a], mapping.order[b]);
            let forming = other.contains(&[i.min(j), i.max(j)]);
            if forming == bonds.contains(&[a, b]) {
                continue;
            }

            // Independent product coordinates and 2D drawings have no shared 3D distance.
            let molecule = product_sites[i].ligand;
            let product = &state.ligands[products[molecule]].common;
            let distance = (p[i].1 - p[j].1).magnitude();
            let product_distance = if molecule == product_sites[j].ligand
                && !product.is_2d
                && (0.4..=10.).contains(&distance)
            {
                Some(crate::quantum_chem::orca::round_to(distance, 3))
            } else {
                None
            };

            changes.push(Suggestion {
                reactant: [sites[a], sites[b]],
                product: [product_sites[i], product_sites[j]],
                forming,
                start: (r[a].1 - r[b].1).magnitude(),
                product_distance,
                selected: false,
                role: Role::Scan,
            });
        }
    }

    if changes.is_empty() {
        return Err(
            "No bonds formed or broke. Check the products. Bond-order changes alone are ignored."
                .into(),
        );
    }

    Ok(changes)
}

pub(super) fn show(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    ui: &mut Ui,
) {
    let qc = state.ui.tool_windows.quantum_chem();
    qc.pocket_progress(ui);
    if qc.busy() {
        if super::open_output_btn(ui) {
            state.ui.browse_orca(None);
        }

        return;
    }

    let mut window = std::mem::take(&mut qc.pocket);
    if window.report.is_none() {
        super::backend_ui(state, Tool::Orca, ui);
    }

    let mut request = None;
    ui.horizontal_wrapped(|ui| {
        let recent = ComboBox::from_id_salt("pocket_history")
            .selected_text("Recent workflows")
            .show_ui(ui, |ui| {
                let entries = window
                    .recent
                    .get_or_insert_with(crate::quantum_chem::runs::recent_pockets);
                if entries.is_empty() {
                    ui.weak("No saved workflows");
                }

                for (dir, name) in entries {
                    if ui
                        .selectable_label(false, name.as_str())
                        .on_hover_text(dir.display().to_string())
                        .clicked()
                    {
                        request = Some(Request::Open(dir.clone()));
                    }
                }
            });
        if recent.inner.is_none() {
            window.recent = None;
        }

        if ui
            .button("Open workflow…")
            .on_hover_text("Select a saved workflow folder containing pocket.json.")
            .clicked()
        {
            window.picking_seed = false;
            window
                .dialog
                .get_or_insert_with(FileDialog::new)
                .pick_directory();
        }

        if super::open_output_btn(ui) {
            state.ui.browse_orca(None);
        }

        if (window.report.is_some() || window.review.is_some()) && ui.button("New setup").clicked()
        {
            window.use_scene();
        }

        if window.review.is_none() || window.report.is_some() {
            super::job_heading(ui, window.report.is_some());
        }

        if let Some(reference) = &window.reference {
            ui.label(format!("Reference   {}", reference.name))
                .on_hover_text(reference.root.display().to_string());
            if ui.small_button("Clear reference").clicked() {
                window.reference = None;
                window.use_reference = false;
            }
        }
    });
    if let Some(dialog) = &mut window.dialog {
        dialog.update(ui.ctx());
        if let Some(path) = dialog.take_picked() {
            if window.picking_seed {
                window.seed = Some(path);
                window.use_reference = false;
            } else {
                request = Some(Request::Open(path));
            }
        }
    }

    ui.separator();
    egui::ScrollArea::vertical()
        .id_salt("pocket")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if window.report.is_some() {
                request = request
                    .take()
                    .or_else(|| window.results(state, scene, updates, ui));
            } else if window.review.is_some() {
                request = request.take().or_else(|| window.review(ui));
            } else {
                window.setup(state, scene, updates, redraw, ui);
            }

            if !window.message.is_empty() {
                ui.colored_label(COLOR_AMBER, &window.message);
            }
        });

    let qc = state.ui.tool_windows.quantum_chem();
    qc.pocket = window;
    if let Some(request) = request {
        qc.start_pocket(ui, &state.volatile.ongoing_computations, request);
    }
}
