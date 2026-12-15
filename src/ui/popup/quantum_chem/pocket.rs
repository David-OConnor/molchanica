//! Guided setup and review of a local pocket reaction.

mod catalytic;
mod complex;
mod results;

use std::{collections::BTreeSet, path::PathBuf};

use egui::{
    ComboBox, DragValue, Label, RichText, Sense, Ui,
    collapsing_header::{CollapsingState, paint_default_icon},
};
use egui_file_dialog::FileDialog;
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::MolType;
use na_seq::Element;

use super::{MolRef, capture_geometry, mol_name, qmmm};
use crate::{
    external_tools::Tool,
    quantum_chem::{
        atom_order,
        pocket::{self, Change, Model, Prepared, Report, Request, Settings, Shell, Site, Until},
    },
    selection::Selection,
    state::State,
    ui::{COLOR_ACTION, COLOR_AMBER, ROW_SPACING},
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

struct Review {
    prepared: Prepared,
    model: Model,
    preview: String,
    mm_charge: Option<f64>,
}

/// Atom picks and distances can be incomplete until review.
#[derive(Default)]
struct ChangeDraft {
    pair: [Option<Site>; 2],
    forming: bool,
    end: String,
}

impl From<Change> for ChangeDraft {
    fn from(change: Change) -> Self {
        Self {
            pair: change.pair.map(Some),
            forming: change.forming,
            end: change.end.to_string(),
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

    fn resolve(&self) -> Result<Change, String> {
        let [Some(a), Some(b)] = self.pair else {
            return Err("Choose both atoms for each bond change.".into());
        };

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

#[derive(Default)]
pub(in crate::ui::popup) struct Window {
    pub visible: bool,
    protein: usize,
    ligands: Vec<usize>,
    products: Vec<usize>,
    placement: complex::Placement,
    catalytic: catalytic::Controls,
    initialized: bool,
    settings: Settings,
    changes: Vec<ChangeDraft>,
    seed: Option<PathBuf>,
    use_reference: bool,
    review: Option<Review>,
    report: Option<Box<Report>>,
    reference: Option<Box<Report>>,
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
            ..Default::default()
        };
        self.changes.clear();
        self.products.clear();
        self.seed = None;
        self.use_reference = false;
        self.message.clear();
    }

    pub fn use_scene(&mut self) {
        self.placement = complex::Placement::default();
        self.visible = true;
        self.report = None;
        self.review = None;
        self.initialized = false;
        self.clear_reaction();
    }

    pub fn finished(&mut self, report: Box<Report>) {
        self.review = None;
        self.frame = report.frame.unwrap_or(2);
        self.animate = false;
        self.report = Some(report);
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

        self.settings.cores = state
            .to_save
            .quantum_threads
            .get(&Tool::Orca)
            .copied()
            .unwrap_or_else(crate::quantum_chem::default_threads);
        self.initialized = true;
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
        let settings = Settings {
            changes: self
                .changes
                .iter()
                .map(ChangeDraft::resolve)
                .collect::<Result<_, _>>()?,
            ..self.settings.clone()
        };
        let mut g = capture_geometry(state, mols)?;
        if !settings.water {
            self.placement.omit_references(&mut g.inputs)?;
        }

        let model = Model::build(&g.inputs, &settings).map_err(|e| e.to_string())?;
        let force_field = if self.settings.water {
            None
        } else {
            Some(qmmm::prepare_molecules(
                state,
                g.inputs.iter().map(|src| src.as_ref()),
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
            name: g.name,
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

    fn changes(&mut self, state: &State, ui: &mut Ui) {
        if !section_header(ui, "3   Reaction", |ui, open| {
            if open && ui.button("Clear").clicked() {
                self.clear_reaction();
            }
        }) {
            return;
        }

        ui.collapsing("Suggest changes from product molecules", |ui| {
            ligand_list(ui, state, &mut self.products);
            if ui.button("Match atoms and compare bonds").clicked() {
                match propose(state, &self.ligands, &self.products) {
                    Ok(changes) => {
                        self.changes = changes;
                        self.message = "Review equivalent atoms, H atoms and distances.".into();
                    }
                    Err(e) => self.message = e,
                }
            }
        });

        let picked = selected_sites(state, &self.ligands);
        let mut remove = None;
        for (i, c) in self.changes.iter_mut().enumerate() {
            ui.push_id(i, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let previous = (c.pair, c.forming);
                    ui.selectable_value(&mut c.forming, false, "Break");
                    ui.selectable_value(&mut c.forming, true, "Form");
                    for (j, site) in c.pair.iter_mut().enumerate() {
                        ui.push_id(j, |ui| {
                            let text = site.map_or_else(
                                || "Choose atom".into(),
                                |site| site_name(state, &self.ligands, site),
                            );
                            ComboBox::from_id_salt("site")
                                .width(94.)
                                .selected_text(text)
                                .show_ui(ui, |ui| {
                                    for (k, &l) in self.ligands.iter().enumerate() {
                                        let Some(mol) = state.ligands.get(l) else {
                                            continue;
                                        };

                                        for atom in &mol.common.atoms {
                                            let candidate = Site {
                                                ligand: k,
                                                serial: atom.serial_number,
                                            };

                                            ui.selectable_value(
                                                site,
                                                Some(candidate),
                                                format!(
                                                    "{} · {}{}",
                                                    k + 1,
                                                    atom.element.to_letter(),
                                                    atom.serial_number
                                                ),
                                            );
                                        }
                                    }
                                });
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
                    }

                    ui.label("to");
                    ui.add(
                        egui::TextEdit::singleline(&mut c.end)
                            .desired_width(58.)
                            .hint_text("Target"),
                    );
                    ui.label("Å");
                    if c.end.is_empty()
                        && let Some(d) = c.estimate(state, &self.ligands)
                    {
                        let source = if c.forming {
                            "Sum of covalent radii. Review the target."
                        } else {
                            "Sum of van der Waals radii. Review the target."
                        };
                        if ui
                            .small_button(format!("Use {d:.2} Å"))
                            .on_hover_text(source)
                            .clicked()
                        {
                            c.end = d.to_string();
                        }
                    }

                    if ui.small_button("Remove").clicked() {
                        remove = Some(i);
                    }
                });
            });
        }

        if let Some(i) = remove {
            self.changes.remove(i);
        }

        ui.add_enabled_ui(self.changes.len() < 3, |ui| {
            ui.horizontal_wrapped(|ui| {
                for (forming, label) in [(false, "+ Break bond"), (true, "+ Form bond")] {
                    if ui.button(label).clicked() {
                        let pair = match picked.as_slice() {
                            [a, b] => [Some(*a), Some(*b)],
                            [a] => [Some(*a), None],
                            _ => [None, None],
                        };

                        self.changes.push(ChangeDraft {
                            pair,
                            forming,
                            ..Default::default()
                        });
                    }
                }

                ui.weak("Select a bond or two atoms first, or use the atom menus.");
            });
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
                );
            }
        });
    }

    fn regions(&mut self, list: &[pocket::Residue], evidence: &BTreeSet<usize>, ui: &mut Ui) {
        let s = &mut self.settings;
        if !section_header(ui, "4   Moveable residues", |ui, open| {
            if !open {
                return;
            }

            for (v, text) in [
                (Shell::Union, "Marked + nearby"),
                (Shell::Marked, "Marked"),
                (Shell::Nearby, "Nearby"),
                (Shell::Manual, "Manual"),
            ] {
                if ui.selectable_value(&mut s.shell, v, text).changed() {
                    s.include.clear();
                    s.exclude.clear();
                }
            }

            if matches!(s.shell, Shell::Nearby | Shell::Union) {
                ui.add(
                    DragValue::new(&mut s.radius)
                        .speed(0.1)
                        .range(1.0..=20.)
                        .suffix(" Å"),
                );
            }

            if let Some(base) = &self.reference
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
            }
        }) {
            return;
        }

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
                ui.colored_label(
                    COLOR_AMBER,
                    format!("Hidden or missing residue overrides: {names}"),
                );
                if ui.button("Clear these overrides").clicked() {
                    s.include.retain(|k| !missing.contains(k));
                    s.exclude.retain(|k| !missing.contains(k));
                    s.quantum.retain(|k| !missing.contains(k));
                }
            });
        }

        let selected = list.iter().filter(|r| s.movable(r)).count();
        let marked = list.iter().filter(|r| r.marked).count();
        let qm = list
            .iter()
            .filter(|r| s.quantum.contains(&r.key))
            .map(|r| r.name.as_str())
            .collect::<Vec<_>>();
        ui.label(format!(
            "{selected} movable · {marked} marked · QM includes all reactants{}",
            if qm.is_empty() {
                String::new()
            } else {
                format!(" and {} side chains", qm.join(", "))
            }
        ));

        ui.collapsing("Review residues and choose QM side chains", |ui| {
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.filter)
                        .hint_text("Filter by chain or residue"),
                );
                if ui.button("Reset overrides").clicked() {
                    s.include.clear();
                    s.exclude.clear();
                    s.quantum.clear();
                }
            });
            let filter = self.filter.trim().to_lowercase();
            let rows = list
                .iter()
                .filter(|r| r.name.to_lowercase().contains(&filter))
                .collect::<Vec<_>>();
            egui::ScrollArea::vertical()
                .id_salt("residues")
                .max_height(186.)
                .show_rows(ui, 23., rows.len(), |ui, range| {
                    for r in &rows[range] {
                        ui.push_id(&r.key, |ui| {
                            ui.horizontal(|ui| {
                                let mut q = s.quantum.contains(&r.key);
                                let mut active = s.movable(r);
                                if ui
                                    .add_enabled(!q, egui::Checkbox::new(&mut active, "Move"))
                                    .changed()
                                {
                                    s.include.remove(&r.key);
                                    s.exclude.remove(&r.key);
                                    if active {
                                        s.include.insert(r.key.clone());
                                    } else {
                                        s.exclude.insert(r.key.clone());
                                    }
                                }

                                if ui
                                    .add_enabled(
                                        !r.side.is_empty(),
                                        egui::Checkbox::new(&mut q, "QM side chain"),
                                    )
                                    .changed()
                                {
                                    if q {
                                        s.quantum.insert(r.key.clone());
                                    } else {
                                        s.quantum.remove(&r.key);
                                    }
                                }

                                ui.label(format!("{}   {:.2} Å", r.name, r.distance));
                                if r.marked {
                                    ui.label("Marked");
                                }

                                if evidence.contains(&r.index) {
                                    ui.label("M-CSA").on_hover_text(
                                        "Matches the selected entry and distance cutoff.",
                                    );
                                }
                            });
                        });
                    }
                });
        });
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

        if let Some((list, evidence)) = site {
            ui.add_space(ROW_SPACING);
            ui.separator();
            self.regions(&list, &evidence, ui);
        }

        ui.separator();
        let s = &mut self.settings;
        ui.horizontal_wrapped(|ui| {
            ui.label("Local ORCA");
            ui.selectable_value(&mut s.dft, false, "GFN2-xTB");
            ui.selectable_value(&mut s.dft, true, "r²SCAN-3c");
            ui.add(
                DragValue::new(&mut s.cores)
                    .range(1..=1024)
                    .suffix(" cores"),
            );
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Reactants’ total charge");
            ui.add(DragValue::new(&mut s.ligand_charge).range(-100..=100));
            if !s.water && !s.quantum.is_empty() {
                ui.label("QM charge");
                ui.add(DragValue::new(&mut s.charge).range(-100..=100));
            }

            ui.label("Spin multiplicity");
            ui.add(DragValue::new(&mut s.multiplicity).range(1..=30));
        });
        ui.weak("Check protonation and all transferred atoms. QM charge includes any selected side chains.");
        if ui.button("Prepare and review").clicked() {
            self.message.clear();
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
            self.placement.review_omissions(ui);
        }
        ui.label(format!(
            "{} total atoms  ·  {} movable  ·  {} QM  ·  {} link atoms",
            m.atoms.len(),
            m.active.len(),
            m.qm.len(),
            m.links
        ));
        ui.label(format!(
            "QM charge {:+}  ·  multiplicity {}  ·  {} cores",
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

        for ((c, &[a, b]), d) in s.changes.iter().zip(&m.pairs).zip(m.distances(&m.atoms)) {
            let [left, right] = c.pair.map(|site| {
                let ligand = p.inputs[site.ligand + usize::from(!s.water)]
                    .molecule
                    .common();
                let atom = ligand
                    .atoms
                    .iter()
                    .find(|a| a.serial_number == site.serial)
                    .unwrap();
                format!(
                    "{} · {}{}",
                    site.ligand + 1,
                    atom.element.to_letter(),
                    site.serial
                )
            });
            ui.label(format!(
                "{} {left} – {right}    {d:.3} Å  →  {:.3} Å    (ORCA rows {a}, {b})",
                if c.forming { "Form" } else { "Break" },
                c.end
            ));
        }

        ui.weak(
            "The starting pose and parameters are frozen. Return to setup to capture scene edits.",
        );

        ui.collapsing("First ORCA input", |ui| {
            ui.monospace(&review.preview);
        });
        if p.seed.is_some() {
            ui.label("Relax → supplied guess → OptTS + frequencies → two downhill optimizations");
        } else {
            ui.label(format!(
                "Relax → {} scan points → OptTS + frequencies → two downhill optimizations",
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

fn site_name(state: &State, ligands: &[usize], site: Site) -> String {
    let el = site_element(state, ligands, site)
        .map(|el| el.to_letter())
        .unwrap_or_else(|| "?".into());

    format!("{} · {el}{}", site.ligand + 1, site.serial)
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
) -> Result<Vec<ChangeDraft>, String> {
    let collect = |indices: &[usize]| {
        let mut atoms = Vec::new();
        let mut sites = Vec::new();
        let mut bonds = BTreeSet::new();
        for (ligand, &i) in indices.iter().enumerate() {
            let m = &state.ligands[i].common;
            let offset = atoms.len();
            for (j, a) in m.atoms.iter().enumerate() {
                sites.push(Site {
                    ligand,
                    serial: a.serial_number,
                });
                atoms.push((a.element, m.atom_posits.get(j).copied().unwrap_or(a.posit)));
            }

            for b in &m.bonds {
                bonds.insert([
                    offset + b.atom_0.min(b.atom_1),
                    offset + b.atom_0.max(b.atom_1),
                ]);
            }
        }

        (atoms, sites, bonds)
    };

    let (r, sites, bonds) = collect(reactants);
    let (p, product_sites, other) = collect(products);
    let mapping = atom_order::match_atoms(&r, &p)
        .ok_or("Use matching elements and explicit hydrogens, up to 250 atoms.")?;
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
            let end = if molecule == product_sites[j].ligand
                && !product.is_2d
                && (0.4..=10.).contains(&distance)
            {
                crate::quantum_chem::orca::round_to(distance, 3).to_string()
            } else {
                String::new()
            };

            changes.push(ChangeDraft {
                pair: [Some(sites[a]), Some(sites[b])],
                forming,
                end,
            });
        }
    }

    if !(1..=3).contains(&changes.len()) {
        return Err(
            "No single step with one to three connectivity changes found. Check the mapping."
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
        return;
    }

    let mut window = std::mem::take(&mut qc.pocket);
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

        if (window.report.is_some() || window.review.is_some()) && ui.button("New setup").clicked()
        {
            window.use_scene();
        }

        if let Some(reference) = &window.reference {
            ui.label(format!("Reference   {}", reference.name));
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
