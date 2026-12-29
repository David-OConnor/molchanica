//! Optional positioning of free reactants before the ordinary TS workflow.

use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
    thread::{self, JoinHandle},
    time::Duration,
};

use egui::{Button, DragValue, RichText, Ui};
use graphics::{EngineUpdates, Scene};
use lin_alg::f64::Vec3;
use mol_defs::molecules::MolType;

use super::{Comparison, Window, section_header, site_name};
use crate::{
    cam,
    edit_history::Operation,
    external_tools::RunControl,
    mol_manip::{self, ManipMode, ManipTarget, Pose},
    mol_placement::reactants::{Candidate, System},
    state::State,
    ui::{COLOR_ACTION, COLOR_ACTIVE, COLOR_AMBER, popup::sterics},
    util::RedrawFlags,
};

enum Output {
    Placed(Arc<System>, Vec<Candidate>),
    Refined(Vec<Candidate>, String),
}

struct Worker {
    control: RunControl,
    handle: JoinHandle<Result<Output, String>>,
}

#[derive(Default)]
pub(super) struct Controls {
    key: Option<u64>,
    job: Option<Worker>,
    system: Option<Arc<System>>,
    geometric: Vec<Candidate>,
    refined: Vec<Candidate>,
    show_refined: bool,
    used_restraints: bool,
    restrain: bool,
    count: usize,
    note: String,
}

impl Drop for Controls {
    fn drop(&mut self) {
        if let Some(job) = &self.job {
            job.control.cancel();
        }
    }
}

impl Controls {
    pub(super) fn busy(&self) -> bool {
        self.job.is_some()
    }

    fn start(&mut self, f: impl FnOnce(&RunControl) -> Result<Output, String> + Send + 'static) {
        self.note.clear();
        let control = RunControl::default();
        let worker = control.clone();
        let handle = thread::spawn(move || f(&worker));
        self.job = Some(Worker { control, handle });
    }

    fn poll(&mut self, ui: &mut Ui) {
        let Some(job) = &self.job else { return };
        if !job.handle.is_finished() {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
            ui.horizontal(|ui| {
                ui.spinner();
                if job.control.is_abort_requested() {
                    ui.label("Cancelling…");
                } else {
                    ui.label(
                        job.control
                            .note()
                            .unwrap_or_else(|| "Positioning reactants…".into()),
                    );
                    if ui.button("Cancel").clicked() {
                        job.control.cancel();
                    }
                }
            });
            return;
        }

        let job = self.job.take().unwrap();
        let cancelled = job.control.is_abort_requested();
        let result = job
            .handle
            .join()
            .unwrap_or_else(|_| Err("Positioning worker stopped.".into()));
        if cancelled {
            self.note = "Cancelled. Scene unchanged.".into();
            return;
        }

        match result {
            Ok(Output::Placed(system, poses)) => {
                self.system = Some(system);
                self.count = poses.len().min(6);
                self.restrain = true;
                self.geometric = poses;
                self.refined.clear();
                self.show_refined = false;
            }
            Ok(Output::Refined(poses, note)) => {
                self.refined = poses;
                self.show_refined = true;
                self.used_restraints = self.restrain;
                self.note = note;
            }
            Err(e) => self.note = e,
        }
    }

    fn pose_table(
        &self,
        ui: &mut Ui,
        labels: &[String],
        current: &[Vec3],
        ready: bool,
    ) -> Option<Vec<Vec3>> {
        let candidates = if self.show_refined {
            &self.refined
        } else {
            &self.geometric
        };
        let mut apply = None;
        let grid = egui::Grid::new("reactant_positions").striped(true);
        let scroll = egui::ScrollArea::both()
            .id_salt("reactant_poses")
            .max_height(225.);

        scroll.show(ui, |ui| {
            grid.show(ui, |ui| {
                ui.label("Pose");
                ui.label("");
                ui.label("Penalty").on_hover_text(
                    "Lower favors plausible approach directions, fewer clashes and a closer \
                     match to the product geometry. Unitless.",
                );
                if self.show_refined {
                    ui.label("ΔE kcal/mol").on_hover_text(
                        "Relative to the lowest accepted energy. Ranking adds 0.15 per kcal/mol \
                         up to 10 kcal/mol to the penalty.",
                    );
                }
                for name in labels {
                    ui.label(format!("{name} (Å)"));
                }
                if candidates.first().is_some_and(|p| p.angle.is_some()) {
                    ui.label("Attack")
                        .on_hover_text("First carbonyl approach angle O–C–incoming atom.");
                }
                ui.end_row();

                for (i, p) in candidates.iter().enumerate() {
                    ui.label((i + 1).to_string());
                    if p.xyz == current {
                        ui.colored_label(COLOR_ACTIVE, "In scene");
                    } else if ui.add_enabled(ready, Button::new("Apply")).clicked() {
                        apply = Some(p.xyz.clone());
                    }

                    ui.label(format!("{:.2}", p.penalty));
                    if let Some(e) = p.energy {
                        ui.label(format!("{e:.2}"));
                    }
                    for d in &p.distances {
                        ui.label(format!("{d:.2}"));
                    }
                    if let Some(angle) = p.angle {
                        ui.label(format!("{angle:.1}°"));
                    }
                    ui.end_row();
                }
            });
        });

        apply
    }
}

impl Window {
    fn positioning_key(&self, state: &State) -> u64 {
        let mut key = DefaultHasher::new();
        self.ligands.hash(&mut key);
        self.products.hash(&mut key);
        self.settings.qm_charge().hash(&mut key);
        self.settings.multiplicity.hash(&mut key);
        for c in &self.changes {
            c.forming.hash(&mut key);
            c.pair
                .map(|s| s.map(|s| (s.ligand, s.serial)))
                .hash(&mut key);
        }
        for &i in self.ligands.iter().chain(&self.products) {
            if let Some(m) = state.ligands.get(i) {
                sterics::hash_molecule(&m.common, &mut key);
                for bond in &m.common.bonds {
                    (bond.atom_0, bond.atom_1, bond.order().to_bits()).hash(&mut key);
                }
            }
        }

        key.finish()
    }

    pub(super) fn position_controls(
        &mut self,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        redraw: &mut RedrawFlags,
        ui: &mut Ui,
    ) {
        if !self.settings.water || self.ligands.len() < 2 {
            self.positioning = Controls::default();
            return;
        }
        let key = self.positioning_key(state);
        if self.positioning.key != Some(key) {
            self.positioning = Controls::default();
            self.positioning.key = Some(key);
        }

        ui.separator();
        self.positioning.poll(ui);
        let open = section_header(ui, "4   Reactant positioning", |ui, _| {
            ui.weak("Optional");
        });
        if !open || self.positioning.job.is_some() {
            return;
        }

        let ready = sterics::can_edit(state) && state.volatile.mol_manip.mode == ManipMode::None;
        let changes: Option<Vec<_>> = self
            .changes
            .iter()
            .map(|c| Some((c.forming, [c.pair[0]?, c.pair[1]?])))
            .collect();
        let blocked = match changes.as_deref() {
            _ if matches!(self.comparison, Some(Comparison::Choose(_))) => {
                Some("Apply or cancel the bond suggestions above.")
            }
            None => Some("Choose both atoms in each row or remove unfinished rows."),
            Some(rows)
                if rows
                    .iter()
                    .any(|(form, [a, b])| *form && a.ligand != b.ligand) =>
            {
                None
            }
            Some(rows) if rows.iter().any(|(form, _)| *form) => Some(
                "Both atoms are on the same reactant. Choose one atom from each reactant in a Form row.",
            ),
            _ => Some("Add a Form bond between two different reactants."),
        };

        let panel = &mut self.positioning;

        if panel.system.is_none() {
            let button = Button::new(RichText::new("Position reactants").color(COLOR_ACTION));
            let position = ui
                .horizontal_wrapped(|ui| {
                    let response = ui
                        .add_enabled(ready && blocked.is_none(), button)
                        .on_hover_text(
                            "Search both faces and flexible bonds. Review poses before applying.",
                        );

                    if let Some(reason) = blocked {
                        ui.colored_label(COLOR_AMBER, reason);
                    }

                    response.clicked()
                })
                .inner;

            if position && let Some(changes) = changes {
                let ligands = self
                    .ligands
                    .iter()
                    .map(|&i| state.ligands[i].common.clone())
                    .collect::<Vec<_>>();
                let products = self
                    .products
                    .iter()
                    .filter_map(|&i| state.ligands.get(i).map(|m| m.common.clone()))
                    .collect::<Vec<_>>();

                panel.start(move |control| {
                    let system = System::new(&ligands, &changes, &products)?;
                    let poses = system.search(control)?;

                    Ok(Output::Placed(Arc::new(system), poses))
                });
                ui.ctx().request_repaint();
            }
        }

        if !ready {
            ui.weak("Finish moving molecules and pause MD in the main view to position reactants.");
        }
        if !panel.note.is_empty() {
            ui.colored_label(COLOR_AMBER, &panel.note);
        }

        let Some(system) = panel.system.clone() else {
            return;
        };
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut panel.show_refined, false, "Geometric");
            if !panel.refined.is_empty() {
                ui.selectable_value(&mut panel.show_refined, true, "GFN2-xTB");
            }
            if system.guided() {
                ui.weak("Product geometry used");
            } else if !self.products.is_empty() {
                ui.weak("No matching 3D product guide. Using bond selections.");
            }
        });

        let current: Vec<_> = self
            .ligands
            .iter()
            .flat_map(|&i| state.ligands[i].common.atom_posits.iter().copied())
            .collect();
        let labels = system
            .contact_sites
            .iter()
            .map(|pair| {
                let [a, b] = pair.map(|site| site_name(state, &self.ligands, site, true));

                format!("{a} – {b}")
            })
            .collect::<Vec<_>>();
        let mut apply = panel.pose_table(ui, &labels, &current, ready);

        ui.horizontal_wrapped(|ui| {
            ui.add(
                DragValue::new(&mut panel.count)
                    .range(1..=panel.geometric.len())
                    .prefix("Top ")
                    .suffix(" geometric poses"),
            );
            ui.checkbox(&mut panel.restrain, "Restrain approach")
                .on_hover_text(
                    "Keep forming distances and carbonyl angles near their starting values. \
                     Compare single-point energies without restraints. The TS workflow relaxes freely.",
                );

            let refine = ui.add_enabled(ready, Button::new("Refine with GFN2-xTB"))
                .on_hover_text(
                    "Optimize with local xTB in ALPB water using the charge, spin and cores above. \
                     The TS method stays unchanged.",
                );
            if refine.clicked() {
                let charge = self.settings.qm_charge();
                let spin = self.settings.multiplicity;
                let cores = self.settings.cores;
                let restrain = panel.restrain;
                let poses = panel.geometric[..panel.count].to_vec();
                let s = system.clone();

                panel.start(move |control| {
                    let (poses, note) = s.refine(&poses, charge, spin, cores, restrain, control)?;

                    Ok(Output::Refined(poses, note))
                });
                ui.ctx().request_repaint();
            }

            let restore = ready && current != system.original;
            if ui.add_enabled(restore, Button::new("Restore original")).clicked() {
                apply = Some(system.original.clone());
            }
        });

        if panel.show_refined && panel.used_restraints {
            ui.weak(
                "Restrained poses · Unrestrained energies · ORCA relaxes again before scanning.",
            );
        } else {
            ui.weak("Prepare and review uses the current scene. Apply a pose to change it.");
        }

        if let Some(xyz) = apply {
            match self.apply_reactants(state, scene, updates, redraw, &system, &xyz) {
                Ok(()) => {
                    self.positioning.key = Some(self.positioning_key(state));
                    self.message.clear();
                    self.seed = None;
                    self.use_reference = false;
                    self.comparison = None;
                }
                Err(e) => self.positioning.note = e,
            }
        }
    }

    fn apply_reactants(
        &self,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        redraw: &mut RedrawFlags,
        system: &System,
        xyz: &[Vec3],
    ) -> Result<(), String> {
        let mut poses = Vec::new();
        for (&i, part) in self.ligands.iter().zip(&system.parts) {
            let mode = ManipMode::Move(ManipTarget::Mol(MolType::Ligand, i));
            let before = Pose::capture(state, mode).ok_or("Cannot record the reactants.")?;
            if before.positions.len() != part.len() {
                return Err("The reactants changed. Position them again.".into());
            }

            let mut after = before.clone();
            after.positions.copy_from_slice(&xyz[part.clone()]);
            poses.push((before, after));
        }

        for (_, after) in &poses {
            mol_manip::restore_pose(state, after, redraw);
        }
        state.volatile.history.push(Operation::Reactants(poses));
        state.to_save.save_flag = true;
        let points: Vec<_> = xyz.iter().copied().map(Into::into).collect();
        state.volatile.orbit_center = None;
        cam::frame_points(state, scene, updates, &points, 1.);

        Ok(())
    }
}
