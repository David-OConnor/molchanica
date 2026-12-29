//! Protein tunnel search and inspection.

mod display;
mod results;
mod trajectory;

use std::{
    hash::{DefaultHasher, Hasher},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    time::Duration,
};

use egui::{ComboBox, Context, DragValue, RichText, Ui};
use graphics::{EngineUpdates, EntityUpdate, Scene};
use lin_alg::f32::Vec3;
use mol_defs::molecules::{AtomRole, peptide::MoleculePeptide};
use na_seq::Element;

use crate::{
    caver::{self, Ball, MAX_PATHS, Obstacle, Settings, Tunnel, profiles, surface},
    file_io::FileDialog,
    selection::expression,
    state::{OperatingMode, State},
    ui::{COLOR_ACTION, COLOR_AMBER, COLOR_REMOVE},
    util::RedrawFlags,
};

struct Job<T> {
    rx: Receiver<Result<T, String>>,
    cancel: Arc<AtomicBool>,
}

impl<T: Send + 'static> Job<T> {
    fn run(
        ctx: &Context,
        task: impl FnOnce(&AtomicBool) -> Result<T, String> + Send + 'static,
    ) -> Self {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let ctx = ctx.clone();

        std::thread::spawn(move || {
            let _ = tx.send(task(&stop));
            ctx.request_repaint();
        });

        Self { rx, cancel }
    }

    fn poll(&self, ctx: &Context) -> Option<Result<T, String>> {
        match self.rx.try_recv() {
            Ok(value) => Some(value),
            Err(TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(100));

                None
            }
            Err(TryRecvError::Disconnected) => {
                Some(Err("Tunnel worker stopped unexpectedly.".into()))
            }
        }
    }
}

impl<T> Drop for Job<T> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

fn signature(mol: &MoleculePeptide) -> u64 {
    let mut hash = DefaultHasher::new();
    super::sterics::hash_molecule(&mol.common, &mut hash);

    hash.finish()
}

fn obstacles(mol: &MoleculePeptide, settings: Settings) -> Vec<Obstacle> {
    mol.common
        .atoms
        .iter()
        .zip(&mol.common.atom_posits)
        .enumerate()
        .filter(|(_, (a, _))| {
            a.role != Some(AtomRole::Water)
                && (settings.hetero || !a.hetero)
                && (settings.hydrogen || a.element != Element::Hydrogen)
        })
        .map(|(atom, (a, p))| {
            let r = a.element.vdw_radius();
            let ball = Ball {
                center: (*p).into(),
                radius: if r > 0. { r } else { 1.7 },
            };

            Obstacle { atom, ball }
        })
        .collect()
}

struct Analysis {
    protein: usize,
    signature: u64,
    settings: Settings,
    origin: String,
    paths: Vec<Tunnel>,
    surfaces: Vec<Result<surface::Surfaces, String>>,
    trajectory: trajectory::Panel,
    export: FileDialog,
}

#[derive(Default, Clone, Copy, PartialEq)]
enum Start {
    #[default]
    Selection,
    Ligand(usize),
    Residue(usize),
    Centroid,
    Point,
}

#[derive(Default)]
pub(crate) struct Tunnels {
    pub open: bool,
    protein: Option<usize>,
    start: Start,
    point: Vec3,
    settings: Settings,
    import: FileDialog,
    search: Option<Job<Analysis>>,
    data: Option<Analysis>,
    view: display::View,
    cache: display::Cache,
    error: String,
}

impl Tunnels {
    fn seed(&self, state: &State, protein: &MoleculePeptide) -> Option<Vec3> {
        let center = |points: Vec<_>| {
            (!points.is_empty()).then(|| crate::superposition::centroid(&points).into())
        };

        match self.start {
            Start::Selection => center(expression::positions(state)),
            Start::Ligand(i) => Some(state.ligands.get(i)?.common.centroid().into()),
            Start::Centroid => Some(protein.common.centroid().into()),
            Start::Point => Some(self.point),
            Start::Residue(i) => center(
                protein
                    .residues
                    .get(i)?
                    .atoms
                    .iter()
                    .filter_map(|&j| protein.common.atom_posits.get(j).copied())
                    .collect(),
            ),
        }
    }

    fn run(&mut self, state: &State, ctx: &Context, file: Option<PathBuf>) {
        let Some(i) = self.protein else { return };
        let Some(protein) = state.peptides.get(i) else {
            return;
        };

        let settings = self.settings;
        let signature = signature(protein);
        let atoms = obstacles(protein, settings);
        let start = self.seed(state, protein);
        self.error.clear();
        self.data = None;
        self.cache.invalidate();

        self.search = Some(Job::run(ctx, move |cancel| {
            if atoms.is_empty() || atoms.iter().any(|a| !caver::valid(a.ball.center)) {
                return Err(
                    "No usable protein atoms. Check the structure and atom filters.".into(),
                );
            }

            let (origin, paths) = if let Some(file) = file {
                let (snap, paths) = profiles::read(&file, &atoms, cancel)?;
                if paths
                    .iter()
                    .all(|p| p.samples.iter().all(|s| s.contacts.is_empty()))
                {
                    return Err(
                        "Check the protein and coordinate frame. No profile contacts found.".into(),
                    );
                }

                (format!("CAVER · {snap} · cluster / tunnel"), paths)
            } else {
                let seed = start.ok_or("Select a starting point.")?;
                let paths = caver::find(&atoms, seed, settings, cancel)?;
                let point = paths[0].samples[0].ball.center;
                let shift = (point - seed).magnitude();

                (
                    format!(
                        "Probe {:.2} Å · grid {:.2} Å · start adjusted by {shift:.2} Å",
                        settings.probe, settings.step
                    ),
                    paths,
                )
            };

            let mut surfaces = Vec::new();
            for path in &paths {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }

                surfaces.push(surface::build(path, &atoms));
            }

            Ok(Analysis {
                protein: i,
                signature,
                settings,
                origin,
                paths,
                surfaces,
                trajectory: Default::default(),
                export: Default::default(),
            })
        }));
    }

    fn setup(&mut self, state: &State, ui: &mut Ui) {
        if self.protein.is_none_or(|i| i >= state.peptides.len()) {
            self.protein = state.peptide_for_tools_i();
        }
        let Some(i) = self.protein else {
            ui.label("Open a protein to search for tunnels or display CAVER profiles.");

            return;
        };

        let old = self.protein;
        ui.horizontal_wrapped(|ui| {
            ui.label("Protein");
            ComboBox::from_id_salt("tunnel_protein")
                .selected_text(&state.peptides[i].common.ident)
                .show_ui(ui, |ui| {
                    for (j, m) in state.peptides.iter().enumerate() {
                        ui.selectable_value(
                            &mut self.protein,
                            Some(j),
                            format!("{} · {}", j + 1, m.common.ident),
                        );
                    }
                });
            ui.label("Start");
            if old != self.protein {
                self.start = Start::Selection;
                self.data = None;
                self.cache.invalidate();
                self.error.clear();
            }

            let mol = &state.peptides[self.protein.unwrap()];
            let name = match self.start {
                Start::Selection => "Selection".into(),
                Start::Point => "Coordinates".into(),
                Start::Centroid => "Protein center".into(),
                Start::Ligand(i) => state
                    .ligands
                    .get(i)
                    .map_or("Choose ligand".into(), |m| m.common.ident.clone()),
                Start::Residue(i) => results::residue_label(mol, i),
            };
            ComboBox::from_id_salt("tunnel_start")
                .selected_text(name)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.start, Start::Selection, "Current selection");
                    ui.selectable_value(&mut self.start, Start::Point, "Coordinates");
                    ui.selectable_value(&mut self.start, Start::Centroid, "Protein center");
                    for (j, m) in state.ligands.iter().enumerate() {
                        ui.selectable_value(
                            &mut self.start,
                            Start::Ligand(j),
                            format!("Ligand {} · {}", j + 1, m.common.ident),
                        );
                    }
                    for j in 0..mol.residues.len() {
                        if mol.is_ligand_res(j) {
                            ui.selectable_value(
                                &mut self.start,
                                Start::Residue(j),
                                format!("Bound · {}", results::residue_label(mol, j)),
                            );
                        }
                    }
                });
        });

        let mol = &state.peptides[self.protein.unwrap()];
        let seed = self.seed(state, mol);
        if self.start == Start::Point {
            ui.horizontal(|ui| {
                for (axis, v) in [
                    ("X", &mut self.point.x),
                    ("Y", &mut self.point.y),
                    ("Z", &mut self.point.z),
                ] {
                    ui.label(axis);
                    ui.add(DragValue::new(v).speed(0.1).suffix(" Å"));
                }
            });
        } else if let Some(p) = seed {
            self.point = p;
            ui.horizontal(|ui| {
                ui.weak(format!("Start at {:.2}, {:.2}, {:.2} Å", p.x, p.y, p.z));
                if ui.small_button("Edit").clicked() {
                    self.start = Start::Point;
                }
            });
        } else {
            ui.label(
                "Pick an atom or residue in the scene, or choose a ligand or coordinates above.",
            );
        }

        ui.horizontal_wrapped(|ui| {
            ui.label("Probe radius");
            ui.add(
                DragValue::new(&mut self.settings.probe)
                    .range(0.2..=3.5)
                    .speed(0.05)
                    .suffix(" Å"),
            )
            .on_hover_text(
                "Minimum clearance along the route. A larger probe excludes narrow passages.",
            );
            ui.label("Max tunnels");
            ui.add(DragValue::new(&mut self.settings.max_paths).range(1..=MAX_PATHS));
            if ui.small_button("Defaults").clicked() {
                self.settings = Settings::default();
            }
        });
        ui.collapsing("Grid, solvent and atoms", |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Grid spacing");
                ui.add(
                    DragValue::new(&mut self.settings.step)
                        .range(0.25..=1.)
                        .speed(0.05)
                        .suffix(" Å"),
                )
                .on_hover_text("Halving spacing uses about 8× the grid memory.");
                ui.label("Solvent shell");
                ui.add(
                    DragValue::new(&mut self.settings.shell)
                        .range(2.0..=6.)
                        .speed(0.1)
                        .suffix(" Å"),
                )
                .on_hover_text("Radius of the sphere that defines bulk solvent.");
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.settings.hetero, "Include bound hetero groups");
                ui.checkbox(&mut self.settings.hydrogen, "Include H");
            });
            ui.small(
                "Excludes water and separate ligands. Leave hetero groups off for a ligand start.",
            );
        });

        ui.horizontal_wrapped(|ui| {
            let ready = seed.is_some() && self.settings.shell > self.settings.probe;
            let find = egui::Button::new(RichText::new("Find tunnels").color(COLOR_ACTION));
            if ui
                .add_enabled(ready, find)
                .on_hover_text(
                    "Adjust the start by up to 5 Å and search for short, wide routes to solvent.",
                )
                .clicked()
            {
                self.run(state, ui.ctx(), None);
            }

            if ui
                .button("Open CAVER profiles…")
                .on_hover_text(
                    "Read up to 8 paths from the first snapshot of a matching tunnel_profiles.csv.",
                )
                .clicked()
            {
                self.import = FileDialog::new().add_file_filter("CAVER tunnel_profiles", &["csv"]);
                self.import.pick_file();
            }

            if self.data.is_some()
                && ui
                    .button(RichText::new("Clear").color(COLOR_REMOVE))
                    .clicked()
            {
                self.data = None;
                self.cache.invalidate();
                self.error.clear();
            }
        });
        if self.settings.shell <= self.settings.probe {
            ui.colored_label(
                COLOR_AMBER,
                "Increase the solvent shell above the probe radius.",
            );
        } else if self
            .data
            .as_ref()
            .is_some_and(|d| d.settings != self.settings)
        {
            ui.weak("Settings changed. Run again to update the paths.");
        }
    }
}

pub(crate) fn show(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    ctx: &Context,
) {
    if !state.ui.tunnels.open
        && state.ui.tunnels.search.is_none()
        && state.ui.tunnels.data.is_none()
    {
        return;
    }

    let mut tool = std::mem::take(&mut state.ui.tunnels);

    if let Some(done) = tool.search.as_ref().and_then(|job| job.poll(ctx)) {
        tool.search = None;
        match done {
            Ok(data) => {
                tool.data = Some(data);
                tool.view = Default::default();
                tool.cache.invalidate();
            }
            Err(e) => tool.error = e,
        }
    }

    if let Some(data) = &mut tool.data {
        if tool.open
            && state
                .peptides
                .get(data.protein)
                .is_none_or(|p| signature(p) != data.signature)
        {
            tool.data = None;
            tool.error = "Protein changed. Run the search again.".into();
            tool.cache.invalidate();
        } else {
            data.poll(state, ctx, &mut tool.error);
        }
    }
    tool.import.update(ctx);
    if let Some(path) = tool.import.take_picked() {
        tool.run(state, ctx, Some(path));
    }

    let primary = state.volatile.operating_mode == OperatingMode::Primary;
    if tool.open && primary {
        tool.view.hover = None;
        tool.open = super::show_popup(
            super::popup("Protein tunnels")
                .default_width(525.)
                .default_height(720.)
                .min_width(405.)
                .vscroll(true),
            ctx,
            |ui| {
                if state.volatile.md_local.draw_md_mols {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Search uses the reference protein.");
                        if ui.button("Show reference").clicked() {
                            state.volatile.md_local.viewer.playing = false;
                            state.volatile.md_local.draw_md_mols = false;
                            scene.entities.clear();
                            updates.entities = EntityUpdate::All;
                            redraw.set_all();
                        }
                    });
                }
                if tool.search.is_some() {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Computing tunnel profiles and surfaces…");
                        if ui.button("Cancel").clicked() {
                            tool.search = None;
                        }
                    });
                } else {
                    tool.setup(state, ui);
                }
                if !tool.error.is_empty() {
                    ui.colored_label(COLOR_AMBER, &tool.error);
                }

                if let Some(data) = &mut tool.data {
                    ui.separator();
                    data.show(&mut tool.view, state, scene, updates, redraw, ui);
                }
            },
        );
    }

    state.ui.tunnels = tool;
}

pub(crate) fn sync(state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates) {
    let mut tool = std::mem::take(&mut state.ui.tunnels);
    let visible = tool.open && state.volatile.operating_mode == OperatingMode::Primary;

    tool.cache.sync(
        tool.data.as_ref().filter(|_| visible),
        &tool.view,
        state,
        scene,
        updates,
    );
    state.ui.tunnels = tool;
}
