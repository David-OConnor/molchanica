use std::{
    fmt::Write,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use egui::{Color32, Context, Ui};
use egui_plot::{HLine, Line, Plot, Points};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{AtomRole, MolType, peptide::MoleculePeptide};
use na_seq::Element;

use super::{Job, display::color, obstacles};
use crate::{
    caver::{
        Obstacle, Settings, Tunnel,
        track::{self, Frame},
    },
    file_io::FileDialog,
    md::viewer::{self, SnapshotViewer, ViewerMolSet},
    state::State,
    ui::COLOR_AMBER,
};

struct Series {
    set: usize,
    path: usize,
    frames: Vec<Frame>,
    export: FileDialog,
}

#[derive(Default)]
pub(super) struct Panel {
    job: Option<Job<Series>>,
    series: Option<Series>,
    progress: Arc<AtomicUsize>,
    error: String,
    copy: usize,
}

fn mapping(
    set: &ViewerMolSet,
    protein: &MoleculePeptide,
    settings: Settings,
    copy: usize,
) -> Result<Vec<Obstacle>, String> {
    let mut atoms = obstacles(protein, settings);
    let mut indices = Vec::new();

    for (i, mol) in set.mols.iter().enumerate() {
        // GRO readers may give each residue its own range.
        if mol.mol_type != MolType::Peptide || (copy != 0 && i + 1 != copy) {
            continue;
        }
        if mol.range.1.checked_sub(mol.range.0) != Some(mol.mol.atoms.len()) {
            return Err("Invalid MD atom range.".into());
        }

        // Inferred GRO ranges mark every atom hetero, including the backbone.
        let inferred = mol.mol.atoms.iter().all(|a| a.hetero);
        for (j, a) in mol.mol.atoms.iter().enumerate() {
            if a.role == Some(AtomRole::Water)
                || (!inferred && !settings.hetero && a.hetero)
                || (!settings.hydrogen && a.element == Element::Hydrogen)
            {
                continue;
            }

            indices.push((mol.range.0 + j, a.element));
        }
    }
    indices.sort_unstable_by_key(|p| p.0);
    if atoms.len() != indices.len() {
        return Err(format!(
            "Reference has {} atoms, MD protein has {}. Check the molecule set, copies and atom filters.",
            atoms.len(),
            indices.len()
        ));
    }

    for (a, (index, el)) in atoms.iter_mut().zip(indices) {
        if protein.common.atoms[a.atom].element != el {
            return Err(format!(
                "Element mismatch at MD atom {}. The protein atom order must match.",
                index + 1
            ));
        }

        a.atom = index;
    }

    Ok(atoms)
}

impl Panel {
    pub fn poll(&mut self, state: &State, ctx: &Context) {
        let viewer = &state.volatile.md_local.viewer;
        if viewer.snapshots.is_empty() {
            self.job = None;
            self.series = None;
            self.copy = 0;

            return;
        }

        if let Some(done) = self.job.as_ref().and_then(|j| j.poll(ctx)) {
            self.job = None;
            match done {
                Ok(series) => self.series = Some(series),
                Err(e) => self.error = e,
            }
        }

        let Some(series) = &mut self.series else {
            return;
        };
        if Some(series.set) != viewer.mol_set_active
            || series.frames.len() != viewer.snapshots.len()
            || series
                .frames
                .iter()
                .zip(&viewer.snapshots)
                .any(|(f, s)| f.snapshot.as_ptr() != Arc::as_ptr(s))
        {
            self.series = None;
            self.error = "Trajectory changed. Track again.".into();

            return;
        }

        series.export.update(ctx);
        if let Some(path) = series.export.take_picked() {
            let trajectory = state.trajectories.iter().find(|t| t.ui_active);
            let mut csv =
                String::from("frame,bottleneck_radius_A,distance_along_path_A,fit_rmsd_A\n");
            for (i, f) in series.frames.iter().enumerate() {
                let index = trajectory.map_or(i, |t| t.frame_index(i));
                let _ = writeln!(csv, "{index},{},{},{}", f.throat.radius, f.distance, f.rmsd);
            }

            if let Err(e) = std::fs::write(path, csv) {
                self.error = e.to_string();
            }
        }
    }

    pub fn current(&self, state: &State, active: usize) -> Option<&Frame> {
        let md = &state.volatile.md_local;
        let series = self.series.as_ref()?;
        if !md.draw_md_mols || series.path != active || Some(series.set) != md.viewer.mol_set_active
        {
            return None;
        }

        let i = md.viewer.current_snapshot?;
        let frame = series.frames.get(i)?;

        (frame.snapshot.as_ptr() == Arc::as_ptr(md.viewer.snapshots.get(i)?)).then_some(frame)
    }

    fn start(
        &mut self,
        ctx: &Context,
        viewer: &SnapshotViewer,
        mol: &MoleculePeptide,
        settings: Settings,
        active: usize,
        path: &Tunnel,
    ) -> Result<(), String> {
        let set = viewer
            .get_active_mol_set()
            .ok_or("Choose a matching MD molecule set.")?;
        if !viewer.mols_and_traj_synced() || set.range_overlaps {
            return Err("Check the active MD molecule set and frame atom counts.".into());
        }

        let atoms = mapping(set, mol, settings, self.copy)?;
        let set = viewer.mol_set_active.unwrap();
        let snapshots = viewer.snapshots.clone();
        let axis: Vec<_> = path.samples.iter().map(|s| s.ball.center).collect();
        self.series = None;
        self.progress = Arc::default();
        let progress = self.progress.clone();

        self.job = Some(Job::run(ctx, move |cancel| {
            let frames = track::measure_all(&snapshots, &atoms, &axis, cancel, &progress)?;

            Ok(Series {
                set,
                path: active,
                frames,
                export: FileDialog::default(),
            })
        }));

        Ok(())
    }

    pub fn show(
        &mut self,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        ui: &mut Ui,
        protein: usize,
        settings: Settings,
        active: usize,
        path: &Tunnel,
    ) {
        let viewer = &state.volatile.md_local.viewer;
        if viewer.snapshots.is_empty() {
            ui.weak("Load a matching MD trajectory to track the bottleneck.");

            return;
        }

        ui.separator();
        ui.strong("Bottleneck through time");
        ui.small("Fits the reference axis to each frame. Use matching atom order and an unwrapped protein.");
        if self.job.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!(
                    "{} / {} frames",
                    self.progress.load(Ordering::Relaxed),
                    viewer.snapshots.len()
                ));
                if ui.button("Cancel").clicked() {
                    self.job = None;
                }
            });

            return;
        }

        ui.horizontal_wrapped(|ui| {
            let before = self.copy;
            if let Some(set) = viewer.get_active_mol_set() {
                let name = if self.copy == 0 {
                    "All protein ranges".into()
                } else {
                    format!("Molecule {}", self.copy)
                };
                egui::ComboBox::from_id_salt("md_tunnel_copy")
                    .selected_text(name)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.copy, 0, "All protein ranges");
                        for (i, m) in set.mols.iter().enumerate() {
                            if m.mol_type == MolType::Peptide {
                                ui.selectable_value(
                                    &mut self.copy,
                                    i + 1,
                                    format!("{} · {}", i + 1, m.mol.ident),
                                );
                            }
                        }
                    });
            }
            if before != self.copy {
                self.series = None;
                self.error.clear();
            }

            if ui
                .button(format!("Track {} frames", viewer.snapshots.len()))
                .clicked()
            {
                self.error = self
                    .start(
                        ui.ctx(),
                        viewer,
                        &state.peptides[protein],
                        settings,
                        active,
                        path,
                    )
                    .err()
                    .unwrap_or_default();
            }
            if let Some(s) = self.series.as_mut().filter(|s| s.path == active)
                && ui.button("Save series…").clicked()
            {
                s.export = FileDialog::new().add_save_extension("CSV", "csv");
                s.export.save_file("bottlenecks.csv");
            }
        });
        if !self.error.is_empty() {
            ui.colored_label(COLOR_AMBER, &self.error);
        }
        let Some(series) = self.series.as_ref().filter(|s| s.path == active) else {
            return;
        };
        let trajectory = state.trajectories.iter().find(|t| t.ui_active);
        let mut points = Vec::with_capacity(series.frames.len());
        let mut open = 0;

        for (i, f) in series.frames.iter().enumerate() {
            let x = trajectory.map_or(i, |t| t.frame_index(i));
            points.push([x as f64, f.throat.radius as f64]);
            open += usize::from(f.throat.radius >= settings.probe);
        }
        ui.label(format!(
            "Fits a {:.2} Å probe in {open}/{} frames · click to view",
            settings.probe,
            points.len()
        ));
        let mut jump = None;
        Plot::new("tunnel_time")
            .height(148.)
            .reset()
            .allow_zoom(false)
            .allow_scroll(false)
            .allow_drag(false)
            .x_axis_label("Frame")
            .y_axis_label("Radius (Å)")
            .include_y(0.)
            .show(ui, |plot| {
                plot.hline(HLine::new("Probe", settings.probe as f64).color(COLOR_AMBER));
                plot.line(
                    Line::new("Bottleneck", points.clone())
                        .color(color(active))
                        .width(1.8),
                );
                if let Some(i) = viewer.current_snapshot.filter(|&i| i < points.len()) {
                    plot.points(
                        Points::new("Current frame", vec![points[i]])
                            .color(Color32::WHITE)
                            .radius(4.),
                    );
                }
                if plot.response().clicked()
                    && let Some(p) = plot.pointer_coordinate()
                {
                    jump = (0..points.len()).min_by(|&i, &j| {
                        (points[i][0] - p.x)
                            .abs()
                            .total_cmp(&(points[j][0] - p.x).abs())
                    });
                }
            });
        if let Some(f) = self.current(state, active) {
            ui.small(format!(
                "Fitted axis · minimum {:.2} Å · fit RMSD {:.2} Å · spheres follow MD playback",
                f.throat.radius, f.rmsd
            ));
        }

        if let Some(i) = jump {
            let md = &mut state.volatile.md_local;
            md.viewer.playing = false;
            if let Err(e) = md.viewer.change_snapshot(i) {
                self.error = e.to_string();

                return;
            }

            md.viewer.current_snapshot = Some(i);
            md.viewer.slider_posit_ui = i;
            md.draw_md_mols = true;
            viewer::draw_mols(state, scene, updates);
            ui.request_repaint();
        }
    }
}
