//! Review run folders before exporting.

use std::{
    collections::HashSet,
    io,
    path::PathBuf,
    thread::{self, JoinHandle},
    time::Duration,
};

use egui::{Button, Context, ScrollArea, Window};
use graphics::Scene;

use crate::{
    file_io::FileDialog,
    md::{runs, trajectory::TrajectorySource},
    project::experiment::archive::Bundle,
    selection::expression,
    state::State,
    util::{handle_err, handle_success},
};

#[derive(Default)]
pub(crate) struct Export {
    pub open: bool,
    included: HashSet<PathBuf>,
    dialog: Option<FileDialog>,
    worker: Option<JoinHandle<io::Result<(PathBuf, usize)>>>,
}

impl Export {
    pub fn reset(&mut self) {
        self.open = false;
        self.included.clear();
        self.dialog = None;
    }

    fn poll(&mut self, state: &mut State, ctx: &Context) {
        if self.worker.as_ref().is_some_and(|job| !job.is_finished()) {
            ctx.request_repaint_after(Duration::from_millis(200));
            return;
        }

        if let Some(job) = self.worker.take() {
            match job
                .join()
                .unwrap_or_else(|_| Err(io::Error::other("Export stopped unexpectedly")))
            {
                Ok((path, 0)) => {
                    handle_success(&mut state.ui, format!("Exported {}", path.display()))
                }
                Ok((path, n)) => handle_success(
                    &mut state.ui,
                    format!(
                        "Exported {} with {n} warnings. See MANIFEST.txt.",
                        path.display()
                    ),
                ),
                Err(e) => handle_err(&mut state.ui, format!("Experiment export failed: {e}")),
            }
        }
    }
}

pub(super) fn show(state: &mut State, scene: &Scene, ctx: &Context) {
    if !state.ui.experiment_export.open
        && state.ui.experiment_export.worker.is_none()
        && state.ui.experiment_export.dialog.is_none()
    {
        return;
    }

    let mut export = std::mem::take(&mut state.ui.experiment_export);
    export.poll(state, ctx);
    let busy = runs::running(state)
        || !state.volatile.ongoing_computations.list().is_empty()
        || !state.volatile.thread_receivers.log_p_jobs.is_empty();

    if let Some(dialog) = &mut export.dialog {
        dialog.update(ctx);
        if let Some(path) = dialog.take_picked() {
            if busy {
                handle_err(
                    &mut state.ui,
                    "Wait for active calculations to finish.".into(),
                );
            } else {
                match Bundle::capture(state, scene, &export.included) {
                    Ok(bundle) => {
                        export.worker = Some(thread::spawn(move || {
                            bundle.write(&path).map(|n| (path, n))
                        }));
                        ctx.request_repaint();
                    }
                    Err(e) => handle_err(&mut state.ui, format!("Could not capture project: {e}")),
                }
            }
            export.dialog = None;
        } else if !matches!(dialog.state(), egui_file_dialog::DialogState::Open) {
            export.dialog = None;
        }
    }

    if export.open {
        let structures = expression::objects(state);
        let originals = structures
            .iter()
            .filter(|(_, _, m)| {
                m.common()
                    .path
                    .as_ref()
                    .is_some_and(|p| state.experiment.originals.contains_key(p))
            })
            .count();
        let mut paths = Vec::new();
        for run in &state.experiment.runs {
            paths.push((
                &run.directory,
                format!(
                    "{} · {} · {}",
                    run.name,
                    run.backend_name(),
                    run.version.as_deref().unwrap_or("version unknown")
                ),
            ));
        }
        for t in &state.trajectories {
            if let TrajectorySource::File(path) = &t.source
                && !paths.iter().any(|(dir, _)| path.starts_with(dir))
            {
                paths.push((path, t.display_name.clone()));
            }
        }

        let window = Window::new("Export experiment")
            .open(&mut export.open)
            .default_width(540.);

        window.show(ctx, |ui| {
            ui.label(format!(
                "{} structures · {originals} captured sources · {} loaded frames",
                structures.len(),
                state.volatile.md_local.viewer.snapshots.len()
            ));
            ui.label("Includes the project, coordinates, settings, citations and a manifest.");
            if !paths.is_empty() {
                ui.separator();
                ui.label("Choose calculation folders and trajectories to include.");
                ui.small("Check entire folders for private files and local paths before sharing.");
                ui.horizontal(|ui| {
                    if ui.button("Select all").clicked() {
                        export
                            .included
                            .extend(paths.iter().map(|(path, _)| (*path).clone()));
                    }
                    if ui.button("Clear").clicked() {
                        export.included.clear();
                    }
                });

                ScrollArea::vertical().max_height(270.).show(ui, |ui| {
                    for (path, label) in &paths {
                        let mut checked = export.included.contains(*path);
                        if ui.checkbox(&mut checked, label).changed() {
                            if checked {
                                export.included.insert((*path).clone());
                            } else {
                                export.included.remove(*path);
                            }
                        }
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(path.display().to_string()).small(),
                            )
                            .wrap(),
                        );
                    }
                });
            }

            ui.separator();
            if export.worker.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Writing experiment ZIP…");
                });
            } else {
                let count = paths
                    .iter()
                    .filter(|(path, _)| export.included.contains(*path))
                    .count();
                let label = if paths.is_empty() {
                    "Save ZIP…".to_owned()
                } else if count == 0 {
                    "Save scene only…".to_owned()
                } else {
                    format!("Save ZIP with {count} of {} items…", paths.len())
                };
                if ui
                    .add_enabled(!busy && export.dialog.is_none(), Button::new(label))
                    .on_disabled_hover_text("Wait for active calculations to finish.")
                    .clicked()
                {
                    let mut dialog = FileDialog::new()
                        .title("Export experiment")
                        .add_save_extension("Experiment ZIP", "zip")
                        .default_save_extension("Experiment ZIP")
                        .default_file_name("experiment.zip");
                    dialog.save_file();
                    export.dialog = Some(dialog);
                }
            }
        });
    }

    state.ui.experiment_export = export;
}
