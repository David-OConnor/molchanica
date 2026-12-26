//! Mode selector, molecular preview and local harmonic analysis.

pub(super) mod preview;
pub(super) mod surface;

use std::{
    f64::consts::TAU,
    fs, io,
    path::PathBuf,
    sync::Arc,
    thread::{self, JoinHandle},
    time::Duration,
};

use bio_files::orca::output::index::Output;
use egui::{Button, Color32, Id, RichText, ScrollArea, Slider, Ui};
use egui_file_dialog::{DialogState, FileDialogConfig};
use egui_plot::{Line, PlotPoints, Points};

use super::{chart, table};
use crate::{
    file_io::FileDialog,
    quantum_chem::vibrations::{Analysis, Mode},
    ui::{
        COL_SPACING, COLOR_ACTION, COLOR_ACTIVE, COLOR_AMBER, COLOR_HIGHLIGHT, COLOR_REMOVE,
        ROW_SPACING, misc::wrap_together,
    },
};

#[derive(Default)]
pub(super) struct Viewer {
    pub index: Option<usize>,
    pub requested: Option<usize>,
    task: Option<JoinHandle<io::Result<Analysis>>>,
    analysis: Option<Analysis>,
    error: Option<String>,
    controls: Controls,
}

impl Viewer {
    pub fn loading(&self) -> bool {
        self.task.as_ref().is_some_and(|task| !task.is_finished())
    }

    pub fn load(&mut self, path: PathBuf, log: Option<(Arc<Output>, usize)>) {
        self.analysis = None;
        self.error = None;
        self.controls = Controls::default();
        self.task = Some(thread::spawn(move || match log {
            Some((out, i)) => Analysis::from_output(&path, &out, i),
            None => Analysis::load(&path),
        }));
    }

    pub fn selected_number(&self) -> Option<usize> {
        let mode = self.analysis.as_ref()?.modes.get(self.controls.selected)?;

        Some(mode.data.mode)
    }

    pub fn show(&mut self, ui: &mut Ui) {
        if self.task.as_ref().is_some_and(JoinHandle::is_finished) {
            match self.task.take().unwrap().join() {
                Ok(Ok(a)) => {
                    self.controls.preview.focus = a.atoms.len() > 80;
                    self.analysis = Some(a);
                }
                Ok(Err(e)) => self.error = Some(e.to_string()),
                Err(_) => self.error = Some("Could not load normal modes.".into()),
            }
        }

        if let Some(a) = &self.analysis {
            if let Some(id) = self.requested.take()
                && let Some(i) = a.modes.iter().position(|m| m.data.mode == id)
            {
                self.controls.selected = i;
                self.controls.center = true;
            }

            self.controls.show(ui, a);
        } else if let Some(error) = &self.error {
            ui.colored_label(COLOR_REMOVE, error);
        } else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Reading normal modes…");
            });
            ui.ctx().request_repaint_after(Duration::from_millis(50));
        }
    }
}

#[derive(Default, PartialEq)]
enum View {
    #[default]
    Motion,
    Energy,
    Surface,
    Hessian,
}

struct Controls {
    selected: usize,
    center: bool,
    view: View,
    preview: preview::Preview,
    surface: surface::Surface,
    playing: bool,
    phase: f64,
    speed: f64,
    amplitude: f64,
    full_system: bool,
    curvature: Option<(usize, f64)>,
    matrix: Option<egui::TextureHandle>,
    save: Option<(Box<FileDialog>, String)>,
    message: Option<Result<String, String>>,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            selected: 0,
            center: true,
            view: View::Motion,
            preview: preview::Preview::default(),
            surface: surface::Surface::default(),
            playing: true,
            phase: 0.,
            speed: 0.7,
            amplitude: 0.35,
            full_system: false,
            curvature: None,
            matrix: None,
            save: None,
            message: None,
        }
    }
}

fn labeled_slider(ui: &mut Ui, text: &str, slider: Slider<'_>) -> egui::Response {
    wrap_together(ui, text, |ui| {
        let label = ui.label(text);

        ui.add(slider).labelled_by(label.id) | label
    })
}

impl Controls {
    fn show(&mut self, ui: &mut Ui, a: &Analysis) {
        if a.modes.is_empty() {
            if let Some(warning) = &a.warning {
                ui.colored_label(COLOR_AMBER, warning);
            }
            self.hessian(ui, a, (ui.available_height() - 50.).max(150.));

            return;
        }

        let imaginary = a.modes.iter().take_while(|m| m.data.imaginary).count();
        ui.horizontal_wrapped(|ui| {
            if !a.atoms.is_empty() {
                ui.strong(format!("{} atoms", a.atoms.len()));
                ui.label(a.source.file_name().unwrap_or_default().to_string_lossy())
                    .on_hover_text(a.source.display().to_string());
                ui.separator();
            }
            ui.label(format!("{} nonzero modes", a.modes.len()));
            ui.colored_label(if imaginary > 0 { COLOR_AMBER } else { COLOR_ACTIVE },
                format!("{imaginary} imaginary"))
                .on_hover_text("At a converged first-order saddle, check that the single imaginary mode follows the intended reaction.");
            if imaginary > 0 && ui.small_button("Next imaginary").clicked() {
                self.selected = if self.selected < imaginary { (self.selected + 1) % imaginary } else { 0 };
                self.center = true;
            }
        });
        if let Some(warning) = &a.warning {
            ui.colored_label(COLOR_AMBER, warning);
        }

        ui.horizontal_top(|ui| {
            let left = (ui.available_width() * 0.33).clamp(245., 365.);
            ui.vertical(|ui| {
                ui.set_width(left);
                self.selector(ui, a);
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.set_width(ui.available_width());
                ScrollArea::vertical()
                    .id_salt("mode_controls")
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.detail(ui, a));
            });
        });

        if let Some((dialog, text)) = &mut self.save {
            dialog.update(ui.ctx());
            if let Some(path) = dialog.take_picked() {
                self.message = Some(
                    fs::write(&path, text.as_bytes())
                        .map(|_| format!("Saved {}", path.display()))
                        .map_err(|e| format!("Could not save XYZ. {e}")),
                );
                self.save = None;
            } else if *dialog.state() == DialogState::Cancelled {
                self.save = None;
            }
        }
    }

    fn selector(&mut self, ui: &mut Ui, a: &Analysis) {
        let selected = &a.modes[self.selected].data;
        let ir: Vec<_> = a
            .modes
            .iter()
            .filter(|m| !m.data.imaginary)
            .filter_map(|m| Some([m.data.frequency_cm1, m.data.ir_intensity_km_mol?]))
            .collect();
        if !ir.is_empty() {
            chart("Wavenumber (cm^-1)", "IR (km/mol)", ui)
                .include_y(0.)
                .show(ui, |plot| {
                    plot.points(
                        Points::new("IR", ir)
                            .stems(0.)
                            .radius(1.8)
                            .color(COLOR_HIGHLIGHT),
                    );
                    if !selected.imaginary
                        && let Some(intensity) = selected.ir_intensity_km_mol
                    {
                        plot.points(
                            Points::new("Selected", vec![[selected.frequency_cm1, intensity]])
                                .stems(0.)
                                .radius(4.)
                                .color(COLOR_ACTION),
                        );
                    }
                    if plot.response().clicked()
                        && let Some(p) = plot.pointer_coordinate()
                    {
                        let distance = |m: &Mode| (m.data.frequency_cm1 - p.x).abs();
                        if let Some((i, _)) = a
                            .modes
                            .iter()
                            .enumerate()
                            .filter(|(_, m)| {
                                !m.data.imaginary && m.data.ir_intensity_km_mol.is_some()
                            })
                            .min_by(|(_, x), (_, y)| distance(x).total_cmp(&distance(y)))
                        {
                            self.selected = i;
                            self.center = true;
                        }
                    }
                });
        } else {
            ui.weak("No IR intensities reported");
        }

        ui.horizontal(|ui| {
            if ui
                .add_enabled(self.selected > 0, Button::new("◀"))
                .clicked()
            {
                self.selected -= 1;
                self.center = true;
            }
            if ui
                .add_enabled(self.selected + 1 < a.modes.len(), Button::new("▶"))
                .clicked()
            {
                self.selected += 1;
                self.center = true;
            }
            ui.label(format!("Row {} of {}", self.selected + 1, a.modes.len()));
        });
        ui.monospace(format!("{:>5} {:>11} {:>10}", "Mode", "cm^-1", "IR km/mol"));
        let pinned = a
            .modes
            .iter()
            .take(3)
            .take_while(|m| m.data.imaginary)
            .count();
        let selected = self.selected.saturating_sub(pinned);
        let mut row = |ui: &mut Ui, i: usize| {
            let m = &a.modes[i].data;
            let ir = m
                .ir_intensity_km_mol
                .map_or_else(|| "—".to_owned(), |v| format!("{v:.2}"));
            let freq = if m.imaginary {
                format!("{:.2}i", m.frequency_cm1.abs())
            } else {
                format!("{:.2}", m.frequency_cm1)
            };
            let text = RichText::new(format!("{:>5} {freq:>11} {ir:>10}", m.mode)).monospace();
            let text = if m.imaginary {
                text.strong().color(COLOR_AMBER)
            } else {
                text
            };
            if ui.selectable_label(i == self.selected, text).clicked() {
                self.selected = i;
            }
        };

        for i in 0..pinned {
            row(ui, i);
        }

        table(
            ui,
            "modes",
            a.modes.len() - pinned,
            selected,
            &mut self.center,
            |ui, i| row(ui, i + pinned),
        );
    }

    fn detail(&mut self, ui: &mut Ui, a: &Analysis) {
        let mode = &a.modes[self.selected];
        let m = &mode.data;
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("Mode {}", m.mode));
            if m.imaginary {
                ui.colored_label(COLOR_AMBER, format!("{:.2}i cm^-1  ·  Imaginary", m.frequency_cm1.abs()))
                    .on_hover_text("The animation illustrates the two directions of negative curvature. Its speed is arbitrary.");
            } else {
                ui.colored_label(COLOR_ACTION, format!("{:.2} cm^-1", m.frequency_cm1));
            }
            if let Some(ir) = m.ir_intensity_km_mol {
                ui.label(format!("IR   {ir:.2} km/mol"));
            }
        });
        if mode.direction.is_empty() {
            ui.weak("No displacement vector available for this mode.");
            return;
        }

        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.view, View::Motion, "3D motion");
            ui.selectable_value(&mut self.view, View::Energy, "Local PES");
            if a.modes.len() > 1 {
                ui.selectable_value(&mut self.view, View::Surface, "Harmonic 3D PES")
                    .on_hover_text("Local harmonic surface along two modes. Choose an imaginary and a stable mode for a saddle.");
            }
            if a.hessian.is_some() {
                ui.selectable_value(&mut self.view, View::Hessian, "Hessian");
            }
            if self.view != View::Hessian {
                ui.separator();
                if ui.small_button("Reset view").clicked() {
                    self.preview.reset();
                    self.surface.reset_view();
                }
                if ui.checkbox(&mut self.preview.focus, "Focus motion")
                    .on_hover_text("Focus on the selected mode (X) and neighbors up to three bonds away.")
                    .changed()
                {
                    self.preview.reset();
                }
            }
        });

        let height = (ui.available_height() - 128.).max(194.);
        if self.view == View::Hessian {
            self.hessian(ui, a, height + 70.);
            return;
        }

        if self.view == View::Surface {
            self.surface.show(ui, a, self.selected, &mut self.preview);

            return;
        }

        if self.playing {
            let dt = ui.input(|i| i.stable_dt.min(0.1)) as f64;
            self.phase = (self.phase + TAU * dt * self.speed) % TAU;
            ui.ctx().request_repaint_after(Duration::from_millis(16));
        }

        let energy = self.view == View::Energy;
        let h = if energy {
            (height * 0.55).max(150.)
        } else {
            height
        };
        self.preview
            .draw(ui, h, a, mode, self.amplitude * self.phase.sin(), None);
        if energy {
            self.energy(ui, a, mode, (height - h - 34.).max(120.));
        }

        ui.add_space(ROW_SPACING / 2.);
        self.playback(ui);
        ui.add_space(ROW_SPACING / 2.);
        self.export(ui, a, mode);
    }

    fn playback(&mut self, ui: &mut Ui) {
        ui.spacing_mut().slider_width = (ui.available_width() * 0.14).clamp(50., 98.);
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(if self.playing { "Pause" } else { "Play" })
                .clicked()
            {
                self.playing = !self.playing;
            }

            ui.add_space(COL_SPACING / 2.);
            labeled_slider(
                ui,
                "Amplitude:",
                Slider::new(&mut self.amplitude, 0.01..=1.5)
                    .suffix(" Å")
                    .fixed_decimals(2),
            )
            .on_hover_text(
                "Maximum displacement of the most mobile atom from its reference position.",
            );

            ui.add_space(COL_SPACING / 2.);
            labeled_slider(
                ui,
                "Speed:",
                Slider::new(&mut self.speed, 0.05..=3.)
                    .suffix(" cycles/s")
                    .fixed_decimals(2),
            );
        });

        ui.add_space(ROW_SPACING / 2.);
        ui.horizontal_wrapped(|ui| {
            for (label, value) in [("−A", -1.), ("Center", 0.), ("+A", 1.)] {
                if ui
                    .button(label)
                    .on_hover_text("Pause at this displacement.")
                    .clicked()
                {
                    self.phase = value * TAU / 4.;
                    self.playing = false;
                }
            }

            ui.add_space(COL_SPACING / 2.);
            let mut frame = self.phase.sin() * self.amplitude;
            if labeled_slider(
                ui,
                "Displacement:",
                Slider::new(&mut frame, -self.amplitude..=self.amplitude)
                    .clamping(egui::SliderClamping::Edits)
                    .suffix(" Å")
                    .fixed_decimals(3),
            )
            .changed()
            {
                self.phase = (frame / self.amplitude).clamp(-1., 1.).asin();
                self.playing = false;
            }
        });

        ui.add_space(ROW_SPACING / 2.);
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.preview.arrows, "Displacement vectors");
            if self.preview.arrows {
                ui.add_space(COL_SPACING / 2.);
                labeled_slider(
                    ui,
                    "Scale:",
                    Slider::new(&mut self.preview.scale, 0.1..=4.).suffix("×"),
                );

                ui.add_space(COL_SPACING / 2.);
                labeled_slider(
                    ui,
                    "Cutoff:",
                    Slider::new(&mut self.preview.cutoff, 0..=100).suffix("%"),
                )
                .on_hover_text("Hide arrows shorter than this fraction of the longest one.");
            }
        });
    }

    fn export(&mut self, ui: &mut Ui, a: &Analysis, mode: &Mode) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Export XYZ");
            for (label, sign, suffix) in [("Save −A…", -1., "minus"), ("Save +A…", 1., "plus")] {
                if ui.button(label).on_hover_text(format!(
                    "Save at {:+.2} Å, independent of playback. The sign of a mode is arbitrary.", self.amplitude * sign
                )).clicked() {
                    let config = FileDialogConfig::default().add_save_extension("XYZ", "xyz");
                    let mut dialog = FileDialog::with_config(config)
                        .id(Id::unique("displaced_xyz"))
                        .title("Save displaced geometry")
                        .default_save_extension("XYZ")
                        .default_file_name(&format!("mode-{}-{suffix}.xyz", mode.data.mode));
                    dialog.save_file();
                    self.message = None;
                    self.save = Some((Box::new(dialog), a.xyz(mode, self.amplitude * sign, self.full_system)));
                }
            }
            if let Some(n) = a.full_count() {
                ui.checkbox(&mut self.full_system, format!("Full system ({n} atoms)"))
                    .on_hover_text(format!("Include the matching XYZ coordinates outside the {} Hessian atoms.", a.atoms.len()));
            } else {
                ui.weak(format!("{} atoms", a.atoms.len()));
            }
        });
        if let Some(message) = &self.message {
            match message {
                Ok(s) => ui.colored_label(COLOR_ACTIVE, s),
                Err(e) => ui.colored_label(COLOR_REMOVE, e),
            };
        }
    }

    fn energy(&mut self, ui: &mut Ui, a: &Analysis, mode: &Mode, height: f32) {
        if self.curvature.is_none_or(|(i, _)| i != self.selected) {
            self.curvature = a.curvature(mode).map(|k| (self.selected, k));
        }

        let Some((_, k)) = self.curvature else {
            ui.weak("No curvature data.");
            return;
        };

        let point = |x: f64| [x, 0.5 * k * x * x];
        let curve =
            PlotPoints::from_iter((-64..=64).map(|i| point(self.amplitude * i as f64 / 64.)));
        chart("Peak displacement (Å)", "ΔE (kcal/mol)", ui)
            .height(height)
            .show(ui, |plot| {
                plot.line(Line::new("Harmonic", curve).color(COLOR_HIGHLIGHT));
                plot.points(
                    Points::new("Frame", vec![point(self.phase.sin() * self.amplitude)])
                        .radius(4.)
                        .color(COLOR_AMBER),
                );
                if plot.response().clicked()
                    && let Some(p) = plot.pointer_coordinate()
                {
                    self.phase = (p.x / self.amplitude).clamp(-1., 1.).asin();
                    self.playing = false;
                }
            });

        let source = if a.hessian.is_some() {
            "Hessian"
        } else {
            "frequency and masses"
        };
        ui.weak(format!("Harmonic estimate from {source} · click to inspect a frame"))
            .on_hover_text("Quadratic term only. A local approximation near a stationary point, without a gradient, relaxation or an IRC calculation.");
    }

    fn hessian(&mut self, ui: &mut Ui, a: &Analysis, height: f32) {
        let Some(h) = &a.hessian else {
            return;
        };
        let n = h.len();
        let texture = self.matrix.get_or_insert_with(|| {
            let side = n.min(1024);
            let mut values = vec![0_f64; side * side];
            for (x, col) in h.iter().enumerate() {
                for (y, &v) in col.iter().enumerate() {
                    let cell = &mut values[(y * side / n) * side + x * side / n];
                    if v.abs() > cell.abs() {
                        *cell = v;
                    }
                }
            }

            let max = values.iter().map(|v| v.abs()).fold(1e-12, f64::max);
            let pixels = values
                .into_iter()
                .map(|v| {
                    let base = if v < 0. {
                        Color32::from_rgb(72, 177, 249)
                    } else {
                        Color32::from_rgb(255, 146, 70)
                    };

                    Color32::from_gray(23).lerp_to_gamma(base, (v.abs() / max).powf(0.33) as f32)
                })
                .collect();

            ui.ctx().load_texture(
                "Cartesian Hessian",
                egui::ColorImage::new([side, side], pixels),
                egui::TextureOptions::NEAREST,
            )
        });
        ui.label(format!("Cartesian Hessian  ·  {n} × {n}  ·  Eh/bohr²"));
        let size = egui::Vec2::splat(ui.available_width().min(height));
        let response = ui.add(egui::Image::new((texture.id(), size)));
        if let Some(p) = response.hover_pos() {
            let point = (p - response.rect.min) / size.x * n as f32;
            let x = (point.x as usize).min(n - 1);
            let y = (point.y as usize).min(n - 1);
            let axis = |i: usize| {
                format!(
                    "{}{} {}",
                    a.atoms.get(i / 3).map_or("Atom ", |a| &a.label),
                    i / 3,
                    ["x", "y", "z"][i % 3]
                )
            };
            response.on_hover_text(format!(
                "{} × {}   {:+.6} Eh/bohr²",
                axis(y),
                axis(x),
                h[x][y]
            ));
        }
        ui.weak("Blue negative  ·  orange positive  ·  hover for atom and axis")
            .on_hover_text("Zero-based atom indices. Color shows the cube root of relative magnitude. Large matrices show the strongest entry per pixel block.");
    }
}
