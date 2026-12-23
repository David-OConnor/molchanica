//! Geometry-linked reaction paths and relaxed scans.

use std::{
    io,
    sync::Arc,
    thread::{self, JoinHandle},
    time::Duration,
};

use bio_files::orca::output::index::Output;
use egui::{Color32, RichText, Slider, Ui, vec2};
use egui_plot::{Line, Plot, Points};

use super::vibrations::{
    preview::Preview,
    surface::{Camera, SurfaceMesh, X, Y},
};
use crate::{
    quantum_chem::{
        pes::{Data, Grid, Source},
        pocket::Report,
        vibrations::{Atom, infer_bonds},
    },
    ui::{COLOR_ACTION, COLOR_AMBER, COLOR_REMOVE},
};

#[derive(Default)]
pub(super) struct Viewer {
    pub sources: Vec<Source>,
    selected: Option<usize>,
    active: bool,
    loading: Option<JoinHandle<io::Result<Data>>>,
    data: Option<Data>,
    error: Option<String>,
    controls: Controls,
}

impl Viewer {
    pub fn active(&self) -> bool {
        self.active
    }

    pub fn select(
        &mut self,
        index: usize,
        output: Option<Arc<Output>>,
        report: Option<Arc<Report>>,
    ) {
        self.active = true;
        if self.selected == Some(index) {
            return;
        }

        let source = self.sources[index].clone();
        self.selected = Some(index);
        self.error = None;
        self.data = None;
        self.loading = Some(thread::spawn(move || {
            let log = output
                .as_ref()
                .map_or("", |out| out.raw(0..out.line_count()));

            source.load(log, report.as_deref())
        }));
    }

    pub fn tabs(&mut self, ui: &mut Ui, output: Option<&Arc<Output>>) {
        if self.sources.is_empty() {
            return;
        }

        ui.horizontal_wrapped(|ui| {
            let label = if output.is_some() {
                "ORCA output"
            } else {
                "Vibrations"
            };
            if ui.selectable_label(!self.active(), label).clicked() {
                self.active = false;
                self.controls.playing = false;
            }

            for i in 0..self.sources.len() {
                if ui
                    .selectable_label(
                        self.active && self.selected == Some(i),
                        self.sources[i].label(),
                    )
                    .clicked()
                {
                    self.select(i, output.cloned(), None);
                }
            }
        });
    }

    pub fn show(&mut self, ui: &mut Ui) {
        if self.loading.as_ref().is_some_and(JoinHandle::is_finished) {
            match self.loading.take().unwrap().join() {
                Ok(Ok(d)) => {
                    self.controls = Controls::new(&d);
                    self.data = Some(d);
                }
                Ok(Err(e)) => self.error = Some(e.to_string()),
                Err(_) => self.error = Some("Could not load these samples.".into()),
            }
        }

        if let Some(d) = &self.data {
            self.controls.show(ui, d);
        } else if let Some(e) = &self.error {
            ui.colored_label(COLOR_REMOVE, e);
        } else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Reading energies and geometries…");
            });
            ui.ctx().request_repaint_after(Duration::from_millis(80));
        }
    }
}

#[derive(Default)]
struct Controls {
    frame: usize,
    zero: usize,
    by_step: bool,
    playing: bool,
    next: f64,
    fps: f64,
    camera: Camera,
    ceiling: f64,
    preview: Preview,
    cached: Option<usize>,
    atoms: Vec<Atom>,
    bonds: Vec<[usize; 2]>,
}

impl Controls {
    fn new(d: &Data) -> Self {
        Self {
            frame: d.ts.unwrap_or_else(|| {
                if d.grid.is_some() {
                    d.lowest
                } else {
                    d.highest
                }
            }),
            zero: if d.ts.is_some() { 0 } else { d.lowest },
            ceiling: d.relative(d.highest, d.lowest),
            camera: Camera::scan(),
            fps: 8.,
            ..Default::default()
        }
    }

    fn show(&mut self, ui: &mut Ui, d: &Data) {
        let sparse = d.ts.is_none() && d.grid.is_none() && d.axes.len() > 1 && !d.paired;

        if self.playing {
            let now = ui.input(|i| i.time);
            let last = d.samples.len() - 1;
            if now >= self.next {
                self.frame = (self.frame + 1).min(last);
                self.playing = self.frame < last;
                self.next = now + 1. / self.fps;
            }
        }

        ui.separator();
        self.header(ui, d, sparse);

        let available = ui.available_height() - 64.;
        let height = if d.elements.is_empty() {
            available - 36.
        } else {
            available * 0.52
        }
        .max(130.);
        if let Some(g) = &d.grid {
            self.surface(ui, d, g, height);
        } else {
            self.profile(ui, d, sparse, height);
        }

        self.navigation(ui, d, sparse);
        self.geometry(ui, d);
    }

    fn header(&mut self, ui: &mut Ui, d: &Data, sparse: bool) {
        let last = d.samples.len() - 1;

        ui.horizontal_wrapped(|ui| {
            if let Some(g) = &d.grid {
                ui.strong(format!(
                    "3D PES  ·  {} × {} relaxed scan",
                    g.x.len(),
                    g.y.len()
                ));
                if ui.button("Top view").clicked() {
                    self.camera.overhead();
                }
                if ui.button("3D view").clicked() {
                    self.camera = Camera::scan();
                }

                egui::ComboBox::from_id_salt("grid_lows")
                    .selected_text(format!("Grid lows ({})", g.lows.len()))
                    .show_ui(ui, |ui| {
                        if g.lows.is_empty() {
                            ui.label("No interior lows");
                        }

                        for &k in &g.lows {
                            let i = g.rows[k];
                            let p = &d.samples[i].coordinates;
                            let energy = d.relative(i, self.zero);
                            let label =
                                format!("X {:.3}   Y {:.3}   {energy:+.2} kcal/mol", p[0], p[1]);

                            ui.selectable_value(&mut self.frame, i, label);
                        }
                    })
                    .response
                    .on_hover_text(
                        "Lower than all eight neighbors. Confirm with unconstrained optimizations.",
                    );
            } else {
                ui.strong(format!("{}  ·  {} samples", d.title, last + 1));
                ui.label("Zero");
                ui.selectable_value(
                    &mut self.zero,
                    0,
                    if d.ts.is_some() { "Reactant" } else { "First" },
                );
                if let Some(ts) = d.ts {
                    ui.selectable_value(&mut self.zero, ts, "TS");
                }
                if d.lowest != 0 && Some(d.lowest) != d.ts {
                    ui.selectable_value(&mut self.zero, d.lowest, "Lowest");
                }
                if !sparse && (d.axes.len() == 1 || d.paired || d.distance[last] > 0.) {
                    ui.checkbox(&mut self.by_step, "By frame");
                }
            }

            if !d.elements.is_empty() && ui.button("Reset molecule").clicked() {
                self.preview.reset();
            }
        });

        if let Some(msg) = &d.warning {
            ui.colored_label(COLOR_AMBER, msg);
        }

        if let Some(g) = &d.grid {
            ui.horizontal_wrapped(|ui| {
                for (label, color, values, name) in
                    [("X", X, &g.x, &d.axes[0]), ("Y", Y, &g.y, &d.axes[1])]
                {
                    let (a, b) = (values[0], values.last().unwrap());
                    ui.colored_label(color, format!("{label}   {name}   {a:.3} to {b:.3}"));
                }

                let span = d.relative(d.highest, d.lowest);
                if span > 0. {
                    ui.add(
                        Slider::new(&mut self.ceiling, span * 0.001..=span)
                            .text("Display cap (kcal/mol)")
                            .logarithmic(true),
                    )
                    .on_hover_text(
                        "Flatten high energies. Readouts and grid lows keep their actual values.",
                    );
                    if ui.small_button("Full range").clicked() {
                        self.ceiling = span;
                    }
                }
            });
        } else if d.paired {
            ui.weak("Simultaneous scan · coordinates move together. Scan independently to sample a 3D surface.");
        } else if sparse {
            ui.weak("A surface needs every combination of two coordinates. Showing individual samples in file order.");
        } else if let Some(ts) = d.ts {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(X, format!("Reactant   {:+.2}", d.relative(0, self.zero)));
                ui.colored_label(
                    COLOR_AMBER,
                    format!("TS   {:+.2}", d.relative(ts, self.zero)),
                );
                ui.colored_label(
                    Y,
                    format!("Product   {:+.2} kcal/mol", d.relative(last, self.zero)),
                );
                ui.weak("Two optimizations joined at the TS");
            });
        }
    }

    fn navigation(&mut self, ui: &mut Ui, d: &Data, sparse: bool) {
        let last = d.samples.len() - 1;

        ui.horizontal_wrapped(|ui| {
            if d.grid.is_none() && !sparse {
                if ui
                    .button(if self.playing { "Pause" } else { "Play" })
                    .clicked()
                {
                    self.playing = !self.playing;
                    if self.playing && self.frame == last {
                        self.frame = 0;
                    }
                    self.next = ui.input(|i| i.time) + 1. / self.fps;
                }

                ui.add(
                    egui::DragValue::new(&mut self.fps)
                        .range(1.0..=60.)
                        .suffix(" fps"),
                );
            }

            let before = self.frame;
            if ui.button("◀").clicked() {
                self.frame = self.frame.saturating_sub(1);
            }
            let mut n = self.frame + 1;
            ui.add(Slider::new(&mut n, 1..=last + 1).show_value(false));
            self.frame = n - 1;
            if ui.button("▶").clicked() {
                self.frame = (self.frame + 1).min(last);
            }
            ui.monospace(format!("{} / {}", self.frame + 1, last + 1));

            if let Some(ts) = d.ts {
                ui.selectable_value(&mut self.frame, 0, "Reactant");
                ui.selectable_value(&mut self.frame, ts, "TS");
                ui.selectable_value(&mut self.frame, last, "Product");
            } else {
                ui.selectable_value(&mut self.frame, d.lowest, "Lowest");
                ui.selectable_value(&mut self.frame, d.highest, "Highest");
            }
            if before != self.frame {
                self.playing = false;
            }
        });

        if self.playing {
            let now = ui.input(|i| i.time);
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f64((self.next - now).max(0.)));
        }
    }

    fn geometry(&mut self, ui: &mut Ui, d: &Data) {
        let s = &d.samples[self.frame];
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!(
                    "ΔE  {:+.3} kcal/mol",
                    d.relative(self.frame, self.zero)
                ))
                .color(COLOR_ACTION)
                .strong(),
            );
            ui.monospace(format!("{:.9} Eh", s.energy));
            for (axis, v) in d.axes.iter().zip(&s.coordinates) {
                ui.label(format!("{axis}  {v:.3}"));
            }
        });
        if s.positions.is_empty() {
            ui.weak("No saved geometry for this point. Keep the matching .allxyz or numbered XYZ files beside the scan.");
        } else {
            if self.cached != Some(self.frame) {
                self.atoms = d
                    .elements
                    .iter()
                    .zip(&s.positions)
                    .map(|(el, &p)| Atom::new(&el.to_letter(), p, None))
                    .collect();
                self.bonds = infer_bonds(&self.atoms);
                self.cached = Some(self.frame);
            }
            if let Some(label) = d.subset {
                ui.weak(label);
            }
            self.preview.geometry(
                ui,
                ui.available_height().max(114.),
                &self.atoms,
                &self.bonds,
                &d.indices,
            );
        }
    }

    fn profile(&mut self, ui: &mut Ui, d: &Data, sparse: bool, height: f32) {
        let steps = self.by_step || sparse;
        let coord = !steps && d.ts.is_none() && !d.axes.is_empty();
        let distance = !steps && !coord && *d.distance.last().unwrap() > 0.;
        let axis = if coord {
            d.axes[0].as_str()
        } else if distance {
            if d.ts.is_some() {
                "Cumulative ligand displacement (Å)"
            } else {
                "Cumulative Cartesian displacement (Å)"
            }
        } else {
            "Frame"
        };
        let points: Vec<_> = d
            .samples
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let x = if coord {
                    s.coordinates[0]
                } else if distance {
                    d.distance[i]
                } else {
                    (i + 1) as f64
                };

                [x, d.relative(i, self.zero)]
            })
            .collect();

        Plot::new("reaction-energy")
            .height(height)
            .allow_drag(false)
            .allow_scroll(false)
            .allow_zoom(false)
            .x_axis_label(axis.to_owned())
            .y_axis_label("ΔE (kcal/mol)")
            .reset()
            .show(ui, |plot| {
                if let Some(ts) = d.ts {
                    if ts > 1 {
                        plot.line(
                            Line::new("Reactant branch", points[..=ts].to_vec())
                                .color(X)
                                .width(2.),
                        );
                    }
                    if points.len() > ts + 2 {
                        plot.line(
                            Line::new("Product branch", points[ts..].to_vec())
                                .color(Y)
                                .width(2.),
                        );
                    }
                    for (i, label, color) in [
                        (0, "Reactant", X),
                        (ts, "TS", COLOR_AMBER),
                        (points.len() - 1, "Product", Y),
                    ] {
                        plot.points(Points::new(label, vec![points[i]]).color(color).radius(5.));
                    }
                } else if !sparse {
                    plot.line(Line::new(d.title, points.clone()).color(X).width(2.));
                }
                plot.points(
                    Points::new("Samples", points.clone())
                        .color(Color32::from_white_alpha(160))
                        .radius(2.),
                );
                if plot.response().clicked()
                    && let Some(p) = plot.pointer_coordinate()
                {
                    let mouse = plot.screen_from_plot(p);
                    self.frame = (0..points.len())
                        .min_by_key(|&i| {
                            mouse.distance_sq(plot.screen_from_plot(points[i].into())) as u64
                        })
                        .unwrap();
                    self.playing = false;
                }
                plot.points(
                    Points::new("Selected", vec![points[self.frame]])
                        .radius(6.)
                        .color(COLOR_ACTION),
                );
            });
    }

    fn surface(&mut self, ui: &mut Ui, d: &Data, g: &Grid, height: f32) {
        fn axis(values: &[f64]) -> Vec<f32> {
            let span = values.last().unwrap() - values[0];

            values
                .iter()
                .map(|&v| (2. * (v - values[0]) / span - 1.) as f32)
                .collect()
        }

        let x = axis(&g.x);
        let y = axis(&g.y);
        let values: Vec<_> = g
            .rows
            .iter()
            .map(|&i| d.relative(i, self.zero).min(self.ceiling))
            .collect();
        let position = |i: usize| vec2(x[i / y.len()], y[i % y.len()]);
        let i = g.rows.iter().position(|&i| i == self.frame).unwrap();
        let mesh = SurfaceMesh {
            xs: &x,
            ys: &y,
            values: &values,
            selected: (position(i), values[i]),
            harmonic: None,
            lows: &g.lows,
            capped: self.ceiling < d.relative(d.highest, d.lowest),
        };
        if let Some(p) = self.camera.draw(ui, height, mesh) {
            let dist = |i: usize| (position(i) - p).length_sq();
            let k = (0..values.len())
                .min_by(|&a, &b| dist(a).total_cmp(&dist(b)))
                .unwrap();
            self.frame = g.rows[k];
        }
    }
}
