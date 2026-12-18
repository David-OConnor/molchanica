//! Interactive browser for ORCA text output.

mod source;

use std::{
    path::PathBuf,
    sync::Arc,
    thread::{self, JoinHandle},
    time::Duration,
};

use bio_files::orca::output::index::{Energy, Mode, Output, Step, StepKind};
use egui::{Button, Grid, Id, RichText, ScrollArea, Ui};
use egui_file_dialog::FileDialog;
use egui_plot::{Line, Plot, PlotPoints, Points};

use super::{popup, quantum_chem::orca::filter_extension, show_popup};
use crate::{
    quantum_chem::KCAL_PER_HARTREE,
    state::StateUi,
    ui::{
        COLOR_ACTION, COLOR_ACTIVE, COLOR_AMBER, COLOR_HIGHLIGHT, COLOR_REMOVE,
        util::open_in_default_app,
    },
};

const TITLE: &str = "ORCA output";

#[derive(Default)]
pub(crate) struct Browser {
    open: bool,
    foreground: bool,
    dialog: Option<FileDialog>,
    path: PathBuf,
    loading: Option<JoinHandle<std::io::Result<Output>>>,
    error: Option<String>,
    output: Option<Arc<Output>>,
    view: View,
}

impl StateUi {
    pub(crate) fn browse_orca(&mut self, path: Option<PathBuf>) {
        self.popup.focus_window = Some(Id::unique(TITLE));
        self.orca_output.open = true;
        if let Some(path) = path {
            self.orca_output.load(path);
        } else {
            self.orca_output.pick();
        }
    }
}

impl Browser {
    pub(crate) fn source_active(&self) -> bool {
        self.foreground && self.view.page == Page::Source
    }

    fn pick(&mut self) {
        let dialog = self.dialog.get_or_insert_with(|| {
            let mut dialog = FileDialog::new().id(Id::unique("pick_orca_output"));
            filter_extension(dialog.config_mut(), "out");

            dialog
        });
        dialog.pick_file();
    }

    fn load(&mut self, path: PathBuf) {
        self.path = path.clone();
        self.error = None;
        self.output = None;
        self.view = View::default();
        self.loading = Some(thread::spawn(move || Output::load(&path)));
    }

    pub(super) fn show(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }

        if let Some(dialog) = &mut self.dialog {
            dialog.update(ctx);
            if let Some(path) = dialog.take_picked() {
                self.load(path);
            }
        }

        if self.loading.as_ref().is_some_and(JoinHandle::is_finished) {
            match self.loading.take().unwrap().join() {
                Ok(Ok(out)) => {
                    self.view = View::new(&out);
                    self.output = Some(Arc::new(out));
                }
                Ok(Err(e)) => self.error = Some(format!("Couldn't read output. {e}")),
                Err(_) => self.error = Some("Couldn't index this output.".into()),
            }
        }

        let window = popup(TITLE)
            .id(Id::unique(TITLE))
            .default_pos([90., 80.])
            .default_size([960., 700.])
            .min_size([670., 440.]);
        self.foreground = false;
        self.open = show_popup(window, ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Open .out…").clicked() {
                    self.pick();
                }
                if !self.path.as_os_str().is_empty() {
                    if ui
                        .add_enabled(self.loading.is_none(), Button::new("Reload"))
                        .clicked()
                    {
                        self.load(self.path.clone());
                    }

                    if ui
                        .add_enabled(self.output.is_some(), Button::new("Open raw"))
                        .on_hover_text("Open this .out file in the system's default application.")
                        .clicked()
                    {
                        self.error = open_in_default_app(&self.path)
                            .err()
                            .map(|e| format!("Couldn't open the .out file. {e}"));
                    }

                    let path = self.path.display().to_string();
                    ui.add(egui::Label::new(&path).truncate())
                        .on_hover_text(path);
                }
            });

            if let Some(error) = &self.error {
                ui.colored_label(COLOR_REMOVE, error);
            }

            if let Some(out) = &self.output {
                self.foreground = ui.memory(|mem| {
                    let top = mem
                        .layer_ids()
                        .filter(|layer| {
                            layer.order == egui::Order::Middle
                                && mem.areas().is_visible(layer)
                                && mem.areas().parent_layer(*layer).is_none()
                        })
                        .last();

                    top == Some(ui.layer_id()) && mem.top_modal_layer().is_none()
                });

                if self.source_active()
                    && !ctx.text_edit_focused()
                    && !egui::Popup::is_any_open(ctx)
                {
                    self.view.source.arrow_keys(ui, out);
                }

                self.view.show(ui, out);
            } else if self.loading.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Indexing ORCA output…");
                });
                ctx.request_repaint_after(Duration::from_millis(100));
            } else if self.error.is_none() {
                ui.weak("Open an ORCA .out file to inspect the calculation.");
            }
        });

        if !self.open {
            *self = Self::default();
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq)]
enum Page {
    #[default]
    Overview,
    Geometry,
    Scf,
    Frequencies,
    Messages,
    Source,
}

#[derive(Default)]
struct View {
    page: Page,
    back: Page,
    links: Vec<(&'static str, usize)>,
    step: usize,
    scf: usize,
    iteration: usize,
    spectrum: usize,
    mode: usize,
    center_row: bool,
    source: source::Source,
}

impl View {
    fn new(out: &Output) -> Self {
        let links = [
            ("CARTESIAN COORDINATES (ANG", "Coordinates"),
            ("BASIS SET INFORMATION", "Basis"),
            ("SCF SETTINGS", "SCF settings"),
            ("SCF CONVERGENCE", "SCF tolerances"),
            ("ORBITAL ENERGIES", "Orbitals"),
            ("xTB orbital energies", "xTB orbitals"),
            ("MULLIKEN ATOMIC", "Mulliken"),
            ("LOEWDIN ATOMIC", "Löwdin"),
            ("Mayer bond orders", "Bond orders"),
            ("CARTESIAN GRADIENT", "Gradient"),
            ("Geometry convergence", "Convergence"),
            ("THERMOCHEMISTRY", "Thermochemistry"),
            ("Timings for individual", "Timings"),
        ]
        .into_iter()
        .filter_map(|(prefix, label)| {
            let section = out.sections.iter().rfind(|s| s.title.starts_with(prefix))?;

            Some((label, section.lines.start))
        })
        .collect();

        let mut view = Self {
            links,
            step: out.steps.len().saturating_sub(1),
            spectrum: out.spectra.len().saturating_sub(1),
            ..Self::default()
        };
        if !out.scf.is_empty() {
            view.select_scf(out, out.scf.len() - 1);
        }

        view
    }

    fn select_scf(&mut self, out: &Output, index: usize) {
        self.scf = index;
        self.iteration = out.scf[index].iterations.len().saturating_sub(1);
        self.center_row = true;
    }

    fn jump(&mut self, out: &Output, line: usize) {
        if self.page != Page::Source {
            self.back = self.page;
        }

        self.page = Page::Source;
        self.source.jump(out, line);
    }

    fn link(&mut self, ui: &mut Ui, out: &Output, line: usize, text: impl Into<egui::WidgetText>) {
        if ui
            .link(text)
            .on_hover_text(format!("Show line {}", line + 1))
            .clicked()
        {
            self.jump(out, line);
        }
    }

    fn energy(&mut self, ui: &mut Ui, out: &Output, label: &str, energy: Energy) {
        self.link(
            ui,
            out,
            energy.line,
            RichText::new(format!("{label}   {:.12} Eh", energy.hartree))
                .monospace()
                .strong()
                .color(COLOR_ACTION),
        );
    }

    fn status(&mut self, ui: &mut Ui, out: &Output, label: &str, status: Option<(usize, bool)>) {
        if let Some((line, ok)) = status {
            let (text, color) = if ok {
                ("converged", COLOR_ACTIVE)
            } else {
                ("not converged", COLOR_REMOVE)
            };
            self.link(
                ui,
                out,
                line,
                RichText::new(format!("{label} {text}")).color(color),
            );
        } else {
            ui.colored_label(COLOR_AMBER, format!("{label} convergence unreported"));
        }
    }

    fn show(&mut self, ui: &mut Ui, out: &Arc<Output>) {
        let last_cycle = out
            .steps
            .iter()
            .rfind(|s| matches!(s.kind, StepKind::Cycle(_)));
        ui.horizontal_wrapped(|ui| {
            if let Some(energy) = out.last_energy() {
                let final_energy = out.terminated
                    && last_cycle.is_none_or(|s| s.convergence.is_some_and(|(_, ok)| ok))
                    && out
                        .scf
                        .last()
                        .is_none_or(|s| !matches!(s.convergence, Some((_, false))));
                let label = match (final_energy, out.qmmm) {
                    (true, true) => "Final QM/MM",
                    (true, false) => "Final energy",
                    (false, true) => "Last QM/MM",
                    (false, false) => "Last energy",
                };
                self.energy(ui, out, label, energy);
                ui.separator();
            }

            if out.terminated {
                ui.colored_label(COLOR_ACTIVE, "Normal termination");
            } else {
                self.link(
                    ui,
                    out,
                    out.line_count() - 1,
                    RichText::new("No normal termination").color(COLOR_AMBER),
                );
            }

            if let Some(step) = last_cycle {
                self.status(ui, out, "Geometry", step.convergence);
            } else if let Some(scf) = out.scf.last() {
                self.status(ui, out, "SCF", scf.convergence);
            }
        });

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            for (page, label, count) in [
                (Page::Overview, "Overview", 1),
                (Page::Geometry, "Steps", out.steps.len()),
                (Page::Scf, "SCF", out.scf.len()),
                (Page::Frequencies, "Frequencies", out.spectra.len()),
                (Page::Messages, "Messages", out.diagnostics.len()),
                (Page::Source, "Source", out.sections.len()),
            ] {
                if count == 0 {
                    continue;
                }

                let text = if page == Page::Overview {
                    label.to_owned()
                } else {
                    format!("{label}  {count}")
                };
                if ui.selectable_value(&mut self.page, page, text).clicked() {
                    self.center_row = true;
                }
            }
        });
        ui.separator();

        match self.page {
            Page::Overview => self.overview(ui, out),
            Page::Geometry => self.geometry(ui, out),
            Page::Scf => self.scf(ui, out),
            Page::Frequencies => self.frequencies(ui, out),
            Page::Messages => self.messages(ui, out),
            Page::Source => {
                if self.source.show(ui, out) {
                    self.page = self.back;
                }
            }
        }
    }

    fn overview(&mut self, ui: &mut Ui, out: &Output) {
        ScrollArea::vertical()
            .id_salt("overview")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if let Some((a, b, c)) = out.version {
                        ui.strong(format!("ORCA {a}.{b}.{c}"));
                    }
                    if let Some(line) = out.input {
                        self.link(ui, out, line, "Input");
                    }
                    if !out.keywords.is_empty() {
                        ui.monospace(out.keywords.join("  ·  "));
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.weak(format!("{} lines", out.line_count()));
                    if let Some(time) = &out.runtime {
                        self.link(ui, out, out.line_count() - 1, time.as_str());
                    }
                    if !out.diagnostics.is_empty()
                        && ui
                            .button(format!("{} messages", out.diagnostics.len()))
                            .clicked()
                    {
                        self.page = Page::Messages;
                    }
                    if ui.button("End of file").clicked() {
                        self.jump(out, out.line_count() - 1);
                    }
                });

                if let Some(step) = out.steps.last() {
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(step_name(step));
                        if ui.button("Inspect step").clicked() {
                            self.page = Page::Geometry;
                            self.step = out.steps.len() - 1;
                        }

                        if let Some(first) = out.steps.first().and_then(|s| s.energy)
                            && let Some(last) = step.energy
                            && first.line != last.line
                        {
                            ui.label(format!(
                                "Change from first step   {:+.4} kcal/mol",
                                (last.hartree - first.hartree) * KCAL_PER_HARTREE
                            ));
                        }
                    });
                    self.components(ui, out, step);
                }

                if let Some(scf) = out.scf.last() {
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .button(format!("Last SCF  ·  {} iterations", scf.iterations.len()))
                            .clicked()
                        {
                            self.select_scf(out, out.scf.len() - 1);
                            self.page = Page::Scf;
                        }
                        if let Some(total) = scf.total {
                            self.energy(ui, out, "SCF total", total);
                        }
                        if out.steps.len() > 1 {
                            self.status(ui, out, "SCF", scf.convergence);
                        }
                    });
                }

                if let Some(spec) = out.spectra.last() {
                    ui.horizontal_wrapped(|ui| {
                        let imaginary = spec.modes.iter().filter(|m| m.data.imaginary).count();
                        let label = format!(
                            "{} nonzero modes  ·  {imaginary} imaginary",
                            spec.modes.len()
                        );
                        if ui.button(label).clicked() {
                            self.spectrum = out.spectra.len() - 1;
                            self.mode = 0;
                            self.center_row = true;
                            self.page = Page::Frequencies;
                        }
                        if spec.partial {
                            ui.colored_label(COLOR_AMBER, "Partial Hessian");
                        }
                        for (i, m) in spec
                            .modes
                            .iter()
                            .enumerate()
                            .filter(|(_, m)| m.data.imaginary)
                            .take(5)
                        {
                            if ui
                                .link(
                                    RichText::new(format!("{:.2} cm⁻¹", m.data.frequency_cm1))
                                        .color(COLOR_AMBER),
                                )
                                .clicked()
                            {
                                self.spectrum = out.spectra.len() - 1;
                                self.mode = i;
                                self.center_row = true;
                                self.page = Page::Frequencies;
                            }
                        }
                    });
                }

                ui.separator();
                Grid::new("output_properties").striped(true).show(ui, |ui| {
                    for p in &out.properties {
                        ui.label(p.name);
                        self.link(ui, out, p.line, p.value.as_str());
                        ui.end_row();
                    }
                });
                ui.separator();
                ui.strong("Last reported sections");
                ui.horizontal_wrapped(|ui| {
                    for i in 0..self.links.len() {
                        let (label, line) = self.links[i];
                        if ui.button(label).clicked() {
                            self.jump(out, line);
                        }
                    }
                });
            });
    }

    fn components(&mut self, ui: &mut Ui, out: &Output, step: &Step) {
        if step.qm.is_some() || step.mm.is_some() {
            ui.horizontal_wrapped(|ui| {
                if let Some(qm) = step.qm {
                    self.energy(ui, out, "QM", qm);
                }
                if let Some(mm) = step.mm {
                    self.energy(ui, out, "MM", mm);
                }
            });
        }

        if !step.components.is_empty() {
            ui.collapsing("Energy components", |ui| {
                Grid::new("energy_components").striped(true).show(ui, |ui| {
                    for &(name, e) in &step.components {
                        ui.label(name);
                        self.link(ui, out, e.line, format!("{:.12} Eh", e.hartree));
                        ui.end_row();
                    }
                });
            });
        }
    }

    fn geometry(&mut self, ui: &mut Ui, out: &Output) {
        navigate(ui, "Step", &mut self.step, out.steps.len());
        ScrollArea::vertical()
            .id_salt("geometry")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if out.steps.len() > 1
                    && let Some(first) = out.steps.iter().find_map(|s| s.energy)
                {
                    let points = out.steps.iter().enumerate().filter_map(|(i, s)| {
                        Some([
                            (i + 1) as f64,
                            (s.energy?.hartree - first.hartree) * KCAL_PER_HARTREE,
                        ])
                    });
                    trace(
                        ui,
                        "Step",
                        "Energy vs. first (kcal/mol)",
                        points,
                        &mut self.step,
                        out.steps.len(),
                    );
                }

                let step = &out.steps[self.step];
                ui.horizontal_wrapped(|ui| {
                    self.link(ui, out, step.line, RichText::new(step_name(step)).strong());
                    if let Some(energy) = step.energy {
                        self.energy(ui, out, if out.qmmm { "QM/MM" } else { "Energy" }, energy);
                    } else {
                        ui.colored_label(COLOR_AMBER, "No total energy reported");
                    }
                    if let Some(index) = step.scf.clone().last()
                        && ui.button("Inspect SCF").clicked()
                    {
                        self.select_scf(out, index);
                        self.page = Page::Scf;
                    }
                });
                self.components(ui, out, step);
                if let Some(scf) = out.scf[step.scf.clone()].last() {
                    ui.horizontal_wrapped(|ui| {
                        self.status(ui, out, "SCF", scf.convergence);
                        ui.label(format!("{} iterations", scf.iterations.len()));
                        if let Some(total) = scf.total {
                            self.energy(ui, out, "SCF total", total);
                        }
                    });
                }
                if step.convergence.is_some() {
                    self.status(ui, out, "Geometry", step.convergence);
                }

                if !step.criteria.is_empty() {
                    ui.separator();
                    Grid::new("criteria").striped(true).show(ui, |ui| {
                        for s in ["Criterion", "Value", "Tolerance", "Met"] {
                            ui.strong(s);
                        }
                        ui.end_row();
                        for c in &step.criteria {
                            self.link(ui, out, c.line, c.name.as_str());
                            ui.monospace(format!("{:.10}", c.value));
                            ui.monospace(format!("{:.10}", c.tolerance));
                            if c.met {
                                ui.colored_label(COLOR_ACTIVE, "Yes");
                            } else {
                                ui.colored_label(COLOR_AMBER, "No");
                            }
                            ui.end_row();
                        }
                    });
                }

                ui.separator();
                ui.strong("Sections in this step");
                let start = out.section_at(step.line);
                let end = out
                    .steps
                    .get(self.step + 1)
                    .map_or(out.sections.len(), |s| out.section_at(s.line));
                ui.horizontal_wrapped(|ui| {
                    for section in &out.sections[start..end] {
                        if ui.small_button(&section.title).clicked() {
                            self.jump(out, section.lines.start);
                        }
                    }
                });
            });
    }

    fn scf(&mut self, ui: &mut Ui, out: &Output) {
        let mut index = self.scf;
        if navigate(ui, "SCF", &mut index, out.scf.len()) {
            self.select_scf(out, index);
        }

        let scf = &out.scf[self.scf];
        ui.horizontal_wrapped(|ui| {
            if ui.button(step_name(&out.steps[scf.step])).clicked() {
                self.page = Page::Geometry;
                self.step = scf.step;
            }
            self.status(ui, out, "SCF", scf.convergence);
            if let Some(total) = scf.total {
                self.energy(ui, out, "SCF total", total);
            }
            self.link(ui, out, scf.line, "Raw SCF");
        });

        let rows = &scf.iterations;
        if rows.is_empty() {
            ui.weak("No iteration rows yet.");
            return;
        }

        self.center_row |= navigate(ui, "Iteration", &mut self.iteration, rows.len());
        let points = rows
            .iter()
            .enumerate()
            .map(|(i, r)| [(i + 1) as f64, r.energy]);
        self.center_row |= trace(
            ui,
            "Iteration",
            "Energy (Eh)",
            points,
            &mut self.iteration,
            rows.len(),
        );

        let selected = &rows[self.iteration];
        ui.horizontal_wrapped(|ui| {
            self.link(
                ui,
                out,
                selected.line,
                format!("Line {}", selected.line + 1),
            );
            ui.strong(format!("Iteration {}", selected.number));
            ui.colored_label(COLOR_ACTION, format!("{:.14} Eh", selected.energy));
            if let Some(delta) = selected.delta {
                ui.label(format!("ΔE   {delta:+.3e} Eh"));
            }
        });

        if !selected.micro.is_empty() {
            egui::ComboBox::from_id_salt("trah_micro")
                .selected_text(format!("{} TRAH microiterations", selected.micro.len()))
                .show_ui(ui, |ui| {
                    for &line in &selected.micro {
                        self.link(ui, out, line, RichText::new(out.line(line)).monospace());
                    }
                });
        }

        // Keep solver-specific columns and the precision printed by ORCA.
        ScrollArea::horizontal()
            .id_salt("scf_values")
            .show(ui, |ui| {
                ui.monospace(out.line(selected.header));
                ui.colored_label(
                    COLOR_HIGHLIGHT,
                    RichText::new(out.line(selected.line)).monospace(),
                );
            });
        ui.separator();
        table(
            ui,
            "iterations",
            rows.len(),
            self.iteration,
            &mut self.center_row,
            |ui, i| {
                let row = &rows[i];
                let method = out
                    .line(row.header.saturating_sub(1))
                    .trim()
                    .trim_matches('-')
                    .trim();
                let method = if out.line(row.header).contains("RMSdq") {
                    "xTB"
                } else if out.line(row.header).contains("Mac/Mic") {
                    "TRAH"
                } else if method.is_empty() || method.len() > 16 {
                    "SCF"
                } else {
                    method
                };
                if ui
                    .selectable_label(
                        i == self.iteration,
                        RichText::new(format!("{method:>10}   {}", out.line(row.line))).monospace(),
                    )
                    .clicked()
                {
                    self.iteration = i;
                }
            },
        );
    }

    fn frequencies(&mut self, ui: &mut Ui, out: &Output) {
        if navigate(ui, "Analysis", &mut self.spectrum, out.spectra.len()) {
            self.mode = 0;
            self.center_row = true;
        }

        let spec = &out.spectra[self.spectrum];
        let modes = &spec.modes;
        ui.horizontal_wrapped(|ui| {
            self.link(ui, out, spec.line, "Raw frequencies");
            if spec.partial {
                ui.colored_label(COLOR_AMBER, "Partial Hessian");
            }
            let imaginary = modes.iter().filter(|m| m.data.imaginary).count();
            ui.label(format!(
                "{} nonzero modes  ·  {imaginary} imaginary",
                modes.len()
            ));
            if imaginary > 0 && ui.button("Next imaginary").clicked() {
                self.mode = (self.mode + 1..modes.len())
                    .chain(0..=self.mode)
                    .find(|&i| modes[i].data.imaginary)
                    .unwrap();
                self.center_row = true;
            }
        });
        if modes.is_empty() {
            return;
        }

        let intensities = modes
            .iter()
            .filter_map(|m| Some([m.data.frequency_cm1, m.data.ir_intensity_km_mol?]));
        let spectrum = PlotPoints::from_iter(intensities);
        if !spectrum.is_empty() {
            chart("Frequency (cm⁻¹)", "IR (km/mol)", ui)
                .include_y(0.)
                .show(ui, |plot| {
                    plot.points(
                        Points::new("IR", spectrum)
                            .stems(0.)
                            .radius(1.8)
                            .color(COLOR_HIGHLIGHT),
                    );
                    let mode = &modes[self.mode].data;
                    if let Some(ir) = mode.ir_intensity_km_mol {
                        plot.points(
                            Points::new("Selected", vec![[mode.frequency_cm1, ir]])
                                .stems(0.)
                                .radius(5.)
                                .color(COLOR_ACTION),
                        );
                    }

                    if plot.response().clicked()
                        && let Some(pos) = plot.pointer_coordinate()
                    {
                        let distance = |m: &Mode| (m.data.frequency_cm1 - pos.x).abs();
                        if let Some((i, _)) = modes
                            .iter()
                            .enumerate()
                            .filter(|(_, m)| m.ir_line.is_some())
                            .min_by(|(_, a), (_, b)| distance(a).total_cmp(&distance(b)))
                        {
                            self.mode = i;
                            self.center_row = true;
                        }
                    }
                });
        }

        self.center_row |= navigate(ui, "Row", &mut self.mode, modes.len());
        let current = &modes[self.mode];
        ui.horizontal_wrapped(|ui| {
            self.link(ui, out, current.line, format!("Mode {}", current.data.mode));
            ui.colored_label(
                if current.data.imaginary {
                    COLOR_AMBER
                } else {
                    COLOR_ACTION
                },
                format!("{:.2} cm⁻¹", current.data.frequency_cm1),
            );
            if let Some(line) = current.ir_line {
                self.link(
                    ui,
                    out,
                    line,
                    format!(
                        "IR   {:.2} km/mol",
                        current.data.ir_intensity_km_mol.unwrap()
                    ),
                );
            }
            if let Some(line) = current.vectors {
                self.link(ui, out, line, "Displacement columns");
            }
        });
        ui.separator();
        ui.monospace(format!(
            "{:>7}   {:>18}   {:>15}",
            "Mode", "Frequency (cm⁻¹)", "IR (km/mol)"
        ));
        table(
            ui,
            "modes",
            modes.len(),
            self.mode,
            &mut self.center_row,
            |ui, i| {
                let m = &modes[i].data;
                let ir = m
                    .ir_intensity_km_mol
                    .map_or_else(|| "—".into(), |v| format!("{v:.2}"));
                let text = format!("{:>7}   {:>18.2}   {ir:>15}", m.mode, m.frequency_cm1);
                let label = if m.imaginary {
                    RichText::new(format!("{text}   imaginary")).color(COLOR_AMBER)
                } else {
                    RichText::new(text)
                };
                if ui
                    .selectable_label(i == self.mode, label.monospace())
                    .clicked()
                {
                    self.mode = i;
                }
            },
        );
    }

    fn messages(&mut self, ui: &mut Ui, out: &Output) {
        ui.weak("Select a message to see the surrounding output.");
        let height = ui.spacing().interact_size.y;
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show_rows(ui, height, out.diagnostics.len(), |ui, rows| {
                for &n in &out.diagnostics[rows] {
                    let text = format!("L{}   {}", n + 1, out.line(n).trim());
                    if ui
                        .add_sized(
                            [ui.available_width(), height],
                            Button::new(RichText::new(&text).color(COLOR_AMBER)).truncate(),
                        )
                        .on_hover_text(text)
                        .clicked()
                    {
                        self.jump(out, n);
                    }
                }
            });
    }
}

fn step_name(step: &Step) -> String {
    let name = match step.kind {
        StepKind::SinglePoint => "Single point".to_owned(),
        StepKind::Cycle(cycle) => format!("Cycle {cycle}"),
        StepKind::StationaryPoint => "Stationary point".to_owned(),
    };

    match step.scan {
        Some(scan) => format!("Scan {scan} · {name}"),
        None => name,
    }
}

fn navigate(ui: &mut Ui, name: &str, index: &mut usize, len: usize) -> bool {
    if len < 2 {
        return false;
    }

    let mut number = *index + 1;
    ui.horizontal(|ui| {
        ui.strong(name);
        if ui.add_enabled(number > 1, Button::new("◀")).clicked() {
            number -= 1;
        }
        if ui.add_enabled(number < len, Button::new("▶")).clicked() {
            number += 1;
        }
        ui.add(egui::Slider::new(&mut number, 1..=len));
        ui.label(format!("of {len}"));
        if ui.small_button("First").clicked() {
            number = 1;
        }
        if ui.small_button("Last").clicked() {
            number = len;
        }
    });
    let changed = *index + 1 != number;
    *index = number - 1;

    changed
}

fn chart(x: &str, y: &str, ui: &Ui) -> Plot<'static> {
    Plot::new(x)
        .height((ui.available_height() * 0.32).clamp(95., 180.))
        .allow_drag(false)
        .allow_scroll(false)
        .allow_zoom(false)
        .x_axis_label(x.to_owned())
        .y_axis_label(y.to_owned())
        .reset()
}

fn trace(
    ui: &mut Ui,
    x: &str,
    y: &str,
    points: impl Iterator<Item = [f64; 2]>,
    selected: &mut usize,
    len: usize,
) -> bool {
    if len < 2 {
        return false;
    }

    let points: Vec<_> = points.collect();
    let current = points
        .iter()
        .find(|p| p[0] == (*selected + 1) as f64)
        .copied();
    let mut changed = false;

    chart(x, y, ui).show(ui, |plot| {
        plot.line(Line::new(y, PlotPoints::new(points)).color(COLOR_HIGHLIGHT));
        if let Some(point) = current {
            plot.points(
                Points::new("Selected", vec![point])
                    .radius(5.)
                    .color(COLOR_ACTION),
            );
        }
        if plot.response().clicked()
            && let Some(p) = plot.pointer_coordinate()
        {
            *selected = (p.x.round() as usize).clamp(1, len) - 1;
            changed = true;
        }
    });

    changed
}

fn table(
    ui: &mut Ui,
    id: &str,
    len: usize,
    selected: usize,
    center: &mut bool,
    mut row: impl FnMut(&mut Ui, usize),
) {
    let height = ui.spacing().interact_size.y;
    let mut area = ScrollArea::both().id_salt(id).auto_shrink([false, false]);
    if std::mem::take(center) {
        let y = selected as f32 * (height + ui.spacing().item_spacing.y);
        area = area.vertical_scroll_offset((y - ui.available_height() * 0.5).max(0.));
    }

    area.show_rows(ui, height, len, |ui, rows| {
        for i in rows {
            row(ui, i);
        }
    });
}
