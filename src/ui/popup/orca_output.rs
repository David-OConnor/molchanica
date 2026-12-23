//! Interactive browser for ORCA text output.

mod pes;
mod source;
mod vibrations;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    thread::{self, JoinHandle},
    time::Duration,
};

use bio_files::orca::output::index::{Energy, Output, Step, StepKind};
use egui::{Button, Grid, Id, RichText, ScrollArea, Ui};
use egui_file_dialog::{FileDialog, Filter};
use egui_plot::{Line, Plot, PlotPoints, Points};

use super::{popup, show_popup};
use crate::{
    quantum_chem::{
        KCAL_PER_HARTREE,
        pes::Source,
        pocket::Report,
        vibrations::{companion_files, standalone},
    },
    state::StateUi,
    ui::{
        COLOR_ACTION, COLOR_ACTIVE, COLOR_AMBER, COLOR_HIGHLIGHT, COLOR_REMOVE,
        util::open_in_default_app,
    },
};

const TITLE: &str = "ORCA output";

type Indexed = (Output, Vec<PathBuf>, Vec<Source>);

#[derive(Default)]
pub(crate) struct Browser {
    open: bool,
    foreground: bool,
    dialog: Option<FileDialog>,
    path: PathBuf,
    loading: Option<JoinHandle<std::io::Result<Indexed>>>,
    error: Option<String>,
    output: Option<Arc<Output>>,
    open_modes: bool,
    pes: pes::Viewer,
    view: View,
}

impl StateUi {
    pub(crate) fn browse_orca(&mut self, path: Option<PathBuf>) {
        self.popup.focus_window = Some(Id::unique(TITLE));
        self.orca_output.open = true;
        if let Some(path) = path {
            self.orca_output.open_modes = false;
            self.orca_output.load(path, None);
        } else {
            self.orca_output.pick();
        }
    }

    pub(crate) fn view_vibrations(&mut self, path: PathBuf) {
        self.browse_orca(Some(path));
        self.orca_output.open_modes = true;
    }

    pub(crate) fn view_reaction(&mut self, report: Arc<Report>) {
        self.popup.focus_window = Some(Id::unique(TITLE));
        self.orca_output.open = true;
        self.orca_output
            .load(report.root.join("pocket.json"), Some(report));
    }
}

impl Browser {
    pub(crate) fn source_active(&self) -> bool {
        self.foreground && !self.pes.active() && self.view.page == Page::Source
    }

    fn pick(&mut self) {
        let dialog = self.dialog.get_or_insert_with(|| {
            let mut dialog = FileDialog::new().id(Id::unique("pick_orca_output"));
            let config = dialog.config_mut();
            let label = "ORCA and xTB outputs, Hessians, scans and trajectories";
            *config = std::mem::take(config).add_file_filter(
                label,
                Filter::new(|path: &Path| {
                    standalone(path)
                        || Source::direct(path).is_some()
                        || path
                            .extension()
                            .is_some_and(|e| e.eq_ignore_ascii_case("out"))
                }),
            );
            config.default_file_filter = Some(label.into());

            dialog
        });
        dialog.pick_file();
    }

    fn load(&mut self, path: PathBuf, report: Option<Arc<Report>>) {
        self.path = path.clone();
        self.error = None;
        self.output = None;
        self.view = View::default();
        self.pes = pes::Viewer::default();

        if let Some(source) = Source::direct(&path) {
            self.loading = None;
            self.pes.sources.push(source);
            self.pes.select(0, None, report);
        } else if standalone(&path) {
            self.loading = None;
            self.pes.sources = Source::companions(&path, false);
            self.view.player.load(path, None);
        } else {
            self.loading = Some(thread::spawn(move || {
                let out = Output::load(&path)?;
                let files = companion_files(&path, &out);

                let scan = out
                    .raw(0..out.line_count())
                    .contains("RELAXED SURFACE SCAN RESULTS");

                Ok((out, files, Source::companions(&path, scan)))
            }));
        }
    }

    pub(super) fn show(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }

        if let Some(dialog) = &mut self.dialog {
            dialog.update(ctx);
            if let Some(path) = dialog.take_picked() {
                self.open_modes = false;
                self.load(path, None);
            }
        }

        if self.loading.as_ref().is_some_and(JoinHandle::is_finished) {
            match self.loading.take().unwrap().join() {
                Ok(Ok((out, files, sources))) => {
                    self.pes.sources = sources;
                    self.view = View::new(&out, files);
                    if self.open_modes && self.view.analysis_count(&out) > 0 {
                        self.view.page = Page::Frequencies;
                    }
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
                if ui.button("Open output / Hessian / PES…")
                    .on_hover_text("ORCA .out, .hess, .carthess, *_trj.xyz, .relaxscanact.dat, .allxyz or pocket.json")
                    .clicked()
                {
                    self.pick();
                }
                if !self.path.as_os_str().is_empty() {
                    if ui
                        .add_enabled(
                            self.loading.is_none() && !self.view.player.loading(),
                            Button::new("Reload"),
                        )
                        .clicked()
                    {
                        self.load(self.path.clone(), None);
                    }

                    if ui
                        .add_enabled(self.loading.is_none(), Button::new("Open raw"))
                        .on_hover_text("Open this file in the system's default application.")
                        .clicked()
                    {
                        self.error = open_in_default_app(&self.path)
                            .err()
                            .map(|e| format!("Couldn't open the file. {e}"));
                    }

                    let path = self.path.display().to_string();
                    ui.add(egui::Label::new(&path).truncate())
                        .on_hover_text(path);
                }
            });

            if let Some(error) = &self.error {
                ui.colored_label(COLOR_REMOVE, error);
            }

            if self.output.is_some() || standalone(&self.path) {
                self.pes.tabs(ui, self.output.as_ref());
            }

            if self.pes.active() {
                self.pes.show(ui);
            } else if let Some(out) = &self.output {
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

                self.view.show(ui, out, &self.path);
            } else if standalone(&self.path) {
                ui.separator();
                self.view.player.show(ui);
            } else if self.loading.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Indexing ORCA output…");
                });
                ctx.request_repaint_after(Duration::from_millis(100));
            } else if self.error.is_none() {
                ui.weak("Open .out, .hess, .carthess, *_trj.xyz, .relaxscanact.dat, .allxyz or pocket.json.");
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
    companions: Vec<PathBuf>,
    player: vibrations::Viewer,
    center_row: bool,
    source: source::Source,
}

impl View {
    fn new(out: &Output, companions: Vec<PathBuf>) -> Self {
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
            spectrum: out
                .spectra
                .iter()
                .rposition(|s| !s.modes.is_empty() && s.modes.iter().all(|m| m.vectors.is_some()))
                .map(|i| companions.len() + i)
                .unwrap_or_else(|| (companions.len() + out.spectra.len()).saturating_sub(1)),
            companions,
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

    fn show(&mut self, ui: &mut Ui, out: &Arc<Output>, path: &Path) {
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
                (Page::Frequencies, "Frequencies", self.analysis_count(out)),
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
            Page::Frequencies => self.frequencies(ui, out, path),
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

                if !self.companions.is_empty()
                    && ui.button("View vibrations from companion files").clicked()
                {
                    self.spectrum = self.companions.len() - 1;
                    self.page = Page::Frequencies;
                }
                if let Some(spec) = out.spectra.last() {
                    ui.horizontal_wrapped(|ui| {
                        let imaginary = spec.modes.iter().filter(|m| m.data.imaginary).count();
                        let label = format!(
                            "View vibrations  ·  {} nonzero modes  ·  {imaginary} imaginary",
                            spec.modes.len()
                        );
                        if ui.button(label).clicked() {
                            self.spectrum = self.analysis_count(out) - 1;
                            self.player.requested = None;
                            self.page = Page::Frequencies;
                        }
                        if spec.partial {
                            ui.colored_label(COLOR_AMBER, "Partial Hessian");
                        }
                        for m in spec.modes.iter().filter(|m| m.data.imaginary).take(5) {
                            if ui
                                .link(
                                    RichText::new(format!(
                                        "{:.2}i cm^-1",
                                        m.data.frequency_cm1.abs()
                                    ))
                                    .color(COLOR_AMBER),
                                )
                                .clicked()
                            {
                                self.spectrum = self.analysis_count(out) - 1;
                                self.player.requested = Some(m.data.mode);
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

    fn analysis_count(&self, out: &Output) -> usize {
        self.companions.len() + out.spectra.len()
    }

    fn frequencies(&mut self, ui: &mut Ui, out: &Arc<Output>, path: &Path) {
        let count = self.analysis_count(out);
        if navigate(ui, "Analysis", &mut self.spectrum, count) {
            self.player.requested = None;
        }

        // Finish the previous read before starting another large matrix.
        if self.player.index != Some(self.spectrum) && self.player.loading() {
            ui.spinner();
            ui.ctx().request_repaint_after(Duration::from_millis(50));
            return;
        }

        if let Some(file) = self.companions.get(self.spectrum) {
            if self.player.index != Some(self.spectrum) {
                self.player.load(file.clone(), None);
                self.player.index = Some(self.spectrum);
            }

            ui.weak("Modes from a companion file. Check the geometry before interpreting a saddle point.");
            self.player.show(ui);
            return;
        }

        let i = self.spectrum - self.companions.len();
        if self.player.index != Some(self.spectrum) {
            self.player.load(path.to_owned(), Some((out.clone(), i)));
            self.player.index = Some(self.spectrum);
        }

        let spec = &out.spectra[i];
        ui.horizontal_wrapped(|ui| {
            self.link(ui, out, spec.line, "Raw frequencies");
            if spec.partial {
                ui.colored_label(COLOR_AMBER, "Partial Hessian");
            }
            if let Some(id) = self.player.selected_number()
                && let Some(m) = spec.modes.iter().find(|m| m.data.mode == id)
            {
                self.link(ui, out, m.line, format!("Mode {id}"));
                if let Some(line) = m.ir_line {
                    self.link(ui, out, line, "IR intensity");
                }
                if let Some(line) = m.vectors {
                    self.link(ui, out, line, "Displacement columns");
                }
            }
        });

        self.player.show(ui);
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
