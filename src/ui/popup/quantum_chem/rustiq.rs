//! The RustiQ backend of the quantum chemistry window: its input form, and how its results are
//! listed. Runs are in [`crate::quantum_chem::rustiq`]; the results summary is shared with ORCA's.

use std::{
    ops::RangeInclusive,
    path::{Path, PathBuf},
};

use egui::{
    Button, CollapsingHeader, Color32, ComboBox, DragValue, Grid, RichText, ScrollArea, TextEdit,
    Ui,
};
use egui_file_dialog::{FileDialogConfig, Filter};
use na_seq::Element;
use serde_json::Value;

use super::{
    GeometryFrom, InputPreview, TWO_COLUMN_MIN_WIDTH, choice_override, input_preview_ui,
    memory_gib,
    orca::{
        GeometryInfo, GeometrySource, GeometrySources, InputMode, heading, keyword_combo,
        molecule_heading, molecule_ui,
    },
};
use crate::{
    quantum_chem::{
        input_geometry,
        orca::{MolTarget, geometry_elements},
        runs::SavedInput,
        rustiq::{
            BASIS_SETS, BSE, DOCS, Guess, Reference, RustiqMethod, RustiqParams, frozen_core,
        },
        xtb_qc,
    },
    ui::{
        COLOR_AMBER, ROW_SPACING,
        misc::{resizable_text_edit, selector_box, selector_option},
        popup::flex_lists::PageLists,
    },
};

/// Atoms beyond this are left out of the preview.
const PREVIEW_MAX_ATOMS: usize = 300;

const GEOMETRY_HELP: &str = "One atom per row: element, then x, y, z in Å.";

/// The RustiQ form's state.
#[derive(Default)]
pub(in crate::ui::popup) struct RustiqForm {
    pub mode: InputMode,
    pub params: RustiqParams,
    /// A complete runfile, for [`InputMode::Text`].
    pub text: String,
    /// For [`InputMode::Upload`].
    pub input_file: String,
    /// The parameters [`Self::text`] was last written from; rewritten on switching to the text
    /// mode if they have changed since.
    text_source: Option<RustiqParams>,
    pub(super) text_inputs: crate::project::qc::Inputs,
    /// The files the parameters make, shown above them.
    pub preview: InputPreview,
    /// The parameters the preview was made from.
    preview_source: Option<RustiqParams>,
    /// The geometry rows' elements, as of the preview.
    elements: Vec<Option<Element>>,
    geometry_source: Option<GeometrySource>,
}

impl RustiqForm {
    /// Why Run is unavailable, if it is.
    pub fn not_ready(&self) -> Option<String> {
        match self.mode {
            InputMode::Parameters if self.params.geometry.trim().is_empty() => {
                Some("Enter a geometry, or use the active molecule.".into())
            }
            InputMode::Parameters if self.params.basis().is_empty() => {
                Some("Choose a basis set.".into())
            }
            InputMode::Parameters => xtb_qc::geometry_error(&self.params.geometry),
            InputMode::Text if self.text.trim().is_empty() => {
                Some("Enter a RustiQ runfile.".into())
            }
            InputMode::Upload if self.input_file.trim().is_empty() => {
                Some("Choose a RustiQ runfile.".into())
            }
            _ => None,
        }
    }

    /// Replace the geometry with molecules' atoms.
    pub(super) fn set_geometry(&mut self, source: GeometrySource) {
        source.suggest(
            self.geometry_source.as_ref(),
            &mut self.params.charge,
            &mut self.params.multiplicity,
        );
        self.params.geometry = source.rows.clone();
        self.geometry_source = Some(source);
        // The title may change with the geometry unchanged.
        self.preview_source = None;
    }

    /// Replace the entered runfile's molecule with `* xyz` rows.
    pub fn set_text_geometry(
        &mut self,
        rows: &str,
        name: &str,
        inputs: crate::project::qc::Inputs,
    ) -> Result<(), String> {
        self.text = input_geometry::rustiq(&self.text, rows, name)?;
        self.text_inputs = inputs;

        Ok(())
    }

    /// Where the geometry came from, while its elements still match.
    fn source(&self) -> Option<&GeometrySource> {
        self.geometry_source
            .as_ref()
            .filter(|source| source.elements == self.elements)
    }

    pub(super) fn inputs(&self) -> crate::project::qc::Inputs {
        self.source()
            .filter(|s| s.unedited(&self.params.geometry))
            .map(|s| s.inputs.clone())
            .unwrap_or_default()
    }

    /// The molecule to apply results to.
    pub fn target(&self) -> Option<MolTarget> {
        self.source()?.target(&self.params.geometry)
    }

    /// The geometry's title: the molecules it came from.
    pub fn title(&self) -> &str {
        self.source_name().unwrap_or("Molecule")
    }

    /// The molecules the geometry came from, while it's still theirs.
    pub fn source_name(&self) -> Option<&str> {
        self.source().map(|source| source.name.as_str())
    }

    /// Remake the preview, and reread the geometry, if the parameters changed.
    pub fn refresh(&mut self) {
        if self.preview_source.as_ref() == Some(&self.params) {
            return;
        }

        self.elements = geometry_elements(&self.params.geometry);
        let text = self.params.preview(self.title(), PREVIEW_MAX_ATOMS);

        self.preview.set(text);
        self.preview_source = Some(self.params.clone());
    }

    /// Default parameters, keeping the CPU threads and the other input modes' inputs.
    pub fn reset(&mut self) {
        let threads = self.params.threads;

        *self = Self {
            mode: self.mode,
            text: std::mem::take(&mut self.text),
            input_file: std::mem::take(&mut self.input_file),
            text_source: self.text_source.take(),
            text_inputs: std::mem::take(&mut self.text_inputs),
            ..Default::default()
        };
        self.params.threads = threads;
    }

    /// The form as a saved run had it, keeping the CPU threads. Runs saved without their form
    /// are read from their runfile. Enter input gets the runfile as given, or as written.
    pub fn restore(&mut self, saved: &SavedInput) {
        let threads = self.params.threads;
        let defaults = RustiqParams {
            threads,
            ..Default::default()
        };

        let mut params = saved
            .params()
            .or_else(|| {
                let runfile = saved.file("calculation.toml")?;
                defaults.with_runfile(&runfile, Some(&saved.directory)).ok()
            })
            .unwrap_or(defaults);
        params.threads = threads;

        let rows = params.geometry.clone();
        let title = saved.title().unwrap_or_else(|| "Molecule".into());

        *self = Self {
            params,
            ..Default::default()
        };
        self.set_geometry(GeometrySource::saved(rows, title, saved));

        match saved.file("input.toml") {
            Some(text) => {
                self.text = text;
                self.text_source = Some(self.params.clone());
                self.text_inputs = self
                    .geometry_source
                    .as_ref()
                    .map(|s| s.inputs.clone())
                    .unwrap_or_default();
            }
            None => self.write_text(),
        }
        // The file chosen, if it's still there.
        let input_file = saved.form["input_file"]
            .as_str()
            .filter(|path| Path::new(path).is_file());
        self.mode = match (saved.input_mode(), input_file) {
            (Some("upload"), Some(path)) => {
                self.input_file = path.to_owned();
                InputMode::Upload
            }
            (Some("text" | "upload"), _) => InputMode::Text,
            _ => InputMode::Parameters,
        };
    }

    /// Write the runfile text from the parameters, with the geometry inline.
    fn write_text(&mut self) {
        self.refresh();
        self.text = self.params.text(self.title());
        self.text_inputs = self.inputs();
        self.text_source = Some(self.params.clone());
    }
}

/// What the form asks of the window, which it can't do itself.
#[derive(Default)]
pub(in crate::ui::popup) struct FormEvent {
    pub pick_file: bool,
    /// Replace the geometry with these molecules'.
    pub use_geometry: Option<GeometryFrom>,
    /// Replace the entered runfile's molecule with these molecules'.
    pub text_geometry: Option<GeometryFrom>,
}

/// The input mode selector, and the selected mode's inputs.
pub(in crate::ui::popup) fn form_ui(
    form: &mut RustiqForm,
    sources: &GeometrySources,
    footer_height: f32,
    ui: &mut Ui,
) -> FormEvent {
    let mut event = FormEvent::default();

    ui.horizontal_wrapped(|ui| {
        ui.label("Input mode");
        selector_box().show(ui, |ui| {
            for mode in InputMode::ALL {
                if selector_option(ui, form.mode == mode, mode.label()).clicked()
                    && form.mode != mode
                {
                    form.mode = mode;
                    let stale = form.text_source.as_ref() != Some(&form.params);
                    if mode == InputMode::Text && (form.text.trim().is_empty() || stale) {
                        form.write_text();
                    }
                }
            }
        });

        if form.mode == InputMode::Parameters && super::reset_btn(ui) {
            form.reset();
        }
    });
    ui.add_space(ROW_SPACING);

    // Fill the window, less the footer.
    let height = ui.available_height() - footer_height - ui.spacing().item_spacing.y;

    match form.mode {
        InputMode::Parameters => {
            form.refresh();

            // Start from the active molecule, once there is one.
            if form.params.geometry.trim().is_empty()
                && form.geometry_source.is_none()
                && sources.active.is_some()
            {
                event.use_geometry = Some(GeometryFrom::Active);
            }

            input_preview_ui(&form.preview, "rustiq_input_preview", height, ui);

            // What the preview left, including the gap below it. See `orca::form_ui`.
            let height = ui.available_height() - footer_height - ui.spacing().item_spacing.y;

            // Decided outside the scroll area, so its scroll bar coming and going can't flip it.
            let two_columns = ui.available_width() >= TWO_COLUMN_MIN_WIDTH;
            ScrollArea::vertical()
                .id_salt("rustiq_form_scroll")
                .max_height(height)
                .auto_shrink([true, false])
                .show(ui, |ui| {
                    if let Some(from) = parameters_ui(form, sources, two_columns, ui) {
                        event.use_geometry = Some(from);
                    }
                });
        }
        InputMode::Text => {
            ui.horizontal(|ui| {
                ui.label("RustiQ runfile");
                if ui
                    .button("Write from parameters")
                    .on_hover_text(
                        "Replace this text with a runfile made from the Set parameters here \
                        settings.",
                    )
                    .clicked()
                {
                    form.write_text();
                }
                super::text_input_btns(&mut form.text, ui);
                ui.hyperlink_to(
                    "Input reference",
                    format!("{DOCS}/user-guide/configuration.html"),
                );
            });
            event.text_geometry = super::text_geometry_btns(sources, ui);
            ui.label(
                RichText::new(
                    "Runs as written. The geometry is an absolute path, or the XYZ itself in a \
                    ''' string. CPU threads and outputs are from Set parameters here.",
                )
                .small(),
            );

            // Up to the window's height, less the lines above and the drag bar.
            let max_height = (height - 76.).max(100.);
            let editor = TextEdit::multiline(&mut form.text)
                .code_editor()
                .desired_rows(20)
                .desired_width(f32::INFINITY);
            let id = ui.make_persistent_id("rustiq_text");
            resizable_text_edit(ui, id, editor, max_height, max_height);
        }
        InputMode::Upload => {
            ui.horizontal(|ui| {
                ui.label("RustiQ runfile");
                ui.add(TextEdit::singleline(&mut form.input_file).desired_width(300.));
                if ui.button("Choose…").clicked() {
                    event.pick_file = true;
                }
            });
            if let Some(name) = Path::new(form.input_file.trim()).file_name() {
                ui.colored_label(Color32::WHITE, name.to_string_lossy());
            }
            ui.label(
                RichText::new(
                    "A RustiQ CLI runfile (.toml). A relative geometry path is from the runfile's \
                    folder. CPU threads and outputs are from Set parameters here.",
                )
                .small(),
            );
        }
    }

    event
}

/// Every section, in two columns where there's room: what's computed on the left, and how on the
/// right.
fn parameters_ui(
    form: &mut RustiqForm,
    sources: &GeometrySources,
    two_columns: bool,
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    let geometry = GeometryInfo::new(&form.elements, form.source(), &form.params.geometry);
    let elements = &form.elements;
    let params = &mut form.params;

    let use_geometry = if two_columns {
        // `vertical`, as columns are justified, which would widen links and checkboxes' click
        // areas to the column.
        ui.columns_const(|[left, right]| {
            let clicked = left
                .vertical(|ui| system_sections_ui(params, sources, &geometry, elements, ui))
                .inner;
            right.vertical(|ui| setup_sections_ui(params, ui));
            clicked
        })
    } else {
        let clicked = system_sections_ui(params, sources, &geometry, elements, ui);
        setup_sections_ui(params, ui);
        clicked
    };

    for warning in params.warnings(elements) {
        ui.colored_label(COLOR_AMBER, warning);
    }
    if let Some(error) = xtb_qc::geometry_error(&params.geometry) {
        ui.colored_label(COLOR_AMBER, error);
    }

    use_geometry
}

/// The molecule, and the calculation.
fn system_sections_ui(
    params: &mut RustiqParams,
    sources: &GeometrySources,
    geometry: &GeometryInfo,
    elements: &[Option<Element>],
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    let mut use_geometry = None;

    molecule_heading("rustiq", geometry, ui, |ui| {
        use_geometry = molecule_ui(
            &mut params.geometry,
            &mut params.charge,
            &mut params.multiplicity,
            geometry,
            sources,
            GEOMETRY_HELP,
            None,
            ui,
        );
    });

    heading(
        "rustiq",
        "Calculation",
        &format!("{DOCS}/user-guide/configuration.html"),
        ui,
        |ui| {
            ui.label(RichText::new("Single-point energy, charges, and orbitals.").small());
            keyword_combo!(
                ui,
                "Method",
                "rustiq_method",
                &mut params.method,
                RustiqMethod,
                params.method.help()
            );
            keyword_combo!(
                ui,
                "Reference",
                "rustiq_reference",
                &mut params.reference,
                Reference,
                "Restricted or unrestricted orbitals."
            );

            ui.horizontal(|ui| {
                ui.label("Basis").on_hover_text(
                    "Downloaded from the Basis Set Exchange the first time it's used. Type any \
                    BSE name to the right.",
                );
                choice_override(
                    ui,
                    "rustiq_basis",
                    BASIS_SETS,
                    &mut params.basis,
                    &mut params.basis_custom,
                );
                ui.hyperlink_to("Basis Set Exchange", BSE);
            });

            if params.method == RustiqMethod::Mp2 {
                ui.indent("rustiq_mp2", |ui| mp2_ui(params, elements, ui));
            }
        },
    );

    use_geometry
}

fn mp2_ui(params: &mut RustiqParams, elements: &[Option<Element>], ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label("Frozen orbitals")
            .on_hover_text("Lowest orbitals left out of the correlation.");
        ui.add(DragValue::new(&mut params.frozen_orbitals).range(0..=10_000));

        if let Some(core) = frozen_core(elements)
            && ui
                .add_enabled(
                    params.frozen_orbitals != core,
                    Button::new(format!("Freeze core ({core})")),
                )
                .on_hover_text("Freeze each atom's inner-shell orbitals.")
                .clicked()
        {
            params.frozen_orbitals = core;
        }
    });

    ui.horizontal(|ui| {
        ui.label("Memory limit")
            .on_hover_text("For MP2's work space. Auto lets RustiQ choose.");
        ui.add(memory_gib(&mut params.mp2_memory_gib));
    });
}

/// SCF, integrals, resources, and outputs.
fn setup_sections_ui(params: &mut RustiqParams, ui: &mut Ui) {
    heading(
        "rustiq",
        "SCF",
        &format!("{DOCS}/user-guide/configuration.html"),
        ui,
        |ui| {
            keyword_combo!(
                ui,
                "Initial guess",
                "rustiq_guess",
                &mut params.guess,
                Guess,
                params.guess.help()
            );

            ui.horizontal(|ui| {
                ui.label("Max iterations");
                ui.add(DragValue::new(&mut params.max_iterations).range(1..=10_000));
                ui.add_space(8.);
                ui.label("Convergence").on_hover_text(
                    "Both the energy change, in E_h, and the orbital gradient must fall below this.",
                );
                exponent_field(ui, &mut params.convergence, -14..=-3);
            });

            ui.horizontal(|ui| {
                ui.checkbox(&mut params.diis, "DIIS")
                    .on_hover_text("Speeds and stabilizes convergence. Off in RustiQ by default.");
                if params.diis {
                    ui.label("History");
                    ui.add(DragValue::new(&mut params.diis_history).range(2..=50));
                }
            });

            ui.horizontal(|ui| {
                ui.label("Linear dependency").on_hover_text(
                    "Basis directions with overlap eigenvalues below this, relative to the \
                    largest, are dropped.",
                );
                exponent_field(ui, &mut params.linear_dependency, -14..=-3);
            });
        },
    );

    heading("rustiq", "Integrals", "", ui, |ui| {
        ui.horizontal(|ui| {
            let mut screen = params.schwarz > 0.;
            if ui
                .checkbox(&mut screen, "Schwarz screening")
                .on_hover_text(
                    "Skip electron repulsion integrals smaller than this. Larger is faster, and \
                    less accurate.",
                )
                .changed()
            {
                params.schwarz = if screen { 1e-12 } else { 0. };
            }
            if screen {
                exponent_field(ui, &mut params.schwarz, -16..=-6);
            }
        });
    });

    heading("rustiq", "Resources", "", ui, |ui| {
        ui.horizontal(|ui| {
            ui.label("CPU threads");
            ui.add(DragValue::new(&mut params.threads).range(1..=256));
        });
    });

    heading("rustiq", "Outputs", "", ui, |ui| {
        ui.checkbox(&mut params.molden, "Save orbital coefficients (Molden)")
            .on_hover_text("For orbital and density plots.");
        ui.label(
            RichText::new(
                "Mulliken and Löwdin charges, and orbital energies, are always reported.",
            )
            .small(),
        );
    });
}

/// A threshold, as a power of ten.
fn exponent_field(ui: &mut Ui, value: &mut f64, range: RangeInclusive<i32>) {
    let mut exponent = value.log10().round() as i32;
    if ui
        .add(DragValue::new(&mut exponent).range(range).prefix("1e"))
        .changed()
    {
        *value = 10_f64.powi(exponent);
    }
}

pub(in crate::ui::popup) fn filter_input_files(config: &mut FileDialogConfig) {
    *config = std::mem::take(config).add_file_filter(
        "RustiQ runfiles",
        Filter::new(|path: &Path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("toml"))
        }),
    );
    config.default_file_filter = Some("RustiQ runfiles".into());
}

// ---------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------

/// How an output file is listed.
pub(in crate::ui::popup) fn output_name(path: &Path) -> Option<&'static str> {
    let name = path.file_name()?.to_str()?;

    Some(match name {
        "rustiq.out" => "RustiQ output",
        "calculation.toml" => "Runfile",
        "input.toml" => "Input, as given",
        "molecule.xyz" => "Calculation geometry (XYZ)",
        "orbitals.molden" => "Orbital coefficients (Molden)",
        _ => return None,
    })
}

/// The file selected first: the output.
pub(in crate::ui::popup) fn primary_file(files: &[PathBuf]) -> Option<PathBuf> {
    files
        .iter()
        .find(|path| path.file_name().is_some_and(|name| name == "rustiq.out"))
        .cloned()
}

/// What the shared summary leaves out: the SCF, and the orbital energies.
pub(in crate::ui::popup) fn details_ui(details: &Value, lists: &mut PageLists, ui: &mut Ui) {
    CollapsingHeader::new("SCF details")
        .id_salt("rustiq_scf")
        .show(ui, |ui| {
            Grid::new("rustiq_scf_grid").show(ui, |ui| {
                let mut row = |label: &str, value: String| {
                    ui.label(label);
                    ui.label(RichText::new(value).color(Color32::WHITE));
                    ui.end_row();
                };

                if let Some(energy) = details["hf_energy_hartree"].as_f64() {
                    row("HF energy", format!("{energy:.10} E_h"));
                }
                if let Some(energy) = details["mp2_correlation_hartree"].as_f64() {
                    row("MP2 correlation energy", format!("{energy:.10} E_h"));
                }
                if let Some(energy) = details["nuclear_repulsion_hartree"].as_f64() {
                    row("Nuclear repulsion", format!("{energy:.10} E_h"));
                }
                if let Some(iterations) = details["scf_iterations"].as_u64() {
                    let state = match details["converged"].as_bool() {
                        Some(false) => ", not converged",
                        _ => ", converged",
                    };
                    row("Iterations", format!("{iterations}{state}"));
                }
                if let (Some(s2), Some(ideal)) = (
                    details["s_squared"].as_f64(),
                    details["ideal_s_squared"].as_f64(),
                ) {
                    row("⟨S²⟩", format!("{s2:.4} (ideal {ideal:.4})"));
                }
                if let Some(count) = details["basis_functions"].as_u64() {
                    let discarded = details["discarded_directions"].as_u64().unwrap_or(0);
                    let text = match discarded {
                        0 => count.to_string(),
                        n => format!("{count}, {n} linearly dependent dropped"),
                    };
                    row("Basis functions", text);
                }
            });
        });

    orbital_energies_ui(details, "rustiq_orbitals", lists, ui);

    ui.separator();
}

/// The orbital energies, from `details["orbital_energies"]`: index, spin, occupation, and energy.
pub(in crate::ui::popup) fn orbital_energies_ui(
    details: &Value,
    id: &'static str,
    lists: &mut PageLists,
    ui: &mut Ui,
) {
    let Some(orbitals) = details["orbital_energies"]
        .as_array()
        .filter(|orbitals| !orbitals.is_empty())
    else {
        return;
    };
    let spins = orbitals
        .iter()
        .any(|orbital| orbital["spin"].as_str().is_some_and(|s| !s.is_empty()));

    CollapsingHeader::new("Orbital energies")
        .id_salt(id)
        .show(ui, |ui| {
            lists.show(ui, id, 150.0, |ui| {
                Grid::new((id, "grid")).striped(true).show(ui, |ui| {
                    ui.strong("Orbital");
                    if spins {
                        ui.strong("Spin");
                    }
                    ui.strong("Occupation");
                    ui.strong("Energy (E_h)");
                    ui.strong("Energy (eV)");
                    ui.end_row();

                    for orbital in orbitals {
                        let energy = orbital["energy_hartree"].as_f64().unwrap_or_default();

                        ui.label(orbital["index"].to_string());
                        if spins {
                            ui.label(orbital["spin"].as_str().unwrap_or_default());
                        }
                        ui.label(format!(
                            "{}",
                            orbital["occupation"].as_f64().unwrap_or_default()
                        ));
                        ui.label(format!("{energy:.6}"));
                        ui.label(format!("{:.4}", energy * 27.211_386_245_988));
                        ui.end_row();
                    }
                });
            });
        });
}
