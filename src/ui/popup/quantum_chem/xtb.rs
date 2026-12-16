//! The xTB and g-xTB backends of the quantum chemistry window: their input form, and how their
//! results are listed. Runs and output parsing are in [`crate::quantum_chem::xtb_qc`]; the results
//! summary is shared with ORCA's.

use std::path::{Path, PathBuf};

use egui::{ComboBox, DragValue, RichText, ScrollArea, TextEdit, Ui};
use na_seq::Element;
use serde_json::Value;

use super::{
    GeometryFrom, InputPreview, TWO_COLUMN_MIN_WIDTH, choice_override, input_preview_ui,
    orca::{
        GeometryInfo, GeometrySource, GeometrySources, heading, keyword_combo, molecule_heading,
        molecule_ui,
    },
    zero_is_default,
};
use crate::{
    quantum_chem::{
        orca::{MolTarget, electron_count, geometry_elements},
        runs::SavedInput,
        xtb_qc::{
            DOCS, GXTB_DOCS, OptLevel, SOLVENTS, XtbMethod, XtbParams, XtbProgram, XtbSolvation,
            XtbTask,
        },
    },
    ui::COLOR_AMBER,
};

/// Atoms beyond this are left out of the preview.
const PREVIEW_MAX_ATOMS: usize = 300;

const GEOMETRY_HELP: &str = "One atom per row: element, then x, y, z in Å.";

/// The xTB or g-xTB form's state.
#[derive(Default)]
pub(in crate::ui::popup) struct XtbForm {
    pub params: XtbParams,
    /// The command line and files the parameters make, shown above them.
    pub preview: InputPreview,
    /// The parameters the preview was made from.
    preview_source: Option<XtbParams>,
    /// The geometry rows' elements, as of the preview.
    elements: Vec<Option<Element>>,
    geometry_source: Option<GeometrySource>,
}

impl XtbForm {
    pub fn new(program: XtbProgram) -> Self {
        Self {
            params: XtbParams::for_program(program),
            ..Default::default()
        }
    }

    /// Why Run is unavailable, if it is.
    pub fn not_ready(&self) -> Option<String> {
        if self.params.geometry.trim().is_empty() {
            return Some("Enter a geometry, or use the active molecule.".into());
        }

        self.params.geometry_error()
    }

    /// Default parameters, keeping the CPU threads.
    pub fn reset(&mut self) {
        let threads = self.params.threads;

        *self = Self::new(self.params.program);
        self.params.threads = threads;
    }

    /// The form as a saved run had it, keeping the CPU threads. Runs saved without their form
    /// are read from their summary and geometry.
    pub fn restore(&mut self, saved: &SavedInput) {
        let program = self.params.program;
        let mut params = saved.params().unwrap_or_else(|| {
            let mut params = XtbParams::for_program(program);
            if let Some(method) = saved.summary_option("method", XtbMethod::ALL, XtbMethod::label) {
                params.set_method(method);
            }
            params.task = saved
                .summary_option("task", XtbTask::ALL, XtbTask::label)
                .unwrap_or_default();
            (params.charge, params.multiplicity) = saved.charge_multiplicity();
            if let Some((model, solvent)) = saved.solvation()
                && let Some(model) = XtbSolvation::ALL.iter().find(|m| m.label() == model)
            {
                params.solvation = *model;
                match SOLVENTS.iter().any(|choice| choice.value == solvent) {
                    true => params.solvent = solvent.to_owned(),
                    false => params.solvent_custom = solvent.to_owned(),
                }
            }
            params.geometry = saved.geometry(&["geometry.xyz"]).unwrap_or_default();

            params
        });
        params.program = program;
        params.threads = self.params.threads;

        let rows = params.geometry.clone();
        let title = saved.title().unwrap_or_else(|| "Molecule".into());

        *self = Self {
            params,
            ..Default::default()
        };
        self.set_geometry(GeometrySource::saved(rows, title, saved));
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

    /// The geometry file's title: the molecules the geometry came from.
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
}

/// The preview, and the parameters. Returns which molecules to take the geometry from, if a button
/// for it was clicked.
pub(in crate::ui::popup) fn form_ui(
    form: &mut XtbForm,
    sources: &GeometrySources,
    footer_height: f32,
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    let mut use_geometry = None;
    if super::reset_btn(ui) {
        form.reset();
    }
    form.refresh();

    // Start from the active molecule, once there is one.
    if form.params.geometry.trim().is_empty()
        && form.geometry_source.is_none()
        && sources.active.is_some()
    {
        use_geometry = Some(GeometryFrom::Active);
    }

    let (preview_id, scroll_id) = match form.params.program {
        XtbProgram::Xtb => ("xtb_input_preview", "xtb_form_scroll"),
        XtbProgram::Gxtb => ("gxtb_input_preview", "gxtb_form_scroll"),
    };

    // Fill the window, less the footer.
    let height = ui.available_height() - footer_height - ui.spacing().item_spacing.y;
    input_preview_ui(&form.preview, preview_id, height, ui);

    // What the preview left, including the gap below it. See `orca::form_ui`.
    let height = ui.available_height() - footer_height - ui.spacing().item_spacing.y;

    // Decided outside the scroll area, so its scroll bar coming and going can't flip it.
    let two_columns = ui.available_width() >= TWO_COLUMN_MIN_WIDTH;
    ScrollArea::vertical()
        .id_salt(scroll_id)
        .max_height(height)
        .auto_shrink([true, false])
        .show(ui, |ui| {
            if let Some(from) = parameters_ui(form, sources, two_columns, ui) {
                use_geometry = Some(from);
            }
        });

    use_geometry
}

/// Every section, in two columns where there's room: what's computed on the left, and how on the
/// right.
fn parameters_ui(
    form: &mut XtbForm,
    sources: &GeometrySources,
    two_columns: bool,
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    let geometry = GeometryInfo::new(&form.elements, form.source(), &form.params.geometry);
    let electrons = form
        .elements
        .iter()
        .copied()
        .collect::<Option<Vec<_>>>()
        .and_then(electron_count);
    let params = &mut form.params;

    let use_geometry = if two_columns {
        // `vertical`, as columns are justified, which would widen links and checkboxes' click
        // areas to the column.
        ui.columns_const(|[left, right]| {
            let clicked = left
                .vertical(|ui| system_sections_ui(params, sources, &geometry, ui))
                .inner;
            right.vertical(|ui| setup_sections_ui(params, ui));
            clicked
        })
    } else {
        let clicked = system_sections_ui(params, sources, &geometry, ui);
        setup_sections_ui(params, ui);
        clicked
    };

    for warning in params.warnings(electrons) {
        ui.colored_label(COLOR_AMBER, warning);
    }
    if let Some(error) = params.geometry_error() {
        ui.colored_label(COLOR_AMBER, error);
    }

    use_geometry
}

/// The molecule, the calculation, and the solvent.
fn system_sections_ui(
    params: &mut XtbParams,
    sources: &GeometrySources,
    geometry: &GeometryInfo,
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    let id = params.program.slug();
    let mut use_geometry = None;

    molecule_heading(id, geometry, ui, |ui| {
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

    let docs = match params.program {
        XtbProgram::Xtb => format!("{DOCS}/commandline.html"),
        XtbProgram::Gxtb => GXTB_DOCS.to_owned(),
    };
    heading(id, "Calculation", &docs, ui, |ui| {
        keyword_combo!(
            ui,
            "Task",
            (id, "task"),
            &mut params.task,
            XtbTask,
            params.task.help(),
            params.task.docs_url(params.program)
        );

        if params.optimizes() {
            ui.indent((id, "task_options"), |ui| {
                ui.horizontal(|ui| {
                    ui.label("Convergence")
                        .on_hover_text(params.opt_level.help());
                    ComboBox::from_id_salt((id, "opt_level"))
                        .selected_text(params.opt_level.label())
                        .show_ui(ui, |ui| {
                            for level in OptLevel::ALL {
                                ui.selectable_value(&mut params.opt_level, *level, level.label())
                                    .on_hover_text(level.help());
                            }
                        });
                    ui.add_space(8.);
                    ui.label("Max steps")
                        .on_hover_text("Maximum optimization cycles. 0 for xTB's choice.");
                    ui.add(
                        DragValue::new(&mut params.opt_cycles)
                            .range(0..=10_000)
                            .custom_formatter(zero_is_default),
                    );
                });
            });
        }

        let task_sets_method = params.task_sets_method();
        let mut method = params.method;
        ui.add_enabled_ui(!task_sets_method, |ui| {
            keyword_combo!(
                ui,
                "Method",
                (id, "method"),
                &mut method,
                in params.program.methods(),
                params.method.help()
            );
        });
        if method != params.method {
            params.set_method(method);
        }
        if task_sets_method {
            ui.label(RichText::new("xTB computes IPs and EAs with GFN1-xTB.").small());
        }
    });

    let docs = match params.method() {
        XtbMethod::Gxtb => GXTB_DOCS.to_owned(),
        _ => format!("{DOCS}/gbsa.html"),
    };
    let solvations = params.method().solvations();
    heading(id, "Solvation", &docs, ui, |ui| {
        keyword_combo!(
            ui,
            "Model",
            (id, "solvation"),
            &mut params.solvation,
            in solvations,
            "Implicit solvent model."
        );
        if params.solvation != XtbSolvation::None {
            ui.horizontal(|ui| {
                ui.label("Solvent");
                choice_override(
                    ui,
                    &format!("{id}_solvent"),
                    SOLVENTS,
                    &mut params.solvent,
                    &mut params.solvent_custom,
                );
            });
        }
    });

    use_geometry
}

/// SCC settings, resources, outputs, and anything else to pass to xTB.
fn setup_sections_ui(params: &mut XtbParams, ui: &mut Ui) {
    let id = params.program.slug();

    heading(
        id,
        "SCC and numerics",
        &format!("{DOCS}/sp.html"),
        ui,
        |ui| {
            ui.horizontal(|ui| {
                ui.label("Electronic temperature (K)").on_hover_text(
                    "Fermi smearing of orbital occupations. Raise it, e.g. to 1000 K, for SCCs \
                     that don't converge. g-xTB's default is 0 K; GFN-xTB's, 300 K.",
                );
                ui.add(
                    DragValue::new(&mut params.electronic_temp)
                        .range(0.0..=50_000.)
                        .speed(10.),
                );
            });
            ui.horizontal(|ui| {
                ui.label("Accuracy").on_hover_text(
                    "Numerical thresholds; lower is tighter. 1 is xTB's default; optimizations \
                     and frequencies set their own unless this is changed.",
                );
                ui.add(
                    DragValue::new(&mut params.accuracy)
                        .range(0.0001..=1000.)
                        .speed(0.01),
                );
                ui.add_space(8.);
                ui.label("Max SCC iterations");
                ui.add(DragValue::new(&mut params.max_scc_iters).range(1..=10_000));
            });
        },
    );

    heading(id, "Resources", "", ui, |ui| {
        ui.horizontal(|ui| {
            ui.label("CPU threads")
                .on_hover_text("Small molecules run fastest on few threads.");
            ui.add(DragValue::new(&mut params.threads).range(1..=256));
        });
    });

    heading(
        id,
        "Outputs",
        &format!("{DOCS}/properties.html"),
        ui,
        |ui| {
            ui.checkbox(&mut params.molden, "Save orbital coefficients (Molden)")
                .on_hover_text("The minimal-basis orbitals, for orbital and density plots.");

            let cube = params.method() != XtbMethod::Gxtb;
            ui.add_enabled_ui(cube, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut params.density_cube, "Electron density (Cube)")
                        .on_hover_text("Also the spin density, for open shells.")
                        .on_disabled_hover_text("g-xTB doesn't write cube files.");
                    if params.density_cube {
                        ui.label("Grid spacing (bohr)");
                        ui.add(
                            DragValue::new(&mut params.cube_step)
                                .range(0.05..=2.)
                                .speed(0.01),
                        );
                    }
                });
            });
            ui.label(
                RichText::new("Charges, Wiberg bond orders, and the dipole are always reported.")
                    .small(),
            );
        },
    );

    heading(
        id,
        "Additional input",
        &format!("{DOCS}/xcontrol.html"),
        ui,
        |ui| {
            ui.horizontal(|ui| {
                ui.label("Arguments")
                    .on_hover_text("More command-line arguments, separated by spaces.");
                ui.add(
                    TextEdit::singleline(&mut params.extra_args)
                        .hint_text("e.g. --vparam file")
                        .desired_width(ui.available_width().min(300.)),
                );
            });
            ui.label("Detailed input").on_hover_text(
                "xcontrol blocks, e.g. to fix atoms or constrain distances in an optimization. \
                 Atom indices start at 1.",
            );
            ui.add(
                TextEdit::multiline(&mut params.detailed_input)
                    .code_editor()
                    .hint_text("$fix\n   atoms: 1-4\n$end")
                    .desired_rows(3)
                    .desired_width(f32::INFINITY),
            );
        },
    );
}

// ---------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------

/// How an output file is listed.
pub(in crate::ui::popup) fn output_name(path: &Path) -> Option<&'static str> {
    let name = path.file_name()?.to_str()?;

    Some(match name {
        "xtb.out" => "xTB output",
        "geometry.xyz" => "Calculation geometry (XYZ)",
        "xtbopt.xyz" => "Final geometry (XYZ)",
        "xtbopt.log" => "Optimization trajectory (XYZ)",
        "xtbscan.log" => "Scan trajectory (XYZ)",
        "xtbout.json" => "Results (JSON)",
        "charges" => "Partial charges",
        "wbo" => "Wiberg bond orders",
        "orbitals.molden" => "Orbital coefficients (Molden)",
        "density.cub" => "Electron density (Cube)",
        "spindensity.cub" => "Spin density (Cube)",
        "hessian" => "Hessian",
        "vibspectrum" => "Vibrational spectrum",
        "g98.out" => "Frequencies, Gaussian format",
        "xcontrol.inp" => "Detailed input",
        "xtbtopo.mol" => "Topology (MOL)",
        _ => return None,
    })
}

/// The file selected first: the final geometry, else the output.
pub(in crate::ui::popup) fn primary_file(details: &Value, files: &[PathBuf]) -> Option<PathBuf> {
    details["final_geometry"]
        .as_str()
        .map(PathBuf::from)
        .or_else(|| {
            files
                .iter()
                .find(|path| path.file_name().is_some_and(|name| name == "xtb.out"))
                .cloned()
        })
}
