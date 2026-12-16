//! The axtb backend of the quantum chemistry window, for GFN2-xTB and g-xTB: its input form, and
//! how its results are listed. Runs are in [`crate::quantum_chem::axtb_qc`]; the results summary
//! is shared with ORCA's.

use std::path::{Path, PathBuf};

use egui::{CollapsingHeader, Color32, ComboBox, DragValue, Grid, RichText, ScrollArea, Ui};
use na_seq::Element;
use serde_json::Value;

use super::{
    GeometryFrom, InputPreview, TWO_COLUMN_MIN_WIDTH, choice_override, input_preview_ui,
    orca::{
        GeometryInfo, GeometrySource, GeometrySources, heading, keyword_combo, molecule_heading,
        molecule_ui,
    },
    rustiq::orbital_energies_ui,
    zero_is_default,
};
use crate::{
    quantum_chem::{
        axtb_qc::{AxtbConventions, AxtbMethod, AxtbParams, AxtbTask, DOCS, GXTB_DOCS},
        orca::{MolTarget, geometry_elements},
        runs::SavedInput,
        xtb_qc::{self, GFN_SOLVATIONS, OptLevel, SOLVENTS, XtbSolvation},
    },
    ui::{COLOR_AMBER, popup::flex_lists::PageLists},
};

/// Atoms beyond this are left out of the preview.
const PREVIEW_MAX_ATOMS: usize = 300;

const GEOMETRY_HELP: &str = "One atom per row: element, then x, y, z in Å.";

/// The axtb form's state.
#[derive(Default)]
pub(in crate::ui::popup) struct AxtbForm {
    pub params: AxtbParams,
    /// The equivalent command and the geometry, shown above the parameters.
    pub preview: InputPreview,
    /// The parameters the preview was made from.
    preview_source: Option<AxtbParams>,
    /// The geometry rows' elements, as of the preview.
    elements: Vec<Option<Element>>,
    geometry_source: Option<GeometrySource>,
}

impl AxtbForm {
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

        *self = Self::default();
        self.params.threads = threads;
    }

    /// The form as a saved run had it, keeping the CPU threads. Runs saved without their form
    /// are read from their summary and geometry.
    pub fn restore(&mut self, saved: &SavedInput) {
        let mut params = saved.params().unwrap_or_else(|| {
            let mut params = AxtbParams::default();
            if let Some(method) = saved.summary_option("method", AxtbMethod::ALL, AxtbMethod::label)
            {
                params.set_method(method);
            }
            params.task = saved
                .summary_option("task", AxtbTask::ALL, AxtbTask::label)
                .unwrap_or_default();
            params.conventions = saved
                .summary_option("conventions", AxtbConventions::ALL, AxtbConventions::label)
                .unwrap_or_default();
            (params.charge, params.multiplicity) = saved.charge_multiplicity();
            if let Some((model, solvent)) = saved.solvation()
                && let Some(model) = GFN_SOLVATIONS.iter().find(|m| m.label() == model)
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
    form: &mut AxtbForm,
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

    // Fill the window, less the footer.
    let height = ui.available_height() - footer_height - ui.spacing().item_spacing.y;
    input_preview_ui(&form.preview, "axtb_input_preview", height, ui);

    // What the preview left, including the gap below it. See `orca::form_ui`.
    let height = ui.available_height() - footer_height - ui.spacing().item_spacing.y;

    // Decided outside the scroll area, so its scroll bar coming and going can't flip it.
    let two_columns = ui.available_width() >= TWO_COLUMN_MIN_WIDTH;
    ScrollArea::vertical()
        .id_salt("axtb_form_scroll")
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
    form: &mut AxtbForm,
    sources: &GeometrySources,
    two_columns: bool,
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    let geometry = GeometryInfo::new(&form.elements, form.source(), &form.params.geometry);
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

    for warning in params.warnings(&form.elements) {
        ui.colored_label(COLOR_AMBER, warning);
    }
    if let Some(error) = params.geometry_error() {
        ui.colored_label(COLOR_AMBER, error);
    }

    use_geometry
}

/// The molecule, the calculation, and the solvent.
fn system_sections_ui(
    params: &mut AxtbParams,
    sources: &GeometrySources,
    geometry: &GeometryInfo,
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    let mut use_geometry = None;

    molecule_heading("axtb", geometry, ui, |ui| {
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

    let docs = if params.method.is_gxtb() {
        GXTB_DOCS
    } else {
        DOCS
    };
    heading("axtb", "Calculation", docs, ui, |ui| {
        let mut method = params.method;
        keyword_combo!(
            ui,
            "Method",
            "axtb_method",
            &mut method,
            AxtbMethod,
            params.method.help()
        );
        if method != params.method {
            params.set_method(method);
        }

        keyword_combo!(
            ui,
            "Task",
            "axtb_task",
            &mut params.task,
            AxtbTask,
            params.task.help()
        );

        if params.optimizes() {
            ui.indent("axtb_task_options", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Convergence")
                        .on_hover_text(params.opt_level.help());
                    ComboBox::from_id_salt("axtb_opt_level")
                        .selected_text(params.opt_level.label())
                        .show_ui(ui, |ui| {
                            for level in OptLevel::ALL {
                                ui.selectable_value(&mut params.opt_level, *level, level.label())
                                    .on_hover_text(level.help());
                            }
                        });
                    ui.add_space(8.);
                    ui.label("Max steps").on_hover_text(
                        "Maximum optimization steps. 0 for automatic: 3 per atom, at least 200.",
                    );
                    ui.add(
                        DragValue::new(&mut params.opt_cycles)
                            .range(0..=10_000)
                            .custom_formatter(zero_is_default),
                    );
                });
                ui.label(
                    RichText::new(
                        "Hartree's optimizer drives axtb; its steps differ from xTB's ANCopt.",
                    )
                    .small(),
                );
            });
        }

        keyword_combo!(
            ui,
            "Conventions",
            "axtb_conventions",
            &mut params.conventions,
            AxtbConventions,
            params.conventions.help()
        );
    });

    heading(
        "axtb",
        "Solvation",
        &format!("{}/gbsa.html", xtb_qc::DOCS),
        ui,
        |ui| {
            keyword_combo!(
                ui,
                "Model",
                "axtb_solvation",
                &mut params.solvation,
                in GFN_SOLVATIONS,
                "Implicit solvent model."
            );
            if params.method.is_gxtb() && params.solvation != XtbSolvation::None {
                ui.label(
                    RichText::new(
                        "g-xTB has no solvent model; GFN2-xTB's solvation energy is added.",
                    )
                    .small(),
                );
            }
            if params.solvation != XtbSolvation::None {
                ui.horizontal(|ui| {
                    ui.label("Solvent");
                    choice_override(
                        ui,
                        "axtb_solvent",
                        SOLVENTS,
                        &mut params.solvent,
                        &mut params.solvent_custom,
                    );
                });
            }
        },
    );

    use_geometry
}

/// SCC settings, resources, and outputs.
fn setup_sections_ui(params: &mut AxtbParams, ui: &mut Ui) {
    heading(
        "axtb",
        "SCC and numerics",
        &format!("{}/sp.html", xtb_qc::DOCS),
        ui,
        |ui| {
            ui.horizontal(|ui| {
                ui.label("Electronic temperature (K)").on_hover_text(
                    "Fermi smearing of orbital occupations. Raise it, e.g. to 1000 K, for SCCs \
                     that don't converge. g-xTB's default is 0 K; GFN2-xTB's, 300 K.",
                );
                ui.add(
                    DragValue::new(&mut params.electronic_temp)
                        .range(0.0..=50_000.)
                        .speed(10.),
                );
            });
            ui.horizontal(|ui| {
                ui.label("Accuracy")
                    .on_hover_text("Numerical thresholds; lower is tighter. 1 is xTB's default.");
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

    heading("axtb", "Resources", "", ui, |ui| {
        ui.horizontal(|ui| {
            ui.label("CPU threads")
                .on_hover_text("Small molecules run fastest on few threads.");
            ui.add(DragValue::new(&mut params.threads).range(1..=256));
        });
    });

    heading("axtb", "Outputs", "", ui, |ui| {
        ui.checkbox(&mut params.molden, "Save orbital coefficients (Molden)")
            .on_hover_text("The minimal-basis orbitals, for orbital and density plots.");
        ui.label(
            RichText::new("Charges, Wiberg bond orders, and the dipole are always reported.")
                .small(),
        );
    });
}

// ---------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------

/// How an output file is listed.
pub(in crate::ui::popup) fn output_name(path: &Path) -> Option<&'static str> {
    let name = path.file_name()?.to_str()?;

    Some(match name {
        "axtb.out" => "axtb output",
        "geometry.xyz" => "Calculation geometry (XYZ)",
        "final.xyz" => "Final geometry (XYZ)",
        "orbitals.molden" => "Orbital coefficients (Molden)",
        _ => return None,
    })
}

/// The file selected first: the final geometry, if the run moved atoms, else the output.
pub(in crate::ui::popup) fn primary_file(details: &Value, files: &[PathBuf]) -> Option<PathBuf> {
    if details["moves_atoms"].as_bool() == Some(true)
        && let Some(geometry) = details["final_geometry"].as_str()
    {
        return Some(PathBuf::from(geometry));
    }

    files
        .iter()
        .find(|path| path.file_name().is_some_and(|name| name == "axtb.out"))
        .cloned()
}

/// What the shared summary leaves out: the energy terms, the SCF, and the orbital energies.
pub(in crate::ui::popup) fn details_ui(details: &Value, lists: &mut PageLists, ui: &mut Ui) {
    CollapsingHeader::new("Calculation details")
        .id_salt("axtb_details")
        .show(ui, |ui| {
            Grid::new("axtb_details_grid").show(ui, |ui| {
                let mut row = |label: &str, value: String| {
                    ui.label(label);
                    ui.label(RichText::new(value).color(Color32::WHITE));
                    ui.end_row();
                };

                for term in details["energy_terms"].as_array().into_iter().flatten() {
                    let (Some(name), Some(value)) = (term["name"].as_str(), term["value"].as_f64())
                    else {
                        continue;
                    };
                    let label = if term["subtotal"].as_bool() == Some(true) {
                        format!("{name} (subtotal)")
                    } else {
                        name.to_owned()
                    };
                    row(&label, format!("{value:.10} E_h"));
                }
                if let Some(zpe) = details["zpe_hartree"].as_f64() {
                    row("Zero-point energy", format!("{zpe:.10} E_h"));
                }
                if let Some(group) = details["point_group"].as_str() {
                    row("Point group", group.to_owned());
                }
                if let Some(iterations) = details["scf_iterations"].as_u64() {
                    row("SCC iterations", iterations.to_string());
                }
                if let Some(steps) = details["optimization_steps"].as_u64() {
                    row("Geometry steps", steps.to_string());
                }
                if let Some(temperature) = details["electronic_temperature_k"].as_f64() {
                    row("Electronic temperature", format!("{temperature:.0} K"));
                }
            });
        });

    orbital_energies_ui(details, "axtb_orbitals", lists, ui);

    ui.separator();
}
