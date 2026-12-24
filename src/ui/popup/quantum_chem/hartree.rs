//! The Hartree backend of the quantum chemistry window: its input form, and how its results are
//! listed. Runs are in [`crate::quantum_chem::hartree_qc`]; the results summary is shared with
//! ORCA's.

use std::path::{Path, PathBuf};

use egui::{CollapsingHeader, Color32, ComboBox, DragValue, Grid, RichText, ScrollArea, Ui};
use na_seq::Element;
use serde_json::Value;

use super::{
    Dropdown, GeometryFrom, InputPreview, TWO_COLUMN_MIN_WIDTH, input_preview_ui, memory_gib,
    orca::{
        GeometryInfo, GeometrySource, GeometrySources, heading, keyword_combo, molecule_heading,
        molecule_ui,
    },
    rustiq::orbital_energies_ui,
};
use crate::{
    quantum_chem::{
        hartree_qc::{
            BASIS_SETS, DOCS, DispersionKind, HartreeParams, HartreeSolvation, HartreeTask,
            IntegralBackend, METHODS, MethodKind,
        },
        orca::{Choice, MolTarget, geometry_elements},
        runs::SavedInput,
        xtb_qc,
    },
    ui::{COLOR_AMBER, popup::flex_lists::PageLists},
};

/// Atoms beyond this are left out of the preview.
const PREVIEW_MAX_ATOMS: usize = 300;

const GEOMETRY_HELP: &str = "One atom per row: element, then x, y, z in Å.";

/// The Hartree form's state.
#[derive(Default)]
pub(in crate::ui::popup) struct HartreeForm {
    pub params: HartreeParams,
    /// The CLI command and geometry the parameters make, shown above them.
    pub preview: InputPreview,
    /// The parameters the preview was made from.
    preview_source: Option<HartreeParams>,
    /// The geometry rows' elements, as of the preview.
    elements: Vec<Option<Element>>,
    geometry_source: Option<GeometrySource>,
}

impl HartreeForm {
    /// Why Run is unavailable, if it is.
    pub fn not_ready(&self) -> Option<String> {
        if self.params.geometry.trim().is_empty() {
            return Some("Enter a geometry, or use the active molecule.".into());
        }
        if self.params.method().is_empty() {
            return Some("Choose a method.".into());
        }

        xtb_qc::geometry_error(&self.params.geometry)
    }

    /// Default parameters, keeping the CPU threads.
    pub fn reset(&mut self) {
        let threads = self.params.threads;

        *self = Self::default();
        self.params.threads = threads;
    }

    /// The form as a saved run had it, keeping the CPU threads. Runs saved without their form
    /// are read from their log's equivalent command, summary, and geometry.
    pub fn restore(&mut self, saved: &SavedInput) {
        let mut params = saved.params().unwrap_or_else(|| {
            let log = saved.file("hartree.out").unwrap_or_default();
            let command = log
                .lines()
                .skip_while(|line| line.trim() != "Equivalent CLI:")
                .nth(1)
                .unwrap_or_default();

            let mut params = HartreeParams::default().with_command(command);
            params.task = saved
                .summary_option("task", HartreeTask::ALL, HartreeTask::label)
                .unwrap_or_default();
            params.geometry = saved.geometry(&["molecule.xyz"]).unwrap_or_default();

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
}

/// The preview, and the parameters. Returns which molecules to take the geometry from, if a button
/// for it was clicked.
pub(in crate::ui::popup) fn form_ui(
    form: &mut HartreeForm,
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
    input_preview_ui(&form.preview, "hartree_input_preview", height, ui);

    // What the preview left, including the gap below it. See `orca::form_ui`.
    let height = ui.available_height() - footer_height - ui.spacing().item_spacing.y;

    // Decided outside the scroll area, so its scroll bar coming and going can't flip it.
    let two_columns = ui.available_width() >= TWO_COLUMN_MIN_WIDTH;
    ScrollArea::vertical()
        .id_salt("hartree_form_scroll")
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
    form: &mut HartreeForm,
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

    for warning in params.warnings(elements) {
        ui.colored_label(COLOR_AMBER, warning);
    }
    if let Some(error) = xtb_qc::geometry_error(&params.geometry) {
        ui.colored_label(COLOR_AMBER, error);
    }

    use_geometry
}

/// The molecule, the calculation, and the solvent.
fn system_sections_ui(
    params: &mut HartreeParams,
    sources: &GeometrySources,
    geometry: &GeometryInfo,
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    let mut use_geometry = None;

    molecule_heading("hartree", geometry, ui, |ui| {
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

    heading("hartree", "Calculation", DOCS, ui, |ui| {
        keyword_combo!(
            ui,
            "Task",
            "hartree_task",
            &mut params.task,
            HartreeTask,
            params.task.help()
        );

        ui.horizontal_wrapped(|ui| {
            ui.label("Method").on_hover_text(
                "Composites bring their own basis and corrections. Type any other functional \
                Hartree knows, e.g. a Libxc name, to the right.",
            );
            Dropdown::Method.with_override(
                ui,
                "hartree_method",
                METHODS,
                &mut params.method,
                &mut params.method_custom,
            );
        });

        let kind = params.kind();
        if matches!(kind, MethodKind::Hf | MethodKind::Dft) {
            keyword_combo!(
                ui,
                "Dispersion",
                "hartree_dispersion",
                &mut params.dispersion,
                DispersionKind,
                params.dispersion.help()
            );
        }

        match params.composite() {
            Some(composite) => {
                ui.horizontal(|ui| {
                    ui.label("Basis");
                    ui.label(RichText::new(composite.basis_label).color(Color32::WHITE))
                        .on_hover_text("Set by the composite method.");
                });
            }
            None => {
                ui.horizontal(|ui| {
                    ui.label("Basis")
                        .on_hover_text("Hartree's bundled basis sets: the only ones it loads.");
                    choice_combo(ui, "hartree_basis", BASIS_SETS, &mut params.basis);
                });
            }
        }

        if kind == MethodKind::Correlated {
            ui.checkbox(&mut params.all_electron, "Correlate core electrons")
                .on_hover_text("Off freezes each atom's inner shells, the usual choice.");
            if params.method() == "mp2" {
                ui.checkbox(&mut params.ri_mp2, "RI-MP2").on_hover_text(
                    "Density-fitted MP2. Needs def2-SVP or def2-TZVP, whose /C auxiliary bases \
                    are bundled.",
                );
            }
        }
    });

    heading("hartree", "Solvation", "", ui, |ui| {
        let task = params.task;
        ui.horizontal(|ui| {
            ui.label("Model").on_hover_text(params.solvation.help());
            ComboBox::from_id_salt("hartree_solvation")
                .selected_text(params.solvation.label())
                .show_ui(ui, |ui| {
                    for &model in HartreeSolvation::ALL {
                        let response = ui.add_enabled_ui(model.supports(task), |ui| {
                            ui.selectable_value(&mut params.solvation, model, model.label())
                        });
                        let help = match model.supports(task) {
                            true => model.help(),
                            false => "Not available for this task.",
                        };
                        if !help.is_empty() {
                            response.response.on_hover_text(help);
                        }
                    }
                });
        });

        let solvents = params.solvation.solvents();
        if !solvents.is_empty() {
            if !solvents.contains(&params.solvent.as_str()) {
                params.solvent = solvents
                    .iter()
                    .find(|&&name| name == "water")
                    .unwrap_or(&solvents[0])
                    .to_string();
            }

            ui.horizontal(|ui| {
                ui.label("Solvent");
                ComboBox::from_id_salt("hartree_solvent")
                    .selected_text(params.solvent.as_str())
                    .height(300.)
                    .show_ui(ui, |ui| {
                        for name in solvents {
                            ui.selectable_value(&mut params.solvent, name.to_owned(), name);
                        }
                    });
            });
        }
    });

    use_geometry
}

/// The grid, integrals, thermochemistry, resources, and outputs.
fn setup_sections_ui(params: &mut HartreeParams, ui: &mut Ui) {
    let kind = params.kind();
    let single_point = params.task == HartreeTask::SinglePoint;

    if matches!(kind, MethodKind::Dft | MethodKind::Composite) {
        heading("hartree", "DFT grid", "", ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Level").on_hover_text(
                    "Integration grid, 0 (coarse) to 4 (fine). Auto is 3, or finer for \
                    grid-sensitive functionals.",
                );
                let label = |grid: Option<usize>| grid.map_or("Auto".to_owned(), |g| g.to_string());
                ComboBox::from_id_salt("hartree_grid")
                    .selected_text(label(params.grid))
                    .show_ui(ui, |ui| {
                        for grid in [None, Some(0), Some(1), Some(2), Some(3), Some(4)] {
                            ui.selectable_value(&mut params.grid, grid, label(grid));
                        }
                    });
            });
        });
    }

    heading("hartree", "Integrals", "", ui, |ui| {
        ui.add_enabled_ui(single_point, |ui| {
            keyword_combo!(
                ui,
                "Backend",
                "hartree_integrals",
                &mut params.integrals,
                IntegralBackend,
                params.integrals.help()
            );
            ui.checkbox(&mut params.cosx, "COSX exchange")
                .on_hover_text(
                    "Semi-numerical exchange on a grid. Faster for HF and hybrid DFT on larger \
                molecules.",
                );
            ui.checkbox(&mut params.x2c, "X2C relativistic").on_hover_text(
                "Scalar-relativistic one-electron Hamiltonian, for heavy elements. Not with the \
                def2 ECP atoms.",
            );
        });
        if !single_point {
            ui.label(RichText::new("These are for single points.").small());
        }
    });

    if params.task.frequencies() {
        heading("hartree", "Thermochemistry", "", ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Symmetry number").on_hover_text(
                    "For the rotational entropy: 2 for water, 3 for ammonia, 12 for methane.",
                );
                ui.add(DragValue::new(&mut params.symmetry_number).range(1..=24));
            });
            ui.label(RichText::new("At 298.15 K, with Grimme's quasi-RRHO entropy.").small());
        });
    }

    heading("hartree", "Resources", "", ui, |ui| {
        ui.horizontal(|ui| {
            ui.label("CPU threads");
            ui.add(DragValue::new(&mut params.threads).range(1..=256));
        });
        ui.horizontal(|ui| {
            ui.label("Memory limit").on_hover_text(
                "Hartree runs in Molchanica's process, so a job over this is refused before it \
                starts, or switched to integral-direct. 0 is 75% of the free memory.",
            );
            ui.add(memory_gib(&mut params.memory_gib));
        });
    });

    heading("hartree", "Outputs", "", ui, |ui| {
        ui.label(
            RichText::new(
                "Orbital energies are always reported. Hartree doesn't save orbital files.",
            )
            .small(),
        );
    });
}

/// A grouped dropdown of fixed choices.
fn choice_combo(ui: &mut Ui, id_salt: &str, choices: &[Choice], value: &mut String) {
    let current = choices.iter().find(|choice| choice.value == value);

    let response = ComboBox::from_id_salt(id_salt)
        .height(450.)
        .selected_text(current.map_or(value.as_str(), |choice| choice.label))
        .show_ui(ui, |ui| {
            let mut group = None;
            for choice in choices {
                if group != Some(choice.group) {
                    if group.is_some() {
                        ui.separator();
                    }
                    ui.strong(choice.group);
                    group = Some(choice.group);
                }

                let response = ui.selectable_value(value, choice.value.to_owned(), choice.label);
                if !choice.help.is_empty() {
                    response.on_hover_text(choice.help);
                }
            }
        })
        .response;
    if let Some(choice) = current.filter(|choice| !choice.help.is_empty()) {
        response.on_hover_text(choice.help);
    }
}

// ---------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------

/// How an output file is listed.
pub(in crate::ui::popup) fn output_name(path: &Path) -> Option<&'static str> {
    let name = path.file_name()?.to_str()?;

    Some(match name {
        "hartree.out" => "Hartree output",
        "molecule.xyz" => "Calculation geometry (XYZ)",
        "final.xyz" => "Final geometry (XYZ)",
        _ => return None,
    })
}

/// The file selected first: the output.
pub(in crate::ui::popup) fn primary_file(files: &[PathBuf]) -> Option<PathBuf> {
    files
        .iter()
        .find(|path| path.file_name().is_some_and(|name| name == "hartree.out"))
        .cloned()
}

/// What the shared summary leaves out: the energy terms, the SCF, and the orbital energies.
pub(in crate::ui::popup) fn details_ui(details: &Value, lists: &mut PageLists, ui: &mut Ui) {
    CollapsingHeader::new("Calculation details")
        .id_salt("hartree_details")
        .show(ui, |ui| {
            Grid::new("hartree_details_grid").show(ui, |ui| {
                let mut row = |label: &str, value: String| {
                    ui.label(label);
                    ui.label(RichText::new(value).color(Color32::WHITE));
                    ui.end_row();
                };
                let energy = |key: &str| details[key].as_f64().map(|e| format!("{e:.10} E_h"));

                for (label, key) in [
                    ("SCF energy", "scf_energy_hartree"),
                    ("Correlation energy", "correlation_hartree"),
                    ("Dispersion", "dispersion_hartree"),
                    ("gCP", "gcp_hartree"),
                    ("SRB", "srb_hartree"),
                    ("VV10", "vv10_hartree"),
                    ("Zero-point energy", "zpe_hartree"),
                    ("Nuclear repulsion", "nuclear_repulsion_hartree"),
                ] {
                    if let Some(value) = energy(key) {
                        row(label, value);
                    }
                }
                if let Some(iterations) = details["scf_iterations"].as_u64() {
                    let state = match details["converged"].as_bool() {
                        Some(false) => ", not converged",
                        _ => ", converged",
                    };
                    row("SCF iterations", format!("{iterations}{state}"));
                }
                if let Some(steps) = details["optimization_steps"].as_u64() {
                    row("Geometry steps", steps.to_string());
                }
                if let Some(frequency) = details["ts_imaginary_cm1"].as_f64() {
                    row(
                        "Imaginary frequency",
                        format!("{:.2}i cm^-1", frequency.abs()),
                    );
                }
                if let Some(s2) = details["s_squared"].as_f64() {
                    row("⟨S²⟩", format!("{s2:.4}"));
                }
                if let Some(count) = details["basis_functions"].as_u64() {
                    row("Basis functions", count.to_string());
                }
                if let Some(frozen) = details["frozen_orbitals"].as_u64() {
                    row("Frozen orbitals", frozen.to_string());
                }
                if let Some(level) = details["grid_level"].as_u64() {
                    let points = details["grid_points"].as_u64().unwrap_or_default();
                    row("DFT grid", format!("level {level}, {points} points"));
                }
                if let Some(backend) = details["backend"].as_str() {
                    row("Integrals", backend.to_owned());
                }
            });

            for note in details["method_notes"].as_array().into_iter().flatten() {
                if let Some(note) = note.as_str() {
                    ui.label(RichText::new(note).small());
                }
            }
        });

    orbital_energies_ui(details, "hartree_orbitals", lists, ui);

    ui.separator();
}
