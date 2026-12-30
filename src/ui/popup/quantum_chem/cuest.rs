//! Calculation settings and results for the native cuEST solver.

use std::path::Path;

use egui::{ComboBox, DragValue, ScrollArea, Ui};
use pauli_effect::{Basis, Grid, MathMode, Method, Solvation};
use serde_json::Value;

use super::{
    ChoiceItem, Dropdown, GeometryFrom,
    forms::{GeometryInfo, GeometrySource, GeometrySources, molecule_heading, molecule_ui},
    results::orbital_energies_ui,
};
use crate::{
    quantum_chem::{
        cuest::{
            GRADIENT, HESSIAN, LAST, MODES, MOLDEN, OPTIMIZED, OUTPUT, Params, TRAJECTORY, Task,
        },
        input_geometry::geometry_elements,
        runs::SavedInput,
    },
    ui::{COLOR_AMBER, popup::flex_lists::PageLists},
};

/// Editable cuEST inputs and the molecule or saved run that supplied the geometry.
#[derive(Default)]
pub(in crate::ui::popup) struct Form {
    pub params: Params,
    source: Option<GeometrySource>,
}

impl Form {
    pub fn set_geometry(&mut self, source: GeometrySource) {
        source.suggest(
            self.source.as_ref(),
            &mut self.params.charge,
            &mut self.params.multiplicity,
        );
        self.params.geometry = source.rows.clone();
        self.source = Some(source);
    }

    pub(super) fn source(&self) -> Option<&GeometrySource> {
        self.source
            .as_ref()
            .filter(|s| s.elements == geometry_elements(&self.params.geometry))
    }

    pub fn restore(&mut self, saved: &SavedInput) {
        self.params = saved.params().unwrap_or_default();
        let title = saved.title().unwrap_or_else(|| "Molecule".into());
        self.source = Some(GeometrySource::saved(
            self.params.geometry.clone(),
            title,
            saved,
        ));
    }

    pub fn draw(
        &mut self,
        sources: &GeometrySources,
        footer: f32,
        ui: &mut Ui,
    ) -> (Option<GeometryFrom>, Option<String>) {
        if super::reset_btn(ui) {
            *self = Self::default();
        }

        let mut from = (self.source.is_none()
            && self.params.geometry.trim().is_empty()
            && sources.active.is_some())
        .then_some(GeometryFrom::Active);
        let info = GeometryInfo::new(
            &geometry_elements(&self.params.geometry),
            self.source(),
            &self.params.geometry,
        );
        let p = &mut self.params;
        let height = ui.available_height() - footer - ui.spacing().item_spacing.y;
        let result = ScrollArea::vertical()
            .id_salt("cuest_form")
            .max_height(height)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.strong("Restricted HF or DFT");
                ui.weak("Closed-shell singlets. Saves orbitals and density in Molden format.");
                ui.weak("Requires NVIDIA cuEST 0.3.");
                ui.add_space(6.0);
                settings_ui(p, ui);
                if p.task.hessian() && info.atom_count > 0 {
                    let count = 6 * info.atom_count;
                    ui.weak(format!("{count} displaced gradient calculations on GPU 0."));
                    if p.task == Task::Frequencies {
                        ui.weak("Use an optimized geometry or select Optimize, then frequencies.");
                    } else if p.task == Task::OptimizeFrequencies {
                        ui.weak("Frequencies run only after geometry convergence.");
                    }
                }
                ui.add_space(6.0);

                molecule_heading("cuest", &info, ui, |ui| {
                    from = molecule_ui(
                        &mut p.geometry,
                        &mut p.charge,
                        &mut p.multiplicity,
                        &info,
                        sources,
                        "One element and x, y, z in Å per row.",
                        None,
                        ui,
                    )
                    .or(from);
                });

                let blocker = p
                    .job()
                    .and_then(|job| job.system())
                    .err()
                    .map(|e| e.to_string());
                if let Some(error) = &blocker {
                    ui.colored_label(COLOR_AMBER, error.as_str());
                }

                blocker
            });

        (from, result.inner)
    }
}

impl ChoiceItem for Method {
    fn value(&self) -> &str {
        self.name()
    }

    fn label(&self) -> &str {
        match self {
            Self::Rhf => "Hartree–Fock (RHF)",
            _ => self.name(),
        }
    }

    fn group(&self) -> &str {
        if self.fixed_basis().is_some() {
            return "Composite (built-in basis)";
        }

        if self.range_separated() {
            return "Range-separated hybrid";
        }

        match self {
            Self::Rhf => "Hartree–Fock",
            Self::Pbe | Self::Blyp => "GGA",
            Self::R2scan | Self::M06l | Self::B97mv => "Meta-GGA",
            Self::Svwn5 => "LDA",
            _ => "Hybrid",
        }
    }
}

fn settings_ui(params: &mut Params, ui: &mut Ui) {
    fn choice<T: Copy + PartialEq, L: Into<egui::WidgetText>>(
        ui: &mut Ui,
        id: &str,
        current: &mut T,
        options: &[T],
        label: impl Fn(T) -> L,
    ) -> egui::Response {
        let response = ComboBox::from_id_salt(id)
            .selected_text(label(*current))
            .show_ui(ui, |ui| {
                for &value in options {
                    ui.selectable_value(current, value, label(value));
                }
            })
            .response;
        ui.end_row();

        response
    }

    let settings = &mut params.settings;
    egui::Grid::new("cuest_settings").show(ui, |ui| {
        ui.label("Task");
        choice(
            ui,
            "cuest_task",
            &mut params.task,
            &[
                Task::SinglePoint,
                Task::Gradient,
                Task::Optimize,
                Task::Hessian,
                Task::Frequencies,
                Task::OptimizeFrequencies,
            ],
            Task::name,
        );
        if params.task.optimizes() {
            let opt = &mut params.optimization;
            ui.label("Max geometry steps");
            ui.add(DragValue::new(&mut opt.max_steps).range(1..=2000));
            ui.end_row();

            ui.label("Max |gradient|")
                .on_hover_text("Cartesian L-BFGS. RMS must also be below two thirds of this threshold.");
            ui.add(
                DragValue::new(&mut opt.max_gradient)
                    .range(0.000001..=0.1)
                    .speed(0.00001)
                    .max_decimals(7)
                    .suffix(" Eh/bohr"),
            );
            ui.end_row();
        }

        if params.task.hessian() {
            let options = &mut params.frequencies;
            ui.label("Displacement").on_hover_text(
                "Central differences of analytic gradients. Use a fine DFT grid for soft modes.",
            );
            ui.add(
                DragValue::new(&mut options.step_bohr)
                    .range(0.00001..=0.1)
                    .speed(0.0001)
                    .max_decimals(6)
                    .suffix(" bohr"),
            );
            ui.end_row();

            if params.task.frequencies() {
                ui.label("Temperature").on_hover_text("Ideal-gas thermochemistry at 1 atm.");
                ui.add(
                    DragValue::new(&mut options.temperature_k)
                        .range(0.01..=10000.)
                        .speed(0.5)
                        .suffix(" K"),
                );
                ui.end_row();

                ui.label("Symmetry number").on_hover_text(
                    "Rotational symmetry number for entropy, e.g. 2 for water and 12 for benzene.",
                );
                ui.add(DragValue::new(&mut options.symmetry_number).range(1..=u32::MAX));
                ui.end_row();
            }
        }

        ui.label("Method");
        ui.horizontal(|ui| {
            if let Some(&method) =
                Dropdown::Method.show(ui, "functional", Method::ALL, settings.method.name(), false)
            {
                settings.method = method;
            }
        });
        ui.end_row();

        if settings.method.vv10() {
            ui.label("Nonlocal XC");
            ui.label("Self-consistent VV10")
                .on_hover_text("Cost grows quadratically with the number of grid points.");
            ui.end_row();
        }

        if let Some(label) = settings.method.correction() {
            ui.label("Corrections");
            ui.label(label).on_hover_text(
                "D3 and gCP use libs-dftd3.so. D4 uses libdftd4.so. Each correction is evaluated once per geometry.",
            );
            ui.end_row();
        }

        ui.label("Basis set");
        if let Some(name) = settings.method.fixed_basis() {
            let note = if settings.method == Method::Wb97x3c {
                "with core potentials"
            } else {
                "fixed by method"
            };
            ui.label(format!("{name} · {note}"));
            ui.end_row();
        } else {
            choice(
                ui,
                "basis",
                &mut settings.basis,
                &[Basis::Svp, Basis::Tzvp, Basis::Tzvpp, Basis::CcPvdz],
                Basis::name,
            );
        }

        if settings.fitting_basis().is_some() {
            let hint = if settings.method.range_separated() {
                "Programs can fit range-separated exchange differently. Uncheck for direct comparisons."
            } else {
                "Fit Coulomb and applicable exchange integrals. Uncheck for direct integrals."
            };

            ui.checkbox(&mut settings.density_fitting, "Density fitting")
                .on_hover_text(hint);
        } else {
            ui.add_enabled(false, egui::Checkbox::new(&mut false, "Density fitting"))
                .on_disabled_hover_text("No fitting basis is available for this basis set.");
        }
        ui.weak(settings.auxiliary_basis().unwrap_or("Direct integrals"));
        ui.end_row();

        ui.label("Implicit solvent");
        choice(
            ui,
            "solvation",
            &mut settings.solvation,
            &[Solvation::Vacuum, Solvation::Cpcm, Solvation::Cosmo],
            Solvation::name,
        );

        if settings.solvation != Solvation::Vacuum {
            ui.label("Dielectric ε").on_hover_text(
                "Self-consistent electrostatics only. iSWIG cavity with 302 points per atom and 1.2 × modified Bondi radii.",
            );
            ui.horizontal(|ui| {
                let solvents = hartree::solv::SOLVENTS;
                let name = solvents
                    .iter()
                    .find(|(_, eps)| *eps == settings.dielectric)
                    .map_or("custom", |(name, _)| *name);
                ComboBox::from_id_salt("cuest_solvent")
                    .selected_text(name)
                    .show_ui(ui, |ui| {
                        for (name, eps) in solvents {
                            ui.selectable_value(&mut settings.dielectric, eps, name);
                        }
                    });
                ui.add(
                    DragValue::new(&mut settings.dielectric)
                        .speed(0.01)
                        .max_decimals(6)
                        .range(1.000001..=f64::MAX),
                )
                    .on_hover_text("Enter a custom relative permittivity greater than 1.");
            });
            ui.end_row();
        }

        let dft = settings.method != Method::Rhf;
        ui.label("Presets")
            .on_hover_text("Interactive selects Auto (mixed precision). Reference selects native FP64.");
        ui.horizontal(|ui| {
            let interactive = if dft {
                "Medium grid, angular pruning and density fitting where available."
            } else {
                "Density fitting where available."
            };
            if ui.button("Interactive").on_hover_text(interactive).clicked() {
                settings.set_interactive();
                settings.math_mode = Params::DEFAULT_MATH_MODE;
            }

            let reference = if dft {
                "Direct integrals and a uniform 99 × 590 grid. Match the basis, grid and partition in the other program."
            } else {
                "Direct Coulomb and exchange integrals."
            };
            if ui.button("Reference").on_hover_text(reference).clicked() {
                settings.set_reference();
            }
        });
        ui.end_row();

        let math_hint = "Native FP64 uses double precision throughout.\n\n\
            Auto lets cuEST choose per GPU and operation. Some matrix products can use fixed-point math. \
            PCM and VV10 can use two FP32 values per number (about 14 digits of precision).\n\n\
            At each geometry, Auto switches to native FP64 once the SCF residual falls below 1e-4. \
            SCF matrices stay in FP64 storage throughout.";
        ui.label("Math mode").on_hover_text(math_hint);
        choice(
            ui,
            "cuest_math_mode",
            &mut settings.math_mode,
            &[MathMode::Auto, MathMode::NativeFp64],
            MathMode::name,
        )
        .on_hover_text(math_hint);

        if dft {
            ui.label("Integration grid")
                .on_hover_text("Mura–Knowles radial shells × maximum Lebedev points per shell. Stratmann partition.");
            choice(
                ui,
                "grid",
                &mut settings.grid,
                &[Grid::Medium, Grid::Fine, Grid::VeryFine],
                |grid| {
                    let (r, a) = grid.points();

                    format!("{} ({r} × {a})", grid.name())
                },
            );

            ui.label("Angular pruning");
            ui.checkbox(&mut settings.prune_grid, "NWChem scheme")
                .on_hover_text(
                    "Use fewer angular points on selected shells. Leave off for a uniform grid.",
                );
            ui.end_row();
        }

        ui.label("Max SCF iterations");
        ui.add(DragValue::new(&mut settings.max_iterations).range(2..=1000));
        ui.end_row();
    });
}

pub(in crate::ui::popup) fn output_name(path: &Path) -> Option<&'static str> {
    match path.file_name()?.to_str()? {
        MOLDEN => Some("Molecular orbitals and electron density (Molden)"),
        OUTPUT => Some("cuEST SCF log"),
        "pauli_job.json" => Some("Pauli Effect input"),
        "pauli.log" => Some("Pauli Effect progress"),
        GRADIENT => Some("Cartesian energy gradient (Eh/bohr)"),
        HESSIAN => Some("Cartesian Hessian (Eh/bohr², CSV)"),
        MODES => Some("Hessian, vibrational modes and IR intensities"),
        OPTIMIZED => Some("Optimized geometry (XYZ)"),
        LAST => Some("Last geometry, unconverged (XYZ)"),
        TRAJECTORY => Some("Optimization trajectory (XYZ)"),
        "geometry.xyz" => Some("Calculation geometry (XYZ)"),
        _ => None,
    }
}

pub(in crate::ui::popup) fn details_ui(details: &Value, lists: &mut PageLists, ui: &mut Ui) {
    let scf = &details["scf"];
    if let Some(steps) = details["optimization_steps"].as_u64() {
        if details["optimization_converged"] == true {
            ui.label(format!("Geometry converged in {steps} steps"));
        } else {
            ui.colored_label(COLOR_AMBER, format!("Step limit reached ({steps}). Geometry did not converge. Last coordinates saved in last.xyz."));
        }
    }

    if let (Some(step), Some(asymmetry)) = (
        details["hessian_step_bohr"].as_f64(),
        details["hessian_max_asymmetry"].as_f64(),
    ) {
        ui.label(format!(
            "Hessian · {} displacements · ±{step} bohr · max asymmetry {asymmetry:.2e} Eh/bohr²",
            details["displacements"]
        ))
        .on_hover_text("Largest difference between transposed entries before symmetrization. CSV rows and columns follow atom order, x, y, z.");
    }
    if let (Some(t), Some(zpe), Some(g)) = (
        details["temperature_k"].as_f64(),
        details["zpe_hartree"].as_f64(),
        details["gibbs_qrrho_hartree"].as_f64(),
    ) {
        ui.label(format!(
            "Ideal gas · {t} K · 1 atm · symmetry number {} · real modes only",
            details["symmetry_number"]
        ));
        ui.label(format!("ZPE {zpe:.8} Eh · Gibbs (quasi-RRHO) {g:.10} Eh"))
            .on_hover_text(
                "The summary shows the standard rigid-rotor harmonic-oscillator result.",
            );
    }

    if let Some(rows) = details["gradient_hartree_per_bohr"].as_array() {
        let elements = &details["charges"]["Mulliken"]["elements"];
        if let (Some(max), Some(rms)) = (
            details["max_gradient"].as_f64(),
            details["rms_gradient"].as_f64(),
        ) {
            ui.label(format!("Gradient · Max {max:.4e} · RMS {rms:.4e} Eh/bohr"));
        }

        ui.collapsing("Cartesian energy gradient (Eh/bohr)", |ui| {
            lists.show(ui, "cuest_gradient", 160.0, |ui| {
                egui::Grid::new("cuest_gradient_table")
                    .striped(true)
                    .show(ui, |ui| {
                        for label in ["Atom", "X", "Y", "Z"] {
                            ui.strong(label);
                        }
                        ui.end_row();

                        for (i, row) in rows.iter().enumerate() {
                            ui.label(format!(
                                "{} {}",
                                i + 1,
                                elements[i].as_str().unwrap_or_default()
                            ));
                            for axis in 0..3 {
                                if let Some(value) = row[axis].as_f64() {
                                    ui.monospace(format!("{value:+.8}"));
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        });
    }

    if let Some(mode) = details["summary"]["math_mode"].as_str() {
        ui.label(format!("Math mode · {mode}"));
    }
    if let Some(label) = details["summary"]["correction"].as_str() {
        ui.label(format!("Corrections · {label}"));
    }
    if let Some(auxiliary) = details["summary"]["auxiliary_basis"].as_str() {
        ui.label(format!("Density fitting · {auxiliary}"));
    } else {
        ui.label("Direct integrals");
    }

    let dft = details["grid"].is_array();
    if dft {
        let pruning = if details["prune_grid"] == true {
            "NWChem pruning"
        } else {
            "unpruned"
        };
        let mut grid = format!(
            "{} × {} grid · {pruning}",
            details["grid"][0], details["grid"][1]
        );
        if let Some(points) = scf["grid_points"].as_u64() {
            grid.push_str(&format!(" · {points} points"));
        }
        ui.label(grid);
    }

    if let Some(seconds) = details["elapsed_seconds"].as_f64() {
        let stage = if details["hessian_step_bohr"].is_number() {
            "reference SCF"
        } else if details["optimization_steps"].is_number() {
            "final SCF"
        } else {
            "SCF"
        };
        ui.label(format!(
            "{} basis functions · {} {stage} iterations · {seconds:.3} s total",
            scf["basis_functions"], scf["iterations"]
        ));
    }

    if let (Some(jk), Some(xc)) = (scf["jk_seconds"].as_f64(), scf["xc_seconds"].as_f64()) {
        let mut timing = format!("Coulomb and exchange {jk:.3} s");
        if dft {
            timing.push_str(&format!(" · Grid XC {xc:.3} s"));
        }
        ui.label(timing)
            .on_hover_text("Wall time for the reported geometry only. Excludes plan setup.");
    }

    if let Ok([x, y, z]) = serde_json::from_value::<[f64; 3]>(details["dipole_xyz_debye"].clone()) {
        ui.label(format!(
            "Solute dipole (D) · X {x:.5} · Y {y:.5} · Z {z:.5}"
        ))
        .on_hover_text(
            "Measured at the coordinate origin. For ions the dipole depends on the origin.",
        );

        ui.weak("Load the Molden wavefunction below to plot orbitals or electron density.");
        if details["summary"]["method"] == Method::Wb97x3c.name() {
            ui.weak("The density excludes electrons represented by core potentials.");
        }
    }

    orbital_energies_ui(details, "cuest_orbitals", lists, ui);
    ui.collapsing("Energy components", |ui| {
        egui::Grid::new("cuest_energy").show(ui, |ui| {
            for (label, key) in [
                ("Nuclear repulsion", "nuclear"),
                ("One-electron", "one_electron"),
                ("Coulomb", "coulomb"),
                ("Exact exchange", "exact_exchange"),
                ("Grid XC", "xc"),
                ("Nonlocal VV10", "vv10"),
                ("Dispersion", "dispersion"),
                ("gCP", "gcp"),
                ("PCM dielectric", "pcm"),
            ] {
                if (!dft && key == "xc")
                    || (key == "pcm" && details["summary"]["solvation"].is_null())
                {
                    continue;
                }

                if let Some(value) = scf[key].as_f64() {
                    if value == 0.0 && matches!(key, "vv10" | "dispersion" | "gcp") {
                        continue;
                    }

                    ui.label(label);
                    ui.monospace(format!("{value:.12} Eh"));
                    ui.end_row();
                }
            }
        });
    });
}
