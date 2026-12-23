//! Native GPU single-point form.

use std::path::Path;

use egui::{ComboBox, DragValue, ScrollArea, Ui};
use serde_json::Value;

use super::{
    GeometryFrom,
    orca::{GeometryInfo, GeometrySource, GeometrySources, molecule_heading, molecule_ui},
    rustiq::orbital_energies_ui,
};
use crate::{
    quantum_chem::{
        cuest::{MOLDEN, OUTPUT, Params},
        orca::geometry_elements,
        runs::SavedInput,
    },
    quantum_chem_native::{Basis, Grid, Method, Settings, Solvation},
    ui::{COLOR_AMBER, popup::flex_lists::PageLists},
};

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
                ui.strong("Single point · Restricted HF or DFT");
                ui.weak("Closed-shell singlets. Saves orbitals and density in Molden format.");
                ui.weak("Requires NVIDIA cuEST 0.3.");
                ui.add_space(6.0);
                settings_ui(&mut p.settings, ui);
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

                let blocker = p.system().err().map(|e| e.to_string());
                if let Some(error) = &blocker {
                    ui.colored_label(COLOR_AMBER, error.as_str());
                }

                blocker
            });

        (from, result.inner)
    }
}

fn settings_ui(settings: &mut Settings, ui: &mut Ui) {
    fn choice<T: Copy + PartialEq, L: Into<egui::WidgetText>>(
        ui: &mut Ui,
        id: &str,
        current: &mut T,
        options: &[T],
        label: impl Fn(T) -> L,
    ) {
        ComboBox::from_id_salt(id)
            .selected_text(label(*current))
            .show_ui(ui, |ui| {
                for &value in options {
                    ui.selectable_value(current, value, label(value));
                }
            });
        ui.end_row();
    }

    egui::Grid::new("cuest_settings").show(ui, |ui| {
        ui.label("Method");
        choice(
            ui,
            "functional",
            &mut settings.method,
            Method::ALL,
            |method| match method {
                Method::Rhf => "Hartree–Fock (RHF)",
                _ => method.name(),
            },
        );

        if settings.method.vv10() {
            ui.label("Nonlocal XC");
            ui.label("Self-consistent VV10")
                .on_hover_text("Cost grows quadratically with the number of grid points.");
            ui.end_row();
        }

        if let Some(label) = settings.method.correction() {
            ui.label("Corrections");
            ui.label(label).on_hover_text(
                "D3 and gCP use libs-dftd3.so. D4 uses libdftd4.so. Each correction is evaluated once.",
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
        ui.label("Presets");
        ui.horizontal(|ui| {
            let interactive = if dft {
                "Medium grid, angular pruning and density fitting where available."
            } else {
                "Density fitting where available."
            };
            if ui.button("Interactive").on_hover_text(interactive).clicked() {
                settings.set_interactive();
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

        ui.label("Density fitting");
        if let Some(aux) = settings.fitting_basis() {
            let hint = if settings.method.range_separated() {
                "Programs can fit range-separated exchange differently. Uncheck for direct comparisons."
            } else {
                "Fit Coulomb and applicable exchange integrals. Uncheck for direct integrals."
            };

            ui.checkbox(&mut settings.density_fitting, aux)
                .on_hover_text(hint);
        } else {
            ui.weak("Direct integrals only");
        }
        ui.end_row();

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
        "geometry.xyz" => Some("Calculation geometry (XYZ)"),
        _ => None,
    }
}

pub(in crate::ui::popup) fn details_ui(details: &Value, lists: &mut PageLists, ui: &mut Ui) {
    let scf = &details["scf"];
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
        ui.label(format!(
            "{} basis functions · {} SCF iterations · {seconds:.3} s",
            scf["basis_functions"], scf["iterations"]
        ));
    }

    if let (Some(jk), Some(xc)) = (scf["jk_seconds"].as_f64(), scf["xc_seconds"].as_f64()) {
        let mut timing = format!("Coulomb and exchange {jk:.3} s");
        if dft {
            timing.push_str(&format!(" · Grid XC {xc:.3} s"));
        }
        ui.label(timing)
            .on_hover_text("Wall time across all iterations. Excludes plan setup.");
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
