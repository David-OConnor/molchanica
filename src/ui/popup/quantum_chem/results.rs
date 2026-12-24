//! Shared quantum chemistry results.

use egui::{CollapsingHeader, Color32, Grid, RichText, Ui};
use hartree::core::units::HARTREE_TO_EV;
use serde_json::Value;

use super::{QcApply, QcRequest};
use crate::{
    external_tools::Tool,
    quantum_chem::{KCAL_PER_HARTREE, runs::MolTarget},
    ui::{COLOR_ACTION, COLOR_AMBER, popup::flex_lists::PageLists},
};

pub(in crate::ui::popup) fn summary_ui(
    details: &Value,
    tool: Tool,
    lists: &mut PageLists,
    ui: &mut Ui,
) -> Option<QcRequest> {
    let title = match tool {
        Tool::Psi4 => {
            super::psi4_summary_ui(details, lists, ui);
            return None;
        }
        Tool::PyScf => {
            super::pyscf_summary_ui(details, lists, ui);
            return None;
        }
        Tool::Orca => "ORCA calculation",
        Tool::Xtb => "xTB calculation",
        Tool::Gxtb => "g-xTB calculation",
        Tool::Axtb => "axtb calculation",
        Tool::Hartree => "Hartree calculation",
        #[cfg(feature = "rustiq")]
        Tool::RustIq => "RustiQ calculation",
        #[cfg(cuest)]
        Tool::Cuest => "cuEST calculation",
        _ => return None,
    };

    let target = MolTarget::from_json(&details["molecule"]);

    ui.strong(title);
    let warnings = details["warnings"].as_array().into_iter().flatten();
    for warning in [&details["orbital_warning"], &details["plot_warning"]]
        .into_iter()
        .chain(warnings)
        .filter_map(Value::as_str)
    {
        ui.colored_label(COLOR_AMBER, warning);
    }

    let summary = &details["summary"];
    ui.horizontal_wrapped(|ui| {
        if let Some(task) = summary["task"].as_str() {
            ui.label(task);
        } else if let Some(solvent) = details["cosmors_solvent"].as_str() {
            ui.label(format!("COSMO-RS ({solvent})"));
        }
        if let Some(method) = summary["method"].as_str() {
            match summary["basis"].as_str().filter(|basis| !basis.is_empty()) {
                Some(basis) => ui.label(format!("{method}/{basis}")),
                None => ui.label(method),
            };
        }
        if let (Some(charge), Some(mult)) =
            (summary["charge"].as_i64(), summary["multiplicity"].as_u64())
        {
            ui.label(format!("charge {charge}, multiplicity {mult}"));
        }
        if let Some(solvation) = summary["solvation"].as_str() {
            ui.label(solvation);
        }
        if let Some(aux) = summary["gpu_auxjk"].as_str() {
            ui.label(format!("GPU RI-JK requested · {aux}"));
        }
        if let Some(target) = &target {
            ui.label(format!("on {}", target.ident));
        }
    });

    let mut request = super::optimization_ui(details, ui);
    let show_energy = !super::has_optimized_geometry(details);
    Grid::new("qc_summary").show(ui, |ui| {
        let mut row = |label: &str, value: String| {
            ui.label(label);
            ui.label(RichText::new(value).color(Color32::WHITE));
            ui.end_row();
        };

        if show_energy && let Some(energy) = details["energy_hartree"].as_f64() {
            row("Final energy", format!("{energy:.10} E_h"));
        }
        if let Some(h) = details["enthalpy_hartree"].as_f64() {
            row("Enthalpy", format!("{h:.10} E_h"));
        }
        if let Some(g) = details["gibbs_hartree"].as_f64() {
            row("Gibbs free energy", format!("{g:.10} E_h"));
        }
        if let Some(g) = details["solvation_hartree"].as_f64() {
            if details["tool_slug"] == "orca" {
                let kcal = details["solvation_kcal_mol"]
                    .as_f64()
                    .unwrap_or(g * KCAL_PER_HARTREE);
                row(
                    "Solvation free energy (ΔGsolv)",
                    format!("{g:.12} E_h · {kcal:.6} kcal/mol"),
                );
            } else {
                row(
                    "Solvation free energy",
                    format!("{g:.6} E_h · {:.2} kcal/mol", g * KCAL_PER_HARTREE),
                );
            }
        }
        if let (Some(homo), Some(lumo)) = (details["homo_ev"].as_f64(), details["lumo_ev"].as_f64())
        {
            row(
                "HOMO / LUMO",
                format!("{homo:.3} / {lumo:.3} eV · gap {:.3} eV", lumo - homo),
            );
        }
        if let Some(dipole) = details["dipole_debye"].as_f64() {
            row("Dipole moment", format!("{dipole:.4} D"));
        }
        if let Some(ip) = details["ip_ev"].as_f64() {
            row("Vertical ionization potential", format!("{ip:.4} eV"));
        }
        if let Some(ea) = details["ea_ev"].as_f64() {
            row("Vertical electron affinity", format!("{ea:.4} eV"));
        }
        if let Some(omega) = details["electrophilicity_ev"].as_f64() {
            row("Global electrophilicity index", format!("{omega:.4} eV"));
        }
    });

    if let Some(charges) = details["charges"].as_object() {
        let schemes: Vec<(&String, Vec<f64>)> = charges
            .iter()
            .map(|(scheme, data)| {
                let values = data["values"]
                    .as_array()
                    .map(|values| values.iter().filter_map(Value::as_f64).collect())
                    .unwrap_or_default();

                (scheme, values)
            })
            .collect();
        let elements: Vec<&str> = charges
            .values()
            .next()
            .and_then(|data| data["elements"].as_array())
            .map(|elements| elements.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();

        CollapsingHeader::new("Partial charges")
            .default_open(true)
            .show(ui, |ui| {
                if let Some(target) = &target {
                    ui.horizontal_wrapped(|ui| {
                        for (scheme, values) in &schemes {
                            if values.len() != target.atom_count {
                                continue;
                            }

                            if ui
                                .button(
                                    RichText::new(format!("Assign {scheme}")).color(COLOR_ACTION),
                                )
                                .on_hover_text(format!(
                                    "Replace {}'s partial charges with these.",
                                    target.ident
                                ))
                                .clicked()
                            {
                                request = Some(QcRequest::Apply(QcApply::Charges {
                                    target: target.clone(),
                                    scheme: (*scheme).clone(),
                                    values: values.clone(),
                                }));
                            }
                        }
                    });
                }

                lists.show(ui, "qc_charges", 150.0, |ui| {
                    Grid::new("qc_charges_grid").striped(true).show(ui, |ui| {
                        ui.strong("Atom");
                        for (scheme, _) in &schemes {
                            ui.strong(*scheme);
                        }
                        ui.end_row();

                        for (i, element) in elements.iter().enumerate() {
                            ui.label(format!("{} {element}", i + 1));
                            for (_, values) in &schemes {
                                ui.label(
                                    values
                                        .get(i)
                                        .map_or_else(|| "—".to_owned(), |q| format!("{q:+.4}")),
                                );
                            }
                            ui.end_row();
                        }
                    });
                });
            });
    }

    if let Some(fukui) = details["fukui"].as_object() {
        let columns = ["f_plus", "f_minus", "f_zero"].map(|key| {
            fukui[key]
                .as_array()
                .map(|values| values.iter().filter_map(Value::as_f64).collect::<Vec<_>>())
                .unwrap_or_default()
        });

        CollapsingHeader::new("Fukui indices")
            .default_open(true)
            .show(ui, |ui| {
                lists.show(ui, "fukui", 150.0, |ui| {
                    Grid::new("fukui_grid").striped(true).show(ui, |ui| {
                        ui.strong("Atom");
                        ui.strong("f(+)").on_hover_text("Nucleophilic attack.");
                        ui.strong("f(−)").on_hover_text("Electrophilic attack.");
                        ui.strong("f(0)").on_hover_text("Radical attack.");
                        ui.end_row();

                        let elements = fukui["elements"].as_array().into_iter().flatten();
                        for (i, element) in elements.enumerate() {
                            ui.label(format!("{} {}", i + 1, element.as_str().unwrap_or("")));
                            for column in &columns {
                                ui.label(
                                    column
                                        .get(i)
                                        .map_or_else(|| "—".to_owned(), |f| format!("{f:+.3}")),
                                );
                            }
                            ui.end_row();
                        }
                    });
                });
            });
    }

    if let Some(modes) = details["vibrational_modes"].as_array() {
        let imaginary = modes
            .iter()
            .filter(|mode| mode["imaginary"].as_bool() == Some(true))
            .count();
        let title = match imaginary {
            0 => "Vibrational modes".to_owned(),
            n => format!("Vibrational modes · {n} imaginary"),
        };

        CollapsingHeader::new(title)
            .id_salt("qc_modes")
            .default_open(true)
            .show(ui, |ui| {
                lists.show(ui, "qc_modes", 150.0, |ui| {
                    Grid::new("qc_modes_grid").striped(true).show(ui, |ui| {
                        for heading in ["Mode", "Frequency (cm^-1)", "IR intensity (km/mol)"] {
                            ui.strong(heading);
                        }
                        ui.end_row();

                        for mode in modes {
                            let frequency = mode["frequency_cm1"].as_f64().unwrap_or_default();
                            let text = RichText::new(format!("{frequency:.2}"));
                            let text = if mode["imaginary"].as_bool() == Some(true) {
                                text.color(COLOR_AMBER)
                            } else {
                                text
                            };

                            ui.label(mode["mode"].to_string());
                            ui.label(text);
                            ui.label(
                                mode["ir_intensity_km_mol"]
                                    .as_f64()
                                    .map_or_else(|| "—".to_owned(), |v| format!("{v:.2}")),
                            );
                            ui.end_row();
                        }
                    });
                });
            });
    }

    ui.separator();

    request
}

pub(super) fn orbital_energies_ui(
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
                        ui.label(format!("{:.4}", energy * HARTREE_TO_EV));
                        ui.end_row();
                    }
                });
            });
        });
}
