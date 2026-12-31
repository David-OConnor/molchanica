//! Shared quantum chemistry results.

use std::path::PathBuf;

use egui::{
    CollapsingHeader, Color32, Grid, Label, RichText, Sense, TextStyle, Ui, WidgetText,
    collapsing_header::{CollapsingState, paint_default_icon},
};
use hartree::core::units::HARTREE_TO_EV;
use na_seq::Element;
use serde_json::Value;

use super::{QcApply, QcRequest, bond_orders};
use crate::{
    external_tools::{Tool, shared_adapter::AdapterResult},
    quantum_chem::{KCAL_PER_HARTREE, runs::MolTarget},
    ui::{COL_SPACING, COLOR_ACTION, COLOR_AMBER, popup::flex_lists::PageLists},
};

pub(in crate::ui::popup) const COLOR_RESULT: Color32 = Color32::LIGHT_GRAY;

pub(in crate::ui::popup) fn show(
    result: &AdapterResult,
    tool: Tool,
    calculation: &str,
    is_ts: bool,
    lists: &mut PageLists,
    ui: &mut Ui,
) -> (Option<PathBuf>, Option<QcRequest>) {
    let details = &result.details;
    let target = MolTarget::from_json(&details["molecule"]);
    header_ui(details, calculation, target.as_ref(), ui);

    ui.scope(|ui| {
        ui.visuals_mut().widgets.noninteractive.fg_stroke.color = COLOR_RESULT;

        let mut request = None;
        match tool {
            Tool::Psi4 => super::psi4_summary_ui(details, lists, ui),
            Tool::PyScf => super::pyscf_summary_ui(details, lists, ui),
            _ => {
                request = super::optimization_ui(details, is_ts, ui);
                properties_ui(details, ui);
                indices_and_modes_ui(details, lists, ui);
            }
        }

        let charges = charges_ui(details, target.as_ref(), lists, ui);
        let orders = match tool {
            Tool::Psi4 => bond_orders::psi4_ui(result, ui),
            Tool::Orca | Tool::Hartree => bond_orders::mayer_ui(result, ui),
            Tool::Xtb | Tool::Gxtb | Tool::Axtb => bond_orders::wiberg_ui(result, ui),
            _ => None,
        };

        let save = super::scan_peak_ui(&details["scan_peak"], &result.directory, lists, ui);
        match tool {
            Tool::Orca => request = super::orca::details_ui(details, lists, ui).or(request),
            Tool::Axtb => super::axtb::details_ui(details, lists, ui),
            Tool::Hartree => super::hartree::details_ui(details, lists, ui),
            #[cfg(feature = "rustiq")]
            Tool::RustIq => super::rustiq::details_ui(details, lists, ui),
            #[cfg(cuest)]
            Tool::Cuest => super::cuest::details_ui(details, lists, ui),
            _ => {}
        }

        ui.separator();

        (save, orders.or(charges).or(request))
    })
    .inner
}

fn header_ui(details: &Value, calculation: &str, target: Option<&MolTarget>, ui: &mut Ui) {
    let summary = &details["summary"];
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(Color32::WHITE, calculation);
        if let (Some(charge), Some(mult)) =
            (summary["charge"].as_i64(), summary["multiplicity"].as_u64())
        {
            ui.add(Label::new(format!("charge {charge}, multiplicity {mult}")).extend());
        }
        if let Some(solvation) = summary["solvation"].as_str() {
            ui.label(solvation);
        }
        if let Some(target) = target {
            ui.label(format!("on {}", target.ident));
        }

        let input = match details["input_format"].as_str() {
            Some("psithon") => Some("Psithon input"),
            Some("psiapi") => Some("PsiAPI input"),
            _ => None,
        };
        if let Some(input) = input {
            ui.label(input);
            if let Some(threads) = details["threads"].as_u64() {
                ui.label(format!(
                    "{threads} CPU thread{}",
                    if threads == 1 { "" } else { "s" }
                ));
            }
            if let Some(memory) = details["memory_mib"].as_f64() {
                ui.label(format!("{memory} MiB"));
            }
        }

        if let Some(device) = details["device"].as_str() {
            ui.label(device.to_uppercase());
        }
        if details["execution"] == "wsl" {
            ui.label("WSL 2");
        }
        if let Some(aux) = summary["gpu_auxjk"].as_str() {
            let label = if details["gpu_setup"] == true {
                "GPU RI-JK"
            } else {
                "GPU RI-JK requested"
            };
            ui.label(format!("{label} · {aux}"));
        } else if details["gpu_setup"] == true {
            ui.label("GPU RI-JK");
        }
    });

    let warnings = details["warnings"].as_array().into_iter().flatten();
    for warning in [
        &details["irc_warning"],
        &details["orbital_warning"],
        &details["plot_warning"],
        &details["gpu_warning"],
    ]
    .into_iter()
    .chain(warnings)
    .filter_map(Value::as_str)
    {
        ui.colored_label(COLOR_AMBER, warning);
    }
}

fn properties_ui(details: &Value, ui: &mut Ui) {
    let mut properties = Vec::new();

    if !super::has_optimized_geometry(details)
        && let Some(energy) = details["energy_hartree"].as_f64()
    {
        properties.push(format!("Final energy   {energy:.10} E_h"));
    }
    if let Some(dipole) = details["dipole_debye"].as_f64() {
        properties.push(format!("Dipole moment   {dipole:.4} D"));
    }

    if let Some(h) = details["enthalpy_hartree"].as_f64() {
        properties.push(format!("Enthalpy   {h:.10} E_h"));
    }
    if let Some(g) = details["gibbs_hartree"].as_f64() {
        properties.push(format!("Gibbs free energy   {g:.10} E_h"));
    }
    if let Some(g) = details["solvation_hartree"].as_f64() {
        if details["tool_slug"] == "orca" {
            let kcal = details["solvation_kcal_mol"]
                .as_f64()
                .unwrap_or(g * KCAL_PER_HARTREE);
            properties.push(format!(
                "Solvation free energy (ΔGsolv)   {g:.12} E_h · {kcal:.6} kcal/mol"
            ));
        } else {
            properties.push(format!(
                "Solvation free energy   {g:.6} E_h · {:.2} kcal/mol",
                g * KCAL_PER_HARTREE
            ));
        }
    }

    if let (Some(homo), Some(lumo)) = (details["homo_ev"].as_f64(), details["lumo_ev"].as_f64()) {
        properties.push(format!(
            "HOMO / LUMO   {homo:.3} / {lumo:.3} eV · gap {:.3} eV",
            lumo - homo
        ));
    }
    if let Some(ip) = details["ip_ev"].as_f64() {
        properties.push(format!("Vertical ionization potential   {ip:.4} eV"));
    }
    if let Some(ea) = details["ea_ev"].as_f64() {
        properties.push(format!("Vertical electron affinity   {ea:.4} eV"));
    }
    if let Some(omega) = details["electrophilicity_ev"].as_f64() {
        properties.push(format!("Global electrophilicity index   {omega:.4} eV"));
    }

    if properties.is_empty() {
        return;
    }

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = COL_SPACING;
        for property in properties {
            // Wrap between properties unless one is wider than the whole row.
            let text = WidgetText::from(property);
            ui.label(text.into_galley(ui, None, ui.available_width(), TextStyle::Body));
        }
    });
}

fn indices_and_modes_ui(details: &Value, lists: &mut PageLists, ui: &mut Ui) {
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
}

pub(super) fn table_section(
    ui: &mut Ui,
    title: &str,
    actions: impl FnOnce(&mut Ui),
    table: impl FnOnce(&mut Ui),
) {
    let id = ui.make_persistent_id(("qc_table", title));
    let mut section = CollapsingState::load_with_default_open(ui.ctx(), id, false);
    let header = ui.horizontal_wrapped(|ui| {
        section.show_toggle_button(ui, paint_default_icon);
        if ui.add(Label::new(title).sense(Sense::click())).clicked() {
            section.toggle(ui);
        }

        actions(ui);
    });

    section.show_body_indented(&header.response, ui, table);
}

pub(super) fn atom_label(details: &Value, i: usize) -> String {
    let element = details["charges"]
        .as_object()
        .and_then(|charges| {
            charges
                .values()
                .find_map(|data| data["elements"][i].as_str())
        })
        .map(str::to_owned)
        .or_else(|| {
            let number = details["molecule"]["atom_ids"][i][1].as_u64()?;

            Element::from_atomic_number(number.try_into().ok()?)
                .ok()
                .map(Element::to_letter)
        });

    match element {
        Some(symbol) => format!("{} {symbol}", i + 1),
        None => (i + 1).to_string(),
    }
}

fn charges_ui(
    details: &Value,
    target: Option<&MolTarget>,
    lists: &mut PageLists,
    ui: &mut Ui,
) -> Option<QcRequest> {
    // Psi4 can return a column vector.
    fn charge(value: &Value) -> Option<f64> {
        match value.as_array().map(Vec::as_slice) {
            Some([q]) => q.as_f64(),
            _ => value.as_f64(),
        }
    }

    let mut schemes = Vec::new();
    if let Some(charges) = details["charges"].as_object() {
        for (name, data) in charges {
            if let Some(values) = data["values"].as_array() {
                schemes.push((name.as_str(), values));
            }
        }
    } else if let Some(arrays) = details["array_variables"].as_object() {
        for (key, name) in [
            ("LOWDIN CHARGES", "Löwdin"),
            ("MULLIKEN CHARGES", "Mulliken"),
            ("MBIS CHARGES", "MBIS"),
        ] {
            if let Some(values) = arrays.get(key).and_then(Value::as_array) {
                let values = match values.as_slice() {
                    [row] => row.as_array().unwrap_or(values),
                    _ => values,
                };
                schemes.push((name, values));
            }
        }
    }

    let count = schemes.iter().map(|(_, values)| values.len()).max()?;
    let mut request = None;
    table_section(
        ui,
        "Partial charges",
        |ui| {
            let Some(target) = target else { return };

            for &(scheme, values) in &schemes {
                if values.len() != target.atom_count || !values.iter().all(|v| charge(v).is_some())
                {
                    continue;
                }

                if ui
                    .button(RichText::new(format!("Assign {scheme}")).color(COLOR_ACTION))
                    .on_hover_text(format!(
                        "Replace {}'s partial charges with these.",
                        target.ident
                    ))
                    .clicked()
                {
                    request = Some(QcRequest::Apply(QcApply::Charges {
                        target: target.clone(),
                        scheme: scheme.to_owned(),
                        values: values.iter().filter_map(charge).collect(),
                    }));
                }
            }
        },
        |ui| {
            lists.show(ui, "qc_charges", 150.0, |ui| {
                Grid::new("qc_charges_grid").striped(true).show(ui, |ui| {
                    ui.strong("Atom");
                    for &(scheme, _) in &schemes {
                        ui.strong(scheme);
                    }
                    ui.end_row();

                    for i in 0..count {
                        ui.label(atom_label(details, i));
                        for (_, values) in &schemes {
                            ui.label(
                                values
                                    .get(i)
                                    .and_then(charge)
                                    .map_or_else(|| "—".to_owned(), |q| format!("{q:+.4}")),
                            );
                        }
                        ui.end_row();
                    }
                });
            });
        },
    );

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
