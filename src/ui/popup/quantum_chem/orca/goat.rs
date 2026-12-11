use std::path::PathBuf;

use egui::{CollapsingHeader, ComboBox, DragValue, Grid, TextEdit, Ui, emath::Numeric};
use serde_json::Value;

use super::{COLOR_AMBER, PageLists, keyword_combo};
use crate::quantum_chem::orca::{GoatKind, GoatMetric, GoatParams, GoatUphill};

pub(super) fn parameters_ui(params: &mut GoatParams, pick_ensemble: &mut bool, ui: &mut Ui) {
    keyword_combo!(
        ui,
        "GOAT mode",
        "goat_kind",
        &mut params.kind,
        GoatKind,
        params.kind.help()
    );
    ui.hyperlink_to(
        "ORCA GOAT manual",
        "https://www.faccts.de/docs/orca/7.0/manual/contents/structurereactivity/goat.html",
    );

    if params.kind == GoatKind::Coarse {
        ui.label("Define rigid fragments in %frag under Additional input.");
    }
    if params.kind == GoatKind::React {
        integer(ui, "Maximum bonds changed", &mut params.max_topo_diff, 8, 0);
        entry(
            ui,
            "Reactive atoms",
            &mut params.reactive_atoms,
            "0, 1, 2, 3",
        );
    }

    CollapsingHeader::new("Search and workers").show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Read ensemble")
                .on_hover_text("Reapply filters to an existing GOAT XYZ ensemble.");
            if ui.button("Choose XYZ…").clicked() {
                *pick_ensemble = true;
            }
            if let Some(path) = &params.read_ensemble {
                ui.label(path.file_name().unwrap_or_default().to_string_lossy())
                    .on_hover_text(path.display().to_string());
                if ui.button("Clear").clicked() {
                    params.read_ensemble = None;
                }
            }
        });
        entry(
            ui,
            "Worker temperatures (K)",
            &mut params.temp_list,
            "3000, 2000, 750, 500",
        );
        for (label, field, example) in [
            ("Workers", &mut params.workers, 8),
            ("Minimum global iterations", &mut params.min_global_iter, 3),
            (
                "Maximum global iterations",
                &mut params.max_global_iter,
                100,
            ),
            (
                "Max iterations per worker optimization",
                &mut params.max_iter,
                128,
            ),
            (
                "Max optimizations per GOAT iteration",
                &mut params.max_opt_iter,
                256,
            ),
            (
                "Max cores for initial optimization",
                &mut params.max_cores_opt,
                32,
            ),
            ("Maximum ring size", &mut params.max_ring_atoms, 12),
        ] {
            integer(ui, label, field, example, 1);
        }
        decimal(
            ui,
            "Worker optimization multiplier",
            &mut params.max_iter_mult,
            3.0,
        );
        for (label, field) in [
            ("Skip initial optimization", &mut params.skip_initial_opt),
            (
                "Strict optimization convergence",
                &mut params.strict_convergence,
            ),
            ("Random seed", &mut params.random_seed),
            (
                "Random worker starting geometries",
                &mut params.worker_random_start,
            ),
            ("Automatic ellipsoid wall", &mut params.auto_wall),
            ("Keep worker files", &mut params.keep_worker_data),
            ("Print internal coordinates", &mut params.print_internals),
        ] {
            toggle(ui, label, field);
        }
    });

    CollapsingHeader::new("Uphill steps and topology").show(ui, |ui| {
        keyword_combo!(
            ui,
            "Uphill method",
            "goat_uphill",
            &mut params.uphill_method,
            GoatUphill,
            params.uphill_method.help()
        );
        decimal(
            ui,
            "Max uphill barrier (kcal/mol per atom)",
            &mut params.max_en_per_atom,
            3.0,
        );
        entry(ui, "Uphill atoms", &mut params.uphill_atoms, "0:2 5 14:29");
        entry(
            ui,
            "Atoms with free topology",
            &mut params.topo_break,
            "1 5 6 13",
        );
        entry(
            ui,
            "Atom coordination limits",
            &mut params.max_coord_number,
            "10, 4, 11, 6",
        );
        for (label, field) in [
            ("Free heteroatom topology", &mut params.free_hetero_atoms),
            (
                "Free non-hydrogen atom topology",
                &mut params.free_non_h_atoms,
            ),
            (
                "Free topology between fragments",
                &mut params.free_fragments,
            ),
            ("Freeze bonds", &mut params.freeze_bonds),
            ("Freeze sp² angles and dihedrals", &mut params.freeze_angles),
            (
                "Freeze cis/trans outside rings",
                &mut params.freeze_cis_trans,
            ),
            ("Freeze amide cis/trans", &mut params.freeze_amides),
        ] {
            toggle(ui, label, field);
        }
    });

    CollapsingHeader::new("Ensemble filters and thermodynamics").show(ui, |ui| {
        keyword_combo!(
            ui,
            "RMSD metric",
            "goat_rmsd_metric",
            &mut params.rmsd_metric,
            GoatMetric,
            params.rmsd_metric.help()
        );
        for (label, field, example) in [
            (
                "Minimum energy difference (kcal/mol)",
                &mut params.en_diff,
                0.1,
            ),
            (
                "Maximum conformer energy (kcal/mol)",
                &mut params.max_en,
                6.0,
            ),
            ("RMSD cutoff (Å)", &mut params.rmsd, 0.125),
            (
                "Rotational constant difference (%)",
                &mut params.rot_const_diff,
                0.01,
            ),
            ("Covalent radii multiplier", &mut params.bond_factor, 1.2),
            ("Ensemble temperature (K)", &mut params.conf_temp, 298.15),
            (
                "Entropy convergence (cal/mol·K)",
                &mut params.min_del_s,
                0.1,
            ),
        ] {
            decimal(ui, label, field, example);
        }
        toggle(ui, "Align final conformers", &mut params.align);
        toggle(
            ui,
            "Converge conformational entropy",
            &mut params.max_entropy,
        );
        entry(
            ui,
            "Conformer degeneracy",
            &mut params.conf_degen,
            "2, auto, or automax",
        );
    });
}

fn entry(ui: &mut Ui, label: &str, value: &mut String, example: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.label(label);
        ui.add(
            TextEdit::singleline(value)
                .hint_text(example)
                .desired_width(125.0),
        );
    });
}

fn toggle(ui: &mut Ui, label: &str, value: &mut Option<bool>) {
    ui.horizontal_wrapped(|ui| {
        ui.label(label);
        let selection = match value {
            Some(true) => "On",
            Some(false) => "Off",
            None => "ORCA default",
        };
        ComboBox::from_id_salt(label)
            .selected_text(selection)
            .show_ui(ui, |ui| {
                ui.selectable_value(value, None, "ORCA default");
                ui.selectable_value(value, Some(true), "On");
                ui.selectable_value(value, Some(false), "Off");
            });
    });
}

fn number<T: Numeric>(
    ui: &mut Ui,
    label: &str,
    value: &mut Option<T>,
    example: T,
    min: T,
    speed: f64,
) {
    ui.horizontal_wrapped(|ui| {
        let mut override_default = value.is_some();
        if ui
            .checkbox(&mut override_default, label)
            .on_hover_text("Enable to override ORCA's default.")
            .changed()
        {
            *value = override_default.then_some(example);
        }
        if let Some(value) = value {
            ui.add(DragValue::new(value).range(min..=T::MAX).speed(speed));
        }
    });
}

fn integer(ui: &mut Ui, label: &str, value: &mut Option<u32>, example: u32, min: u32) {
    number(ui, label, value, example, min, 1.0);
}

fn decimal(ui: &mut Ui, label: &str, value: &mut Option<f64>, example: f64) {
    number(ui, label, value, example, 0.0, 0.01);
}

pub(super) fn summary_ui(details: &Value, lists: &mut PageLists, ui: &mut Ui) -> Option<PathBuf> {
    let goat = details.get("goat")?;
    if let Some(warning) = goat["warning"].as_str() {
        ui.colored_label(COLOR_AMBER, warning);
    }
    if goat["hit_iteration_limit"].as_bool() == Some(true) {
        ui.colored_label(COLOR_AMBER, "GOAT reached its global iteration limit.");
    }
    if let (Some(temperature), Some(entropy), Some(free_energy)) = (
        goat["temperature"].as_f64(),
        goat["entropy_cal_mol_k"].as_f64(),
        goat["free_energy_kcal_mol"].as_f64(),
    ) {
        ui.label(format!(
            "At {temperature:.2} K · Sconf {entropy:.2} cal/mol·K · Gconf {free_energy:.2} kcal/mol"
        ));
    }

    if let Some(rows) = goat["conformers"]
        .as_array()
        .filter(|rows| !rows.is_empty())
    {
        CollapsingHeader::new(format!("Final ensemble · {} conformers", rows.len())).show(
            ui,
            |ui| {
                lists.show(ui, "goat_conformers", 150.0, |ui| {
                    Grid::new("goat_conformers_grid")
                        .striped(true)
                        .show(ui, |ui| {
                            for heading in [
                                "Conformer",
                                "ΔE (kcal/mol)",
                                "Degeneracy",
                                "Population (%)",
                                "Cumulative (%)",
                            ] {
                                ui.strong(heading);
                            }
                            ui.end_row();

                            for row in rows {
                                for (col, precision) in [0, 3, 0, 2, 2].into_iter().enumerate() {
                                    ui.label(super::super::number(&row[col], precision));
                                }
                                ui.end_row();
                            }
                        });
                });
            },
        );
    }

    let mut open = None;
    if let Some(path) = goat["products"].as_str()
        && let Some(products) = goat["product_comments"].as_array()
    {
        if products.is_empty() {
            ui.label("GOAT-REACT found no products beyond its reference structure.");
        } else {
            if ui
                .button(format!(
                    "Open all {} GOAT-REACT products as new molecules",
                    products.len()
                ))
                .on_hover_text("Open the lowest-energy conformer of each unique product.")
                .clicked()
            {
                open = Some(PathBuf::from(path));
            }
            CollapsingHeader::new("Unique reaction products").show(ui, |ui| {
                lists.show(ui, "goat_products", 150.0, |ui| {
                    for (index, product) in products.iter().enumerate() {
                        ui.label(format!(
                            "Product {} · {}",
                            index + 1,
                            product.as_str().unwrap_or_default().trim()
                        ));
                    }
                });
            });
        }
    }

    open
}
