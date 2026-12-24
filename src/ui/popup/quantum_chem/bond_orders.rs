use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
};

use bio_files::BondType;
use egui::{CollapsingHeader, DragValue, RichText, Ui};
use mol_defs::molecules::{Bond, common::MoleculeCommon};
use serde_json::Value;

use super::QcRequest;
use crate::{
    external_tools::shared_adapter::AdapterResult, quantum_chem::runs::MolTarget, ui::COLOR_ACTION,
};

/// Open molecule or saved geometry that should receive the calculated bond orders.
pub(in crate::ui::popup) enum Destination {
    Molecule(MolTarget),
    Geometry(PathBuf),
}

/// Bond orders supplied as atom pairs, a matrix or a CSV file.
pub(in crate::ui::popup) enum Source {
    Pairs(Value),
    Matrix(Value),
    Csv(PathBuf),
}

impl Source {
    pub fn assign(self, mol: &mut MoleculeCommon, threshold: Option<f32>) -> io::Result<usize> {
        let atom_count = mol.atoms.len();
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Bond orders do not match the molecule's atoms",
            )
        };
        let include = |order: f32| order.is_finite() && threshold.is_none_or(|min| order > min);
        let mut orders = HashMap::new();

        match self {
            Self::Pairs(values) => {
                let pairs: Vec<(usize, usize, f32)> = serde_json::from_value(values)?;
                for (a, b, order) in pairs {
                    if a >= atom_count || b >= atom_count || a == b || !order.is_finite() {
                        return Err(invalid());
                    }
                    orders.insert(pair(a, b), order);
                }
                orders.retain(|_, order| include(*order));
            }
            Self::Matrix(values) => {
                let rows: Vec<Vec<Option<f32>>> = serde_json::from_value(values)?;
                if rows.len() != atom_count || rows.iter().any(|row| row.len() != atom_count) {
                    return Err(invalid());
                }

                if threshold.is_some() {
                    for (a, row) in rows.iter().enumerate() {
                        for (b, order) in row.iter().enumerate().skip(a + 1) {
                            if let Some(order) = *order
                                && include(order)
                            {
                                orders.insert((a, b), order);
                            }
                        }
                    }
                } else {
                    for bond in &mol.bonds {
                        let (a, b) = pair(bond.atom_0, bond.atom_1);
                        if let Some(&Some(order)) = rows.get(a).and_then(|row| row.get(b))
                            && include(order)
                        {
                            orders.insert((a, b), order);
                        }
                    }
                }
            }
            Self::Csv(path) => {
                let mut partners = vec![Vec::new(); atom_count];
                if threshold.is_none() {
                    for bond in &mol.bonds {
                        let (a, b) = pair(bond.atom_0, bond.atom_1);
                        if a < b && b < atom_count {
                            partners[a].push(b);
                        }
                    }
                }

                let mut count = 0;
                for (a, line) in BufReader::new(File::open(path)?).lines().enumerate() {
                    let partners = partners.get_mut(a).ok_or_else(invalid)?;
                    partners.sort_unstable();
                    partners.dedup();
                    let mut partners = partners.iter().copied().peekable();
                    let line = line?;
                    let mut columns = 0;
                    for (b, value) in line.split(',').enumerate() {
                        columns += 1;
                        if b <= a || (threshold.is_none() && partners.next_if_eq(&b).is_none()) {
                            continue;
                        }

                        match value.parse::<f32>() {
                            Ok(order) if include(order) => {
                                orders.insert((a, b), order);
                            }
                            Err(_) if threshold.is_some() => return Err(invalid()),
                            _ => (),
                        }
                    }
                    if columns != atom_count {
                        return Err(invalid());
                    }
                    count += 1;
                }
                if count != atom_count {
                    return Err(invalid());
                }
            }
        }

        if threshold.is_some() {
            return Ok(rebuild_bonds(mol, orders));
        }

        let mut assigned = 0;
        for bond in &mut mol.bonds {
            if matches!(bond.bond_type, BondType::NotConnected | BondType::Dummy) {
                continue;
            }
            if let Some(&order) = orders.get(&pair(bond.atom_0, bond.atom_1)) {
                bond.bond_type = BondType::NonInteger;
                bond.non_integer_bond_order = Some(order);
                assigned += 1;
            }
        }

        if assigned == 0 {
            return Err(io::Error::other(
                "No reported bond orders match existing bonds",
            ));
        }

        Ok(assigned)
    }
}

fn rebuild_bonds(mol: &mut MoleculeCommon, mut orders: HashMap<(usize, usize), f32>) -> usize {
    let count = orders.len();
    mol.bonds.retain_mut(|bond| {
        let Some(order) = orders.remove(&pair(bond.atom_0, bond.atom_1)) else {
            return false;
        };

        bond.bond_type = BondType::NonInteger;
        bond.non_integer_bond_order = Some(order);
        true
    });

    let mut new_bonds: Vec<_> = orders.into_iter().collect();
    new_bonds.sort_unstable_by_key(|&(indices, _)| indices);
    mol.bonds
        .extend(new_bonds.into_iter().map(|((a, b), order)| Bond {
            bond_type: BondType::NonInteger,
            non_integer_bond_order: Some(order),
            atom_0_sn: mol.atoms[a].serial_number,
            atom_1_sn: mol.atoms[b].serial_number,
            atom_0: a,
            atom_1: b,
            is_backbone: false,
        }));
    mol.build_adjacency_list();

    count
}

fn pair(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

pub(in crate::ui::popup) fn mayer_ui(details: &Value, ui: &mut Ui) -> Option<QcRequest> {
    let values = details.get("mayer_bond_orders")?;
    let geometry = details["final_geometry"].as_str().map(Path::new);

    actions_ui(
        details,
        geometry,
        "Mayer",
        || Source::Pairs(values.clone()),
        ui,
    )
}

pub(in crate::ui::popup) fn wiberg_ui(details: &Value, ui: &mut Ui) -> Option<QcRequest> {
    let values = details.get("wiberg_bond_orders")?;
    let geometry = details["final_geometry"]
        .as_str()
        .or(details["input_geometry"].as_str())
        .map(Path::new);

    actions_ui(
        details,
        geometry,
        "Wiberg",
        || Source::Pairs(values.clone()),
        ui,
    )
}

pub(in crate::ui::popup) fn psi4_ui(result: &AdapterResult, ui: &mut Ui) -> Option<QcRequest> {
    let geometry = result
        .files
        .iter()
        .find(|path| super::is_final_geometry(path));
    let mut actions = None;

    for (scheme, variable, matrix_file, geometry_file) in [
        (
            "Mayer",
            "MAYER INDICES",
            "mayer-bond-orders.csv",
            "mayer-bond-orders.xyz",
        ),
        (
            "Wiberg–Löwdin",
            "WIBERG LOWDIN INDICES",
            "wiberg-lowdin-bond-orders.csv",
            "wiberg-lowdin-bond-orders.xyz",
        ),
    ] {
        let values = result.details["array_variables"].get(variable);
        let file = result.files.iter().find(|path| path.ends_with(matrix_file));
        if file.is_none() && values.is_none() {
            continue;
        }

        let geometry = result
            .files
            .iter()
            .find(|path| path.ends_with(geometry_file))
            .or(geometry);
        let source = || match file {
            Some(path) => Source::Csv(path.clone()),
            None => Source::Matrix(values.cloned().unwrap_or_default()),
        };
        let action = actions_ui(
            &result.details,
            geometry.map(PathBuf::as_path),
            scheme,
            source,
            ui,
        );
        actions = action.or(actions);
    }

    actions
}

fn actions_ui(
    details: &Value,
    geometry: Option<&Path>,
    scheme: &'static str,
    source: impl FnOnce() -> Source,
    ui: &mut Ui,
) -> Option<QcRequest> {
    let mut destination = None;
    let target = &details["molecule"];
    let options_id = ui.make_persistent_id(("bond_order_options", scheme));
    let (mut add_remove, mut threshold) = ui.data(|data| {
        data.get_temp::<(bool, f64)>(options_id)
            .unwrap_or((false, 0.20))
    });

    CollapsingHeader::new(format!("{scheme} bond orders"))
        .default_open(true)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some(ident) = target["ident"].as_str()
                    && target["atom_ids"]
                        .as_array()
                        .is_some_and(|ids| !ids.is_empty())
                    && ui
                        .button(RichText::new(format!("Assign BOs to {ident}")).color(COLOR_ACTION))
                        .on_hover_text("Apply the calculation's bond orders to this molecule.")
                        .clicked()
                    && let Some(target) = MolTarget::from_json(target)
                {
                    destination = Some(Destination::Molecule(target));
                }
                if let Some(path) = geometry
                    && ui
                        .button(RichText::new("Load geom with BOs").color(COLOR_ACTION))
                        .on_hover_text("Load the calculated geometry and apply its bond orders.")
                        .clicked()
                {
                    destination = Some(Destination::Geometry(path.to_owned()));
                }

                ui.checkbox(&mut add_remove, "Add / remove bonds")
                    .on_hover_text("Keep only atom pairs with a reported order above Thresh.");
                ui.add_enabled_ui(add_remove, |ui| {
                    ui.label("Thresh");
                    ui.add(
                        DragValue::new(&mut threshold)
                            .speed(0.01)
                            .fixed_decimals(2)
                            .range(0.0..=f64::from(f32::MAX)),
                    );
                });
            });
        });
    ui.data_mut(|data| data.insert_temp(options_id, (add_remove, threshold)));

    destination.map(|destination| QcRequest::ApplyBondOrders {
        destination,
        scheme,
        source: source(),
        threshold: add_remove.then(|| ((threshold * 100.).round() / 100.) as f32),
    })
}
