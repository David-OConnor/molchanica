use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
};

use bio_files::BondType;
use egui::{CollapsingHeader, RichText, Ui};
use mol_defs::molecules::common::MoleculeCommon;
use serde_json::Value;

use super::QcRequest;
use crate::{
    external_tools::shared_adapter::AdapterResult, quantum_chem::orca::MolTarget, ui::COLOR_ACTION,
};

pub(super) enum Destination {
    Molecule(MolTarget),
    Geometry(PathBuf),
}

pub(super) enum Source {
    Pairs(Value),
    Matrix(Value),
    Csv(PathBuf),
}

impl Source {
    pub fn assign(self, mol: &mut MoleculeCommon) -> io::Result<usize> {
        let atom_count = mol.atoms.len();
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Bond orders do not match the molecule's atoms",
            )
        };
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
            }
            Self::Matrix(values) => {
                let rows: Vec<Vec<Option<f32>>> = serde_json::from_value(values)?;
                if rows.len() != atom_count || rows.iter().any(|row| row.len() != atom_count) {
                    return Err(invalid());
                }

                for bond in &mol.bonds {
                    let (a, b) = pair(bond.atom_0, bond.atom_1);
                    if let Some(&Some(order)) = rows.get(a).and_then(|row| row.get(b))
                        && order.is_finite()
                    {
                        orders.insert((a, b), order);
                    }
                }
            }
            Self::Csv(path) => {
                let mut partners = vec![Vec::new(); atom_count];
                for bond in &mol.bonds {
                    let (a, b) = pair(bond.atom_0, bond.atom_1);
                    if a < b && b < atom_count {
                        partners[a].push(b);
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
                        if partners.next_if_eq(&b).is_some()
                            && let Ok(order) = value.parse::<f32>()
                            && order.is_finite()
                        {
                            orders.insert((a, b), order);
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

fn pair(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

pub(in crate::ui::popup) fn orca_ui(details: &Value, ui: &mut Ui) -> Option<QcRequest> {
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

pub(in crate::ui::popup) fn xtb_ui(details: &Value, ui: &mut Ui) -> Option<QcRequest> {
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
    CollapsingHeader::new(format!("{scheme} bond orders"))
        .default_open(true)
        .show(ui, |ui| {
            if let Some(ident) = target["ident"].as_str()
                && target["atom_ids"]
                    .as_array()
                    .is_some_and(|ids| !ids.is_empty())
                && ui
                    .button(
                        RichText::new(format!("Assign bond orders to {ident}")).color(COLOR_ACTION),
                    )
                    .on_hover_text(
                        "Update existing bonds using the atom order from this calculation.",
                    )
                    .clicked()
                && let Some(target) = MolTarget::from_json(target)
            {
                destination = Some(Destination::Molecule(target));
            }
            if let Some(path) = geometry
                && ui
                    .button(RichText::new("Load geometry with bond orders").color(COLOR_ACTION))
                    .on_hover_text(
                        "Load the final geometry and assign orders to its inferred bonds.",
                    )
                    .clicked()
            {
                destination = Some(Destination::Geometry(path.to_owned()));
            }
        });

    destination.map(|destination| QcRequest::ApplyBondOrders {
        destination,
        scheme,
        source: source(),
    })
}
