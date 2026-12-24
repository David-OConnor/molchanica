//! Compare checked paths at one temperature.

use egui::{Color32, DragValue, Grid, Ui};

use super::Report;
use crate::ui::{COLOR_ACTIVE, COLOR_AMBER};

const KB_OVER_H: f64 = 1.380_649e-23 / 6.626_070_15e-34;
const R_KCAL: f64 = 8.314_462_618_153_24 / 4184.;

/// Energy barrier, reaction energy and estimated Eyring rate at the selected temperature.
struct Metrics {
    barrier: f64,
    reaction: f64,
    rate: String,
}

impl Metrics {
    fn new(r: &Report, temperature: f64) -> Option<Self> {
        let barrier = r.barrier()?;
        let log_rate = (KB_OVER_H * temperature).ln() - barrier / (R_KCAL * temperature);

        Some(Self {
            barrier,
            reaction: r.reaction_energy()?,
            rate: scientific(log_rate),
        })
    }
}

fn scientific(log: f64) -> String {
    if log.abs() < 700. {
        return format!("{:.3e}", log.exp());
    }

    format!("10^({:.2})", log / std::f64::consts::LN_10)
}

fn rate_ratio(delta: f64, temperature: f64) -> String {
    let log = -delta / (R_KCAL * temperature);

    if log.abs() < 4.6 {
        format!("{:.3}", log.exp())
    } else {
        scientific(log)
    }
}

fn region_changes(r: &Report, base: &Report) -> Vec<String> {
    let mut changes = Vec::new();
    for (key, current) in &r.signature.residue_names {
        if let Some(previous) = base.signature.residue_names.get(key)
            && current != previous
        {
            changes.push(format!("{previous} -> {current}"));
        }
    }

    changes
}

pub(super) fn names(r: &Report, keys: &[String]) -> String {
    keys.iter()
        .map(|key| r.signature.residue_names.get(key).unwrap_or(key).as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

fn table_text(r: &Report, reference: Option<&Report>, temp: f64) -> String {
    let mut rows = vec![String::from(
        "Run\tName\tModel\tMethod\tQM charge\tActive residues\tQM side chains\tT (K)\t\
         Barrier (kcal/mol)\tReaction energy (kcal/mol)\tEyring estimate (1/s, dG=dE, kappa=1)\t\
         Barrier change (kcal/mol)\tRate / reference\tWorkflow folder",
    )];
    let delta = reference.and_then(|base| r.comparison(base).ok());

    for (label, report, delta) in [("Current", Some(r), delta), ("Reference", reference, None)] {
        let Some(item) = report else {
            continue;
        };

        let Some(m) = Metrics::new(item, temp) else {
            continue;
        };

        rows.push(
            [
                label.to_owned(),
                item.name.replace(['\t', '\n', '\r'], " "),
                if item.settings.water {
                    "Water"
                } else {
                    "Amber QM/MM"
                }
                .into(),
                item.settings.method.label(),
                item.settings.qm_charge().to_string(),
                names(item, &item.signature.movable),
                names(item, &item.signature.quantum),
                temp.to_string(),
                format!("{:.6}", m.barrier),
                format!("{:.6}", m.reaction),
                m.rate,
                delta.map(|d| format!("{d:.6}")).unwrap_or_default(),
                delta.map(|d| rate_ratio(d, temp)).unwrap_or_default(),
                item.root.display().to_string(),
            ]
            .join("\t"),
        );
    }

    rows.join("\n")
}

pub(super) fn show(r: &Report, reference: Option<&Report>, temp: &mut f64, ui: &mut Ui) {
    if r.barrier().is_none() {
        ui.label("A barrier and rate estimate require a checked transition state and two distinct endpoints.");
        return;
    }

    let base = reference.filter(|b| b.root != r.root);
    ui.horizontal_wrapped(|ui| {
        ui.strong("Energetics and chemical step");
        ui.colored_label(Color32::WHITE, "Temperature");
        ui.add(
            DragValue::new(temp)
                .range(1.0..=5000.)
                .speed(0.25)
                .fixed_decimals(2)
                .suffix(" K"),
        );

        if ui
            .button("Copy results")
            .on_hover_text("Copy tab-separated values for this run and its reference.")
            .clicked()
        {
            ui.ctx().copy_text(table_text(r, base, *temp));
        }
    });

    let Some(current) = Metrics::new(r, *temp) else {
        return;
    };

    let previous = base.and_then(|b| Metrics::new(b, *temp));
    let comparison = base.map(|b| r.comparison(b));
    let delta = comparison.as_ref().and_then(|v| v.as_ref().ok()).copied();

    Grid::new("path_metrics").striped(true).show(ui, |ui| {
        ui.colored_label(Color32::GRAY, "Quantity");
        ui.colored_label(Color32::GRAY, "This run");
        if previous.is_some() {
            ui.colored_label(Color32::GRAY, "Reference");
            ui.colored_label(Color32::GRAY, "Change");
        }
        ui.end_row();

        ui.colored_label(Color32::WHITE, "Barrier ΔE‡ (kcal/mol)")
            .on_hover_text(
                "Optimized transition state energy minus the recovered reactant energy.",
            );
        ui.colored_label(Color32::GREEN, format!("{:.2}", current.barrier));
        if let Some(b) = &previous {
            ui.colored_label(Color32::LIGHT_BLUE, format!("{:.2}", b.barrier));
            if let Some(d) = delta {
                ui.colored_label(Color32::WHITE, format!("{d:+.2}"));
            }
        }
        ui.end_row();

        ui.colored_label(Color32::WHITE, "Reaction ΔE (kcal/mol)")
            .on_hover_text("Recovered product energy minus the recovered reactant energy.");
        ui.colored_label(Color32::GREEN, format!("{:+.2}", current.reaction));
        if let Some(b) = &previous {
            ui.colored_label(Color32::LIGHT_BLUE, format!("{:+.2}", b.reaction));
            if delta.is_some() {
                ui.colored_label(
                    Color32::WHITE,
                    format!("{:+.2}", current.reaction - b.reaction),
                );
            }
        }
        ui.end_row();

        ui.colored_label(Color32::WHITE, "Estimated rate (1/s)");
        ui.colored_label(Color32::GREEN, current.rate);
        if let Some(b) = &previous {
            ui.colored_label(Color32::LIGHT_BLUE, &b.rate);
            if let Some(d) = delta {
                ui.colored_label(Color32::WHITE, format!("{}x", rate_ratio(d, *temp)))
                    .on_hover_text("This run divided by the reference rate.");
            }
        }
        ui.end_row();
    });
    ui.label(
        "The rate uses ΔE‡ as an approximation for ΔG‡. It omits entropy and does not measure enzyme turnover (kcat).",
    )
    .on_hover_text(
        "Eyring estimate for the chemical step from preassembled reactants.\n\
         k = (kB T / h) exp(-ΔE‡ / RT), with transmission coefficient 1.\n\
         Temperature changes the estimate only. ORCA energies stay fixed.",
    );

    if let Some(Err(error)) = comparison {
        ui.colored_label(COLOR_AMBER, format!("Comparison unavailable. {error}"));
    }

    if let Some(b) = base {
        if let Some(d) = delta {
            let direction = if d.abs() < 0.005 {
                "Similar barrier"
            } else if d < 0. {
                "Lower barrier"
            } else {
                "Higher barrier"
            };
            ui.label(format!(
                "{direction} relative to the reference. Rate ratio = this run / reference."
            ));
        }
        if r.settings.water != b.settings.water {
            if let Some(d) = delta {
                let lowering = if r.settings.water { d } else { -d };
                ui.strong(format!(
                    "Water minus pocket barrier   {lowering:+.2} kcal/mol    ·    Pocket / water rate   {}x",
                    rate_ratio(-lowering, *temp)
                ));
            }
            ui.colored_label(COLOR_AMBER, "Pocket vs implicit water compares preassembled reactants. Check association and protonation.");
        } else {
            let changes = region_changes(r, b);
            if !changes.is_empty() {
                ui.colored_label(
                    COLOR_ACTIVE,
                    format!("Active residue changes   {}", changes.join(", ")),
                );
            }
            if r.settings.qm_charge() != b.settings.qm_charge() {
                ui.colored_label(
                    COLOR_AMBER,
                    "QM charge changed. Check protonation and the selected side chains.",
                );
            }
        }
    } else if reference.is_some() {
        ui.label(
            "Reference selected. Open another workflow or reuse this reaction on a modified scene.",
        );
    } else {
        ui.label("To assess catalysis, compare with the same reaction in water. To assess a mutation, use the original enzyme as the reference.");
    }
}
