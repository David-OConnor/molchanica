//! ORCA MD settings, and the SURFF model.

use bio_files::orca::{dynamics::Thermostat, surff::BondType};
use egui::{CollapsingHeader, ComboBox, DragValue, Ui};

use crate::{state::State, ui::num_field};

const MD_DOCS: &str =
    "https://www.faccts.de/docs/orca/7.0/manual/contents/moleculardynamics/moldyn.html";
const SURFF_DOCS: &str =
    "https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/surff.html";

pub(super) fn setup(state: &mut State, ui: &mut Ui) {
    CollapsingHeader::new("ORCA settings").show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.hyperlink_to("ORCA MD reference", MD_DOCS);
            ui.hyperlink_to("SURFF", SURFF_DOCS);
        });

        CollapsingHeader::new("Run control")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let options = &mut state.volatile.md_local.orca_options;
                    if options.thermostat != Thermostat::None {
                        ui.label("Coupling (fs):")
                            .on_hover_text("Thermostat time constant. ORCA suggests 100 fs.");
                        ui.add(DragValue::new(&mut options.timecon_fs).range(1.0..=10_000.));
                    }
                    ui.checkbox(&mut options.center_com, "Center COM")
                        .on_hover_text("Remove center-of-mass motion.");

                    let mut limit = options.step_limit.is_some();
                    if ui
                        .checkbox(&mut limit, "Step limit")
                        .on_hover_text(
                            "Cap each atom's displacement per step, in Å. Steadies rough starts.",
                        )
                        .changed()
                    {
                        options.step_limit = limit.then_some(0.1);
                    }
                    if let Some(v) = &mut options.step_limit {
                        ui.add(DragValue::new(v).range(0.001..=1.).speed(0.005));
                    }

                    num_field(&mut options.cores, "Cores:", 40, ui);
                });

                // Relax, in the main settings, turns this on.
                if let Some(iters) = &mut state.to_save.md.config.max_init_relaxation_iters {
                    ui.horizontal_wrapped(|ui| {
                        num_field(iters, "Max minimization steps:", 60, ui);
                    });
                }
            });

        CollapsingHeader::new("SURFF model and executable").show(ui, |ui| {
            surff_model(state, ui);
        });
    });
}

/// The thermostat, and target temperature.
pub(super) fn temperature(state: &mut State, ui: &mut Ui) {
    let options = &mut state.volatile.md_local.orca_options;
    let label = |t: Thermostat| match t {
        Thermostat::Csvr => "CSVR",
        Thermostat::Nhc => "Nosé–Hoover chain",
        Thermostat::Berendsen => "Berendsen",
        Thermostat::None => "None (NVE)",
    };

    ui.label("Therm:");
    ComboBox::from_id_salt("orca_thermostat")
        .width(80.)
        .selected_text(label(options.thermostat))
        .show_ui(ui, |ui| {
            for t in [
                Thermostat::Csvr,
                Thermostat::Nhc,
                Thermostat::Berendsen,
                Thermostat::None,
            ] {
                ui.selectable_value(&mut options.thermostat, t, label(t));
            }
        })
        .response
        .on_hover_text("CSVR suits production. Berendsen is for early equilibration only.");

    num_field(
        &mut state.to_save.md.config.temp_target,
        "Temp (K):",
        55,
        ui,
    );
}

/// Charge, solvent, `%SURFF` options and the ORCA path. Changes rebuild SURFF.
pub(in crate::ui) fn surff_model(state: &mut State, ui: &mut Ui) {
    ui.horizontal(|ui| {
        crate::md::force_fields::gfnff_solvent_selector(state, ui, "surff_alpb");
    });

    let Some(set) = state
        .force_fields
        .params
        .as_mut()
        .and_then(|p| p.surff_mut())
    else {
        return;
    };
    let before = (
        set.total_charge,
        set.options.clone(),
        set.executable.clone(),
    );

    ui.horizontal_wrapped(|ui| {
        let mut charge = set.total_charge.unwrap_or(0.);
        num_field(&mut charge, "Total charge (e):", 50, ui);
        if charge != set.total_charge.unwrap_or(0.) {
            set.total_charge = Some(charge);
        }

        let bond_label = |b: Option<BondType>| b.map_or("Default (harmonic)", BondType::keyword);
        ui.label("Bonds:");
        ComboBox::from_id_salt("surff_bond_type")
            .selected_text(bond_label(set.options.bond_type))
            .show_ui(ui, |ui| {
                for b in [None, Some(BondType::Harmonic), Some(BondType::Morse)] {
                    ui.selectable_value(&mut set.options.bond_type, b, bond_label(b));
                }
            })
            .response
            .on_hover_text("Morse bonds stretch realistically, but cost more.");
    });

    ui.horizontal_wrapped(|ui| {
        ui.label("Cutoffs, × summed vdW radii:");
        for (label, value, default) in [
            ("Elec", &mut set.options.elec_shift, 3.5),
            ("vdW", &mut set.options.vdw_shift, 6.0),
            ("Pauli", &mut set.options.pauli_shift, 2.0),
        ] {
            let mut v = value.unwrap_or(default);
            ui.label(label);
            if ui
                .add(DragValue::new(&mut v).range(0.5..=20.).speed(0.05))
                .changed()
            {
                *value = ((v - default).abs() > 1e-4).then_some(v);
            }
        }
    });

    super::md_xtb::path_field(
        ui,
        "ORCA executable:",
        &mut set.executable,
        "ORCA 7 or newer. Blank uses the installed ORCA, or orca on PATH.",
    );

    let after = (
        set.total_charge,
        set.options.clone(),
        set.executable.clone(),
    );
    if after != before {
        state.force_fields.invalidate();
    }
}
