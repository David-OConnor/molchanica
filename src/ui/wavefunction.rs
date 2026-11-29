//! Wavefunction sidebar rows, orbital coefficient windows, and the save dialog.

use std::sync::Arc;

use bio_files::molden::Wavefunction;
use egui::{Color32, Context, DragValue, Id, RichText, Ui};
use egui_file_dialog::DialogState;
use graphics::{EngineUpdates, Scene};

use crate::{
    file_io::FileDialogs,
    state::State,
    ui::{
        COLOR_ACTION,
        sidebar::mol_picker::{RowInfo, RowPart, picker_row, row_drop},
    },
    util::{handle_err, handle_success},
    volume,
    wavefunction::{self, Field, Item},
};

/// The drag-and-drop payload of a wavefunction row being rearranged.
struct DraggedWavefunction(usize);

fn summary(w: &Wavefunction) -> String {
    format!(
        "{} atoms · {} basis functions · {} orbitals",
        w.atoms.len(),
        w.labels.len(),
        w.orbitals.len()
    )
}

fn save_as(item: &Item, dialogs: &mut FileDialogs) {
    let name = if item
        .path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("input"))
    {
        item.path.file_stem()
    } else {
        item.path.file_name()
    };

    let dialog = &mut dialogs.save_wavefunction;
    dialog.config_mut().default_file_name = name
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "orbitals.molden".into());
    dialogs.save_wavefunction_source = Some(Arc::clone(&item.source));
    dialog.save_file();
}

/// Returns true when the user asks for a plot.
fn controls(item: &mut Item, ui: &mut Ui) -> bool {
    let mut plot = false;
    let w = &item.data;
    ui.label(summary(w));

    let mut number = item.orbital + 1;
    ui.horizontal(|ui| {
        ui.label("Orbital");
        ui.add(DragValue::new(&mut number).range(1..=w.orbitals.len()));
        item.orbital = number - 1;
        let o = &w.orbitals[item.orbital];
        ui.label(format!(
            "{}    E = {:.8} Eh    Occupation = {}",
            if o.beta { "Beta" } else { "Alpha" },
            o.energy,
            o.occupation
        ));
    });
    ui.strong("Atomic basis coefficients");

    // Fill the window, leaving room for the controls below (measured last frame).
    let below_id = ui.id().with("below_coefficients");
    let below = ui.data(|d| d.get_temp(below_id)).unwrap_or(170.);
    egui::ScrollArea::vertical()
        .max_height((ui.available_height() - below).max(80.))
        .show_rows(
            ui,
            ui.text_style_height(&egui::TextStyle::Monospace),
            w.labels.len(),
            |ui, rows| {
                for i in rows {
                    ui.monospace(format!(
                        "{:>5}  {:>16.9e}    {}",
                        i + 1,
                        w.orbitals[item.orbital].coefficients[i],
                        w.labels[i]
                    ));
                }
            },
        );

    let below_top = ui.cursor().top();
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.label("Local plot");
        for (field, label) in [
            (Field::Density, "Total density"),
            (Field::Spin, "Spin density"),
            (Field::Orbital, "Selected orbital"),
        ] {
            ui.selectable_value(&mut item.field, field, label);
        }
    });
    ui.small("Density uses the exported orbital occupations.");

    egui::Grid::new("region").show(ui, |ui| {
        for h in ["Region (Å)", "X", "Y", "Z"] {
            ui.label(h);
        }
        ui.end_row();
        for (label, bounds) in [
            ("Minimum", &mut item.region.low),
            ("Maximum", &mut item.region.high),
        ] {
            ui.label(label);
            for b in bounds {
                ui.add(DragValue::new(b).speed(0.1));
            }
            ui.end_row();
        }
    });
    ui.horizontal(|ui| {
        ui.label("Grid spacing (Å)");
        ui.add(
            DragValue::new(&mut item.region.spacing)
                .speed(0.01)
                .max_decimals(5),
        );
        if let Ok(([x, y, z], _)) = item.region.dimensions() {
            ui.label(format!("{x} × {y} × {z}"));
        }
    });

    if item.sampling() {
        ui.label("Sampling grid…");
    } else if ui
        .button(RichText::new("Open orbitals").color(COLOR_ACTION))
        .clicked()
    {
        match item.region.dimensions() {
            Err(e) => item.error = Some(e.to_string()),
            Ok(_) => {
                item.error = None;
                plot = true;
            }
        }
    }
    if let Some(error) = &item.error {
        ui.colored_label(Color32::LIGHT_RED, error);
    }

    let below_new = ui.cursor().top() - below_top;
    if (below_new - below).abs() > 0.5 {
        ui.data_mut(|d| d.insert_temp(below_id, below_new));
        ui.ctx().request_repaint();
    }

    plot
}

/// Rows for open wavefunctions, like the molecule rows.
pub(in crate::ui) fn sidebar(state: &mut State, ui: &mut Ui) {
    if state.wavefunctions.is_empty() {
        return;
    }

    // Applied after the loop; avoids borrow errors, and index shifts while iterating.
    let mut toggle = None;
    let mut close = None;
    let mut dropped = None;

    let dialogs = &mut state.volatile.dialogs;
    for (i, item) in state.wavefunctions.iter_mut().enumerate() {
        let title = item.title();
        let help = format!(
            "{}\n\nMake this wavefunction the active / selected one, and inspect its orbitals. \
            Middle click to close it.",
            item.path.display()
        );

        let info = RowInfo {
            active: item.inspect,
            type_letter: 'W',
            type_color: volume::TYPE_COLOR,
            type_name: "Wavefunction",
            name: &title,
            help: &help,
            close_help: "Close this wavefunction.",
        };

        let drag = (
            Id::new(("wavefunction_drag", i)),
            DraggedWavefunction(i),
            "Drag up or down to rearrange wavefunctions.",
        );

        let (row, clicks) = picker_row(ui, info, drag, |ui, part| match part {
            RowPart::Buttons => {
                if ui
                    .button("Save")
                    .on_hover_text("Save this wavefunction as a Molden file.")
                    .clicked()
                {
                    save_as(item, dialogs);
                }
            }
            RowPart::Body => {
                let color = if item.inspect {
                    Color32::WHITE
                } else {
                    Color32::GRAY
                };

                ui.label(RichText::new(summary(&item.data)).color(color));
            }
        });

        if clicks.select {
            toggle = Some(i);
        }
        if clicks.close {
            close = Some(i);
        }

        if let Some((dragged, after)) = row_drop::<DraggedWavefunction>(ui, &row) {
            dropped = Some((dragged.0, i, after));
        }
    }

    if let Some(i) = toggle {
        let next = (!state.wavefunctions[i].inspect).then_some(i);
        wavefunction::select(&mut state.wavefunctions, next);
    }

    if let Some(i) = close {
        wavefunction::close(state, i);
    } else if let Some((from, to, after)) = dropped
        && from != to
    {
        let items = &mut state.wavefunctions;
        let item = items.remove(from);
        let to = if from < to { to - 1 } else { to };
        items.insert(to + after as usize, item);
    }
}

pub(in crate::ui) fn update_save_dialog(state: &mut State, ctx: &Context) {
    let dialogs = &mut state.volatile.dialogs;
    let dialog = &mut dialogs.save_wavefunction;
    dialog.update(ctx);
    if matches!(dialog.state(), DialogState::Open) {
        return;
    }

    let (Some(path), Some(source)) = (
        dialog.take_picked(),
        dialogs.save_wavefunction_source.take(),
    ) else {
        return;
    };

    match wavefunction::save(&path, &source) {
        Ok(()) => handle_success(
            &mut state.ui,
            format!("Saved wavefunction: {}", path.display()),
        ),
        Err(error) => handle_err(&mut state.ui, format!("Error saving wavefunction: {error}")),
    }
}

/// Orbital coefficient windows, and grid sampling they request.
pub(in crate::ui) fn update(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    ctx: &Context,
) {
    let mut requests = Vec::new();
    for (i, item) in state.wavefunctions.iter_mut().enumerate() {
        if !item.inspect {
            continue;
        }

        let mut open = true;
        let plot = egui::Window::new(format!("Orbital coefficients · {}", item.title()))
            .id(Id::new(("orbitals", &item.path)))
            .default_height(640.)
            .open(&mut open)
            .show(ctx, |ui| controls(item, ui))
            .and_then(|response| response.inner)
            .unwrap_or(false);
        item.inspect = open;
        if plot {
            requests.push(i);
        }
    }

    wavefunction::receive_plots(state, scene, updates);
    wavefunction::start_plots(state, &requests, ctx);
}
