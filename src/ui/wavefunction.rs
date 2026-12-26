//! Wavefunction sidebar, orbital browser and surface controls.

use std::sync::Arc;

use bio_files::molden::Wavefunction;
use egui::{Color32, Context, DragValue, Id, Key, Modifiers, RichText, ScrollArea, Slider, Ui};
use egui_file_dialog::DialogState;
use graphics::{EngineUpdates, Scene};

use crate::{
    file_io::FileDialogs,
    state::State,
    ui::{
        COLOR_ACTION, COLOR_ACTIVE,
        sidebar::mol_picker::{RowInfo, RowPart, picker_row, row_drop},
    },
    util::{RedrawFlags, handle_err, handle_success},
    volume,
    wavefunction::{self, Field, Item, OCCUPIED, Region, SpinSet},
};

/// The drag-and-drop payload of a wavefunction row being rearranged.
struct DraggedWavefunction(usize);

const HARTREE_TO_EV: f64 = 27.211386245988;

fn summary(w: &Wavefunction) -> String {
    format!(
        "{} atoms · {} basis functions · {} orbitals",
        w.atoms.len(),
        w.labels.len(),
        w.orbitals.len()
    )
}

/// Integers without decimals; e.g. occupations.
fn number(x: f64) -> String {
    if x.fract() == 0. {
        format!("{x:.0}")
    } else {
        format!("{x:.4}")
    }
}

/// E.g. "HOMO 43 · LUMO 44 · gap 2.87 eV", one-based.
fn frontier_text(w: &Wavefunction, spin: &SpinSet) -> String {
    let (homo, lumo) = (spin.homo, spin.lumo);
    let mut parts = Vec::new();
    if let Some(h) = homo {
        parts.push(format!("HOMO {}", spin.number(h)));
    }
    if let Some(l) = lumo {
        parts.push(format!("LUMO {}", spin.number(l)));
    }
    if let (Some(h), Some(l)) = (homo, lumo) {
        let gap = (w.orbitals[l].energy - w.orbitals[h].energy) * HARTREE_TO_EV;
        parts.push(format!("gap {gap:.3} eV"));
    }

    parts.join(" · ")
}

/// E.g. "HOMO−1" or "LUMO+2", assuming energy order within each spin, as exporters write.
fn frontier_label(spin: &SpinSet, i: usize) -> Option<String> {
    let (homo, lumo) = (spin.homo, spin.lumo);
    let offset = |label: &str, n: usize, sign: char| {
        if n == 0 {
            label.to_owned()
        } else {
            format!("{label}{sign}{n}")
        }
    };

    match (homo, lumo) {
        (Some(h), _) if i <= h => Some(offset("HOMO", spin.number(h) - spin.number(i), '−')),
        (_, Some(l)) if i >= l => Some(offset("LUMO", spin.number(i) - spin.number(l), '+')),
        _ => None,
    }
}

/// Program, method, basis set, size, and electronic structure.
fn details(item: &Item, ui: &mut Ui) {
    let w = &item.data;
    let origin = &item.origin;
    let unrestricted = !item.spins[1].indices.is_empty();
    let electrons: f64 = w.orbitals.iter().map(|o| o.occupation).sum();

    egui::Grid::new("wavefunction_details")
        .num_columns(2)
        .spacing([12., 2.])
        .show(ui, |ui| {
            for (label, value) in [
                ("Program", origin.program.map(str::to_owned)),
                ("Method", origin.method.clone()),
                ("Basis set", origin.basis.clone()),
            ] {
                ui.label(label);
                match value {
                    Some(value) => ui.strong(value),
                    None => ui.label(RichText::new("Unknown").color(Color32::GRAY)),
                };
                ui.end_row();
            }

            ui.label("Size");
            ui.label(summary(w));
            ui.end_row();

            ui.label("Electrons");
            ui.label(format!(
                "{} · {}",
                number((electrons * 1e4).round() / 1e4),
                if unrestricted {
                    "unrestricted"
                } else {
                    "restricted"
                }
            ));
            ui.end_row();

            if unrestricted {
                for (label, beta) in [("Frontier α", false), ("Frontier β", true)] {
                    ui.label(label);
                    ui.label(frontier_text(w, &item.spins[beta as usize]));
                    ui.end_row();
                }
            } else {
                ui.label("Frontier");
                ui.label(frontier_text(w, &item.spins[0]));
                ui.end_row();
            }
        });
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

#[derive(Clone, Default, PartialEq)]
struct Filter {
    occupied: Option<bool>,
    min: String,
    max: String,
}

impl Filter {
    fn matches(&self, w: &Wavefunction, spin: &SpinSet) -> Result<Vec<usize>, &'static str> {
        fn bound(text: &str, default: f64) -> Result<f64, &'static str> {
            if text.trim().is_empty() {
                return Ok(default);
            }

            text.trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or("Enter a finite energy in Eh.")
        }

        let min = bound(&self.min, f64::NEG_INFINITY)?;
        let max = bound(&self.max, f64::INFINITY)?;
        if min > max {
            return Err("Minimum energy exceeds maximum.");
        }

        Ok(spin
            .indices
            .iter()
            .copied()
            .filter(|&i| {
                let o = &w.orbitals[i];

                (min..=max).contains(&o.energy)
                    && self
                        .occupied
                        .is_none_or(|occ| (o.occupation > OCCUPIED) == occ)
            })
            .collect())
    }

    fn menu(&mut self, ui: &mut Ui) {
        let label = if *self == Self::default() {
            "Filter"
        } else {
            "Filter •"
        };
        ui.menu_button(label, |ui| {
            ui.radio_value(&mut self.occupied, None, "All");
            ui.radio_value(&mut self.occupied, Some(true), "Occupied");
            ui.radio_value(&mut self.occupied, Some(false), "Virtual");
            ui.separator();
            ui.label("Energy range (Eh)");
            ui.horizontal(|ui| {
                for (hint, value) in [("Min", &mut self.min), ("Max", &mut self.max)] {
                    ui.add(
                        egui::TextEdit::singleline(value)
                            .desired_width(72.)
                            .hint_text(hint),
                    );
                }
            });
            if ui.button("Clear filters").clicked() {
                *self = Self::default();
            }
        });
    }
}

fn browse(item: &mut Item, ui: &mut Ui) {
    let filter_id = ui.scope_id().with("orbital_filter");
    let mut filter: Filter = ui.data(|d| d.get_temp(filter_id)).unwrap_or_default();
    let old_filter = filter.clone();
    let mut index = item.view.orbital;
    if item.spins.iter().all(|s| !s.indices.is_empty()) {
        ui.horizontal(|ui| {
            ui.label("Spin");
            for (beta, text) in [(false, "Alpha"), (true, "Beta")] {
                if ui
                    .selectable_label(item.data.orbitals[index].beta == beta, text)
                    .clicked()
                {
                    index = item.spins[beta as usize].initial().unwrap();
                    filter = Filter::default();
                }
            }
        });
    }

    let w = &item.data;
    let spin = &item.spins[w.orbitals[index].beta as usize];
    let mut direction = 0;
    ui.horizontal_wrapped(|ui| {
        ui.label("MO");
        let mut n = spin.number(index);
        if ui
            .add(DragValue::new(&mut n).range(1..=spin.indices.len()))
            .on_hover_text("Orbital number within this spin set")
            .changed()
        {
            index = spin.indices[n - 1];
            filter = Filter::default();
        }
        if ui
            .button("◀")
            .on_hover_text("Previous matching orbital")
            .clicked()
        {
            direction = -1;
        }
        if ui
            .button("▶")
            .on_hover_text("Next matching orbital")
            .clicked()
        {
            direction = 1;
        }
        for (label, target) in [("HOMO", spin.homo), ("LUMO", spin.lumo)] {
            let Some(i) = target else { continue };

            let mut text = RichText::new(label);
            if index == i {
                text = text.color(COLOR_ACTIVE);
            }

            if ui.button(text).clicked() {
                index = i;
                filter = Filter::default();
                item.reveal = true;
            }
        }
        filter.menu(ui);
    });

    item.reveal |= filter != old_filter || index != item.view.orbital;
    let rows = filter.matches(w, spin);
    ui.data_mut(|d| d.insert_temp(filter_id, filter));
    item.view.orbital = index;
    let visible = match rows {
        Err(message) => {
            ui.colored_label(Color32::LIGHT_YELLOW, message);
            return;
        }
        Ok(rows) if rows.is_empty() => {
            ui.weak("No matching orbitals");
            return;
        }
        Ok(rows) => rows,
    };

    ui.monospace(format!(
        "{:>4}  {:<7} {:>10} {:>6}",
        "#", "Sym", "E (Eh)", "Occ"
    ));
    let height = ui.available_height().clamp(110., 380.);
    let rect = egui::Rect::from_min_size(ui.cursor().min, egui::vec2(ui.available_width(), height));
    if ui.rect_contains_pointer(rect) && !ui.ctx().text_edit_focused() {
        ui.input_mut(|input| {
            if input.consume_key(Modifiers::NONE, Key::ArrowUp) {
                direction = -1;
            }
            if input.consume_key(Modifiers::NONE, Key::ArrowDown) {
                direction = 1;
            }
        });
    }

    let mut selected = visible.binary_search(&index).ok();
    if direction != 0 {
        let last = visible.len() - 1;
        let next = match selected {
            Some(i) => i.saturating_add_signed(direction).min(last),
            None if direction < 0 => last,
            None => 0,
        };
        selected = Some(next);
        item.view.orbital = visible[next];
        item.reveal = true;
    }

    let row_height = ui.spacing().interact_size.y.max(
        ui.text_style_height(&egui::TextStyle::Monospace) + 2. * ui.spacing().button_padding.y,
    );
    let mut scroll = ScrollArea::vertical()
        .id_salt("orbitals")
        .auto_shrink([false, true])
        .max_height(height);
    if item.reveal {
        let y = selected.unwrap_or(0) as f32 * (row_height + ui.spacing().item_spacing.y);
        scroll = scroll.vertical_scroll_offset((y - (height - row_height) * 0.5).max(0.));
        item.reveal = false;
    }

    scroll.show_rows(ui, row_height, visible.len(), |ui, range| {
        for row in range {
            let i = visible[row];
            let o = &w.orbitals[i];
            let tag = if spin.homo == Some(i) {
                "HOMO"
            } else if spin.lumo == Some(i) {
                "LUMO"
            } else {
                ""
            };
            let label = format!(
                "{:>4}  {:<7.7} {:>10.5} {:>6.2}  {tag}",
                spin.number(i),
                o.symmetry,
                o.energy,
                o.occupation
            );
            if ui
                .selectable_label(item.view.orbital == i, RichText::new(label).monospace())
                .on_hover_text(format!(
                    "{}  {:.6} Eh  ({:.3} eV)\n↑ / ↓ to browse",
                    o.symmetry,
                    o.energy,
                    o.energy * HARTREE_TO_EV
                ))
                .clicked()
            {
                item.view.orbital = i;
            }
        }
    });
}

fn coefficients(item: &Item, ui: &mut Ui) {
    let w = &item.data;
    let i = item.view.orbital;
    let o = &w.orbitals[i];
    let tag = frontier_label(item.spin(), i).unwrap_or_default();
    ui.label(format!(
        "MO {} {tag}   {:.6} Eh ({:.3} eV)   Occupation {}",
        item.spin().number(i),
        o.energy,
        o.energy * HARTREE_TO_EV,
        number(o.occupation)
    ));
    ui.monospace(format!(
        "{:>5}  {:>16}    {}",
        "#", "Coefficient", "Atom · function"
    ));
    ScrollArea::vertical()
        .id_salt("coefficients")
        .max_height(150.)
        .show_rows(
            ui,
            ui.text_style_height(&egui::TextStyle::Monospace),
            w.labels.len(),
            |ui, rows| {
                for j in rows {
                    let c = if item.view.flip {
                        -o.coefficients[j]
                    } else {
                        o.coefficients[j]
                    };
                    ui.monospace(format!("{:>5}  {:>16.9e}    {}", j + 1, c, w.labels[j]));
                }
            },
        );
}

fn region_controls(item: &mut Item, ui: &mut Ui) {
    let region = &mut item.view.region;
    ui.horizontal_wrapped(|ui| {
        let mut level = region.resolution.max(1);
        let text = if region.resolution == 0 {
            format!("Custom spacing · {:.3} Å", region.spacing)
        } else {
            format!("Resolution · {:.3} Å", region.spacing)
        };
        if ui
            .add(Slider::new(&mut level, 1..=10).text(text))
            .on_hover_text("Finer levels use more points. Large grids use coarser spacing to fit.")
            .changed()
        {
            region.set_resolution(level);
        }
    });
    ui.collapsing("Sampling region", |ui| {
        egui::Grid::new("region").show(ui, |ui| {
            for h in ["Bounds (Å)", "X", "Y", "Z"] {
                ui.label(h);
            }
            ui.end_row();
            for (label, bounds) in [("Minimum", &mut region.low), ("Maximum", &mut region.high)] {
                ui.label(label);
                for b in bounds {
                    ui.add(DragValue::new(b).speed(0.1));
                }
                ui.end_row();
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Grid spacing (Å)");
            if ui
                .add(
                    DragValue::new(&mut region.spacing)
                        .speed(0.005)
                        .max_decimals(5),
                )
                .changed()
            {
                region.resolution = 0;
            }
            if let Ok(([x, y, z], _)) = region.dimensions() {
                ui.label(format!("{x} × {y} × {z}"));
            }
            if ui.button("Reset").clicked() {
                *region = Region::initial(&item.data);
            }
        });
    });
}

fn controls(item: &mut Item, volumes: &mut volume::Volumes, ui: &mut Ui) -> Option<usize> {
    let previous = item.view;
    let mut keep = None;
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut item.view.field, Field::Orbital, "Orbitals")
            .on_hover_text("Signed molecular orbital amplitude");
        ui.selectable_value(&mut item.view.field, Field::Density, "Electron density")
            .on_hover_text("Total density from the exported occupations");
        ui.add_enabled_ui(item.spin_density, |ui| {
            ui.selectable_value(&mut item.view.field, Field::Spin, "Spin density")
                .on_hover_text("Alpha density minus beta density")
        })
        .inner
        .on_disabled_hover_text("Requires separate spin sets or singly occupied orbitals.");
    });
    if previous.field != item.view.field {
        item.reveal = true;
    }

    item.series.controls(ui, &item.path, item.view.field);
    if item.series.changing() || item.series.playing {
        item.live = true;
        item.error = None;
    }

    let preview = volumes.preview(&item.path);
    if let Some(i) = preview {
        volumes.preview_controls(i, ui);
    }
    region_controls(item, ui);
    ui.collapsing("Calculation details", |ui| details(item, ui));
    if item.view.field == Field::Orbital {
        ui.collapsing("MO coefficients by basis function", |ui| {
            coefficients(item, ui)
        });
    }
    ui.separator();

    ui.horizontal_wrapped(|ui| {
        if let Err(error) = item.view.region.dimensions() {
            ui.colored_label(Color32::LIGHT_RED, error.to_string());
        } else if item.needs_preview() {
            ui.spinner();
            ui.label("Sampling grid…");
        } else if let Some(i) = preview && item.live {
            if ui.button("Keep as volume").on_hover_text(
                "Keep this grid as an independent volume. Select another orbital to compare them.").clicked()
            {
                keep = Some(i);
            }
            if item.view.field == Field::Orbital {
                ui.checkbox(&mut item.view.flip, "Invert phase")
                    .on_hover_text("Reverse the displayed sign. The saved Molden file stays unchanged.");
            }
            if !volumes.preview_ready(&item.path) {
                ui.spinner().on_hover_text("Building surface…");
            }
        } else if ui.button(RichText::new("Show surface").color(COLOR_ACTION)).clicked() {
            item.live = true;
            item.error = None;
        }
    });
    if let Some(error) = &item.error {
        ui.colored_label(Color32::LIGHT_RED, error);
    }

    if item.view.field == Field::Orbital {
        browse(item, ui);
    }

    if item.view.orbital != previous.orbital {
        item.view.flip = false;
        item.series.overlap = None;
    }
    if item.view != previous {
        item.live = true;
        item.error = None;
    }

    keep
}

/// Rows for open wavefunctions, like the molecule rows.
pub(in crate::ui) fn sidebar(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    ui: &mut Ui,
) {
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
            "{}\n\nView orbitals, electron density and spin density. \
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
            Id::unique(("wavefunction_drag", i)),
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

                let origin = item.origin.summary();
                if !origin.is_empty() {
                    ui.label(RichText::new(origin).color(color));
                }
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
        if let Some(index) = state.volumes.preview(&state.wavefunctions[i].path) {
            if state.volatile.mol_manip.mode.volume().is_some() {
                crate::mol_manip::end_transform(state, scene, false, redraw, updates);
            }
            volume::close(state, scene, index);
        }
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

/// Orbital viewers and their sampling jobs.
pub(in crate::ui) fn update(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    ctx: &Context,
) {
    for item in &mut state.wavefunctions {
        if !item.inspect {
            continue;
        }

        let mut open = true;
        let keep = egui::Window::new(format!("Molecular orbitals · {}", item.title()))
            .id(Id::unique(("orbitals", item.history_path())))
            .default_size([405., 585.])
            .min_width(340.)
            .open(&mut open)
            .show(ctx, |ui| controls(item, &mut state.volumes, ui))
            .and_then(|response| response.inner)
            .flatten();
        item.inspect = open;
        if let Some(i) = keep {
            state
                .volumes
                .keep_preview(i, &state.volatile.prefs_dir, ctx);
            item.stop_preview();
        }
    }

    wavefunction::update(state, scene, updates, ctx);
}
