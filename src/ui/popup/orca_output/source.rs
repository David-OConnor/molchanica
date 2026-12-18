//! Section navigation and full-file search.

use std::{
    sync::Arc,
    thread::{self, JoinHandle},
    time::Duration,
};

use bio_files::orca::output::index::Output;
use egui::{
    Button, Color32, DragValue, FocusDirection, Key, Label, Modifiers, RichText, ScrollArea,
    TextEdit, TextStyle, Ui,
};
use regex::RegexBuilder;

use crate::ui::{COLOR_ACTION, COLOR_HIGHLIGHT};

#[derive(Default)]
pub(super) struct Source {
    section: usize,
    filter: String,
    filtered: Vec<usize>,
    line: usize,
    center: bool,
    query: String,
    search: Option<JoinHandle<Vec<usize>>>,
    hits: Option<Vec<usize>>,
    hit: usize,
}

impl Source {
    pub(super) fn jump(&mut self, out: &Output, line: usize) {
        self.line = line;
        self.section = out.section_at(line);
        self.center = true;
        if !self.filter.is_empty() && self.filtered.binary_search(&self.section).is_err() {
            self.filter.clear();
        }
    }

    pub(super) fn arrow_keys(&mut self, ui: &Ui, out: &Output) {
        let delta = ui.input_mut(|input| {
            if !input.modifiers.is_none() {
                return 0;
            }

            let mut presses = |key| input.count_and_consume_key(Modifiers::NONE, key) as isize;

            presses(Key::ArrowRight) + presses(Key::ArrowDown)
                - presses(Key::ArrowLeft)
                - presses(Key::ArrowUp)
        });

        if delta != 0 {
            ui.memory_mut(|mem| mem.move_focus(FocusDirection::None));
            self.move_section(out, delta);
        }
    }

    fn move_section(&mut self, out: &Output, delta: isize) {
        let next = self
            .section
            .saturating_add_signed(delta)
            .min(out.sections.len() - 1);

        if next != self.section {
            self.jump(out, out.sections[next].lines.start);
        }
    }

    pub(super) fn show(&mut self, ui: &mut Ui, out: &Arc<Output>) -> bool {
        let mut back = false;
        ui.horizontal_wrapped(|ui| {
            back = ui.button("< Back").clicked();
            self.find(ui, out);
            ui.separator();
            let mut number = self.line + 1;
            ui.label("Line");
            if ui
                .add(DragValue::new(&mut number).range(1..=out.line_count()))
                .changed()
            {
                self.jump(out, number - 1);
            }
        });

        ui.horizontal_top(|ui| {
            let left = (ui.available_width() * 0.28).clamp(195., 330.);
            ui.vertical(|ui| {
                ui.set_width(left);
                self.sections(ui, out);
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.set_width(ui.available_width());
                self.raw(ui, out);
            });
        });

        self.center = false;

        back
    }

    fn find(&mut self, ui: &mut Ui, out: &Arc<Output>) {
        if self.search.as_ref().is_some_and(JoinHandle::is_finished) {
            let hits = self.search.take().unwrap().join().unwrap_or_default();
            if let Some(&line) = hits.first() {
                self.jump(out, line);
            }

            self.hits = Some(hits);
            self.hit = 0;
        }

        let field = ui.add(
            TextEdit::singleline(&mut self.query)
                .desired_width(170.)
                .hint_text("Find in whole file"),
        );
        if field.changed() {
            self.hits = None;
            self.search = None;
        }

        let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if (ui.button("Find").clicked() || enter) && !self.query.is_empty() && self.search.is_none()
        {
            let text = Arc::clone(out);
            let pattern = regex::escape(&self.query);
            self.search = Some(thread::spawn(move || {
                let Ok(re) = RegexBuilder::new(&pattern).case_insensitive(true).build() else {
                    return Vec::new();
                };

                text.raw(0..text.line_count())
                    .lines()
                    .enumerate()
                    .filter_map(|(i, line)| re.is_match(line).then_some(i))
                    .collect()
            }));
        }

        if self.search.is_some() {
            ui.spinner();
            ui.ctx().request_repaint_after(Duration::from_millis(80));
        } else if let Some(hits) = &self.hits {
            if hits.is_empty() {
                ui.weak("No matches");
                return;
            }

            let len = hits.len();
            ui.label(format!("{} / {len}", self.hit + 1));
            let prev = ui.small_button("Previous").clicked();
            let next = ui.small_button("Next").clicked();
            if prev || next {
                self.hit = if prev {
                    (self.hit + len - 1) % len
                } else {
                    (self.hit + 1) % len
                };
                self.jump(out, hits[self.hit]);
            }
        }
    }

    fn sections(&mut self, ui: &mut Ui, out: &Output) {
        let changed = ui
            .add(
                TextEdit::singleline(&mut self.filter)
                    .desired_width(f32::INFINITY)
                    .hint_text("Filter sections"),
            )
            .changed();
        if changed {
            let query = self.filter.to_ascii_lowercase();
            self.filtered = out
                .sections
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.title.to_ascii_lowercase().contains(&query).then_some(i))
                .collect();
        }

        let all = self.filter.is_empty();
        let len = if all {
            out.sections.len()
        } else {
            self.filtered.len()
        };
        ui.weak(format!("{len} sections"));
        let height = ui.spacing().interact_size.y;
        let mut list = ScrollArea::vertical()
            .id_salt("sections")
            .auto_shrink([false, false]);
        if self.center || changed {
            let index = if all {
                self.section
            } else {
                self.filtered.binary_search(&self.section).unwrap_or(0)
            };
            let y = index as f32 * (height + ui.spacing().item_spacing.y);
            list = list.vertical_scroll_offset((y - ui.available_height() * 0.4).max(0.));
        }

        list.show_rows(ui, height, len, |ui, rows| {
            for i in rows {
                let index = if all { i } else { self.filtered[i] };
                let s = &out.sections[index];
                let text = format!("{}   {}", s.lines.start + 1, s.title);
                let button = Button::selectable(index == self.section, &text).truncate();
                if ui
                    .add_sized([ui.available_width(), height], button)
                    .on_hover_text(text)
                    .clicked()
                {
                    self.jump(out, s.lines.start);
                }
            }
        });
    }

    fn raw(&mut self, ui: &mut Ui, out: &Output) {
        ui.horizontal(|ui| {
            if ui
                .add_enabled(self.section > 0, Button::new("◀"))
                .on_hover_text("Previous section (Left or Up)")
                .clicked()
            {
                self.move_section(out, -1);
            }
            if ui
                .add_enabled(self.section + 1 < out.sections.len(), Button::new("▶"))
                .on_hover_text("Next section (Right or Down)")
                .clicked()
            {
                self.move_section(out, 1);
            }

            let s = &out.sections[self.section];
            if ui.button("Copy section").clicked() {
                ui.ctx().copy_text(out.raw(s.lines.clone()).to_owned());
            }
            ui.weak(format!("Lines {}–{}", s.lines.start + 1, s.lines.end));
        });

        let section = &out.sections[self.section];
        let end = out
            .steps
            .partition_point(|step| out.section_at(step.line) <= self.section);
        let title = match out.steps[..end].last() {
            Some(step) => format!("{}   ·   {}", super::step_name(step), section.title),
            None => section.title.clone(),
        };
        ui.add(Label::new(RichText::new(&title).strong().color(COLOR_HIGHLIGHT)).truncate())
            .on_hover_text(title);
        ui.spacing_mut().item_spacing.y = 1.;
        let height = ui.text_style_height(&TextStyle::Monospace);
        let mut area = ScrollArea::both()
            .id_salt("raw")
            .auto_shrink([false, false]);
        if self.center {
            let y =
                (self.line - section.lines.start) as f32 * (height + ui.spacing().item_spacing.y);
            area = area.scroll_offset(egui::vec2(0., (y - 3. * height).max(0.)));
        }

        area.show_rows(ui, height, section.lines.len(), |ui, rows| {
            for i in rows {
                let n = section.lines.start + i;
                let mut text = RichText::new(format!("{:>7}   {}", n + 1, out.line(n))).monospace();
                if n == self.line {
                    text = text
                        .color(COLOR_ACTION)
                        .background_color(ui.visuals().selection.bg_fill);
                } else if self
                    .hits
                    .as_ref()
                    .is_some_and(|hits| hits.binary_search(&n).is_ok())
                {
                    text = text.color(COLOR_ACTION);
                } else if out.diagnostics.binary_search(&n).is_ok() {
                    text = text.color(Color32::LIGHT_RED);
                }

                ui.add(Label::new(text).extend().selectable(true));
            }
        });
    }
}
