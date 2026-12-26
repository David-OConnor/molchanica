//! Numbered Molden frames and optional orbital matching.

use std::{
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bio_files::molden::Wavefunction;
use egui::{Context, Slider, Ui};

use super::{Field, Item, Region, Request, Sampler, invalid, sample};

#[derive(Default)]
pub(crate) struct Series {
    pub(super) original: Option<PathBuf>,
    pub(super) files: Vec<PathBuf>,
    pub(super) current: usize,
    pub(super) target: usize,
    pub(crate) playing: bool,
    pub(super) track: bool,
    pub overlap: Option<f64>,
    last: Option<Instant>,
    error: Option<String>,
}

/// Match the last number in the name, keeping the prefix and suffix fixed.
fn pattern(path: &Path) -> Option<(&str, &str, usize)> {
    let name = path.file_name()?.to_str()?;
    let end = name.rfind(|c: char| c.is_ascii_digit())? + 1;
    let start = name[..end]
        .trim_end_matches(|c: char| c.is_ascii_digit())
        .len();
    let number = name[start..end].parse().ok()?;

    Some((&name[..start], &name[end..], number))
}

impl Series {
    fn find(&mut self, path: &Path) -> io::Result<()> {
        let (prefix, suffix, _) =
            pattern(path).ok_or_else(|| invalid("Expected a numbered file."))?;
        let mut files = Vec::new();
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        for entry in fs::read_dir(parent)? {
            let file = entry?.path();
            if let Some((before, after, number)) = pattern(&file)
                && before == prefix
                && after == suffix
                && file.is_file()
            {
                files.push((number, file));
            }
        }
        files.sort();
        if files.len() < 2 {
            return Err(invalid("No other numbered frames found."));
        }

        self.current = files
            .iter()
            .position(|(_, file)| file.file_name() == path.file_name())
            .ok_or_else(|| invalid("Current frame missing on disk."))?;
        files[self.current].1 = path.to_owned();
        self.original = Some(path.to_owned());
        self.target = self.current;
        self.files = files.into_iter().map(|(_, path)| path).collect();

        Ok(())
    }

    pub fn changing(&self) -> bool {
        self.current != self.target
    }

    pub(super) fn pause(&mut self) {
        self.playing = false;
        self.target = self.current;
    }

    pub(super) fn advance(&mut self, ctx: &Context) {
        let delay = Duration::from_millis(350);
        if let Some(last) = self.last
            && last.elapsed() < delay
        {
            ctx.request_repaint_after(delay.saturating_sub(last.elapsed()));
            return;
        }

        self.target = (self.current + 1) % self.files.len();
        self.last = Some(Instant::now());
    }

    pub fn controls(&mut self, ui: &mut Ui, path: &Path, field: Field) {
        if pattern(path).is_none() {
            return;
        }

        if self.files.is_empty() {
            if ui
                .small_button("Browse numbered frames")
                .on_hover_text("Find matching Molden files in this folder.")
                .clicked()
            {
                self.error = self.find(path).err().map(|e| e.to_string());
            }
            if let Some(error) = &self.error {
                ui.weak(error);
            }

            return;
        }

        ui.horizontal_wrapped(|ui| {
            if ui.button(if self.playing { "Pause" } else { "Play" }).clicked() {
                self.playing = !self.playing;
                self.last = None;
            }

            let mut frame = self.target + 1;
            if ui.add(Slider::new(&mut frame, 1..=self.files.len()).text("Frame")).changed() {
                self.playing = false;
                self.target = frame - 1;
            }
            if field == Field::Orbital {
                ui.checkbox(&mut self.track, "Track MO").on_hover_text(
                    "Match within four orbitals of the same spin by sampled overlap and align the phase.");
                if self.track && let Some(score) = self.overlap {
                    let text = format!("|overlap| {score:.3}");
                    if score < 0.5 {
                        ui.colored_label(egui::Color32::LIGHT_YELLOW, text)
                            .on_hover_text("Weak match. Check the selected orbital.");
                    } else {
                        ui.small(text);
                    }
                }
            }
        });
    }
}

/// Match in real space, so basis centers can move. Use one common, coarse grid.
fn closest(
    w: &Wavefunction,
    next: &Item,
    view: Request,
    sampler: &Sampler,
) -> io::Result<(usize, f64)> {
    let mut region = Region::around(w, 0.25);
    let other = Region::around(&next.data, 0.25);
    for i in 0..3 {
        region.low[i] = region.low[i].min(other.low[i]);
        region.high[i] = region.high[i].max(other.high[i]);
    }
    region.fit(180_000);

    let reference = sample(w, region, Field::Orbital, view.orbital, sampler)?;
    let values = &reference.datasets[0].values;
    let norm = values.iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
    let spin = next.spin();
    let center = spin.number(next.view.orbital) - 1;
    let mut best = (next.view.orbital, 0_f64);

    for &i in &spin.indices[center.saturating_sub(4)..(center + 5).min(spin.indices.len())] {
        let candidate = sample(&next.data, region, Field::Orbital, i, sampler)?;
        let (mut dot, mut length) = (0., 0.);
        for (&x, &y) in values.iter().zip(&candidate.datasets[0].values) {
            dot += x as f64 * y as f64;
            length += (y as f64).powi(2);
        }

        let overlap = dot / (norm * length).sqrt();
        if overlap.abs() > best.1.abs() {
            best = (i, overlap);
        }
    }

    if best.1.abs() < 1e-6 {
        return Err(invalid(
            "No clear orbital match. Step to a closer frame or turn off tracking.",
        ));
    }

    Ok(best)
}

pub(super) fn load(
    path: &Path,
    w: &Wavefunction,
    view: Request,
    track: bool,
    sampler: &Sampler,
) -> io::Result<Box<Item>> {
    let mut next = Box::new(Item::load(path)?);
    if !w
        .atoms
        .iter()
        .map(|a| a.number)
        .eq(next.data.atoms.iter().map(|a| a.number))
    {
        return Err(invalid("Frame has different atoms or atom order."));
    }

    if view.field == Field::Spin && !next.spin_density {
        return Err(invalid("This frame has no spin density."));
    }

    let mut region = view.region;
    let bounds = Region::around(w, region.spacing);
    if region.low == bounds.low && region.high == bounds.high {
        region = Region::around(&next.data, region.spacing);
        if view.region.resolution != 0 {
            region.set_resolution(view.region.resolution);
        }
    }
    next.view.region = region;
    next.view.field = view.field;
    next.view.flip = view.flip;
    if view.field == Field::Orbital {
        let beta = w.orbitals[view.orbital].beta;
        let n = w.orbitals[..view.orbital]
            .iter()
            .filter(|o| o.beta == beta)
            .count();
        next.view.orbital = *next.spins[beta as usize]
            .indices
            .get(n)
            .ok_or_else(|| invalid("Orbital unavailable in this frame."))?;

        if track {
            let (index, overlap) = closest(w, &next, view, sampler)?;
            next.view.orbital = index;
            next.view.flip = view.flip ^ (overlap < 0.);
            next.series.overlap = Some(overlap.abs());
        }
    }

    Ok(next)
}
