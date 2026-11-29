//! Imported wavefunctions and on-demand sampling on a user-defined Cartesian grid.

#[cfg(feature = "cuda")]
pub(crate) mod gpu;

use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    thread,
};

use bio_files::molden::{
    BOHR_TO_ANGSTROM, Field as MolecularField, Grid, OrbitalField, RowScratch, Wavefunction,
    is_molden,
};
#[cfg(feature = "cuda")]
use cudarc::driver::CudaStream;
#[cfg(feature = "cuda")]
use dynamics::ComputationDevice;
use egui::{Context, DragValue, Ui};
use egui_file_dialog::DialogState;
use graphics::{EngineUpdates, Scene};
use lin_alg::f32::Vec3;
use rayon::prelude::*;

use crate::{
    file_io::FileDialogs,
    state::State,
    util::{handle_err, handle_success},
    volume::{
        self,
        cube::{Atom, Cube, Dataset, Kind},
    },
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    Density,
    Spin,
    Orbital,
}
impl Field {
    fn kind(self) -> Kind {
        match self {
            Self::Density => Kind::Density,
            Self::Spin => Kind::Spin,
            Self::Orbital => Kind::Orbital,
        }
    }
}
#[derive(Clone, Copy)]
struct Region {
    low: [f64; 3],
    high: [f64; 3],
    spacing: f64,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

impl Region {
    fn dimensions(self) -> io::Result<([usize; 3], usize)> {
        if !self.spacing.is_finite() || self.spacing <= 0. {
            return Err(invalid("Enter a positive grid spacing."));
        }
        let mut dims = [0; 3];
        for (i, n) in dims.iter_mut().enumerate() {
            let width = self.high[i] - self.low[i];
            if !width.is_finite() || width <= 0. {
                return Err(invalid("Each upper bound must exceed its lower bound."));
            }
            *n = ((width / self.spacing).ceil() as usize).saturating_add(1);
        }
        let count = dims
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&n| n <= 16_777_216)
            .ok_or_else(|| {
                invalid("Grid exceeds 16 million points. Increase spacing or reduce the region.")
            })?;
        Ok((dims, count))
    }
}

fn vec3(x: [f64; 3]) -> Vec3 {
    Vec3::new(x[0] as f32, x[1] as f32, x[2] as f32)
}

/// Where grids are sampled.
#[derive(Clone)]
enum Sampler {
    Cpu,
    #[cfg(feature = "cuda")]
    Gpu(Arc<CudaStream>, gpu::Kernels),
}

impl Sampler {
    fn new(state: &State) -> Self {
        #[cfg(feature = "cuda")]
        {
            let resources = state.computation_resources();
            if let (ComputationDevice::Gpu(stream), Some(kernels)) =
                (&resources.device, &resources.kernels_wavefunction)
            {
                return Self::Gpu(Arc::clone(stream), kernels.clone());
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = state;

        Self::Cpu
    }
}

fn sample_cpu(field: &OrbitalField, grid: Grid) -> Vec<f32> {
    let field = field.on_grid(grid);
    let nx = grid.dims[0];
    let mut values = vec![0.; grid.dims.iter().product()];
    values.par_chunks_mut(nx).enumerate().for_each_init(
        || (RowScratch::default(), vec![0.; nx]),
        |(scratch, row), (index, out)| {
            field.row(index, scratch, row);
            for (o, v) in out.iter_mut().zip(row.iter()) {
                *o = *v as f32;
            }
        },
    );

    values
}

fn sample(
    w: &Wavefunction,
    region: Region,
    field: Field,
    selected: usize,
    sampler: &Sampler,
) -> io::Result<Cube> {
    let (dims, _) = region.dimensions()?;
    let step: [f64; 3] =
        std::array::from_fn(|i| (region.high[i] - region.low[i]) / (dims[i] - 1) as f64);
    let evaluator = w.field(match field {
        Field::Density => MolecularField::ElectronDensity,
        Field::Spin => MolecularField::SpinDensity,
        Field::Orbital => MolecularField::Orbital(selected),
    })?;
    let grid = Grid {
        origin: region.low.map(|x| x / BOHR_TO_ANGSTROM),
        step: step.map(|x| x / BOHR_TO_ANGSTROM),
        dims,
    };

    let values = match sampler {
        Sampler::Cpu => sample_cpu(&evaluator, grid),
        #[cfg(feature = "cuda")]
        Sampler::Gpu(stream, kernels) => gpu::sample(stream, kernels, w, &evaluator, grid)
            .unwrap_or_else(|e| {
                eprintln!("GPU wavefunction sampling failed; using the CPU. Error: {e}");
                sample_cpu(&evaluator, grid)
            }),
    };

    let kind = field.kind();
    let cube = Cube {
        kind,
        dims,
        origin: vec3(region.low),
        axes: [
            vec3([step[0], 0., 0.]),
            vec3([0., step[1], 0.]),
            vec3([0., 0., step[2]]),
        ],
        atoms: w
            .atoms
            .iter()
            .map(|a| Atom {
                number: a.number,
                position: vec3(a.xyz.map(|x| x * BOHR_TO_ANGSTROM)),
            })
            .collect(),
        datasets: vec![Dataset {
            label: kind.label().into(),
            values,
        }],
    };
    cube.validate()?;
    Ok(cube)
}

pub(crate) struct Item {
    pub path: PathBuf,
    pub source: Arc<str>,
    data: Arc<Wavefunction>,
    inspect: bool,
    orbital: usize,
    region: Region,
    field: Field,
    pending: Option<mpsc::Receiver<io::Result<(String, Cube)>>>,
    error: Option<String>,
}

impl Item {
    pub fn load(path: &Path) -> io::Result<Self> {
        Self::new(path.into(), fs::read_to_string(path)?)
    }
    pub fn new(path: PathBuf, source: String) -> io::Result<Self> {
        let w = Wavefunction::parse(&source)?;
        let low = std::array::from_fn(|i| {
            w.atoms
                .iter()
                .map(|a| a.xyz[i] * BOHR_TO_ANGSTROM)
                .fold(f64::INFINITY, f64::min)
                - 3.
        });
        let high = std::array::from_fn(|i| {
            w.atoms
                .iter()
                .map(|a| a.xyz[i] * BOHR_TO_ANGSTROM)
                .fold(f64::NEG_INFINITY, f64::max)
                + 3.
        });
        Ok(Self {
            path,
            source: source.into(),
            data: Arc::new(w),
            inspect: false,
            orbital: 0,
            region: Region {
                low,
                high,
                spacing: 0.2,
            },
            field: Field::Density,
            pending: None,
            error: None,
        })
    }
    fn title(&self) -> String {
        let file = self.path.file_name().unwrap_or_default().to_string_lossy();
        let parent = self
            .path
            .parent()
            .and_then(Path::file_name)
            .unwrap_or_default()
            .to_string_lossy();
        format!("{parent} / {file}")
    }
    fn save_as(&self, dialogs: &mut FileDialogs) {
        let name = if self
            .path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("input"))
        {
            self.path.file_stem()
        } else {
            self.path.file_name()
        };
        let dialog = &mut dialogs.save_wavefunction;
        dialog.config_mut().default_file_name = name
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "orbitals.molden".into());
        dialogs.save_wavefunction_source = Some(Arc::clone(&self.source));
        dialog.save_file();
    }
    /// Returns true when the user asks for a plot.
    fn controls(&mut self, ui: &mut Ui) -> bool {
        let mut plot = false;
        let w = &self.data;
        ui.label(format!(
            "{} atoms · {} basis functions · {} orbitals",
            w.atoms.len(),
            w.labels.len(),
            w.orbitals.len()
        ));
        let mut number = self.orbital + 1;
        ui.horizontal(|ui| {
            ui.label("Orbital");
            ui.add(DragValue::new(&mut number).range(1..=w.orbitals.len()));
            self.orbital = number - 1;
            let o = &w.orbitals[self.orbital];
            ui.label(format!(
                "{}    E = {:.8} Eh    Occupation = {}",
                if o.beta { "Beta" } else { "Alpha" },
                o.energy,
                o.occupation
            ));
        });
        ui.strong("Atomic basis coefficients");
        egui::ScrollArea::vertical().max_height(190.).show_rows(
            ui,
            ui.text_style_height(&egui::TextStyle::Monospace),
            w.labels.len(),
            |ui, rows| {
                for i in rows {
                    ui.monospace(format!(
                        "{:>5}  {:>16.9e}    {}",
                        i + 1,
                        w.orbitals[self.orbital].coefficients[i],
                        w.labels[i]
                    ));
                }
            },
        );
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.label("Local plot");
            for (field, label) in [
                (Field::Density, "Total density"),
                (Field::Spin, "Spin density"),
                (Field::Orbital, "Selected orbital"),
            ] {
                ui.selectable_value(&mut self.field, field, label);
            }
        });
        ui.small("Density uses the exported orbital occupations.");
        egui::Grid::new("region").show(ui, |ui| {
            for h in ["Region (Å)", "X", "Y", "Z"] {
                ui.label(h);
            }
            ui.end_row();
            for (label, bounds) in [
                ("Minimum", &mut self.region.low),
                ("Maximum", &mut self.region.high),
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
                DragValue::new(&mut self.region.spacing)
                    .speed(0.01)
                    .max_decimals(5),
            );
            if let Ok(([x, y, z], _)) = self.region.dimensions() {
                ui.label(format!("{x} × {y} × {z}"));
            }
        });
        if self.pending.is_some() {
            ui.label("Sampling grid…");
        } else if ui.button("Plot in viewer").clicked() {
            match self.region.dimensions() {
                Err(e) => self.error = Some(e.to_string()),
                Ok(_) => {
                    self.error = None;
                    plot = true;
                }
            }
        }
        if let Some(error) = &self.error {
            ui.colored_label(egui::Color32::LIGHT_RED, error);
        }

        plot
    }

    fn plot(&mut self, sampler: Sampler, ctx: &Context) {
        let (tx, rx) = mpsc::channel();
        self.pending = Some(rx);
        let (w, region, field, orbital) = (
            Arc::clone(&self.data),
            self.region,
            self.field,
            self.orbital,
        );
        let name = if field == Field::Orbital {
            format!("Orbital {}", orbital + 1)
        } else {
            field.kind().label().into()
        };
        let ctx = ctx.clone();
        thread::spawn(move || {
            let _ = tx.send(sample(&w, region, field, orbital, &sampler).map(|cube| (name, cube)));
            ctx.request_repaint();
        });
    }
}

pub(crate) fn open(state: &mut State, path: &Path) -> io::Result<()> {
    if let Some(item) = state.wavefunctions.iter_mut().find(|i| i.path == path) {
        item.inspect = true;
        return Ok(());
    }
    let mut item = Item::load(path)?;
    state.update_history(
        path,
        crate::prefs::OpenType::Wavefunction,
        Some(item.title()),
    );
    item.inspect = true;
    state.wavefunctions.push(item);
    Ok(())
}

pub(crate) fn sidebar(state: &mut State, ui: &mut Ui) {
    let items = &mut state.wavefunctions;
    let dialogs = &mut state.volatile.dialogs;
    let mut closed = None;
    if items.is_empty() {
        return;
    }
    ui.strong("Wavefunctions");
    items.retain_mut(|item| {
        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), ui.spacing().interact_size.y),
            egui::Layout::right_to_left(egui::Align::Center),
            |ui| {
                let close = ui
                    .small_button("×")
                    .on_hover_text("Close wavefunction")
                    .clicked();
                if close {
                    closed = Some(item.path.clone());
                }
                if ui.small_button("Save As…").clicked() {
                    item.save_as(dialogs);
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    if ui
                        .add(egui::Button::selectable(item.inspect, item.title()).truncate())
                        .on_hover_text(item.path.display().to_string())
                        .clicked()
                    {
                        item.inspect = true;
                    }
                });
                !close
            },
        )
        .inner
    });
    if let Some(path) = closed {
        for history in &mut state.to_save.open_history {
            if history.type_ == crate::prefs::OpenType::Wavefunction && history.path == path {
                history.last_session = false;
            }
        }
        state.update_save_prefs();
    }
}

pub(crate) fn update_save_dialog(state: &mut State, ctx: &Context) {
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
    let result = if is_molden(&path) {
        fs::write(&path, source.as_bytes())
    } else {
        Err(invalid("Use a .molden or .molden.input file name."))
    };
    match result {
        Ok(()) => handle_success(
            &mut state.ui,
            format!("Saved wavefunction: {}", path.display()),
        ),
        Err(error) => handle_err(&mut state.ui, format!("Error saving wavefunction: {error}")),
    }
}

pub(crate) fn update(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    ctx: &Context,
) {
    let mut plots = Vec::new();
    let mut requests = Vec::new();
    for (index, item) in state.wavefunctions.iter_mut().enumerate() {
        if item.inspect {
            let mut open = true;
            let plot = egui::Window::new(format!("Orbital coefficients · {}", item.title()))
                .id(egui::Id::new(("orbitals", &item.path)))
                .open(&mut open)
                .show(ctx, |ui| item.controls(ui))
                .and_then(|response| response.inner)
                .unwrap_or(false);
            item.inspect = open;
            if plot {
                requests.push(index);
            }
        }
        if let Some(rx) = &item.pending {
            match rx.try_recv() {
                Ok(Ok((name, cube))) => {
                    plots.push((
                        item.path.with_file_name(format!(
                            "{} · {name}.grid",
                            item.path.file_stem().unwrap_or_default().to_string_lossy()
                        )),
                        cube,
                    ));
                    item.pending = None;
                }
                Ok(Err(error)) => {
                    item.error = Some(error.to_string());
                    item.pending = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    item.error = Some("Sampling worker stopped".into());
                    item.pending = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
    }
    if !requests.is_empty() {
        let sampler = Sampler::new(state);
        for index in requests {
            state.wavefunctions[index].plot(sampler.clone(), ctx);
        }
    }
    for (name, cube) in plots {
        volume::show_sampled(state, scene, updates, name, cube);
    }
}
