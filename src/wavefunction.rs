//! Imported wavefunctions and on-demand sampling on a user-defined Cartesian grid.

#[cfg(feature = "cuda")]
pub(crate) mod gpu;
mod origin;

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
use egui::Context;
use graphics::{EngineUpdates, Scene};
use lin_alg::f32::Vec3;
pub(crate) use origin::Origin;
use rayon::prelude::*;

use crate::{
    prefs::{OpenHistory, OpenType},
    state::State,
    volume::{
        self,
        cube::{Atom, Cube, Dataset, Kind},
    },
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Field {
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
pub(crate) struct Region {
    pub low: [f64; 3],
    pub high: [f64; 3],
    pub spacing: f64,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

impl Region {
    pub fn dimensions(self) -> io::Result<([usize; 3], usize)> {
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

/// Under the prefs folder. Holds sampled grids, each in its own folder, so they reopen next
/// session.
const GRIDS_DIR: &str = "orbital_grids";

/// A sampled grid, and where it was written.
struct Plot {
    path: PathBuf,
    cube: Cube,
    name: String,
    saved: io::Result<()>,
}

/// Replaces characters file names can't hold.
fn file_label(text: &str) -> String {
    let label: String = text
        .chars()
        .map(|c| {
            if c.is_control() || r#"<>:"/\|?*"#.contains(c) {
                '-'
            } else {
                c
            }
        })
        .take(80)
        .collect();

    label.trim().to_owned()
}

pub(crate) struct Item {
    pub path: PathBuf,
    /// E.g. the molecule it was computed for. Shown instead of the file name.
    pub name: Option<String>,
    pub origin: Origin,
    pub source: Arc<str>,
    pub data: Arc<Wavefunction>,
    /// Whether this is the active one, inspected in its own window.
    pub inspect: bool,
    pub orbital: usize,
    pub region: Region,
    pub field: Field,
    pending: Option<mpsc::Receiver<io::Result<Plot>>>,
    pub error: Option<String>,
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
            origin: Origin::read(&path, &source),
            path,
            name: None,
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

    pub fn title(&self) -> String {
        match &self.name {
            Some(name) => format!("{name} orbitals"),
            None => self.file_title(),
        }
    }

    /// From the file's name and folder.
    fn file_title(&self) -> String {
        let file = self.path.file_name().unwrap_or_default().to_string_lossy();
        let parent = self
            .path
            .parent()
            .and_then(Path::file_name)
            .unwrap_or_default()
            .to_string_lossy();
        format!("{parent} / {file}")
    }

    /// Whether a grid is being sampled.
    pub fn sampling(&self) -> bool {
        self.pending.is_some()
    }

    /// Samples a grid, and writes it under `grids_dir`.
    fn plot(&mut self, sampler: Sampler, grids_dir: &Path, ctx: &Context) {
        let (tx, rx) = mpsc::channel();
        self.pending = Some(rx);
        let (w, region, field, orbital) = (
            Arc::clone(&self.data),
            self.region,
            self.field,
            self.orbital,
        );

        let field_name = match field {
            Field::Density => "elec density".to_owned(),
            Field::Spin => "spin density".to_owned(),
            Field::Orbital => format!("orbital {}", orbital + 1),
        };
        let label = match &self.name {
            Some(name) => name.clone(),
            None => self
                .path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        };
        let name = format!("{label} {field_name}");
        let dir = grids_dir.join(format!("{:016x}", rand::random::<u64>()));
        let path = dir.join(format!("{}.cube", file_label(&name)));

        let ctx = ctx.clone();
        thread::spawn(move || {
            let plot = sample(&w, region, field, orbital, &sampler).map(|cube| {
                let saved = fs::create_dir_all(&dir).and_then(|_| cube.save(&path, &name));
                Plot {
                    path,
                    cube,
                    name,
                    saved,
                }
            });

            let _ = tx.send(plot);
            ctx.request_repaint();
        });
    }
}

/// Makes one wavefunction the active one, inspected in its window, or none.
pub(crate) fn select(items: &mut [Item], index: Option<usize>) {
    for (i, item) in items.iter_mut().enumerate() {
        item.inspect = index == Some(i);
    }
}

/// `name`: e.g. the molecule it was computed for. Defaults to the name it had when last open.
/// `inspect`: make it the active one, and show its orbital coefficients.
pub(crate) fn open(
    state: &mut State,
    path: &Path,
    name: Option<String>,
    inspect: bool,
) -> io::Result<usize> {
    if let Some(i) = state.wavefunctions.iter().position(|i| i.path == path) {
        if name.is_some() {
            state.wavefunctions[i].name = name;
        }
        if inspect {
            select(&mut state.wavefunctions, Some(i));
        }

        return Ok(i);
    }

    let mut item = Item::load(path)?;
    item.name = name.or_else(|| {
        let history = state
            .to_save
            .open_history
            .iter()
            .find(|h| h.type_ == OpenType::Wavefunction && h.path == path)?;

        restored_name(&item, history)
    });

    let ident = item.name.clone().unwrap_or_else(|| item.file_title());
    state.update_history(path, OpenType::Wavefunction, Some(ident));
    state.wavefunctions.push(item);

    let i = state.wavefunctions.len() - 1;
    if inspect {
        select(&mut state.wavefunctions, Some(i));
    }

    Ok(i)
}

/// The name a wavefunction had in its history entry, if not its file title.
pub(crate) fn restored_name(item: &Item, history: &OpenHistory) -> Option<String> {
    history
        .ident
        .clone()
        .filter(|name| *name != item.file_title())
}

/// Closes a wavefunction, and stops it reopening next session.
pub(crate) fn close(state: &mut State, index: usize) {
    let path = state.wavefunctions.remove(index).path;

    for history in &mut state.to_save.open_history {
        if history.type_ == OpenType::Wavefunction && history.path == path {
            history.last_session = false;
        }
    }
    state.update_save_prefs();
}

/// Writes a wavefunction's Molden source.
pub(crate) fn save(path: &Path, source: &str) -> io::Result<()> {
    if !is_molden(path) {
        return Err(invalid("Use a .molden or .molden.input file name."));
    }

    fs::write(path, source)
}

/// Starts sampling grids for these wavefunctions.
pub(crate) fn start_plots(state: &mut State, indices: &[usize], ctx: &Context) {
    if indices.is_empty() {
        return;
    }

    let sampler = Sampler::new(state);
    let grids_dir = state.volatile.prefs_dir.join(GRIDS_DIR);
    for &i in indices {
        state.wavefunctions[i].plot(sampler.clone(), &grids_dir, ctx);
    }
}

/// Removes sampled grids no history entry refers to.
pub(crate) fn cleanup_grids(prefs_dir: &Path, referenced: &[PathBuf]) -> io::Result<()> {
    let entries = match fs::read_dir(prefs_dir.join(GRIDS_DIR)) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };

    for entry in entries {
        let dir = entry?.path();
        if dir.is_dir() && !referenced.iter().any(|path| path.starts_with(&dir)) {
            fs::remove_dir_all(dir)?;
        }
    }

    Ok(())
}

/// Shows grids that finished sampling.
pub(crate) fn receive_plots(state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates) {
    let mut plots = Vec::new();
    for item in &mut state.wavefunctions {
        let Some(rx) = &item.pending else {
            continue;
        };

        match rx.try_recv() {
            Ok(Ok(plot)) => {
                if let Err(error) = &plot.saved {
                    item.error = Some(format!(
                        "Couldn't save the grid, so it won't reopen next session: {error}"
                    ));
                }
                plots.push(plot);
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

    for plot in plots {
        let saved = plot.saved.is_ok();
        volume::show_sampled(
            state, scene, updates, plot.path, plot.cube, plot.name, saved,
        );
    }
}
