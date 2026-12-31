//! Imported wavefunctions and on-demand sampling on a user-defined Cartesian grid.

#[cfg(feature = "cuda")]
pub(crate) mod gpu;
mod origin;
mod series;

use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    thread,
};

use bincode::{Decode, Encode};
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

#[derive(Clone, Copy, PartialEq, Eq, Encode, Decode, serde::Serialize, serde::Deserialize)]
pub(crate) enum Field {
    Density,
    Spin,
    Orbital,
}

impl Field {
    pub fn kind(self) -> Kind {
        match self {
            Self::Density => Kind::Density,
            Self::Spin => Kind::Spin,
            Self::Orbital => Kind::Orbital,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize)]
pub(crate) struct Region {
    pub low: [f64; 3],
    pub high: [f64; 3],
    pub spacing: f64,
    pub resolution: usize,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

impl Region {
    const SPACING: [f64; 10] = [0.40, 0.30, 0.25, 0.20, 0.15, 0.12, 0.09, 0.07, 0.05, 0.04];

    pub fn initial(w: &Wavefunction) -> Self {
        let mut region = Self::around(w, Self::SPACING[6]);
        region.set_resolution(7);

        region
    }

    pub fn around(w: &Wavefunction, spacing: f64) -> Self {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for atom in &w.atoms {
            for (i, x) in atom.xyz.iter().enumerate() {
                let x = x * BOHR_TO_ANGSTROM;
                low[i] = low[i].min(x - 3.);
                high[i] = high[i].max(x + 3.);
            }
        }

        Self {
            low,
            high,
            spacing,
            resolution: 0,
        }
    }

    pub fn set_resolution(&mut self, level: usize) {
        self.resolution = level;
        self.spacing = Self::SPACING[level - 1];

        // Reserve the largest grids for explicit high-resolution requests.
        self.fit(2_000_000 << level.saturating_sub(7));
    }

    fn fit(&mut self, budget: usize) {
        if (0..3).any(|i| self.high[i] <= self.low[i]) {
            return;
        }

        while self.spacing < 1000. && !matches!(self.dimensions(), Ok((_, n)) if n <= budget) {
            self.spacing *= 1.15;
        }
    }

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

            *n = ((width / self.spacing).ceil() as usize)
                .saturating_add(1)
                .max(2);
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

/// File indices in one spin channel.
pub(crate) struct SpinSet {
    pub indices: Vec<usize>,
    pub homo: Option<usize>,
    pub lumo: Option<usize>,
}

pub(crate) const OCCUPIED: f64 = 1e-6;

impl SpinSet {
    fn new(w: &Wavefunction, beta: bool) -> Self {
        let indices: Vec<_> = (0..w.orbitals.len())
            .filter(|&i| w.orbitals[i].beta == beta)
            .collect();
        let energy = |&a: &usize, &b: &usize| w.orbitals[a].energy.total_cmp(&w.orbitals[b].energy);
        let homo = indices
            .iter()
            .copied()
            .filter(|&i| w.orbitals[i].occupation > OCCUPIED)
            .max_by(energy);
        let lumo = indices
            .iter()
            .copied()
            .filter(|&i| w.orbitals[i].occupation <= OCCUPIED)
            .min_by(energy);

        Self {
            indices,
            homo,
            lumo,
        }
    }

    pub fn initial(&self) -> Option<usize> {
        self.homo.or(self.lumo)
    }

    pub fn number(&self, i: usize) -> usize {
        self.indices.binary_search(&i).unwrap() + 1
    }
}

#[derive(Clone, Copy, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize)]
pub(crate) struct Request {
    pub region: Region,
    pub field: Field,
    pub orbital: usize,
    pub flip: bool,
}

struct Sample {
    cube: Cube,
    frame: Option<Box<Item>>,
}

struct Job {
    request: Request,
    frame: usize,
    result: mpsc::Receiver<io::Result<Sample>>,
}

type QuickVolumes = Vec<Result<(String, Cube), String>>;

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
    pub spins: [SpinSet; 2],
    pub spin_density: bool,
    pub view: Request,
    pub series: series::Series,
    pub reveal: bool,
    pub live: bool,
    pub displayed: Option<Request>,
    pending: Option<Job>,
    quick: Option<mpsc::Receiver<QuickVolumes>>,
    pub error: Option<String>,
}

impl Item {
    pub fn load(path: &Path) -> io::Result<Self> {
        Self::new(path.into(), fs::read_to_string(path)?)
    }

    pub fn new(path: PathBuf, source: String) -> io::Result<Self> {
        let w = Wavefunction::parse(&source)?;
        let spins = [SpinSet::new(&w, false), SpinSet::new(&w, true)];
        let orbital = spins[0].initial().or_else(|| spins[1].initial()).unwrap();
        let spin_density = w
            .field(MolecularField::SpinDensity)
            .is_ok_and(|f| !f.orbitals().is_empty());
        let region = Region::initial(&w);

        Ok(Self {
            origin: Origin::read(&path, &source),
            path,
            name: None,
            source: source.into(),
            data: Arc::new(w),
            inspect: false,
            spins,
            spin_density,
            view: Request {
                orbital,
                region,
                field: Field::Orbital,
                flip: false,
            },
            series: Default::default(),
            reveal: true,
            live: false,
            displayed: None,
            pending: None,
            quick: None,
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

    pub fn history_path(&self) -> &Path {
        self.series.original.as_deref().unwrap_or(&self.path)
    }

    pub fn spin(&self) -> &SpinSet {
        &self.spins[self.data.orbitals[self.view.orbital].beta as usize]
    }

    fn label(&self, request: Request) -> String {
        let label = self.name.clone().unwrap_or_else(|| {
            self.path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        });
        let field = match request.field {
            Field::Density => "elec density".to_owned(),
            Field::Spin => "spin density".to_owned(),
            Field::Orbital => {
                let beta = self.data.orbitals[request.orbital].beta;
                let spin = if self.spins[1].indices.is_empty() {
                    ""
                } else if beta {
                    "β "
                } else {
                    "α "
                };
                let n = self.spins[beta as usize].number(request.orbital);

                format!("{spin}orbital {n}")
            }
        };

        format!("{label} {field}")
    }

    pub fn needs_preview(&self) -> bool {
        self.live && (self.displayed != Some(self.view) || self.series.changing())
    }

    fn adopt_frame(&mut self, next: Item, index: usize) {
        self.series.current = index;
        self.series.overlap = next.series.overlap;
        self.path = next.path;
        self.data = next.data;
        self.source = next.source;
        self.origin = next.origin;
        self.view = next.view;
        self.spins = next.spins;
        self.spin_density = next.spin_density;
        self.reveal = true;
    }

    pub fn stop_preview(&mut self) {
        self.live = false;
        self.series.pause();
        self.pending = None;
        self.displayed = None;
        self.error = None;
    }

    fn sample_preview(&self, sampler: Sampler, ctx: &Context) -> Job {
        let request = self.view;
        let w = Arc::clone(&self.data);
        let ctx = ctx.clone();
        let (tx, result) = mpsc::channel();
        let frame = self.series.target;
        let path = self
            .series
            .changing()
            .then(|| self.series.files[frame].clone());
        let track = self.series.track;

        thread::spawn(move || {
            let compute = || {
                let frame = path
                    .map(|path| series::load(&path, &w, request, track, &sampler))
                    .transpose()?;
                let (w, view) = match &frame {
                    Some(item) => (&item.data, item.view),
                    None => (&w, request),
                };
                let mut cube = sample(w, view.region, view.field, view.orbital, &sampler)?;
                if view.flip && view.field == Field::Orbital {
                    for value in &mut cube.datasets[0].values {
                        *value = -*value;
                    }
                }

                Ok(Sample { cube, frame })
            };

            let _ = tx.send(compute());
            ctx.request_repaint();
        });

        Job {
            request,
            frame,
            result,
        }
    }
}

/// Makes one wavefunction the active one, inspected in its window, or none.
pub(crate) fn select(items: &mut [Item], index: Option<usize>) {
    for (i, item) in items.iter_mut().enumerate() {
        item.inspect = index == Some(i);
        if item.inspect {
            item.live = true;
            item.reveal = true;
        }
    }
}

/// `name`: e.g. the molecule it was computed for. Defaults to the name it had when last open.
/// `inspect` opens the orbital viewer.
pub(crate) fn open(
    state: &mut State,
    path: &Path,
    name: Option<String>,
    inspect: bool,
) -> io::Result<usize> {
    if let Some(i) = state
        .wavefunctions
        .iter()
        .position(|i| i.path == path || (inspect && i.history_path() == path))
    {
        let item = &mut state.wavefunctions[i];
        if item.path != path {
            item.series.pause();
            item.series.target = item.series.files.iter().position(|p| p == path).unwrap();
        }

        if name.is_some() {
            item.name = name;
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
    let item = state.wavefunctions.remove(index);
    let path = item.history_path();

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

/// Sample the three independent volumes from one g-xTB run.
pub(crate) fn start_quick_orbitals(state: &mut State, i: usize, ctx: &Context) {
    let sampler = Sampler::new(state);
    let item = &mut state.wavefunctions[i];
    let density = Request {
        region: Region::around(&item.data, 0.2),
        field: Field::Density,
        flip: false,
        ..item.view
    };
    let mut requests = vec![(item.label(density), density)];

    let spin = item.spin();
    for (label, orbital) in [("HOMO", spin.homo), ("LUMO", spin.lumo)] {
        let Some(orbital) = orbital else {
            crate::util::handle_err(&mut state.ui, format!("No {label} in {}", item.title()));
            continue;
        };

        let request = Request {
            field: Field::Orbital,
            orbital,
            ..density
        };
        requests.push((format!("{label} · {}", item.label(request)), request));
    }

    let w = Arc::clone(&item.data);
    let ctx = ctx.clone();
    let (tx, rx) = mpsc::channel();
    item.quick = Some(rx);

    thread::spawn(move || {
        let volumes = requests
            .into_iter()
            .map(|(name, request)| {
                let grid = sample(&w, request.region, request.field, request.orbital, &sampler)
                    .map_err(|error| format!("{name}: {error}"))?;

                Ok((name, grid))
            })
            .collect();
        let _ = tx.send(volumes);
        ctx.request_repaint();
    });
}

pub(crate) fn grid_path(prefs_dir: &Path, name: &str) -> PathBuf {
    prefs_dir
        .join(GRIDS_DIR)
        .join(format!("{:016x}", rand::random::<u64>()))
        .join(format!("{}.cube", file_label(name)))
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

fn receive(job: &mut Option<Job>) -> Option<(Request, usize, io::Result<Sample>)> {
    let result = match job.as_ref()?.result.try_recv() {
        Ok(result) => result,
        Err(mpsc::TryRecvError::Disconnected) => Err(invalid("Sampling worker stopped")),
        Err(mpsc::TryRecvError::Empty) => return None,
    };

    let job = job.take()?;

    Some((job.request, job.frame, result))
}

fn receive_quick(job: &mut Option<mpsc::Receiver<QuickVolumes>>) -> QuickVolumes {
    let Some(rx) = job else {
        return Vec::new();
    };

    let volumes = match rx.try_recv() {
        Ok(volumes) => volumes,
        Err(mpsc::TryRecvError::Disconnected) => vec![Err("Sampling worker stopped".into())],
        Err(mpsc::TryRecvError::Empty) => return Vec::new(),
    };
    *job = None;

    volumes
}

/// Run at most one preview job per wavefunction. Skip superseded selections.
pub(crate) fn update(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    ctx: &Context,
) {
    let mut ready = Vec::new();
    let mut start = Vec::new();
    for (i, item) in state.wavefunctions.iter_mut().enumerate() {
        for result in receive_quick(&mut item.quick) {
            match result {
                Ok((name, grid)) => ready.push((None, name, grid)),
                Err(error) => crate::util::handle_err(&mut state.ui, error),
            }
        }

        let mut updated = false;
        if let Some((request, target, result)) = receive(&mut item.pending)
            && item.live
            && request == item.view
            && item.series.target == target
        {
            match result {
                Ok(sample) => {
                    if let Some(next) = sample.frame {
                        if let Some(i) = state.volumes.preview(&item.path) {
                            state.volumes.change_source(i, &next.path);
                        }
                        item.adopt_frame(*next, target);
                    }
                    item.reveal |= item.displayed.is_none();
                    item.displayed = Some(item.view);
                    updated = true;
                    ready.push((Some(item.path.clone()), item.label(item.view), sample.cube));
                }
                Err(error) => {
                    item.error = Some(error.to_string());
                    item.series.pause();
                    item.live = false;
                }
            }
        }

        if !item.inspect {
            item.series.playing = false;
        }

        if !updated
            && item.series.playing
            && !item.needs_preview()
            && state.volumes.preview_ready(&item.path)
        {
            item.series.advance(ctx);
        }

        if item.needs_preview() && item.pending.is_none() && item.view.region.dimensions().is_ok() {
            start.push(i);
        }
    }

    for (path, name, grid) in ready {
        volume::show_sampled(state, scene, updates, ctx, path, grid, name);
        ctx.request_repaint();
    }

    for i in start {
        let item = &state.wavefunctions[i];
        if item.series.changing()
            && state.wavefunctions.iter().enumerate().any(|(j, other)| {
                let path = &item.series.files[item.series.target];

                j != i && (other.path == *path || other.history_path() == path)
            })
        {
            let item = &mut state.wavefunctions[i];
            item.series.pause();
            item.error = Some("That frame is already open in another viewer.".into());
            continue;
        }

        let sampler = Sampler::new(state);
        let item = &mut state.wavefunctions[i];
        item.pending = Some(item.sample_preview(sampler, ctx));
    }
}
