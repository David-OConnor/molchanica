//! Volumetric fields and their molecular geometry.

pub(crate) mod cube;
mod wire;

use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        mpsc::{self, TryRecvError},
    },
    thread,
};

use bincode::{Decode, Encode};
use bio_files::{AtomGeneric, bond_inference::create_bonds};
pub(crate) use cube::is_cube;
use cube::{Cube, Kind};
use egui::{Color32, ComboBox, Context, DragValue, Id, RichText, Slider, SliderClamping, Ui};
use graphics::{EngineUpdates, Entity, EntityUpdate, Mesh, Scene, UP_VEC, Vertex};
use lin_alg::f32::{Quaternion, Vec3};
use mcubes::{MarchingCubes, MeshSide};
use na_seq::Element;

use crate::{
    cam::{VIEW_DIR_FRONT, cam_look_at_outside},
    drawing::{EntityClass, append_translucent_mesh, atoms_bonds::BOND_RADIUS_BASE},
    mol_manip::{self, RigidTransform, transform_peptide_mesh},
    prefs::{OpenHistory, OpenType},
    render::{MESH_BOND, MESH_SPHERE_MEDRES, MESH_VOLUME, MESH_VOLUME_APART, set_flashlight},
    selection::{
        Selection,
        pick::{PickRay, PickScore},
    },
    state::{OperatingMode, State},
    ui::{
        misc::{active_color, opacity_slider},
        sidebar::mol_picker::{RowInfo, RowPart, picker_row, row_drop},
    },
    util::{RedrawFlags, clear_mol_entity_indices, handle_err, orbit_center},
    wavefunction,
};

const DENSITY: [u8; 3] = [85, 200, 208];
const POSITIVE: [u8; 3] = [66, 145, 250];
const NEGATIVE: [u8; 3] = [240, 85, 89];
const NEUTRAL: [u8; 3] = [242, 242, 242];
pub(crate) const TYPE_COLOR: Color32 = Color32::from_rgb(85, 200, 208);

/// Marks the entities of the volume drawn apart, to update them in place.
const ID_APART: u32 = 1;

#[derive(Clone, Decode, Encode, serde::Serialize, serde::Deserialize)]
pub(crate) struct SavedVolume {
    pub(crate) path: PathBuf,
    // Shared so meshing threads can take cheap snapshots.
    grid: Arc<Cube>,
    potential: Option<Arc<Cube>>,
    dataset: usize,
    contour: f32,
    opacity: f32,
    potential_range: f32,
    visible: bool,
    show_atoms: bool,
}

impl SavedVolume {
    pub fn load(path: &Path) -> io::Result<Self> {
        let source = Cube::load(path)?;
        let sibling_density = (source.kind == Kind::Potential && source.datasets.len() == 1)
            .then(|| matching_density(path, &source))
            .flatten();
        let (grid, potential) = match sibling_density {
            Some(density) => (density, Some(source)),
            None => (source, None),
        };
        Ok(Self::from_grid(path, grid, potential))
    }

    fn from_grid(path: &Path, grid: Cube, potential: Option<Cube>) -> Self {
        let contour = default_contour(grid.kind, contour_peak(&grid, 0));

        Self {
            path: path.to_owned(),
            grid: Arc::new(grid),
            potential: potential.map(Arc::new),
            dataset: 0,
            contour,
            opacity: 0.68,
            potential_range: 0.05,
            visible: true,
            show_atoms: true,
        }
    }

    fn label(&self) -> &'static str {
        if self.potential.is_some() {
            "ESP on electron density"
        } else {
            self.grid.kind.label()
        }
    }

    fn name(&self) -> String {
        self.path
            .file_stem()
            .unwrap_or(self.path.as_os_str())
            .to_string_lossy()
            .into_owned()
    }

    fn validate(&self) -> io::Result<()> {
        self.grid.validate()?;
        if let Some(potential) = &self.potential {
            potential.validate()?;
            if potential.kind != Kind::Potential || !self.grid.matches_grid(potential) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Cube density and potential grids differ",
                ));
            }
        }
        if self.dataset >= self.grid.datasets.len()
            || !self.contour.is_finite()
            || self.contour <= 0.
            || !self.potential_range.is_finite()
            || self.potential_range <= 0.
            || !(0.0..=1.0).contains(&self.opacity)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid Cube display settings",
            ));
        }

        Ok(())
    }

    fn bounds(&self) -> (Vec3, f32) {
        let grid = &self.grid;
        if grid.atoms.is_empty() {
            let edges = grid
                .axes
                .iter()
                .zip(grid.dims)
                .map(|(axis, size)| *axis * (size - 1) as f32);
            let (offset, lengths) = edges.fold((Vec3::new_zero(), 0.), |(sum, len), v| {
                (sum + v, len + v.magnitude())
            });

            return (grid.origin + offset * 0.5, lengths * 0.5);
        }

        let center = grid
            .atoms
            .iter()
            .fold(Vec3::new_zero(), |sum, atom| sum + atom.position)
            / grid.atoms.len() as f32;
        let radius = grid
            .atoms
            .iter()
            .map(|atom| (atom.position - center).magnitude())
            .fold(0., f32::max);

        (center, radius + 1.8)
    }
}

/// Moves and rotates the grids and atoms.
fn place_view(view: &mut SavedVolume, t: RigidTransform) {
    let place = |cube: &mut Cube| {
        cube.origin = t.transform_point(cube.origin);
        for axis in &mut cube.axes {
            *axis = t.rotation.rotate_vec(*axis);
        }
        for atom in &mut cube.atoms {
            atom.position = t.transform_point(atom.position);
        }
    };

    place(Arc::make_mut(&mut view.grid));
    if let Some(potential) = &mut view.potential {
        place(Arc::make_mut(potential));
    }
}

fn matching_density(path: &Path, potential: &Cube) -> Option<Cube> {
    let folder = path.parent()?;
    for name in ["Dt.cube", "electron-density.cube", "input.eldens.cube"] {
        if let Ok(density) = Cube::load(&folder.join(name))
            && density.kind == Kind::Density
            && density.datasets.len() == 1
            && density.matches_grid(potential)
        {
            return Some(density);
        }
    }

    None
}

fn contour_peak(grid: &Cube, dataset: usize) -> f32 {
    grid.datasets[dataset]
        .values
        .iter()
        .map(|v| v.abs())
        .fold(0., f32::max)
}

fn default_contour(kind: Kind, peak: f32) -> f32 {
    let recommended = match kind {
        Kind::Density => 0.001,
        Kind::Orbital | Kind::Potential => 0.03,
        Kind::Spin | Kind::Scalar => 0.005,
    };
    if peak > 0. && peak <= recommended {
        return (peak * 0.25).max(f32::MIN_POSITIVE);
    }

    recommended
}

#[derive(Clone, Copy, Decode, Encode, PartialEq, serde::Serialize, serde::Deserialize)]
struct SurfaceStyle {
    visible: bool,
    positive: [u8; 3],
    negative: [u8; 3],
    mesh: bool,
    sticks: bool,
    spacing: f32,
    width: f32,
}

#[derive(Decode, Encode, serde::Serialize, serde::Deserialize)]
pub(crate) struct SavedSurface {
    style: SurfaceStyle,
    preview: Option<(wavefunction::Request, Quaternion, Vec3)>,
}

impl SurfaceStyle {
    fn new(kind: Kind) -> Self {
        Self {
            visible: true,
            positive: if kind == Kind::Density {
                DENSITY
            } else {
                POSITIVE
            },
            negative: NEGATIVE,
            mesh: false,
            sticks: false,
            spacing: 0.14,
            width: 0.023,
        }
    }
}

fn preview_contour(kind: Kind, peak: f32) -> f32 {
    let iso = match kind {
        Kind::Orbital => 0.07,
        Kind::Density => 0.05,
        Kind::Spin => 0.01,
        _ => return default_contour(kind, peak),
    };

    if peak > 0. && peak <= iso {
        peak * 0.25
    } else {
        iso
    }
}

struct Volume {
    style: SurfaceStyle,
    saving: Option<mpsc::Receiver<io::Result<()>>>,
    view: SavedVolume,
    /// E.g. the molecule it was computed for. Shown instead of the file name.
    name: Option<String>,
    /// The latest finished surface, drawn until a newer one replaces it.
    mesh: Option<Mesh>,
    /// Settings changed since the current mesh or job started.
    stale: bool,
    job: Option<mpsc::Receiver<Mesh>>,
    atoms: Vec<Entity>,
    contour_peak: f32,
    /// Identifies the volume in edit history, as indices shift.
    id: u64,
    /// Moves and rotations since opening.
    placement: RigidTransform,
    /// The part of `placement` applied to the geometry, mesh, and atoms. The rest is drawn as an
    /// entity transform, so dragging doesn't rebuild the mesh.
    baked: RigidTransform,
}

impl Volume {
    fn new(view: SavedVolume, name: Option<String>, id: u64) -> Self {
        let atoms = atom_entities(&view.grid, false);
        let contour_peak = contour_peak(&view.grid, view.dataset);

        Self {
            style: SurfaceStyle::new(view.grid.kind),
            saving: None,
            view,
            name,
            mesh: None,
            stale: true,
            job: None,
            atoms,
            contour_peak,
            id,
            placement: RigidTransform::default(),
            baked: RigidTransform::default(),
        }
    }

    fn keep(&mut self, prefs_dir: &Path, ctx: &Context) {
        let name = self.name();
        let path = wavefunction::grid_path(prefs_dir, &name);
        self.view.path = path.clone();
        let grid = Arc::clone(&self.view.grid);
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        self.saving = Some(rx);

        thread::spawn(move || {
            let result =
                fs::create_dir_all(path.parent().unwrap()).and_then(|_| grid.save(&path, &name));
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }

    fn name(&self) -> String {
        self.name.clone().unwrap_or_else(|| self.view.name())
    }

    fn unbaked(&self) -> RigidTransform {
        if self.placement == self.baked {
            return RigidTransform::default();
        }

        self.placement.relative_to(self.baked)
    }

    /// Center and radius, as drawn.
    fn bounds(&self) -> (Vec3, f32) {
        let (center, radius) = self.view.bounds();

        (self.unbaked().transform_point(center), radius)
    }

    /// Applies moves and rotations to the geometry, mesh, and atoms.
    fn bake(&mut self) {
        if self.placement == self.baked {
            return;
        }

        let t = self.unbaked();
        place_view(&mut self.view, t);

        if let Some(mesh) = &mut self.mesh {
            transform_peptide_mesh(mesh, t);
        }
        for entity in &mut self.atoms {
            entity.position = t.transform_point(entity.position);
            entity.orientation = t.rotation * entity.orientation;
        }

        // A surface being meshed has the old geometry.
        if self.job.take().is_some() {
            self.stale = true;
        }

        self.baked = self.placement;
    }

    /// Where the cursor ray meets the drawn surface, atoms, or bonds.
    fn pick(&self, ray: &PickRay) -> Option<PickScore> {
        let t = self.unbaked();
        let mut best = PickScore::NONE;

        if self.view.show_atoms {
            for entity in &self.atoms {
                let center = t.transform_point(entity.position);

                let score = match entity.scale_partial {
                    // Half-bonds: unit-length cylinders along Y, centered on the entity.
                    Some(scale) if entity.mesh == MESH_BOND => {
                        let axis = (t.rotation * entity.orientation).rotate_vec(UP_VEC);
                        let half = axis * (scale.y * 0.5);

                        ray.capsule(center - half, center + half, BOND_RADIUS_BASE * scale.x)
                    }
                    _ => ray.sphere(center, entity.scale),
                };

                if let Some(score) = score
                    && score < best
                {
                    best = score;
                }
            }
        }

        // The mesh is stored without the unbaked transform; bring the ray to it instead.
        if let Some(mesh) = &self.mesh
            && self.style.visible
            && self.view.opacity > 0.
        {
            let inv = t.rotation.inverse();
            let origin = inv.rotate_vec(ray.origin - t.translation);
            let dir = inv.rotate_vec(ray.dir);

            if let Some(depth) = mesh_hit(mesh, origin, dir, ray.len) {
                let score = PickScore { miss_px: 0., depth };
                if score < best {
                    best = score;
                }
            }
        }

        (best != PickScore::NONE).then_some(best)
    }

    /// Collect a finished surface, and start meshing if settings changed. Returns true when a
    /// new surface is ready. One job runs at a time; the latest settings win.
    fn update_mesh(&mut self, ctx: &Context) -> bool {
        let mut ready = false;
        if let Some(job) = &self.job {
            match job.try_recv() {
                Ok(mesh) => {
                    self.job = None;
                    if !self.stale {
                        self.mesh = Some(mesh);
                        ready = true;
                    }
                }
                Err(TryRecvError::Disconnected) => self.job = None,
                Err(TryRecvError::Empty) => {}
            }
        }

        if self.stale && self.job.is_none() && self.style.visible {
            self.stale = false;
            let (tx, rx) = mpsc::channel();
            let view = self.view.clone();
            let style = self.style;
            let ctx = ctx.clone();
            thread::spawn(move || {
                let _ = tx.send(surface(&view, style));
                ctx.request_repaint();
            });
            self.job = Some(rx);
        }

        ready
    }
}

#[derive(Default)]
pub(crate) struct Volumes {
    items: Vec<Volume>,
    pub active: Option<usize>,
    dirty: bool,
    drawn: bool,
    next_id: u64,
    /// The volume being moved or rotated, drawn apart from the others.
    apart: Option<usize>,
    /// A placement changed; entity transforms need updating.
    moved: bool,
}

impl Volumes {
    /// Live previews use the source path. Kept volumes have their own Cube paths.
    pub fn preview(&self, path: &Path) -> Option<usize> {
        self.items.iter().position(|v| v.view.path == path)
    }

    pub fn change_source(&mut self, i: usize, path: &Path) {
        self.items[i].view.path = path.to_owned();
    }

    pub fn preview_ready(&self, path: &Path) -> bool {
        self.preview(path).is_some_and(|i| {
            let v = &self.items[i];

            !v.view.visible || !v.style.visible || (!v.stale && v.job.is_none())
        })
    }

    pub fn preview_controls(&mut self, i: usize, ui: &mut Ui) {
        let volume = &mut self.items[i];
        if !volume.view.visible {
            if ui.button("Show hidden volume").clicked() {
                volume.view.visible = true;
                self.dirty = true;
            }

            return;
        }

        let (update, remesh) = settings_ui(volume, ui);
        self.dirty |= update;
        volume.stale |= remesh;
    }

    pub fn keep_preview(&mut self, i: usize, prefs_dir: &Path, ctx: &Context) {
        self.items[i].bake();
        self.items[i].keep(prefs_dir, ctx);
        self.dirty = true;
    }

    pub fn push(&mut self, volume: SavedVolume, name: Option<String>) -> usize {
        self.items.push(Volume::new(volume, name, self.next_id));
        self.next_id += 1;
        self.dirty = true;

        self.items.len() - 1
    }

    /// Edit-history key, center, and placement.
    pub fn placement(&self, i: usize) -> Option<(String, Vec3, RigidTransform)> {
        let volume = self.items.get(i)?;

        Some((volume.id.to_string(), volume.bounds().0, volume.placement))
    }

    /// Returns false if `key` no longer identifies volume `i`.
    pub fn set_placement(&mut self, i: usize, key: &str, placement: RigidTransform) -> bool {
        let Some(volume) = self.items.get_mut(i).filter(|v| v.id.to_string() == key) else {
            return false;
        };

        volume.placement = placement;
        self.moved = true;

        true
    }

    pub fn center(&self, i: usize) -> Option<Vec3> {
        self.items.get(i).map(|volume| volume.bounds().0)
    }

    /// Moves volume `i` so its center is at `posit`.
    pub fn move_to(&mut self, i: usize, posit: Vec3) {
        let Some(volume) = self.items.get_mut(i) else {
            return;
        };

        volume.placement.translation += posit - volume.bounds().0;
        self.moved = true;
    }

    /// Moves volume `from` before or after volume `to`.
    fn reorder(&mut self, from: usize, to: usize, after: bool) {
        let len = self.items.len();
        if from == to || from >= len || to >= len {
            return;
        }

        let active_id = self.active.map(|i| self.items[i].id);

        let volume = self.items.remove(from);
        let to = if from < to { to - 1 } else { to };
        self.items.insert(to + after as usize, volume);

        self.active = active_id.and_then(|id| self.items.iter().position(|v| v.id == id));
    }

    /// Includes moves not yet applied to the geometry.
    pub fn saved(&self) -> impl Iterator<Item = SavedVolume> {
        self.items.iter().map(|volume| {
            let mut view = volume.view.clone();
            if volume.placement != volume.baked {
                place_view(&mut view, volume.unbaked());
            }

            view
        })
    }

    /// Display names, in order. See [`Volume::name`].
    pub fn names(&self) -> Vec<Option<String>> {
        self.items
            .iter()
            .map(|volume| volume.name.clone())
            .collect()
    }

    pub fn titles(&self) -> impl Iterator<Item = String> + '_ {
        self.items.iter().map(Volume::name)
    }

    pub fn surfaces(&self, items: &[wavefunction::Item]) -> Vec<SavedSurface> {
        if self
            .items
            .iter()
            .all(|v| v.style == SurfaceStyle::new(v.view.grid.kind) && is_cube(&v.view.path))
        {
            return Vec::new();
        }

        self.items
            .iter()
            .map(|v| {
                let preview = items
                    .iter()
                    .find(|w| w.path == v.view.path)
                    .and_then(|w| w.displayed)
                    .map(|request| (request, v.placement.rotation, v.placement.translation));

                SavedSurface {
                    style: v.style,
                    preview,
                }
            })
            .collect()
    }

    pub fn restore_surfaces(
        &mut self,
        surfaces: Vec<SavedSurface>,
        items: &mut [wavefunction::Item],
    ) -> io::Result<()> {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid volume surface settings",
            )
        };
        if self.items.len() != surfaces.len() {
            return Err(invalid());
        }

        for (v, surface) in self.items.iter_mut().zip(surfaces) {
            let style = surface.style;
            if !(0.06..=0.5).contains(&style.spacing) || !(0.004..=0.08).contains(&style.width) {
                return Err(invalid());
            }

            v.style = style;
            if style.sticks {
                v.atoms = atom_entities(&v.view.grid, true);
            }
            let Some((request, rotation, translation)) = surface.preview else {
                continue;
            };
            let item = items
                .iter_mut()
                .find(|w| w.path == v.view.path)
                .ok_or_else(invalid)?;
            if request.orbital >= item.data.orbitals.len()
                || request.region.resolution > 10
                || request.region.dimensions()?.0 != v.view.grid.dims
                || request.field.kind() != v.view.grid.kind
                || !rotation.magnitude().is_finite()
                || (rotation.magnitude() - 1.).abs() > 1e-3
                || !translation.magnitude().is_finite()
            {
                return Err(invalid());
            }

            v.placement = RigidTransform {
                rotation,
                translation,
            };
            v.baked = v.placement;
            item.view = request;
            item.displayed = Some(request);
            item.live = true;
        }

        Ok(())
    }

    /// `names` may be shorter than `views`.
    pub fn restore(
        views: Vec<SavedVolume>,
        names: Vec<Option<String>>,
        active: Option<usize>,
    ) -> io::Result<Self> {
        for view in &views {
            view.validate()?;
        }

        let mut volumes = Self::default();
        let mut names = names.into_iter();
        for view in views {
            volumes.push(view, names.next().flatten());
        }
        volumes.active = active.filter(|&i| i < volumes.items.len());

        Ok(volumes)
    }

    /// The visible volume nearest the front under the cursor.
    pub fn pick(&self, ray: &PickRay) -> Option<(usize, PickScore)> {
        let mut best: Option<(usize, PickScore)> = None;

        for (i, volume) in self.items.iter().enumerate() {
            if !volume.view.visible {
                continue;
            }

            if let Some(score) = volume.pick(ray)
                && best.is_none_or(|(_, b)| score < b)
            {
                best = Some((i, score));
            }
        }

        best
    }

    pub fn active_center(&self) -> Option<Vec3> {
        self.active_bounds().map(|(center, _)| center)
    }

    pub fn active_bounds(&self) -> Option<(Vec3, f32)> {
        self.items.get(self.active?).map(Volume::bounds)
    }

    pub fn visible_positions(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.items.iter().filter(|v| v.view.visible).flat_map(|v| {
            let (center, radius) = v.bounds();
            let x = Vec3::new(radius, 0., 0.);
            let y = Vec3::new(0., radius, 0.);
            let z = Vec3::new(0., 0., radius);

            [
                center,
                center + x,
                center - x,
                center + y,
                center - y,
                center + z,
                center - z,
            ]
        })
    }
}

/// The name a volume had in its history entry, if not its file name.
pub(crate) fn restored_name(view: &SavedVolume, history: &OpenHistory) -> Option<String> {
    history.ident.clone().filter(|name| *name != view.name())
}

/// `name`: e.g. the molecule it was computed for. Defaults to the name it had when last open.
pub(crate) fn open(
    state: &mut State,
    path: &Path,
    name: Option<String>,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
) -> io::Result<()> {
    let index = match state
        .volumes
        .items
        .iter()
        .position(|volume| volume.view.path == path)
    {
        Some(index) => {
            let volume = &mut state.volumes.items[index];
            volume.view.visible = true;
            if name.is_some() {
                volume.name = name;
            }
            state.volumes.dirty = true;

            index
        }
        None => {
            let view = SavedVolume::load(path)?;
            let name = name.or_else(|| {
                let history = state
                    .to_save
                    .open_history
                    .iter()
                    .find(|h| h.type_ == OpenType::Cube && h.path == path)?;

                restored_name(&view, history)
            });

            state.volumes.push(view, name)
        }
    };

    let name = state.volumes.items[index].name();
    state.update_history(path, OpenType::Cube, Some(name));
    focus(state, scene, updates, index);

    Ok(())
}

/// Replace the live volume in place, keeping the camera and any rigid transform.
pub(crate) fn show_sampled(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    ctx: &Context,
    source: Option<PathBuf>,
    grid: Cube,
    name: String,
) {
    let path = source.as_deref().unwrap_or(Path::new(""));
    let mut view = SavedVolume::from_grid(path, grid, None);

    if let Some(i) = source.as_ref().and_then(|p| state.volumes.preview(p)) {
        let v = &mut state.volumes.items[i];
        if v.baked != RigidTransform::default() {
            place_view(&mut view, v.baked);
        }

        v.contour_peak = contour_peak(&view.grid, 0);
        if v.view.grid.kind != view.grid.kind {
            v.view.contour = preview_contour(view.grid.kind, v.contour_peak);
        }

        if !v.view.grid.matches_atoms(&view.grid) {
            v.atoms = atom_entities(&view.grid, v.style.sticks);
        }
        v.view.grid = view.grid;
        v.name = Some(name);
        v.mesh = None;
        v.stale = true;
        state.volumes.dirty = true;

        return;
    }

    let i = state.volumes.push(view, Some(name));
    let v = &mut state.volumes.items[i];
    if source.is_some() {
        v.view.contour = preview_contour(v.view.grid.kind, v.contour_peak);
        v.view.opacity = 1.;
        v.style.positive = [10, 44, 218];
        v.style.negative = [193, 15, 15];
        v.style.sticks = true;
        v.atoms = atom_entities(&v.view.grid, true);
    } else {
        v.keep(&state.volatile.prefs_dir, ctx);
    }

    focus(state, scene, updates, i);
}

fn receive_saves(state: &mut State) {
    let mut saved = Vec::new();
    for volume in &mut state.volumes.items {
        let Some(job) = &volume.saving else {
            continue;
        };

        match job.try_recv() {
            Ok(Ok(())) => saved.push((volume.view.path.clone(), volume.name())),
            Ok(Err(error)) => handle_err(&mut state.ui, format!("Couldn't save volume: {error}")),
            Err(TryRecvError::Empty) => continue,
            Err(TryRecvError::Disconnected) => {
                handle_err(&mut state.ui, "Grid writer stopped".into())
            }
        }
        volume.saving = None;
    }

    for (path, name) in saved {
        state.update_history(&path, OpenType::Cube, Some(name));
    }
}

/// Makes a volume the active one, and orbits around it.
pub(crate) fn select(state: &mut State, scene: &mut Scene, index: usize) {
    state.volumes.active = Some(index);
    state.volatile.active_mol = None;
    state.volatile.active_seq = None;
    state.volatile.orbit_center = None;
    state.ui.selection = Selection::None;
    state.ui.seq_selection.clear();

    if let Some(center) = scene.input_settings.control_scheme.orbit_center_mut() {
        *center = orbit_center(state);
    }
}

/// Selects a volume, and frames it.
pub(crate) fn show_and_focus(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    index: usize,
) {
    state.volumes.items[index].view.visible = true;
    state.volumes.dirty = true;
    focus(state, scene, updates, index);
}

fn focus(state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates, index: usize) {
    let (center, radius) = state.volumes.items[index].bounds();
    select(state, scene, index);

    state.ui.cam_snapshot = None;
    let distance = crate::cam::frame_dist(&scene.camera, radius);
    cam_look_at_outside(scene, center, center + VIEW_DIR_FRONT, distance);

    crate::cam::set_fog(state, &mut scene.camera);
    set_flashlight(scene);
    updates.camera = true;
    updates.lighting = true;
}

pub(crate) fn close(state: &mut State, scene: &mut Scene, index: usize) {
    let path = state.volumes.items.remove(index).view.path;
    if let Some(item) = state
        .wavefunctions
        .iter_mut()
        .find(|item| item.path == path)
    {
        item.stop_preview();
    }

    state.volumes.dirty = true;
    for history in &mut state.to_save.open_history {
        if history.type_ == OpenType::Cube && history.path == path {
            history.last_session = false;
        }
    }
    state.volumes.active = match state.volumes.active {
        Some(active) if active == index => None,
        Some(active) if active > index => Some(active - 1),
        active => active,
    };
    crate::util::reset_orbit_center(state, scene);
    state.update_save_prefs();
}

/// The drag-and-drop payload of a volume map row being rearranged.
struct DraggedVolume(usize);

/// Rows for open volume maps, like the molecule rows.
pub(crate) fn sidebar(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    ui: &mut Ui,
) {
    if state.volumes.items.is_empty() {
        return;
    }
    if state.volatile.active_mol.is_some() || state.volatile.active_seq.is_some() {
        state.volumes.active = None;
    }

    // Applied after the loop; avoids borrow errors, and index shifts while iterating.
    let mut select_index = None;
    let mut cam_index = None;
    let mut close_index = None;
    let mut dropped = None;
    let mut changed = false;

    let volumes = &mut state.volumes;
    for (i, volume) in volumes.items.iter_mut().enumerate() {
        let active = volumes.active == Some(i);
        let name = volume.name();
        let help = format!(
            "{}\n\nMake this volume map the active / selected one. Middle click to close it.",
            volume.view.path.display()
        );

        let info = RowInfo {
            active,
            type_letter: 'V',
            type_color: TYPE_COLOR,
            type_name: volume.view.label(),
            name: &name,
            help: &help,
            close_help: "Close this volume map.",
        };

        let drag = (
            Id::unique(("volume_drag", i)),
            DraggedVolume(i),
            "Drag up or down to rearrange volume maps.",
        );

        let row = ui.push_id(("volume", i), |ui| {
            picker_row(ui, info, drag, |ui, part| match part {
                RowPart::Buttons => {
                    let vis_text = if volume.view.visible {
                        "Visible"
                    } else {
                        "Hidden"
                    };

                    if ui
                        .button(RichText::new("👁").color(active_color(volume.view.visible)))
                        .on_hover_text(format!("{vis_text}. Click to show or hide."))
                        .clicked()
                    {
                        volume.view.visible = !volume.view.visible;
                        changed = true;
                    }

                    if ui
                        .button("Cam")
                        .on_hover_text("Move camera near this volume map, looking at it.")
                        .clicked()
                    {
                        cam_index = Some(i);
                    }
                }
                RowPart::Body => {
                    if active {
                        let (update, remesh) = settings_ui(volume, ui);
                        changed |= update;
                        volume.stale |= remesh;
                    }
                }
            })
        });
        let (row, clicks) = row.inner;

        if clicks.select {
            select_index = Some(i);
        }
        if clicks.close {
            close_index = Some(i);
        }

        if let Some((dragged, after)) = row_drop::<DraggedVolume>(ui, &row) {
            dropped = Some((dragged.0, i, after));
        }
    }

    state.volumes.dirty |= changed;

    // Closing or rearranging shifts the indices that manipulation uses.
    if (close_index.is_some() || dropped.is_some())
        && state.volatile.mol_manip.mode.volume().is_some()
    {
        mol_manip::end_transform(state, scene, false, redraw, updates);
    }

    // Selecting a volume clears the active molecule and atom selection, which are drawn
    // highlighted.
    if (select_index.is_some() || cam_index.is_some())
        && (state.volatile.active_mol.is_some() || state.ui.selection != Selection::None)
    {
        redraw.set_all();
    }

    if let Some(i) = select_index {
        if state.volumes.active == Some(i) {
            state.volumes.active = None;

            if let Some(center) = scene.input_settings.control_scheme.orbit_center_mut() {
                *center = orbit_center(state);
            }
        } else {
            select(state, scene, i);
        }
    }

    if let Some(i) = cam_index {
        focus(state, scene, updates, i);
    }

    if let Some(i) = close_index {
        close(state, scene, i);
    } else if let Some((from, to, after)) = dropped {
        state.volumes.reorder(from, to, after);
    }
}

fn settings_ui(volume: &mut Volume, ui: &mut Ui) -> (bool, bool) {
    fn color(ui: &mut Ui, rgb: &mut [u8; 3]) -> bool {
        let mut linear = rgb.map(|c| c as f32 / 255.);
        if !ui.color_edit_button_rgb(&mut linear).changed() {
            return false;
        }

        *rgb = linear.map(|c| (c * 255.).round() as u8);

        true
    }

    let view = &mut volume.view;
    let style = &mut volume.style;
    let peak = &mut volume.contour_peak;
    let live = !is_cube(&view.path);
    let mut update = false;
    let mut remesh = false;
    ui.indent("cube_settings", |ui| {
        ui.horizontal_wrapped(|ui| {
            update |= ui.checkbox(&mut style.visible, "Show surface").changed();
            if !view.grid.atoms.is_empty() {
                update |= ui
                    .checkbox(&mut view.show_atoms, "Atoms and bonds")
                    .changed();
                if view.show_atoms && ui.checkbox(&mut style.sticks, "Sticks").changed() {
                    volume.atoms = atom_entities(&view.grid, style.sticks);
                    update = true;
                }
            }
        });
        if view.grid.datasets.len() > 1 {
            let previous = view.dataset;
            ComboBox::from_id_salt("dataset")
                .selected_text(&view.grid.datasets[previous].label)
                .show_ui(ui, |ui| {
                    for (i, dataset) in view.grid.datasets.iter().enumerate() {
                        ui.selectable_value(&mut view.dataset, i, &dataset.label);
                    }
                });
            if view.dataset != previous {
                *peak = contour_peak(&view.grid, view.dataset);
                view.contour = default_contour(view.grid.kind, *peak);
                remesh = true;
            }
        }
        ui.horizontal(|ui| {
            let default = if live {
                preview_contour(view.grid.kind, *peak)
            } else {
                default_contour(view.grid.kind, *peak)
            };
            let min = (default * 0.01).max(f32::MIN_POSITIVE);
            let max = peak.max(2. * default);
            let previous = view.contour;
            if ui
                .add(
                    Slider::new(&mut view.contour, min..=max)
                        .text("Isovalue")
                        .logarithmic(true)
                        .clamping(SliderClamping::Never)
                        .max_decimals(8),
                )
                .on_hover_text("Isovalue in the grid’s units")
                .changed()
            {
                if view.contour.is_finite() && view.contour > 0. {
                    remesh = true;
                } else {
                    view.contour = previous;
                }
            }
            if ui.small_button("Reset").clicked() {
                view.contour = default;
                remesh = true;
            }
        });
        update |= opacity_slider(ui, &mut view.opacity);
        if style.visible && view.contour >= *peak {
            ui.colored_label(
                Color32::LIGHT_YELLOW,
                format!("No surface at this isovalue. Peak {peak:.4e}"),
            );
        }
        if view.potential.is_some() {
            ui.horizontal(|ui| {
                ui.label("ESP scale");
                remesh |= ui
                    .add(
                        DragValue::new(&mut view.potential_range)
                            .speed(0.001)
                            .range(0.001..=10.),
                    )
                    .changed();
            });
        }
        ui.horizontal_wrapped(|ui| {
            remesh |= ui
                .selectable_value(&mut style.mesh, false, "Solid")
                .changed();
            remesh |= ui.selectable_value(&mut style.mesh, true, "Mesh").changed();
            let signed = view.grid.kind != Kind::Density || view.potential.is_some();
            ui.label(if signed { "+" } else { "Color" });
            remesh |= color(ui, &mut style.positive);
            if signed {
                ui.label("−");
                remesh |= color(ui, &mut style.negative);
            }
        });

        if style.mesh {
            remesh |= ui
                .add(Slider::new(&mut style.spacing, 0.06..=0.50).text("Mesh spacing (Å)"))
                .changed();
            remesh |= ui
                .add(Slider::new(&mut style.width, 0.004..=0.08).text("Line width (Å)"))
                .changed();
        }
    });

    (update, remesh)
}

fn atom_entities(grid: &Cube, sticks: bool) -> Vec<Entity> {
    let mut entities = Vec::new();
    let mut atoms = Vec::new();
    let thickness = if sticks { 1.35 } else { 0.85 };
    for (i, atom) in grid.atoms.iter().enumerate() {
        if let Ok(element) = Element::from_atomic_number(atom.number) {
            atoms.push(AtomGeneric {
                serial_number: i as u32,
                element,
                posit: atom.position.into(),
                ..Default::default()
            });
            let radius = if sticks {
                BOND_RADIUS_BASE * thickness
            } else {
                (element.covalent_radius() as f32 * 0.48).clamp(0.17, 0.44)
            };
            entities.push(Entity::new(
                MESH_SPHERE_MEDRES,
                atom.position,
                Quaternion::new_identity(),
                radius,
                element.color(),
                0.3,
            ));
        }
    }
    for bond in create_bonds(&atoms) {
        let a = &grid.atoms[bond.atom_0_sn as usize];
        let b = &grid.atoms[bond.atom_1_sn as usize];
        let delta = b.position - a.position;
        let length = delta.magnitude();
        let orientation = Quaternion::from_unit_vecs(UP_VEC, delta / length);
        for (end, fraction) in [(a, 0.25), (b, 0.75)] {
            let color = Element::from_atomic_number(end.number).unwrap().color();
            let mut entity = Entity::new(
                MESH_BOND,
                a.position + delta * fraction,
                orientation,
                1.,
                color,
                0.3,
            );
            entity.scale_partial = Some(Vec3::new(thickness, length * 0.5, thickness));
            entities.push(entity);
        }
    }
    for entity in &mut entities {
        entity.class = EntityClass::Volume as u32;
    }

    entities
}

fn potential_color(value: f32, range: f32, style: SurfaceStyle) -> [u8; 3] {
    let sign_color = if value >= 0. {
        style.positive
    } else {
        style.negative
    };
    let t = (value.abs() / range).min(1.);

    std::array::from_fn(|i| ((1. - t) * NEUTRAL[i] as f32 + t * sign_color[i] as f32).round() as u8)
}

fn sample(grid: &Cube, p: Vec3) -> f32 {
    let [nx, ny, nz] = grid.dims;
    let [x, y, z] = p.to_arr();
    let coords = [x, y, z];
    let bounds: [(usize, f32); 3] = std::array::from_fn(|i| {
        let coord = coords[i].clamp(0., (grid.dims[i] - 1) as f32);
        let lower = (coord as usize).min(grid.dims[i] - 2);

        (lower, coord - lower as f32)
    });
    let [(x, u), (y, v), (z, w)] = bounds;
    let mut value = 0.;
    let values = &grid.datasets[0].values;
    for (k, weight_z) in [(z, 1. - w), ((z + 1).min(nz - 1), w)] {
        for (j, weight_y) in [(y, 1. - v), (y + 1, v)] {
            value += (values[x + nx * (j + ny * k)] * (1. - u)
                + values[x + 1 + nx * (j + ny * k)] * u)
                * weight_y
                * weight_z;
        }
    }

    value
}

/// Distance along the ray to the nearest triangle it crosses, from either side.
fn mesh_hit(mesh: &Mesh, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<f32> {
    let posit = |i: usize| {
        let [x, y, z] = mesh.vertices[i].position;
        Vec3::new(x, y, z)
    };

    let mut nearest = f32::INFINITY;

    // Möller–Trumbore.
    for tri in mesh.indices.chunks_exact(3) {
        let a = posit(tri[0]);
        let (e1, e2) = (posit(tri[1]) - a, posit(tri[2]) - a);

        let p = dir.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-12 {
            continue;
        }

        let inv_det = 1. / det;
        let s = origin - a;
        let u = s.dot(p) * inv_det;
        if !(0. ..=1.).contains(&u) {
            continue;
        }

        let q = s.cross(e1);
        let v = dir.dot(q) * inv_det;
        if v < 0. || u + v > 1. {
            continue;
        }

        let t = e2.dot(q) * inv_det;
        if (0. ..=max_dist).contains(&t) && t < nearest {
            nearest = t;
        }
    }

    nearest.is_finite().then_some(nearest)
}

fn surface(view: &SavedVolume, style: SurfaceStyle) -> Mesh {
    let grid = &view.grid;
    let [nx, ny, nz] = grid.dims;
    let [a, b, c] = grid.axes;
    let det = a.dot(b.cross(c));
    let [ra, rb, rc] = [b.cross(c) / det, c.cross(a) / det, a.cross(b) / det];
    let values = &grid.datasets[view.dataset].values;
    let mut mesh = Mesh::default();

    for sign in [1., -1.] {
        if (sign < 0. && grid.kind == Kind::Density)
            || !values.iter().any(|value| sign * value > view.contour)
        {
            continue;
        }

        let values = values.iter().map(|value| sign * value).collect();
        // Mesh in voxel coordinates, then apply the full affine transform.
        let dims = (nx, ny, nz);
        let size = (nx as f32, ny as f32, nz as f32);
        let mc = MarchingCubes::new(dims, size, size, Vec3::new_zero(), values, view.contour)
            .expect("validated Cube grid");
        let mut contour = mc.generate(MeshSide::OutsideOnly);
        let offset = mesh.vertices.len();
        mesh.vertices.extend(contour.vertices.into_iter().map(|v| {
            let p = v.posit;
            let world = grid.origin + a * p.x + b * p.y + c * p.z;
            let normal = v.normal;
            let normal = ra * normal.x + rb * normal.y + rc * normal.z;
            let length = normal.magnitude();
            let normal = if length.is_finite() && length > 0. {
                normal / length
            } else {
                UP_VEC
            };
            let [r, g, b] = match &view.potential {
                Some(potential) => {
                    potential_color(sample(potential, p), view.potential_range, style)
                }
                None if sign > 0. => style.positive,
                None => style.negative,
            };
            let mut vertex = Vertex::new(world.to_arr(), normal);
            vertex.color = Some((r, g, b, 255));

            vertex
        }));
        if det < 0. {
            for triangle in contour.indices.chunks_exact_mut(3) {
                triangle.swap(1, 2);
            }
        }
        mesh.indices
            .extend(contour.indices.into_iter().map(|i| offset + i));
    }

    if style.mesh {
        return wire::net(&mesh, grid.origin, [ra, rb, rc], style);
    }

    mesh
}

impl Volumes {
    /// Rebuilds volume meshes and entities. The volume being moved or rotated gets its own mesh,
    /// so dragging only changes its entity transforms.
    fn draw(&self, scene: &mut Scene, show: bool) {
        scene
            .entities
            .retain(|entity| entity.class != EntityClass::Volume as u32);

        let mut combined = Mesh::default();
        let mut apart = Mesh::default();
        let mut double_sided = [false; 2];

        if show {
            let mut geometry: Vec<&Cube> = Vec::new();
            for (i, volume) in self.items.iter().enumerate() {
                if !volume.view.visible {
                    continue;
                }

                let is_apart = self.apart == Some(i);

                if let Some(mesh) = &volume.mesh
                    && volume.style.visible
                {
                    let target = if is_apart { &mut apart } else { &mut combined };
                    double_sided[is_apart as usize] |=
                        volume.style.mesh || volume.view.opacity < 1.;
                    append_translucent_mesh(target, mesh, volume.view.opacity);
                }

                if !volume.view.show_atoms {
                    continue;
                }

                if is_apart {
                    scene
                        .entities
                        .extend(volume.atoms.iter().map(|atom| Entity {
                            id: ID_APART,
                            ..atom.clone()
                        }));
                } else if !geometry
                    .iter()
                    .any(|grid| volume.view.grid.matches_atoms(grid))
                {
                    scene.entities.extend_from_slice(&volume.atoms);
                    geometry.push(&volume.view.grid);
                }
            }

            for (mesh_i, mesh, id) in [
                (MESH_VOLUME, &combined, 0),
                (MESH_VOLUME_APART, &apart, ID_APART),
            ] {
                if mesh.indices.is_empty() {
                    continue;
                }

                let mut entity = Entity::new(
                    mesh_i,
                    Vec3::new_zero(),
                    Quaternion::new_identity(),
                    1.,
                    (1., 1., 1.),
                    0.25,
                );
                entity.class = EntityClass::Volume as u32;
                entity.id = id;
                // The translucent pass also draws the back of the wire mesh.
                if double_sided[id as usize] {
                    entity.opacity = 0.5;
                }
                scene.entities.push(entity);
            }

            self.place_apart(scene);
        }

        scene.meshes[MESH_VOLUME] = combined;
        scene.meshes[MESH_VOLUME_APART] = apart;
    }

    /// Moves the entities of the volume drawn apart to its placement.
    fn place_apart(&self, scene: &mut Scene) {
        let Some(volume) = self.apart.and_then(|i| self.items.get(i)) else {
            return;
        };

        let t = volume.unbaked();
        let mut atoms = volume.atoms.iter();

        for entity in scene
            .entities
            .iter_mut()
            .filter(|e| e.class == EntityClass::Volume as u32 && e.id == ID_APART)
        {
            if entity.mesh == MESH_VOLUME_APART {
                entity.position = t.translation;
                entity.orientation = t.rotation;
            } else if let Some(atom) = atoms.next() {
                entity.position = t.transform_point(atom.position);
                entity.orientation = t.rotation * atom.orientation;
            }
        }
    }
}

pub(crate) fn sync_scene(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    ctx: &Context,
) {
    receive_saves(state);
    let viewing = state.volatile.operating_mode == OperatingMode::Primary;
    let volumes = &mut state.volumes;

    let apart = state
        .volatile
        .mol_manip
        .mode
        .volume()
        .filter(|&i| i < volumes.items.len());

    if apart != volumes.apart {
        volumes.apart = apart;
        volumes.dirty = true;
    }

    for (i, volume) in volumes.items.iter_mut().enumerate() {
        if apart != Some(i) && volume.placement != volume.baked {
            volume.bake();
            volumes.dirty = true;
        }
    }

    let show = viewing && volumes.items.iter().any(|v| v.view.visible);
    if show {
        for volume in volumes.items.iter_mut().filter(|v| v.view.visible) {
            volumes.dirty |= volume.update_mesh(ctx);
        }
    }
    if !volumes.dirty && !volumes.drawn && !show {
        volumes.moved = false;
        return;
    }

    let lost = show
        && matches!(updates.entities, EntityUpdate::All)
        && !scene
            .entities
            .iter()
            .any(|entity| entity.class == EntityClass::Volume as u32);

    if !volumes.dirty && show == volumes.drawn && !lost {
        if volumes.moved && show {
            volumes.place_apart(scene);
            updates.entities.push_class(EntityClass::Volume as u32);
        }
        volumes.moved = false;

        return;
    }

    volumes.draw(scene, show);
    volumes.dirty = false;
    volumes.moved = false;
    volumes.drawn = show;

    clear_mol_entity_indices(state, None);
    updates.entities = EntityUpdate::All;
    updates.meshes = true;
}
