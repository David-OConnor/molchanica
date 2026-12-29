use std::collections::BTreeSet;

use egui::Color32;
use graphics::{EngineUpdates, Entity, EntityUpdate, Mesh, Outline, Scene, UP_VEC};
use lin_alg::f32::{Quaternion, Vec3};

use super::Analysis;
use crate::{
    caver::{Ball, MAX_PATHS, track::Frame},
    drawing::{EntityClass, atoms_bonds::BOND_RADIUS_BASE},
    render::{Color, MESH_BOND, MESH_SPHERE_MEDRES, MESH_TUNNELS},
    state::State,
    util::clear_mol_entity_indices,
};

const CLASS: u32 = EntityClass::Tunnels as u32;
const COLORS: [[u8; 3]; MAX_PATHS] = [
    [35, 204, 235],
    [247, 120, 168],
    [146, 217, 82],
    [182, 145, 255],
    [234, 155, 58],
    [83, 152, 251],
    [42, 221, 166],
    [254, 104, 84],
];
pub(super) const THROAT: Color32 = Color32::from_rgb(255, 195, 37);

pub(super) fn color(i: usize) -> Color32 {
    let [r, g, b] = COLORS[i];

    Color32::from_rgb(r, g, b)
}

fn rgb(c: Color32) -> Color {
    (
        c.r() as f32 / 255.,
        c.g() as f32 / 255.,
        c.b() as f32 / 255.,
    )
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Style {
    Surface,
    Wall,
    Spheres,
    Line,
}

#[derive(PartialEq, Clone, Copy)]
pub(super) struct View {
    pub active: usize,
    pub visible: [bool; MAX_PATHS],
    pub style: Style,
    pub opacity: f32,
    pub bottleneck: bool,
    pub lining: bool,
    pub axis: bool,
    pub all_surfaces: bool,
    pub hover: Option<usize>,
    pub pin: Option<usize>,
}

impl Default for View {
    fn default() -> Self {
        Self {
            active: 0,
            visible: [true; MAX_PATHS],
            style: Style::Surface,
            opacity: 0.55,
            bottleneck: true,
            lining: false,
            axis: true,
            all_surfaces: false,
            hover: None,
            pin: None,
        }
    }
}

fn sphere(ball: Ball, color: Color, opacity: f32) -> Entity {
    Entity {
        class: CLASS,
        mesh: MESH_SPHERE_MEDRES,
        position: ball.center,
        scale: ball.radius,
        color,
        opacity,
        shinyness: 0.25,
        ..Default::default()
    }
}

fn marker(mut ball: Ball, color: Color) -> Entity {
    ball.radius = ball.radius.max(0.22);
    let mut entity = sphere(ball, color, 0.6);
    entity.outline = Some(Outline {
        color,
        thickness: 1.8,
    });

    entity
}

fn line(scene: &mut Scene, a: Vec3, b: Vec3, color: Color, active: bool) {
    let diff = b - a;
    let len = diff.magnitude();
    if len < 1e-5 {
        return;
    }

    let scale = if active { 0.11 } else { 0.065 } / BOND_RADIUS_BASE;
    scene.entities.push(Entity {
        class: CLASS,
        mesh: MESH_BOND,
        color,
        position: (a + b) * 0.5,
        orientation: Quaternion::from_unit_vecs(UP_VEC, diff / len),
        scale_partial: Some(Vec3::new(scale, len, scale)),
        ..Default::default()
    });
}

fn surface<'a>(data: &'a Analysis, view: &View, i: usize) -> Option<&'a Mesh> {
    let meshes = data.surfaces[i].as_ref().ok()?;

    match view.style {
        Style::Wall => meshes.wall.as_ref(),
        Style::Surface => Some(&meshes.envelope),
        _ => None,
    }
}

fn draw(state: &State, scene: &mut Scene, data: &Analysis, view: &View, frame: Option<&Frame>) {
    for (i, path) in data.paths.iter().enumerate() {
        let active = i == view.active;
        if !view.visible[i] || (frame.is_some() && !active) {
            continue;
        }

        let tint = rgb(color(i));
        let filled = view.style != Style::Line && (active || view.all_surfaces);
        if filled && !scene.meshes[MESH_TUNNELS + i].indices.is_empty() {
            scene.entities.push(Entity {
                class: CLASS,
                mesh: MESH_TUNNELS + i,
                color: tint,
                opacity: view.opacity,
                shinyness: 0.25,
                ..Default::default()
            });
        }

        let balls = |j: usize| frame.map_or(path.samples[j].ball, |f| f.balls[j]);
        let spheres = filled && (frame.is_some() || surface(data, view, i).is_none());

        for j in 0..path.samples.len() {
            let ball = balls(j);
            if spheres && ball.radius > 0. {
                scene.entities.push(sphere(ball, tint, view.opacity));
            }
            if j > 0 && (view.axis || !filled) {
                line(scene, balls(j - 1).center, ball.center, tint, active);
            }
        }

        if !active {
            continue;
        }

        let throat = frame.map_or(path.samples[path.throat].ball, |f| f.throat);
        if view.bottleneck {
            scene.entities.push(marker(throat, rgb(THROAT)));
        }
        let cursor = view.hover.or(view.pin);
        if let Some(j) = cursor {
            scene.entities.push(marker(balls(j), (1., 1., 1.)));
        }

        if frame.is_none() && view.lining {
            let atoms = &state.peptides[data.protein].common.atom_posits;
            let contacts: BTreeSet<_> = path
                .samples
                .iter()
                .flat_map(|s| s.contacts.iter().copied())
                .collect();
            for j in contacts {
                let c = if cursor.is_some_and(|k| path.samples[k].contacts.contains(&j)) {
                    (1., 1., 1.)
                } else if path.samples[path.throat].contacts.contains(&j) {
                    rgb(THROAT)
                } else {
                    (0.26, 0.94, 0.5)
                };
                let ball = Ball {
                    center: atoms[j].into(),
                    radius: 0.42,
                };
                scene.entities.push(sphere(ball, c, 1.));
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Cache {
    last: Option<(View, Option<usize>)>,
    dirty: bool,
}

impl Cache {
    pub fn invalidate(&mut self) {
        self.dirty = true;
    }

    pub fn sync(
        &mut self,
        data: Option<&Analysis>,
        view: &View,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
    ) {
        let md = &state.volatile.md_local;
        let frame = data.and_then(|d| d.trajectory.current(state, view.active));
        let data = data.filter(|d| {
            if md.draw_md_mols {
                frame.is_some() && view.visible[view.active]
            } else {
                view.visible[..d.paths.len()].contains(&true)
            }
        });
        let key = data.map(|_| (*view, frame.and(md.viewer.current_snapshot)));
        let lost = key.is_some() && !scene.entities.iter().any(|e| e.class == CLASS);
        if !self.dirty && key == self.last && !lost {
            return;
        }

        let surface_mode = |key: Option<(View, Option<usize>)>| {
            key.and_then(|(v, f)| f.is_none().then_some(v.style))
        };
        let rebuild = self.dirty || surface_mode(key) != surface_mode(self.last);
        self.last = key;
        self.dirty = false;
        scene.entities.retain(|e| e.class != CLASS);
        if rebuild {
            for i in 0..MAX_PATHS {
                let mesh = data
                    .filter(|d| frame.is_none() && i < d.paths.len())
                    .and_then(|d| surface(d, view, i));
                let slot = &mut scene.meshes[MESH_TUNNELS + i];
                if mesh.is_some() || !slot.vertices.is_empty() {
                    *slot = mesh.cloned().unwrap_or_default();
                    updates.meshes = true;
                }
            }
        }

        if let Some(data) = data {
            draw(state, scene, data, view, frame);
        }
        clear_mol_entity_indices(state, None);
        updates.entities = EntityUpdate::All;
    }
}
