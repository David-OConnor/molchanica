//! Camera and molecule transform gizmos.

use std::f32::consts::TAU;

use egui::{Align2, FontFamily};
use graphics::{
    Camera, ControlScheme, EngineUpdates, FWD_VEC, OverlayAnchor, OverlayColor, OverlayPrimitive,
    OverlayStroke, RIGHT_VEC, Scene, UP_VEC, VectorOverlay,
};
use lin_alg::f32::{Quaternion, Vec3};
use mol_defs::molecules::MolType;

use crate::{
    cam,
    mol_manip::{self, Axis, Constraint, Handle, ManipMode, ManipTarget},
    prefs::DepthMode,
    render::set_flashlight,
    state::{OperatingMode, State},
};

const X_COLOR: OverlayColor = (235, 78, 78, 255);
const Y_COLOR: OverlayColor = (92, 205, 112, 255);
const Z_COLOR: OverlayColor = (82, 142, 245, 255);
const TEXT_COLOR: OverlayColor = (225, 230, 238, 235);
const MUTED_COLOR: OverlayColor = (170, 180, 195, 100);
const HIGHLIGHT: OverlayColor = (255, 225, 90, 255);
const RING_RADIUS: f32 = 43.;
const RING_SEGMENTS: usize = 64;
const CAMERA_INSET: f32 = 72.;

#[derive(Clone, Copy, Debug)]
struct AxisProjection {
    axis: Axis,
    label: &'static str,
    color: OverlayColor,
    /// Unit axis in screen-aligned view coordinates; see `world_to_view`.
    view: Vec3,
}

/// Rotate a world-space direction into screen-aligned view coordinates: +X right, +Y up,
/// and +Z into the screen. This accounts for the camera's handedness, which may mirror X.
fn world_to_view(camera: &Camera, dir: Vec3) -> Vec3 {
    let mut result = camera.orientation.inverse().rotate_vec(dir);
    result.x *= camera.screen_x_sign();

    result
}

fn project_axes(camera: &Camera, frame_orientation: Quaternion) -> [AxisProjection; 3] {
    [
        (Axis::X, "X", X_COLOR, RIGHT_VEC),
        (Axis::Y, "Y", Y_COLOR, UP_VEC),
        (Axis::Z, "Z", Z_COLOR, FWD_VEC),
    ]
    .map(|(axis, label, color, vector)| AxisProjection {
        axis,
        label,
        color,
        view: world_to_view(camera, frame_orientation.rotate_vec(vector)),
    })
}

fn screen_point(view: Vec3, radius: f32) -> (f32, f32) {
    (view.x * radius, -view.y * radius)
}

fn magnitude_2d((x, y): (f32, f32)) -> f32 {
    (x * x + y * y).sqrt()
}

fn scaled((x, y): (f32, f32), scale: f32) -> (f32, f32) {
    (x * scale, y * scale)
}

fn add_axis(
    primitives: &mut Vec<OverlayPrimitive>,
    axis: AxisProjection,
    radius: f32,
    arrowhead: bool,
) {
    let end = screen_point(axis.view, radius);
    let projected_len = magnitude_2d(end);

    primitives.push(OverlayPrimitive::Line {
        start: scaled(end, -0.42),
        end: (0., 0.),
        stroke: OverlayStroke::new(1.25, MUTED_COLOR),
    });
    primitives.push(OverlayPrimitive::Line {
        start: (0., 0.),
        end,
        stroke: OverlayStroke::new(2.25, axis.color),
    });

    if arrowhead {
        if projected_len > 7. {
            let direction = (end.0 / projected_len, end.1 / projected_len);
            let perpendicular = (-direction.1, direction.0);
            let base = (end.0 - direction.0 * 9., end.1 - direction.1 * 9.);
            primitives.push(OverlayPrimitive::Polygon {
                points: vec![
                    end,
                    (
                        base.0 + perpendicular.0 * 4.5,
                        base.1 + perpendicular.1 * 4.5,
                    ),
                    (
                        base.0 - perpendicular.0 * 4.5,
                        base.1 - perpendicular.1 * 4.5,
                    ),
                ],
                fill: axis.color,
                stroke: None,
            });
        } else {
            // A view-aligned axis projects to a point, so retain a visible tip.
            primitives.push(OverlayPrimitive::Circle {
                center: end,
                radius: 5.,
                fill: Some(axis.color),
                stroke: Some(OverlayStroke::new(1., (255, 255, 255, 145))),
            });
        }
    } else {
        // The navigation gizmo uses Blender-style labeled pucks on each positive axis.
        primitives.push(OverlayPrimitive::Circle {
            center: end,
            radius: 9.,
            fill: Some(axis.color),
            stroke: Some(OverlayStroke::new(1., (255, 255, 255, 145))),
        });
        primitives.push(OverlayPrimitive::Text {
            position: end,
            text: axis.label.to_owned(),
            size: 12.,
            color: (255, 255, 255, 255),
            align: Align2::CENTER_CENTER,
            font_family: FontFamily::Proportional,
        });
    }
}

fn overlay_at(scene: &Scene, scale: f32, point: (f32, f32)) -> VectorOverlay {
    let (x, y, _, _) = viewport_points(scene, scale);
    let mut overlay = VectorOverlay::new(OverlayAnchor::ViewportTopLeft);
    overlay.offset = (point.0 - x, point.1 - y);

    overlay
}

fn camera_overlay(state: &State, scene: &Scene) -> VectorOverlay {
    const RADIUS: f32 = 42.;

    let scale = state.volatile.mol_manip.pixels_per_point;
    let (x, y, w, _) = viewport_points(scene, scale);
    let mut overlay = overlay_at(scene, scale, (x + w - CAMERA_INSET, y + 70.));
    overlay.primitives.push(OverlayPrimitive::Circle {
        center: (0., 0.),
        radius: 55.,
        fill: Some((12, 16, 24, 155)),
        stroke: Some(OverlayStroke::new(1., (190, 205, 225, 100))),
    });

    let axes = project_axes(&scene.camera, Quaternion::new_identity());
    for axis in axes {
        overlay.primitives.push(OverlayPrimitive::Line {
            start: screen_point(axis.view, -RADIUS * 0.8),
            end: screen_point(axis.view, RADIUS),
            stroke: OverlayStroke::new(2., axis.color),
        });
    }
    let mut ends: Vec<_> = axes
        .into_iter()
        .flat_map(|a| [(a, true), (a, false)])
        .collect();
    ends.sort_by(|(a, positive_a), (b, positive_b)| {
        (b.view.z * if *positive_b { 1. } else { -1. })
            .total_cmp(&(a.view.z * if *positive_a { 1. } else { -1. }))
    });
    for (axis, positive) in ends {
        let end = screen_point(axis.view, RADIUS * if positive { 1. } else { -0.8 });
        let color = if state.volatile.mol_manip.hovered == Some(Handle::Camera(axis.axis, positive))
        {
            HIGHLIGHT
        } else {
            axis.color
        };
        overlay.primitives.push(OverlayPrimitive::Circle {
            center: end,
            radius: if positive { 9. } else { 5. },
            fill: Some(color),
            stroke: Some(OverlayStroke::new(1., (255, 255, 255, 150))),
        });
        if positive {
            overlay.primitives.push(OverlayPrimitive::Text {
                position: end,
                text: axis.label.to_owned(),
                size: 12.,
                color: (255, 255, 255, 255),
                align: Align2::CENTER_CENTER,
                font_family: FontFamily::Proportional,
            });
        }
    }

    let p = scene.camera.position;
    overlay.primitives.push(OverlayPrimitive::Text {
        position: (55., 61.),
        text: format!("CAM  x {:+.1}  y {:+.1}  z {:+.1}", p.x, p.y, p.z),
        size: 11.,
        color: TEXT_COLOR,
        align: Align2::RIGHT_TOP,
        font_family: FontFamily::Monospace,
    });

    overlay
}

#[derive(Clone, Copy)]
pub(crate) struct PanDrag {
    pointer: egui::Pos2,
    depth: f32,
}

// Selection and transform tools suspend the engine camera controls while active.
fn pan_controls<'a>(state: &'a mut State, scene: &'a mut Scene) -> &'a mut ControlScheme {
    if scene.input_settings.control_scheme != ControlScheme::None {
        &mut scene.input_settings.control_scheme
    } else if let Some(saved) = &mut state.volatile.region_selection.previous_controls {
        saved
    } else {
        &mut state.volatile.control_scheme_prev
    }
}

pub(crate) fn pan_button_rect(scene: &Scene, scale: f32) -> Option<egui::Rect> {
    let (x, y, w, h) = viewport_points(scene, scale);
    let viewport = egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(w, h));
    let rect = egui::Rect::from_center_size(
        egui::pos2(viewport.right() - CAMERA_INSET, viewport.top() + 165.),
        egui::vec2(46., 24.),
    );
    viewport.contains_rect(rect).then_some(rect)
}

/// A floating egui widget captures the drag outside the button and takes precedence
/// over the engine's left-drag orbit handler.
pub(crate) fn pan_control(
    state: &mut State,
    scene: &mut Scene,
    ctx: &egui::Context,
    updates: &mut EngineUpdates,
) {
    let scale = ctx.pixels_per_point();
    let Some(rect) = pan_button_rect(scene, scale) else {
        state.ui.pan_drag = None;
        return;
    };
    let response = egui::Area::new(egui::Id::unique("camera_pan"))
        .fixed_pos(rect.min)
        .default_size(rect.size())
        .movable(false)
        .show(ctx, |ui| {
            ui.add(
                egui::Button::new("Pan")
                    .min_size(rect.size())
                    .sense(egui::Sense::drag()),
            )
            .on_hover_cursor(egui::CursorIcon::Grab)
            .on_hover_text("Left-drag to pan the viewport")
        })
        .inner;

    let primary = egui::PointerButton::Primary;
    let dragging = response.dragged_by(primary);
    if !ctx.input(|i| i.focused) || !(dragging || response.drag_stopped_by(primary)) {
        state.ui.pan_drag = None;
        return;
    }
    if dragging {
        ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
    }
    if response.drag_started_by(primary)
        && let Some(pointer) = ctx.input(|i| i.pointer.press_origin())
    {
        let center = match *pan_controls(state, scene) {
            ControlScheme::Arc { center } => center,
            _ => crate::util::orbit_center(state),
        };
        let forward = scene.camera.orientation.rotate_vec(FWD_VEC);
        let depth = (center - scene.camera.position).dot(forward);
        state.ui.pan_drag = Some(PanDrag {
            pointer,
            depth: if depth > 0. {
                depth
            } else {
                cam::MOVE_TO_CAM_DIST
            },
        });
    }
    // The release and subsequent pointer motion can arrive in the same frame.
    let pointer = ctx.input(|i| {
        if dragging {
            i.pointer.interact_pos()
        } else {
            i.events.iter().find_map(|event| match event {
                egui::Event::PointerButton {
                    pos,
                    button,
                    pressed: false,
                    ..
                } if *button == primary => Some(*pos),
                _ => None,
            })
        }
    });
    if let Some(drag) = &mut state.ui.pan_drag
        && let Some(pointer) = pointer
        && pointer != drag.pointer
    {
        let delta = pointer - drag.pointer;
        drag.pointer = pointer;
        let height = viewport_points(scene, scale).3;
        let units_per_point = 2. * drag.depth * (scene.camera.fov_y * 0.5).tan() / height;
        let local = Vec3::new(-delta.x * scene.camera.screen_x_sign(), delta.y, 0.);
        let offset = scene.camera.orientation.rotate_vec(local) * units_per_point;
        scene.camera.position += offset;
        if let ControlScheme::Arc { center } = pan_controls(state, scene) {
            *center += offset;
        }
        state.ui.cam_snapshot = None;
        if state.to_save.depth_mode == DepthMode::Auto {
            cam::set_fog(state, &mut scene.camera);
        }
        set_flashlight(scene);
        updates.camera = true;
        updates.lighting = true;
    }
    if !dragging {
        state.ui.pan_drag = None;
    }
}

fn add_rotation_rings(
    primitives: &mut Vec<OverlayPrimitive>,
    camera: &Camera,
    frame_orientation: Quaternion,
    selected: Option<Axis>,
) {
    let mut back = Vec::new();
    let mut front = Vec::new();
    for (axis, color) in [(Axis::X, X_COLOR), (Axis::Y, Y_COLOR), (Axis::Z, Z_COLOR)] {
        let (a, b) = axis.plane_axes();
        let ring_color = if selected == Some(axis) {
            HIGHLIGHT
        } else {
            color
        };
        for i in 0..RING_SEGMENTS {
            let angle_a = TAU * i as f32 / RING_SEGMENTS as f32;
            let angle_b = TAU * (i + 1) as f32 / RING_SEGMENTS as f32;
            let local_a = a * angle_a.cos() + b * angle_a.sin();
            let local_b = a * angle_b.cos() + b * angle_b.sin();
            let view_a = world_to_view(camera, frame_orientation.rotate_vec(local_a));
            let view_b = world_to_view(camera, frame_orientation.rotate_vec(local_b));
            let is_front = (view_a.z + view_b.z) * 0.5 < 0.;
            let alpha = if is_front { 225 } else { 65 };
            let segment = OverlayPrimitive::Line {
                start: screen_point(view_a, RING_RADIUS),
                end: screen_point(view_b, RING_RADIUS),
                stroke: OverlayStroke::new(
                    if is_front { 2.25 } else { 1.25 },
                    (ring_color.0, ring_color.1, ring_color.2, alpha),
                ),
            };
            if is_front {
                front.push(segment);
            } else {
                back.push(segment);
            }
        }
    }
    primitives.extend(back);
    primitives.extend(front);
}

fn target_name(target: ManipTarget) -> &'static str {
    match target {
        ManipTarget::Mol(MolType::Peptide, _) => "peptide",
        ManipTarget::Mol(MolType::Ligand, _) => "ligand",
        ManipTarget::Mol(MolType::NucleicAcid, _) => "nucleic acid",
        ManipTarget::Mol(MolType::Lipid, _) => "lipid",
        ManipTarget::Mol(MolType::Pocket, _) => "pocket",
        ManipTarget::Mol(MolType::Water, _) => "water",
        ManipTarget::Volume(_) => "volume map",
    }
}

pub(crate) fn manipulation_position(state: &State, target: ManipTarget) -> Option<Vec3> {
    let (mol_type, index) = match target {
        ManipTarget::Mol(mol_type, index) => (mol_type, index),
        ManipTarget::Volume(i) => return state.volumes.center(i),
    };

    match state.volatile.operating_mode {
        OperatingMode::Primary
            if mol_manip::atom_pull_mode(state, state.volatile.mol_manip.mode) =>
        {
            let i = mol_manip::pull_atom(state, state.volatile.mol_manip.mode)?;
            state
                .get_mol(mol_type, index)?
                .common()
                .atom_posits
                .get(i)
                .copied()
                .map(Into::into)
        }
        OperatingMode::Primary => state
            .get_mol(mol_type, index)
            .map(|mol| mol.common().centroid().into()),
        OperatingMode::MolEditor => match mol_type {
            MolType::Ligand => match state.volatile.mol_manip.mode {
                ManipMode::Move(_) => state
                    .mol_editor
                    .mol
                    .common
                    .atom_posits
                    .get(index)
                    .copied()
                    .map(Into::into),
                ManipMode::Rotate(_) => {
                    let mol = &state.mol_editor.mol.common;
                    let bond = mol.bonds.get(index)?;

                    Some(
                        ((mol.atom_posits[bond.atom_0] + mol.atom_posits[bond.atom_1]) * 0.5)
                            .into(),
                    )
                }
                ManipMode::None => None,
            },
            MolType::Pocket => state
                .mol_editor
                .mol
                .pharmacophore
                .pocket
                .as_ref()
                .map(|pocket| pocket.common.centroid().into()),
            _ => None,
        },
        OperatingMode::ProteinEditor => None,
    }
}

fn molecule_overlay(state: &State, scene: &Scene) -> Option<VectorOverlay> {
    const AXIS_RADIUS: f32 = 48.;

    let (mode_label, target, rotating) = match state.volatile.mol_manip.mode {
        ManipMode::None => return None,
        ManipMode::Move(target) => ("MOVE", target, false),
        ManipMode::Rotate(target) => ("ROTATE", target, true),
    };
    let position = manipulation_position(state, target)?;
    let orientation = Quaternion::new_identity();
    let mut overlay = overlay_at(
        scene,
        state.volatile.mol_manip.pixels_per_point,
        molecule_screen_center(state, scene)?,
    );

    overlay.primitives.push(OverlayPrimitive::Circle {
        center: (0., 0.),
        radius: 6.,
        fill: Some((235, 240, 250, 190)),
        stroke: Some(OverlayStroke::new(1.5, (20, 24, 32, 230))),
    });

    if rotating {
        let selected = match state
            .volatile
            .mol_manip
            .dragged
            .or(state.volatile.mol_manip.hovered)
        {
            Some(Handle::Rotate(axis)) => Some(axis),
            _ => match state.volatile.mol_manip.constraint {
                Constraint::Axis(axis) => Some(axis),
                _ => None,
            },
        };
        add_rotation_rings(
            &mut overlay.primitives,
            &scene.camera,
            orientation,
            selected,
        );
    } else {
        for axis in Axis::ALL {
            let points = plane_points(&scene.camera, axis);
            let selected = state
                .volatile
                .mol_manip
                .dragged
                .or(state.volatile.mol_manip.hovered)
                == Some(Handle::MovePlane(axis))
                || state.volatile.mol_manip.constraint == Constraint::Plane(axis);
            let color = if selected {
                HIGHLIGHT
            } else {
                axis_color(axis)
            };
            overlay.primitives.push(OverlayPrimitive::Polygon {
                points: points.to_vec(),
                fill: (color.0, color.1, color.2, if selected { 150 } else { 60 }),
                stroke: Some(OverlayStroke::new(1.5, color)),
            });
        }
    }

    let mut axes = project_axes(&scene.camera, orientation);
    axes.sort_by(|a, b| b.view.z.total_cmp(&a.view.z));
    for mut axis in axes {
        if !rotating
            && (state
                .volatile
                .mol_manip
                .dragged
                .or(state.volatile.mol_manip.hovered)
                == Some(Handle::MoveAxis(axis.axis))
                || state.volatile.mol_manip.constraint == Constraint::Axis(axis.axis))
        {
            axis.color = HIGHLIGHT;
        }
        add_axis(
            &mut overlay.primitives,
            axis,
            if rotating {
                AXIS_RADIUS * 0.72
            } else {
                AXIS_RADIUS
            },
            true,
        );
    }

    overlay.primitives.push(OverlayPrimitive::Text {
        position: (0., 60.),
        text: format!(
            "{mode_label} {}  x {:+.2}  y {:+.2}  z {:+.2}",
            target_name(target),
            position.x,
            position.y,
            position.z
        ),
        size: 11.,
        color: TEXT_COLOR,
        align: Align2::CENTER_TOP,
        font_family: FontFamily::Monospace,
    });
    overlay.primitives.push(OverlayPrimitive::Text {
        position: (0., 76.),
        text: mol_manip::status(state),
        size: 12.,
        color: HIGHLIGHT,
        align: Align2::CENTER_TOP,
        font_family: FontFamily::Monospace,
    });

    Some(overlay)
}

/// Rebuild the small overlay command lists from the live camera and manipulation state.
pub(crate) fn update_overlays(state: &mut State, scene: &mut Scene, ctx: &egui::Context) {
    state.volatile.mol_manip.pixels_per_point = ctx.pixels_per_point();
    let cursor = ctx.input(|input| input.pointer.hover_pos().filter(|_| input.focused));
    state.volatile.mol_manip.hovered = cursor.and_then(|p| {
        let cursor = (p.x * ctx.pixels_per_point(), p.y * ctx.pixels_per_point());
        state.ui.cursor_pos = Some(cursor);

        hit_test(state, scene, cursor)
    });
    let molecule = molecule_overlay(state, scene);
    scene.vector_overlays.clear();
    scene.vector_overlays.push(camera_overlay(state, scene));
    if let Some(molecule) = molecule {
        scene.vector_overlays.push(molecule);
    }
    if state.volatile.operating_mode == OperatingMode::MolEditor {
        scene.vector_overlays.push(imd_overlay(state, scene));
    }
    if state.volatile.operating_mode == OperatingMode::Primary && state.ui.imd_enabled {
        scene.vector_overlays.push(pin_overlay(state, scene));
    }
}

/// A pushpin marker on each IMD-pinned atom of visible molecules.
fn pin_overlay(state: &State, scene: &Scene) -> VectorOverlay {
    const NEEDLE: OverlayColor = (215, 220, 230, 255);
    const HEAD: OverlayColor = (235, 70, 70, 255);
    const OUTLINE: OverlayColor = (20, 24, 32, 230);

    let scale = state.volatile.mol_manip.pixels_per_point;
    let (x, y, w, h) = viewport_points(scene, scale);
    let mut overlay = overlay_at(scene, scale, (x, y));

    for target in mol_manip::pin_targets(state) {
        let Some(mol) = state.get_mol(target.0, target.1) else {
            continue;
        };
        if !mol.common().visible() {
            continue;
        }

        for &i in mol_manip::pinned_atoms(state, target) {
            let Some(&posit) = mol.common().atom_posits.get(i) else {
                continue;
            };
            let (visible, ndc) = scene.camera.in_view(posit.into());
            if !visible {
                continue;
            }

            let (px, py) = ((ndc.0 * 0.5 + 0.5) * w, (0.5 - ndc.1 * 0.5) * h);
            overlay.primitives.push(OverlayPrimitive::Line {
                start: (px, py),
                end: (px + 6., py - 9.),
                stroke: OverlayStroke::new(1.5, NEEDLE),
            });
            overlay.primitives.push(OverlayPrimitive::Circle {
                center: (px + 8., py - 12.),
                radius: 4.5,
                fill: Some(HEAD),
                stroke: Some(OverlayStroke::new(1., OUTLINE)),
            });
            overlay.primitives.push(OverlayPrimitive::Circle {
                center: (px, py),
                radius: 1.5,
                fill: Some(NEEDLE),
                stroke: None,
            });
        }
    }

    overlay
}

fn imd_overlay(state: &State, scene: &Scene) -> VectorOverlay {
    let scale = state.volatile.mol_manip.pixels_per_point;
    let (x, y, w, h) = viewport_points(scene, scale);
    let project = |position| {
        let (visible, ndc) = scene.camera.in_view(position);

        visible.then_some(((ndc.0 * 0.5 + 0.5) * w, (0.5 - ndc.1 * 0.5) * h))
    };

    let mut overlay = overlay_at(scene, scale, (x, y));
    let editor = &state.mol_editor;
    for &i in &editor.md.pinned_atoms {
        if let Some(atom) = editor.mol.common.atom_posits.get(i)
            && let Some(center) = project((*atom).into())
        {
            overlay.primitives.push(OverlayPrimitive::Circle {
                center,
                radius: 10.,
                fill: None,
                stroke: Some(OverlayStroke::new(2., (80, 220, 255, 255))),
            });
        }
    }

    if let Some((i, target)) = editor.md.pull_target
        && let Some(atom) = editor.mol.common.atom_posits.get(i)
        && let (Some(start), Some(end)) = (project((*atom).into()), project(target))
    {
        overlay.primitives.push(OverlayPrimitive::Line {
            start,
            end,
            stroke: OverlayStroke::new(2., HIGHLIGHT),
        });
        overlay.primitives.push(OverlayPrimitive::Circle {
            center: end,
            radius: 5.,
            fill: None,
            stroke: Some(OverlayStroke::new(2., HIGHLIGHT)),
        });
    }

    overlay
}

fn axis_color(axis: Axis) -> OverlayColor {
    match axis {
        Axis::X => X_COLOR,
        Axis::Y => Y_COLOR,
        Axis::Z => Z_COLOR,
    }
}

fn plane_points(camera: &Camera, axis: Axis) -> [(f32, f32); 4] {
    let (a, b) = axis.plane_axes();

    [(0.22, 0.22), (0.48, 0.22), (0.48, 0.48), (0.22, 0.48)]
        .map(|(x, y)| screen_point(world_to_view(camera, a * x + b * y), 48.))
}

fn segment_distance(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let v = (b.0 - a.0, b.1 - a.1);
    let t = (((p.0 - a.0) * v.0 + (p.1 - a.1) * v.1) / (v.0 * v.0 + v.1 * v.1).max(1.0e-6))
        .clamp(0., 1.);

    magnitude_2d((p.0 - a.0 - t * v.0, p.1 - a.1 - t * v.1))
}

/// The 3D viewport, in EGUI points. `scene.gui_size` and `scene.window_size` are physical pixels.
pub(crate) fn viewport_points(scene: &Scene, scale: f32) -> (f32, f32, f32, f32) {
    let (x, y, w, h) = graphics::viewport_rect(
        scene.gui_size,
        scene.window_size.0 as u32,
        scene.window_size.1 as u32,
        &graphics::UiSettings::default(),
        scale,
    );

    (x / scale, y / scale, w / scale, h / scale)
}

fn molecule_screen_center(state: &State, scene: &Scene) -> Option<(f32, f32)> {
    let target = state.volatile.mol_manip.mode.target()?;
    let position = manipulation_position(state, target)?;
    let (visible, ndc) = scene.camera.in_view(position);
    if !visible {
        return None;
    }
    let (x, y, w, h) = viewport_points(scene, state.volatile.mol_manip.pixels_per_point);

    Some((x + (ndc.0 * 0.5 + 0.5) * w, y + (0.5 - ndc.1 * 0.5) * h))
}

pub(crate) fn hit_test(state: &State, scene: &Scene, cursor: (f32, f32)) -> Option<Handle> {
    let scale = state.volatile.mol_manip.pixels_per_point;
    let cursor = (cursor.0 / scale, cursor.1 / scale);
    let (x, y, w, h) = viewport_points(scene, scale);
    if cursor.0 < x || cursor.1 < y || cursor.0 > x + w || cursor.1 > y + h {
        return None;
    }

    let camera_p = (cursor.0 - (x + w - CAMERA_INSET), cursor.1 - (y + 70.));
    let mut axes = project_axes(&scene.camera, Quaternion::new_identity());
    axes.sort_by(|a, b| a.view.z.total_cmp(&b.view.z));
    let mut ends: Vec<_> = axes
        .into_iter()
        .flat_map(|a| [(a, true), (a, false)])
        .collect();
    ends.sort_by(|(a, positive_a), (b, positive_b)| {
        (a.view.z * if *positive_a { 1. } else { -1. })
            .total_cmp(&(b.view.z * if *positive_b { 1. } else { -1. }))
    });
    for (axis, positive) in ends {
        let end = screen_point(axis.view, if positive { 42. } else { -42. * 0.8 });
        if magnitude_2d((camera_p.0 - end.0, camera_p.1 - end.1)) <= if positive { 11. } else { 7. }
        {
            return Some(Handle::Camera(axis.axis, positive));
        }
    }
    let center = molecule_screen_center(state, scene)?;
    let p = (cursor.0 - center.0, cursor.1 - center.1);
    if matches!(state.volatile.mol_manip.mode, ManipMode::Rotate(_)) {
        let mut best = (f32::INFINITY, Axis::X);
        for axis in Axis::ALL {
            for i in 0..RING_SEGMENTS {
                let a = ring_point(&scene.camera, axis, TAU * i as f32 / RING_SEGMENTS as f32);
                let b = ring_point(
                    &scene.camera,
                    axis,
                    TAU * (i + 1) as f32 / RING_SEGMENTS as f32,
                );
                let distance = segment_distance(p, a, b);
                if distance < best.0 {
                    best = (distance, axis);
                }
            }
        }

        return (best.0 <= 6.).then_some(Handle::Rotate(best.1));
    }
    for axis in Axis::ALL {
        let points = plane_points(&scene.camera, axis);
        let cross = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| {
            (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
        };
        let area = cross(points[0], points[1], points[3]);
        if area.abs() > 8. && (0..4).all(|i| cross(points[i], points[(i + 1) % 4], p) * area >= 0.)
        {
            return Some(Handle::MovePlane(axis));
        }
    }
    let mut best = (f32::INFINITY, Axis::X);
    for axis in axes {
        let end = screen_point(axis.view, 48.);
        let distance = segment_distance(p, scaled(end, 0.24), end);
        if distance < best.0 {
            best = (distance, axis.axis);
        }
    }

    (best.0 <= 7.).then_some(Handle::MoveAxis(best.1))
}

fn ring_point(camera: &Camera, axis: Axis, angle: f32) -> (f32, f32) {
    let (a, b) = axis.plane_axes();

    screen_point(
        world_to_view(camera, a * angle.cos() + b * angle.sin()),
        RING_RADIUS,
    )
}

pub(crate) fn ring_tangent_at(
    state: &State,
    scene: &Scene,
    axis: Axis,
    cursor: (f32, f32),
) -> Option<(f32, f32)> {
    let center = molecule_screen_center(state, scene)?;
    let scale = state.volatile.mol_manip.pixels_per_point;
    let p = (cursor.0 / scale - center.0, cursor.1 / scale - center.1);
    let (a, b) = axis.plane_axes();
    let mut best = (f32::INFINITY, (0., 0.));
    for i in 0..RING_SEGMENTS {
        let angle = TAU * i as f32 / RING_SEGMENTS as f32;
        let step = TAU / RING_SEGMENTS as f32;
        let start = ring_point(&scene.camera, axis, angle);
        let end = ring_point(&scene.camera, axis, angle + step);
        let midpoint = angle + step * 0.5;
        let depth = world_to_view(&scene.camera, a * midpoint.cos() + b * midpoint.sin()).z;
        let score = segment_distance(p, start, end) + depth * 1.0e-3;
        if score < best.0 {
            best = (score, (end.0 - start.0, end.1 - start.1));
        }
    }

    Some(best.1)
}

pub(crate) fn ring_drag_delta(
    state: &State,
    scene: &Scene,
    axis: Axis,
    previous: (f32, f32),
    cursor: (f32, f32),
) -> f32 {
    let Some(center) = molecule_screen_center(state, scene) else {
        return 0.;
    };
    let scale = state.volatile.mol_manip.pixels_per_point;
    let p = (previous.0 / scale - center.0, previous.1 / scale - center.1);
    let q = (cursor.0 / scale - center.0, cursor.1 / scale - center.1);
    let a = ring_point(&scene.camera, axis, 0.);
    let b = ring_point(&scene.camera, axis, TAU * 0.25);
    let determinant = a.0 * b.1 - a.1 * b.0;
    if determinant.abs() > RING_RADIUS * RING_RADIUS * 0.08 {
        let angle = |p: (f32, f32)| {
            ((a.0 * p.1 - a.1 * p.0) / determinant).atan2((p.0 * b.1 - p.1 * b.0) / determinant)
        };
        let delta = angle(q) - angle(p);

        return (delta + TAU * 0.5).rem_euclid(TAU) - TAU * 0.5;
    }
    let mut best = (f32::INFINITY, (0., 0.));
    for i in 0..RING_SEGMENTS {
        let angle = TAU * i as f32 / RING_SEGMENTS as f32;
        let start = ring_point(&scene.camera, axis, angle);
        let end = ring_point(&scene.camera, axis, angle + TAU / RING_SEGMENTS as f32);
        let distance = segment_distance(p, start, end);
        if distance < best.0 {
            best = (distance, (end.0 - start.0, end.1 - start.1));
        }
    }
    let tangent = state.volatile.mol_manip.ring_tangent.unwrap_or(best.1);

    ((q.0 - p.0) * tangent.0 + (q.1 - p.1) * tangent.1)
        / magnitude_2d(tangent).max(1.0e-3)
        / RING_RADIUS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pan_drag_tracks_pointer_and_keeps_orbit_radius() {
        check_pan_drag(
            ControlScheme::Arc {
                center: Vec3::new_zero(),
            },
            2.,
        );
    }

    #[test]
    fn pan_drag_tracks_pointer_in_free_camera() {
        check_pan_drag(ControlScheme::FreeCamera, 1.);
    }

    fn check_pan_drag(scheme: ControlScheme, scale: f32) {
        let mut state = State::default();
        let mut scene = Scene::default();
        let ctx = egui::Context::default();
        ctx.set_pixels_per_point(scale);
        let center = Vec3::new_zero();
        scene.input_settings.control_scheme = scheme;
        let size = egui::vec2(scene.window_size.0, scene.window_size.1) / scale;
        scene.camera.orientation = Quaternion::from_axis_angle(UP_VEC, 1.2);
        scene.camera.aspect = scene.window_size.0 / scene.window_size.1;
        scene.camera.update_proj_mat();
        let start = -scene.camera.orientation.rotate_vec(FWD_VEC) * 30.;
        scene.camera.position = start;
        let button = pan_button_rect(&scene, scale).unwrap().center();
        let end = button + egui::vec2(-100., 60.);
        let click = |pos, pressed| egui::Event::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: Default::default(),
        };
        let mut frame = |events| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                    events,
                    ..Default::default()
                },
                |ui| {
                    pan_control(
                        &mut state,
                        &mut scene,
                        ui.ctx(),
                        &mut EngineUpdates::default(),
                    )
                },
            );
            output.textures_delta.clear();
        };
        frame(vec![]);
        frame(vec![egui::Event::PointerMoved(button)]);
        assert!(ctx.egui_wants_pointer_input());
        frame(vec![click(button, true)]);
        frame(vec![egui::Event::PointerMoved(button.lerp(end, 0.5))]);
        frame(vec![
            egui::Event::PointerMoved(end),
            click(end, false),
            egui::Event::PointerMoved(button),
        ]);

        let (_, (x, y, _)) = scene.camera.in_view(center);
        assert!((x * size.x * 0.5 + 100.).abs() < 0.001);
        assert!((-y * size.y * 0.5 - 60.).abs() < 0.001);
        match scene.input_settings.control_scheme {
            ControlScheme::Arc { center: pivot } => {
                assert!((scene.camera.position - pivot - start).magnitude() < 0.001);
            }
            controls => assert_eq!(controls, scheme),
        }
        assert!(state.ui.pan_drag.is_none());
    }
}
