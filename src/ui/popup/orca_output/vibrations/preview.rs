//! Orthographic ball-and-stick view for normal modes and sampled geometries.

use std::collections::HashMap;

use egui::{
    Align2, Color32, FontId, Painter, Pos2, Rect, Sense, Shape, Stroke, TextureHandle, Ui, Vec2,
    pos2, vec2,
};
use lin_alg::f64::{Quaternion, Vec3, X_VEC, Y_VEC};
use na_seq::Element;

use super::{Analysis, Mode};
use crate::quantum_chem::vibrations::Atom;

pub(in crate::ui::popup::orca_output) struct Preview {
    pub arrows: bool,
    pub scale: f64,
    pub cutoff: u32,
    pub focus: bool,
    rotation: Quaternion,
    zoom: f32,
    pan: Vec2,
    spheres: HashMap<Element, TextureHandle>,
}

impl Default for Preview {
    fn default() -> Self {
        Self {
            arrows: true,
            scale: 1.,
            cutoff: 10,
            focus: false,
            rotation: initial_rotation(),
            zoom: 1.,
            pan: Vec2::ZERO,
            spheres: HashMap::new(),
        }
    }
}

fn initial_rotation() -> Quaternion {
    Quaternion::from_axis_angle(X_VEC, -0.85) * Quaternion::from_axis_angle(Y_VEC, 0.35)
}

impl Preview {
    pub fn reset(&mut self) {
        self.rotation = initial_rotation();
        self.zoom = 1.;
        self.pan = Vec2::ZERO;
    }

    pub fn draw(
        &mut self,
        ui: &mut Ui,
        height: f32,
        a: &Analysis,
        mode: &Mode,
        displacement: f64,
        second: Option<(&Mode, f64)>,
    ) {
        let visible = visible_atoms(a, mode, self.focus);
        let offset = |i: usize| {
            mode.direction[i] * displacement
                + second.map_or_else(Vec3::default, |(m, y)| m.direction[i] * y)
        };

        self.render(
            ui,
            height,
            &a.atoms,
            &a.bonds,
            visible,
            offset,
            second.is_none().then_some(mode),
            None,
        );
    }

    pub fn geometry(
        &mut self,
        ui: &mut Ui,
        height: f32,
        atoms: &[Atom],
        bonds: &[[usize; 2]],
        indices: &[usize],
    ) {
        self.render(
            ui,
            height,
            atoms,
            bonds,
            vec![true; atoms.len()],
            |_| Vec3::default(),
            None,
            Some(indices),
        );
    }

    fn render(
        &mut self,
        ui: &mut Ui,
        height: f32,
        atoms: &[Atom],
        bonds: &[[usize; 2]],
        visible: Vec<bool>,
        offset: impl Fn(usize) -> Vec3,
        single: Option<&Mode>,
        indices: Option<&[usize]>,
    ) {
        let size = vec2(ui.available_width(), height);
        let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let draw = ui.painter_at(rect);
        draw.rect_filled(rect, 7., Color32::from_rgb(20, 25, 34));

        let delta = response.drag_delta();
        if response.dragged_by(egui::PointerButton::Secondary) {
            self.pan += delta;
        } else if response.dragged() {
            let yaw = Quaternion::from_axis_angle(Y_VEC, delta.x as f64 * 0.012);
            let pitch = Quaternion::from_axis_angle(X_VEC, delta.y as f64 * 0.012);
            self.rotation = (yaw * pitch * self.rotation).to_normalized();
        }
        if response.hovered() {
            let scroll = ui.input_mut(|i| std::mem::take(&mut i.smooth_scroll_delta.y));
            self.zoom = (self.zoom * (scroll * 0.004).exp()).clamp(0.25, 16.);
        }
        if response.double_clicked() {
            self.reset();
        }

        let (center, radius) = bounds(atoms, &visible);
        let scale =
            self.zoom * (rect.height() - 34.).min(rect.width() - 12.) / (2. * radius as f32);
        let origin = rect.center() + self.pan - vec2(0., 6.);
        let screen = |v: Vec3| vec2(v.x as f32, -v.y as f32) * scale;
        let positions: Vec<_> = atoms
            .iter()
            .enumerate()
            .map(|(i, atom)| {
                let p = self.rotation.rotate_vec(atom.pos - center + offset(i));

                (origin + screen(p), p.z)
            })
            .collect();

        let mut order: Vec<_> = (0..positions.len()).filter(|&i| visible[i]).collect();
        order.sort_unstable_by(|&i, &j| positions[i].1.total_cmp(&positions[j].1));

        let width = (scale * 0.115).clamp(1., 14.);
        for &[i, j] in bonds {
            let (p, _) = positions[i];
            let (q, _) = positions[j];
            if visible[i] && visible[j] {
                draw.line_segment([p, q], Stroke::new(width, Color32::from_gray(116)));
                draw.line_segment([p, q], Stroke::new(width * 0.52, Color32::from_gray(178)));
            }
        }

        let mut hovered = None;
        for &i in &order {
            let (point, _) = positions[i];
            let element = atoms[i].element;
            let texture = self
                .spheres
                .entry(element)
                .or_insert_with(|| sphere(ui, element));
            let r = if element == Element::Hydrogen {
                0.17
            } else {
                0.27
            };
            let r = (r * scale).clamp(2.3, 70.);
            draw.image(
                texture.id(),
                Rect::from_center_size(point, Vec2::splat(2. * r)),
                Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
                Color32::WHITE,
            );
            if response
                .hover_pos()
                .is_some_and(|p| p.distance(point) <= r.max(6.))
            {
                hovered = Some(i);
            }
        }

        if self.arrows && indices.is_none() {
            let peak = if single.is_none() {
                order
                    .iter()
                    .map(|&i| offset(i).magnitude())
                    .fold(1e-12, f64::max)
            } else {
                1.
            };

            for &i in &order {
                let d = single.map_or_else(|| offset(i) / peak, |m| m.direction[i]);
                if d.magnitude() * 100. + 1e-8 >= self.cutoff as f64 {
                    let arrow = screen(self.rotation.rotate_vec(d) * self.scale);

                    draw_arrow(&draw, positions[i].0, arrow);
                }
            }
        }

        let caption = if let Some(i) = hovered
            && let Some(indices) = indices
        {
            let p = atoms[i].pos;

            format!(
                "{}{}  ·  {:.3}, {:.3}, {:.3} Å",
                atoms[i].label, indices[i], p.x, p.y, p.z
            )
        } else if let Some(i) = hovered
            && single.is_none()
        {
            format!(
                "{}{}  ·  {:.3} Å from center",
                atoms[i].label,
                i,
                offset(i).magnitude()
            )
        } else if let Some(i) = hovered {
            let d = single.unwrap().direction[i].magnitude();
            format!(
                "{}{}  ·  {:.1}% of peak  ·  {:.3} Å from center",
                atoms[i].label,
                i,
                d * 100.,
                offset(i).magnitude()
            )
        } else {
            format!(
                "{} shown  ·  drag to orbit  ·  scroll to zoom  ·  right-drag to pan",
                order.len()
            )
        };
        draw.text(
            rect.left_bottom() + vec2(10., -7.),
            Align2::LEFT_BOTTOM,
            caption,
            FontId::proportional(12.),
            Color32::from_gray(200),
        );
    }
}

fn visible_atoms(a: &Analysis, mode: &Mode, focus: bool) -> Vec<bool> {
    if !focus {
        return vec![true; a.atoms.len()];
    }

    let mut visible: Vec<_> = mode
        .direction
        .iter()
        .map(|d| d.magnitude() >= 0.2)
        .collect();
    for _ in 0..3 {
        let prior = visible.clone();
        for &[i, j] in &a.bonds {
            visible[i] |= prior[j];
            visible[j] |= prior[i];
        }
    }

    visible
}

fn bounds(atoms: &[Atom], visible: &[bool]) -> (Vec3, f64) {
    let points = atoms
        .iter()
        .zip(visible)
        .filter(|(_, show)| **show)
        .map(|(atom, _)| atom.pos);
    let center = points.clone().fold(Vec3::default(), |p, q| p + q) / points.clone().count() as f64;
    let extent = points.map(|p| (p - center).magnitude()).fold(0., f64::max);

    (center, extent + 0.9)
}

fn draw_arrow(draw: &Painter, start: Pos2, v: Vec2) {
    let len = v.length();
    if len < 2. {
        return;
    }

    let end = start + v;
    let tip = v / len * (len * 0.36).min(10.);
    let side = tip.rot90() * 0.46;
    let color = Color32::from_rgb(255, 84, 82);
    draw.line_segment(
        [start, end - tip * 0.6],
        Stroke::new(3.5, Color32::from_black_alpha(160)),
    );
    draw.line_segment([start, end - tip * 0.6], Stroke::new(2., color));
    draw.add(Shape::convex_polygon(
        vec![end, end - tip + side, end - tip - side],
        color,
        Stroke::NONE,
    ));
}

/// A lit sphere projects to the same disk at every orientation.
fn sphere(ui: &Ui, element: Element) -> TextureHandle {
    const N: usize = 96;
    let base = match element {
        Element::Carbon => Color32::from_rgb(133, 148, 167),
        Element::Nitrogen => Color32::from_rgb(80, 139, 255),
        Element::Chlorine => Color32::from_rgb(62, 223, 128),
        _ => {
            let (r, g, b) = element.color();

            Color32::from_rgb((r * 255.) as u8, (g * 255.) as u8, (b * 255.) as u8)
        }
    };

    let mut pixels = Vec::with_capacity(N * N);
    for i in 0..N * N {
        let x = (2. * (i % N) as f32 + 1.) / N as f32 - 1.;
        let y = (2. * (i / N) as f32 + 1.) / N as f32 - 1.;
        let z2 = 1. - x * x - y * y;
        if z2 <= 0. {
            pixels.push(Color32::TRANSPARENT);
            continue;
        }

        let z = z2.sqrt();
        let light = (0.8 * z - 0.35 * x - 0.48 * y).max(0.);
        let highlight = (0.947 * z - 0.19 * x - 0.255 * y).max(0.).powi(70);
        let color = Color32::BLACK
            .lerp_to_gamma(base, 0.43 + 0.57 * light)
            .lerp_to_gamma(Color32::WHITE, highlight * 0.8);
        pixels.push(color.gamma_multiply((z2 * N as f32 * 0.5).min(1.)));
    }

    ui.ctx().load_texture(
        "Mode atom",
        egui::ColorImage::new([N, N], pixels),
        egui::TextureOptions::LINEAR,
    )
}
