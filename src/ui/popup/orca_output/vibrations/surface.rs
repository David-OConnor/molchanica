//! Harmonic mode pairs and the shared surface renderer.

use egui::{
    Align2, Color32, ComboBox, FontId, Mesh, Pos2, Sense, Shape, Slider, Stroke, Ui, Vec2, vec2,
};

use super::{Analysis, Mode, labeled_slider, preview::Preview};
use crate::{quantum_chem::vibrations::HarmonicPlane, ui::COL_SPACING};

pub(in crate::ui::popup::orca_output) const X: Color32 = Color32::from_rgb(100, 211, 255);
pub(in crate::ui::popup::orca_output) const Y: Color32 = Color32::from_rgb(255, 193, 108);
const N: usize = 32;

pub(super) struct Surface {
    pair: Option<(usize, usize)>,
    plane: Option<HarmonicPlane>,
    camera: Camera,
    span: f64,
    point: Vec2,
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            pair: None,
            plane: None,
            camera: Camera::default(),
            span: 0.06,
            point: Vec2::ZERO,
        }
    }
}

fn mode_name(m: &Mode) -> String {
    let f = m.data.frequency_cm1;
    let suffix = if m.data.imaginary { "i" } else { "" };

    format!("{} · {:.2}{suffix} cm^-1", m.data.mode, f.abs())
}

impl Surface {
    pub fn reset_view(&mut self) {
        self.camera = Camera::default();
        self.point = Vec2::ZERO;
    }

    pub fn show(&mut self, ui: &mut Ui, a: &Analysis, i: usize, preview: &mut Preview) {
        let mut j = match self.pair {
            Some((x, y)) if x == i => y,
            _ => match a.surface_partner(i) {
                Some(j) => j,
                None => {
                    ui.weak("Two displacement vectors are needed.");
                    return;
                }
            },
        };

        ui.horizontal_wrapped(|ui| {
            ui.colored_label(X, format!("X  ·  {}", mode_name(&a.modes[i])))
                .on_hover_text("Select the X mode in the mode list.");
            ui.colored_label(Y, "Y");
            ComboBox::from_id_salt("pes_y")
                .selected_text(mode_name(&a.modes[j]))
                .width(165.)
                .show_ui(ui, |ui| {
                    for (k, m) in a.modes.iter().enumerate() {
                        if k != i && !m.direction.is_empty() {
                            ui.selectable_value(&mut j, k, mode_name(m));
                        }
                    }
                })
                .response
                .on_hover_text("For a saddle, pair an imaginary mode with a stable one. The initial suggestion favors independent changes in nearby heavy-atom distances.");
            ui.checkbox(&mut preview.arrows, "Arrows")
                .on_hover_text("Combined displacement at the selected point, scaled to the largest visible motion.");
        });

        if self.pair != Some((i, j)) {
            self.pair = Some((i, j));
            self.plane = a.plane(i, j);
            self.point = Vec2::ZERO;
        }

        let Some(plane) = self.plane else {
            ui.weak("Missing curvature data.");
            return;
        };

        let height = (ui.available_height() - 84.).max(405.);
        let range = self.range(plane);
        self.plot(ui, height * 0.61, plane, range);

        let x = self.point.x as f64 * range[0];
        let y = self.point.y as f64 * range[1];
        ui.horizontal_wrapped(|ui| {
            ui.monospace(format!(
                "X {x:+.3} Å   Y {y:+.3} Å   ΔE {:+.3} kcal/mol",
                plane.energy(x, y)
            ));
            if ui.small_button("Center").clicked() {
                self.point = Vec2::ZERO;
            }
        });
        ui.horizontal_wrapped(|ui| {
            labeled_slider(
                ui,
                "Range:",
                Slider::new(&mut self.span, 0.01..=0.30)
                    .suffix(" Å")
                    .fixed_decimals(2),
            )
            .on_hover_text("Peak atom displacement per mode. When one direction is much stiffer, its range shrinks to keep both directions visible.");

            ui.add_space(COL_SPACING / 2.);
            ui.label(format!("X ±{:.3} Å  ·  Y ±{:.3} Å", range[0], range[1]));
        });
        preview.draw(ui, height * 0.39, a, &a.modes[i], x, Some((&a.modes[j], y)));
        ui.weak("Local harmonic estimate · other modes held fixed")
            .on_hover_text("The origin is the input structure. Curvature alone cannot predict reaction endpoints or barrier heights. Without a Hessian the modes are assumed uncoupled.");
    }

    fn range(&self, plane: HarmonicPlane) -> [f64; 2] {
        let k = [plane.xx.abs(), plane.yy.abs()];
        let soft = k[0].min(k[1]).max(1e-12);

        k.map(|v| self.span * (2. * soft / v.max(2. * soft)).sqrt())
    }

    fn plot(&mut self, ui: &mut Ui, height: f32, plane: HarmonicPlane, [rx, ry]: [f64; 2]) {
        let axis: Vec<_> = (0..=N).map(|i| 2. * i as f32 / N as f32 - 1.).collect();
        let energy = |p: Vec2| plane.energy(rx * p.x as f64, ry * p.y as f64);
        let values: Vec<_> = axis
            .iter()
            .flat_map(|&x| axis.iter().map(move |&y| energy(vec2(x, y))))
            .collect();
        let shape = if plane.xx * plane.yy < plane.xy * plane.xy {
            "Harmonic saddle"
        } else if plane.xx > 0. {
            "Harmonic bowl"
        } else {
            "Harmonic peak"
        };

        let mesh = SurfaceMesh {
            xs: &axis,
            ys: &axis,
            values: &values,
            selected: (self.point, energy(self.point)),
            harmonic: Some(shape),
            lows: &[],
            capped: false,
        };
        if let Some(hit) = self.camera.draw(ui, height, mesh) {
            self.point = hit;
        }
    }
}

pub(in crate::ui::popup::orca_output) struct SurfaceMesh<'a> {
    pub xs: &'a [f32],
    pub ys: &'a [f32],
    pub values: &'a [f64],
    pub selected: (Vec2, f64),
    pub harmonic: Option<&'a str>,
    pub lows: &'a [usize],
    pub capped: bool,
}

pub(in crate::ui::popup::orca_output) struct Camera {
    yaw: f32,
    tilt: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.32,
            tilt: 0.72,
        }
    }
}

impl Camera {
    pub fn scan() -> Self {
        Self {
            yaw: -0.7,
            tilt: 1.1,
        }
    }

    pub fn overhead(&mut self) {
        self.yaw = 0.;
        self.tilt = std::f32::consts::FRAC_PI_2;
    }

    pub fn draw(&mut self, ui: &mut Ui, height: f32, mesh: SurfaceMesh<'_>) -> Option<Vec2> {
        let SurfaceMesh {
            xs,
            ys,
            values,
            selected,
            harmonic,
            lows,
            capped,
        } = mesh;
        let (rect, response) =
            ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        let draw = ui.painter_at(rect);
        draw.rect_filled(rect, 7., Color32::from_rgb(20, 25, 34));
        if response.dragged() {
            let d = response.drag_delta();
            self.yaw += d.x * 0.012;
            self.tilt = (self.tilt + d.y * 0.009).clamp(0.12, 1.55);
        }

        let ny = ys.len();
        let low = values.iter().copied().fold(f64::INFINITY, f64::min);
        let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let zero = if harmonic.is_some() {
            0.
        } else {
            low.midpoint(high)
        };
        let scale = (high - zero).max(zero - low).max(1e-16);
        let (s, c) = self.yaw.sin_cos();
        let (tilt, up) = self.tilt.sin_cos();
        let depth = |p: Vec2| s * p.x - c * p.y;
        let local = |p: Vec2, e: f64| {
            vec2(
                c * p.x + s * p.y,
                depth(p) * tilt - 0.85 * up * ((e - zero) / scale) as f32,
            )
        };

        let mut vertices = Vec::new();
        let mut bounds = egui::Rect::NOTHING;
        for &x in xs {
            for &y in ys {
                let p = vec2(x, y);
                bounds.extend_with(local(p, values[vertices.len()]).to_pos2());
                vertices.push(p);
            }
        }

        let sx = (rect.width() - 56.) / bounds.width();
        let sy = (rect.height() - 73.) / bounds.height();
        let project = |p: Vec2, e: f64| {
            let v = local(p, e) - bounds.center().to_vec2();

            rect.center() + vec2(v.x * sx.min(sy * 1.9), v.y * sy)
        };
        let mut mesh = Mesh::default();
        for (&p, &e) in vertices.iter().zip(values) {
            let t = ((e - zero) / scale).clamp(-1., 1.) as f32;
            let color = if t < 0. {
                Color32::from_rgb(47, 132, 194)
            } else {
                Color32::from_rgb(220, 132, 66)
            };
            mesh.colored_vertex(
                project(p, e),
                Color32::from_rgb(76, 91, 109).lerp_to_gamma(color, t.abs().sqrt()),
            );
        }

        let mut cells = Vec::with_capacity(values.len());
        for i in 0..xs.len() - 1 {
            for j in 0..ys.len() - 1 {
                cells.push(i * ny + j);
            }
        }

        cells.sort_unstable_by(|&i, &j| depth(vertices[i]).total_cmp(&depth(vertices[j])));
        let pointer = response.hover_pos();
        let mut hit = None;
        for i in cells {
            let j = i + ny;
            let mut triangles = [[i, j, j + 1], [i, j + 1, i + 1]];
            if depth(vertices[j]) > depth(vertices[i + 1]) {
                triangles.reverse();
            }

            for tri in triangles {
                mesh.add_triangle(tri[0] as u32, tri[1] as u32, tri[2] as u32);
                if let Some(mouse) = pointer {
                    let [a, b, c] = tri.map(|k| vertices[k]);
                    let [pa, pb, pc] = tri.map(|k| mesh.vertices[k].pos);
                    if let Some([u, v]) = barycentric(mouse, pa, pb, pc) {
                        hit = Some(a + (b - a) * u + (c - a) * v);
                    }
                }
            }
        }
        draw.add(Shape::mesh(mesh));

        let screen = |i: usize| project(vertices[i], values[i]);
        for axis in [0, 1] {
            let (along, across) = if axis == 0 {
                (xs.len(), ny)
            } else {
                (ny, xs.len())
            };
            let stride = if harmonic.is_some() {
                4
            } else {
                across.div_ceil(36)
            };
            for i in (0..across).step_by(stride) {
                let line = (0..along)
                    .map(|j| screen(if axis == 0 { j * ny + i } else { i * ny + j }))
                    .collect();
                let stroke = if harmonic.is_some() && i == N / 2 {
                    Stroke::new(2.3, [X, Y][axis])
                } else {
                    Stroke::new(1., Color32::from_white_alpha(92))
                };
                draw.add(Shape::line(line, stroke));
            }
        }

        if harmonic.is_none() && vertices.len() <= 1200 {
            for i in 0..vertices.len() {
                draw.circle_filled(screen(i), 2., Color32::from_white_alpha(170));
            }
        }
        let axes = if harmonic.is_some() {
            [(N * ny + N / 2, "+X", X), (N / 2 * ny + N, "+Y", Y)]
        } else {
            [
                ((xs.len() - 1) * ny + ny / 2, "+X", X),
                ((xs.len() / 2) * ny + ny - 1, "+Y", Y),
            ]
        };
        for (i, name, color) in axes {
            let pos = screen(i);
            let offset = (pos - rect.center()).normalized() * 14.;
            draw.text(
                pos + offset,
                Align2::CENTER_CENTER,
                name,
                FontId::proportional(13.),
                color,
            );
        }

        if harmonic.is_some() {
            draw.circle_filled(project(Vec2::ZERO, 0.), 4., Color32::WHITE);
        }
        for &i in lows {
            draw.circle_stroke(
                screen(i),
                8.,
                Stroke::new(2., Color32::from_rgb(96, 244, 196)),
            );
        }
        if let Some(p) = pointer
            && hit.is_some()
        {
            draw.circle_stroke(p, 4., Stroke::new(1.5, Color32::WHITE));
        }

        let mark = project(selected.0, selected.1);
        draw.circle_filled(mark, 5., Color32::WHITE);
        draw.circle_stroke(mark, 5., Stroke::new(1.5, Color32::from_gray(30)));
        let shape = harmonic.unwrap_or(if capped {
            "Relaxed scan  ·  display capped"
        } else {
            "Relaxed scan  ·  zero at lowest sample"
        });
        draw.text(
            rect.left_top() + vec2(10., 7.),
            Align2::LEFT_TOP,
            format!("{shape}  ·  ΔE {low:+.3} to {high:+.3} kcal/mol"),
            FontId::proportional(12.),
            Color32::WHITE,
        );
        draw.text(
            rect.left_bottom() + vec2(10., -7.),
            Align2::LEFT_BOTTOM,
            "Drag to rotate  ·  click to inspect geometry",
            FontId::proportional(12.),
            Color32::from_gray(205),
        );

        hit.filter(|_| response.clicked())
    }
}

fn barycentric(p: Pos2, a: Pos2, b: Pos2, c: Pos2) -> Option<[f32; 2]> {
    let cross = |v: Vec2, w: Vec2| v.x * w.y - v.y * w.x;
    let det = cross(b - a, c - a);
    if det.abs() < 1e-6 {
        return None;
    }

    let u = cross(p - a, c - a) / det;
    let v = cross(b - a, p - a) / det;

    (u >= 0. && v >= 0. && u + v <= 1.).then_some([u, v])
}
