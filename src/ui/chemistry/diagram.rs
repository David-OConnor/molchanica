use chematic::core::{self, AtomIdx, BondOrder};
use egui::{Align2, Color32, FontId, Pos2, Sense, Stroke, Ui, vec2};

use crate::chemistry::Structure;

fn label(item: &Structure, i: AtomIdx) -> String {
    let atom = item.mol.atom(i);
    let mut s = atom.isotope.map(|v| v.to_string()).unwrap_or_default();
    s.push_str(atom.element.symbol());
    match core::implicit_hcount(&item.mol, i) {
        0 => (),
        1 => s.push('H'),
        n => s.push_str(&format!("H{n}")),
    }
    match atom.charge {
        0 => (),
        1 => s.push('+'),
        -1 => s.push('−'),
        v => s.push_str(&format!("{v:+}")),
    }

    s
}

/// Hover previews are local. Only clicks change the scene selection.
pub(super) fn draw(
    ui: &mut Ui,
    item: &Structure,
    selected: &[usize],
    number: bool,
) -> Option<usize> {
    let width = ui.available_width().clamp(170., 480.);
    let (rect, response) = ui.allocate_exact_size(
        vec2(width, (width * 0.65).clamp(160., 285.)),
        Sense::click(),
    );
    if item.xy.is_empty() || !ui.is_rect_visible(rect) {
        return None;
    }

    let mut min = vec2(f32::INFINITY, f32::INFINITY);
    let mut max = -min;
    for &[x, y] in &item.xy {
        let p = vec2(x, y);
        min = min.min(p);
        max = max.max(p);
    }
    let scale = ((width - 68.) / (max.x - min.x).max(1.))
        .min((rect.height() - 50.) / (max.y - min.y).max(1.))
        .min(57.);
    let points: Vec<Pos2> = item
        .xy
        .iter()
        .map(|&[x, y]| rect.center() + (vec2(x, y) - (min + max) * 0.5) * scale)
        .collect();
    let hover = response.hover_pos().and_then(|pos| {
        points
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.distance(pos)))
            .filter(|&(_, d)| d < 15.)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    });

    let painter = ui.painter_at(rect);
    let bg = Color32::from_rgb(245, 248, 250);
    let ink = Color32::from_rgb(43, 59, 73);
    painter.rect_filled(rect, 6., bg);
    for (i, &p) in points.iter().enumerate() {
        if hover == Some(i) || selected.contains(&i) {
            painter.circle_filled(p, 12., Color32::from_rgb(255, 204, 91));
        }
    }
    for (_, bond) in item.mol.bonds() {
        let (a, b) = (points[bond.atom1.0 as usize], points[bond.atom2.0 as usize]);
        let d = b - a;
        if d.length() < 0.01 {
            continue;
        }

        let offset = vec2(-d.y, d.x).normalized() * 2.2;
        let line = |shift: f32| {
            painter.line_segment(
                [a + offset * shift, b + offset * shift],
                Stroke::new(1.65, ink),
            )
        };
        match bond.order {
            BondOrder::Double => {
                line(-1.);
                line(1.);
            }
            BondOrder::Triple => {
                line(-1.7);
                line(0.);
                line(1.7);
            }
            BondOrder::Aromatic => {
                line(-0.8);
                for j in 0..3 {
                    let start = a + d * (0.12 + j as f32 * 0.28) + offset;
                    painter.line_segment([start, start + d * 0.16], Stroke::new(1.3, ink));
                }
            }
            _ => {
                line(0.);
            }
        }
    }
    for (idx, atom) in item.mol.atoms() {
        let i = idx.0 as usize;
        let p = points[i];
        let color = match atom.element.atomic_number() {
            6 if atom.charge == 0
                && atom.isotope.is_none()
                && item.mol.neighbors(idx).next().is_some() =>
            {
                None
            }
            7 => Some(Color32::from_rgb(39, 83, 193)),
            8 => Some(Color32::from_rgb(194, 40, 36)),
            9 | 17 | 35 | 53 => Some(Color32::from_rgb(26, 123, 69)),
            16 => Some(Color32::from_rgb(163, 104, 10)),
            _ => Some(ink),
        };
        if let Some(c) = color {
            let text = label(item, idx);
            let font = FontId::proportional(14.);
            let galley = painter.layout_no_wrap(text, font, c);
            let size = galley.size();
            if hover != Some(i) && !selected.contains(&i) {
                painter.rect_filled(egui::Rect::from_center_size(p, size), 2., bg);
            }
            painter.galley(p - size * 0.5, galley, c);
        }
        if number || hover == Some(i) {
            painter.text(
                p + vec2(5., -11.),
                Align2::LEFT_CENTER,
                (i + 1).to_string(),
                FontId::monospace(11.),
                ink,
            );
        }
    }
    let clicked = response.clicked();
    if let Some(i) = hover {
        let info = item
            .atom_info
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("Atom {} · {}", i + 1, label(item, AtomIdx(i as u32))));
        response.on_hover_text(info);
    }

    hover.filter(|_| clicked)
}
