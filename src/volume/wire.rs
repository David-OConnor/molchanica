//! Contours on equally spaced planes through an isosurface.

use graphics::{Mesh, Vertex};
use lin_alg::f32::Vec3;

use super::SurfaceStyle;

fn position(v: &Vertex) -> Vec3 {
    let [x, y, z] = v.position;

    Vec3::new(x, y, z)
}

fn intersection((a, x): (&Vertex, f32), (b, y): (&Vertex, f32), plane: f32) -> Vertex {
    let t = (plane - x) / (y - x);
    let p = position(a) + (position(b) - position(a)) * t;
    let mut vertex = Vertex::new(p.to_arr(), a.normal + (b.normal - a.normal) * t);
    vertex.color = if t < 0.5 { a.color } else { b.color };

    vertex
}

fn ribbon(mesh: &mut Mesh, a: Vertex, b: Vertex, width: f32) {
    let direction = position(&b) - position(&a);
    let side = direction.cross(a.normal + b.normal);
    let length = side.magnitude();
    if length < 1e-8 {
        return;
    }

    let offset = side * (0.5 * width / length);
    let i = mesh.vertices.len();
    for v in [a, b] {
        for point in [position(&v) - offset, position(&v) + offset] {
            mesh.vertices.push(Vertex {
                position: point.to_arr(),
                ..v
            });
        }
    }
    mesh.indices.extend([i, i + 1, i + 2, i + 2, i + 1, i + 3]);
}

pub(super) fn net(surface: &Mesh, origin: Vec3, axes: [Vec3; 3], style: SurfaceStyle) -> Mesh {
    let mut mesh = Mesh::default();
    for axis in axes {
        let axis = axis.to_normalized() / style.spacing;
        for tri in surface.indices.chunks_exact(3) {
            let mut points = [tri[0], tri[1], tri[2]].map(|i| {
                let vertex = &surface.vertices[i];

                (vertex, (position(vertex) - origin).dot(axis))
            });
            points.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
            let [low, middle, high] = points;

            // Half-open interval so adjacent triangles don't draw a shared edge twice.
            for plane in low.1.ceil() as i32..high.1.ceil() as i32 {
                let plane = plane as f32;
                let a = intersection(low, high, plane);
                let b = if plane < middle.1 {
                    intersection(low, middle, plane)
                } else {
                    intersection(middle, high, plane)
                };
                ribbon(&mut mesh, a, b, style.width);
            }
        }
    }

    mesh
}
