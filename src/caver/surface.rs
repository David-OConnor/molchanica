//! Sphere envelope and a local estimate of the asymmetric wall.

use graphics::{Mesh, Vertex};
use mcubes::{MarchingCubes, MeshSide};

use super::{Ball, Obstacle, Tunnel, grid::Grid};

pub struct Surfaces {
    pub envelope: Mesh,
    pub wall: Option<Mesh>,
}

fn mesh(grid: Grid) -> Mesh {
    let [x, y, z] = grid.dims;
    let spacing = (grid.step, grid.step, grid.step);
    let mc = MarchingCubes::new(
        (x, y, z),
        spacing,
        (1., 1., 1.),
        grid.origin,
        grid.values,
        0.,
    )
    .expect("grid dimensions match");
    let surface = mc.generate(MeshSide::OutsideOnly);
    let vertices = surface
        .vertices
        .into_iter()
        .map(|v| {
            let n = if super::valid(v.normal) {
                v.normal
            } else {
                graphics::UP_VEC
            };

            Vertex::new(v.posit.to_arr(), n)
        })
        .collect();

    Mesh {
        vertices,
        indices: surface.indices,
        material: 0,
    }
}

fn field(path: &Tunnel, extra: f32) -> Result<Grid, String> {
    let balls = path.samples.iter().map(|s| Ball {
        center: s.ball.center,
        radius: s.ball.radius + extra.min(s.ball.radius),
    });
    let mut grid = Grid::new(balls.clone(), 0.3, 0.9, 3_000_000)?;
    grid.values.fill(-0.9);

    for ball in balls {
        grid.paint(ball, 0.9, |v, d| *v = v.max(-d));
    }

    Ok(grid)
}

pub fn build(path: &Tunnel, atoms: &[Obstacle]) -> Result<Surfaces, String> {
    let envelope = mesh(field(path, 0.)?);
    let mut grid = field(path, 1.6)?;

    // Clip an expanded envelope against the vdW walls and keep the connected lumen.
    for a in atoms {
        grid.paint(a.ball, 0.9, |v, d| *v = v.min(d));
    }
    let start = grid.nearest(path.samples[0].ball.center);
    let wall = if grid.values[start] > 0. {
        let inside = grid.flood(start, |v| v > 0.);
        if path
            .samples
            .iter()
            .all(|s| inside[grid.nearest(s.ball.center)])
        {
            for (v, keep) in grid.values.iter_mut().zip(inside) {
                if !keep && *v > 0. {
                    *v = -*v;
                }
            }

            Some(mesh(grid))
        } else {
            None
        }
    } else {
        None
    };

    Ok(Surfaces { envelope, wall })
}
