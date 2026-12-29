use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    sync::atomic::{AtomicBool, Ordering},
};

use lin_alg::f32::Vec3;

use super::{Ball, Neighbors, Obstacle, Settings, Tunnel, grid::Grid};

const MAX_CELLS: usize = 16_000_000;
const SNAP: f32 = 5.;

fn start(grid: &Grid, bulk: &[bool], seed: Vec3, probe: f32) -> Result<usize, String> {
    let nearest = grid.nearest(seed);
    if bulk[nearest] {
        return Err(
            "Start is in bulk solvent. Pick a deeper point or increase the solvent shell.".into(),
        );
    }

    let mut best = None;
    let mut score = f32::INFINITY;
    let preferred = probe.max(1.4);

    let [x, y, z] = grid.coords(nearest);
    let [nx, ny, nz] = grid.dims;
    let n = (SNAP / grid.step).ceil() as usize;

    for k in z.saturating_sub(n)..=(z + n).min(nz - 1) {
        for j in y.saturating_sub(n)..=(y + n).min(ny - 1) {
            for l in x.saturating_sub(n)..=(x + n).min(nx - 1) {
                let i = l + nx * (j + ny * k);
                let r = grid.values[i];
                if r < probe || bulk[i] {
                    continue;
                }

                let d = (grid.position(i) - seed).magnitude();
                let cost = d + 3. * (preferred - r).max(0.);
                if d <= SNAP && cost < score {
                    score = cost;
                    best = Some(i);
                }
            }
        }
    }

    best.ok_or_else(|| {
        "No space for the probe within 5 Å of this start. Try a different point or a smaller probe."
            .into()
    })
}

fn steps(grid: &Grid) -> Vec<(isize, f32)> {
    let [nx, ny, _] = grid.dims;
    let mut result = Vec::new();

    for x in -1..=1isize {
        for y in -1..=1isize {
            for z in -1..=1isize {
                if x == 0 && y == 0 && z == 0 {
                    continue;
                }

                let offset = x + nx as isize * y + (nx * ny) as isize * z;
                let length = ((x * x + y * y + z * z) as f32).sqrt() * grid.step;
                result.push((offset, length));
            }
        }
    }

    result
}

// A probe anywhere inside this reduced sphere can go straight to its solvent center.
fn outlets(grid: &Grid, radius: f32) -> Vec<[isize; 3]> {
    let n = (radius / grid.step).floor() as isize;
    let mut offsets = Vec::new();

    for z in -n..=n {
        for y in -n..=n {
            for x in -n..=n {
                let d2 = x * x + y * y + z * z;
                if d2 as f32 * grid.step * grid.step <= radius * radius {
                    offsets.push((d2, [x, y, z]));
                }
            }
        }
    }
    offsets.sort_unstable();

    offsets.into_iter().map(|(_, v)| v).collect()
}

fn outlet(grid: &Grid, i: usize, bulk: &[bool], offsets: &[[isize; 3]]) -> Option<usize> {
    let [nx, ny, nz] = grid.dims;
    let [x, y, z] = grid.coords(i);

    offsets.iter().find_map(|&[dx, dy, dz]| {
        let (a, b, c) = (
            x.wrapping_add_signed(dx),
            y.wrapping_add_signed(dy),
            z.wrapping_add_signed(dz),
        );
        if a >= nx || b >= ny || c >= nz {
            return None;
        }
        let j = a + nx * (b + ny * c);

        bulk[j].then_some(j)
    })
}

fn trace(grid: &Grid, parents: &[u32], mut i: usize) -> Vec<Vec3> {
    let mut path = vec![grid.position(i)];

    while parents[i] != u32::MAX {
        i = parents[i] as usize;
        path.push(grid.position(i));
    }
    path.reverse();

    path
}

fn distinct(path: &[Vec3], paths: &[Tunnel], shell: f32) -> bool {
    let end = *path.last().unwrap();

    paths.iter().all(|other| {
        let samples = &other.samples;
        if (end - samples.last().unwrap().ball.center).magnitude() < 1.5 * shell {
            return false;
        }

        // Two ends on the same flared mouth can be far apart.
        path.iter()
            .rev()
            .take_while(|p| {
                samples
                    .iter()
                    .all(|s| (s.ball.center - **p).magnitude_squared() > 4.)
            })
            .map(|p| (*p - end).magnitude())
            .any(|d| d >= shell)
    })
}

fn refine(points: &mut [Vec3], atoms: &Neighbors, settings: Settings) -> Vec<Ball> {
    let limit = settings.shell + 2.;
    let mut next = points.to_vec();

    // Smooth corners, then move toward the widest nearby point in the normal plane.
    for step in [
        settings.step * 0.5,
        settings.step * 0.25,
        settings.step * 0.125,
    ] {
        for i in 1..points.len() - 1 {
            let (a, p, b) = (next[i - 1], points[i], points[i + 1]);
            let tangent = (b - a).to_normalized();
            let axis = if tangent.x.abs() < 0.8 {
                Vec3::new(1., 0., 0.)
            } else {
                Vec3::new(0., 1., 0.)
            };
            let u = tangent.cross(axis).to_normalized() * step;
            let v = tangent.cross(u);
            let mid = (a + b) * 0.5;
            let q = (p + mid) * 0.5;
            let score = |x| atoms.segment(x, x, limit).radius - 0.4 * (x - mid).magnitude();
            let mut best = score(p);

            for trial in [
                q,
                q + u,
                q - u,
                q + v,
                q - v,
                q + u + v,
                q - u - v,
                q + u - v,
                q - u + v,
            ] {
                let value = score(trial);
                if value > best
                    && atoms.segment(a, trial, settings.probe).radius >= settings.probe
                    && atoms.segment(trial, b, settings.probe).radius >= settings.probe
                {
                    next[i] = trial;
                    best = value;
                }
            }
        }
        points.copy_from_slice(&next);
    }

    // Include exact segment minima between regular profile points.
    let mut balls = vec![atoms.clearance(points[0], points[0])];
    for pair in points.windows(2) {
        let delta = pair[1] - pair[0];
        let count = (delta.magnitude() / 0.45).ceil().max(1.) as usize;
        for j in 1..=count {
            let prev = *balls.last().unwrap();
            let p = pair[0] + delta * (j as f32 / count as f32);
            let end = atoms.clearance(p, p);
            let min = atoms.segment(prev.center, p, prev.radius.min(end.radius));
            if min.radius < prev.radius.min(end.radius) - 1e-5 {
                balls.push(min);
            }
            balls.push(end);
        }
    }

    balls
}

pub fn find(
    atoms: &[Obstacle],
    seed: Vec3,
    settings: Settings,
    cancel: &AtomicBool,
) -> Result<Vec<Tunnel>, String> {
    if atoms.is_empty() || !super::valid(seed) || atoms.iter().any(|a| !super::valid(a.ball.center))
    {
        return Err("Check the protein coordinates and starting point.".into());
    }

    let Settings {
        step,
        shell,
        probe,
        max_paths,
        ..
    } = settings;
    if shell <= probe
        || !(0.2..=3.5).contains(&probe)
        || !(2.0..=6.).contains(&shell)
        || !(0.25..=1.).contains(&step)
        || !(1..=super::MAX_PATHS).contains(&max_paths)
    {
        return Err("Check grid settings and choose a solvent shell larger than the probe.".into());
    }

    let mut grid = Grid::new(
        atoms.iter().map(|a| a.ball),
        step,
        shell + step * 2.,
        MAX_CELLS,
    )?;
    for a in atoms {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }

        grid.paint(a.ball, shell + step * 2., |v, d| *v = v.min(d));
    }

    let bulk = grid.flood(0, |r| r >= shell);
    let root = start(&grid, &bulk, seed, probe)?;
    let neighbors = Neighbors::new(atoms);
    let mut costs = vec![f32::INFINITY; grid.values.len()];
    let mut parent = vec![u32::MAX; grid.values.len()];
    let mut queue = BinaryHeap::from([Reverse((0u32, root))]);
    let moves = steps(&grid);
    let offsets = outlets(&grid, shell - probe);
    let mut paths = Vec::new();
    costs[root] = 0.;

    // Positive floats sort by their bits.
    while let Some(Reverse((bits, i))) = queue.pop() {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        if bits != costs[i].to_bits() {
            continue;
        }

        if let Some(exit) = outlet(&grid, i, &bulk, &offsets) {
            if i == root {
                return Err(
                    "Start already accessible to bulk solvent. Pick a deeper point.".into(),
                );
            }

            let mut path = trace(&grid, &parent, i);
            if exit != i {
                path.push(grid.position(exit));
            }
            if path.len() < 2 || !distinct(&path, &paths, shell) {
                continue;
            }

            let balls = refine(&mut path, &neighbors, settings);
            if balls.iter().any(|b| b.radius < probe) {
                continue;
            }

            let name = format!("Tunnel {}", paths.len() + 1);
            paths.push(Tunnel::new(name, balls, &neighbors));
            if paths.len() >= max_paths {
                break;
            }

            continue;
        }

        // Padding guarantees every face is in bulk solvent.
        let r = grid.values[i];
        for &(offset, length) in &moves {
            let j = i.wrapping_add_signed(offset);
            let s = grid.values[j];
            if s < probe || costs[j] <= costs[i] {
                continue;
            }

            let new = costs[i] + length / (0.5 * (r + s)).powi(2);
            if new >= costs[j] {
                continue;
            }

            // Clearance is 1-Lipschitz. Check uncertain edges against the atoms.
            if (r + s - length) * 0.5 < probe
                && neighbors
                    .segment(grid.position(i), grid.position(j), probe)
                    .radius
                    < probe
            {
                continue;
            }

            costs[j] = new;
            parent[j] = i as u32;
            queue.push(Reverse((new.to_bits(), j)));
        }
    }

    if paths.is_empty() {
        return Err(
            "No path to solvent. Try a smaller probe, finer grid or different start.".into(),
        );
    }

    Ok(paths)
}
