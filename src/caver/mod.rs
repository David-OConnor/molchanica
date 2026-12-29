//! Access paths through a static structure. Distances are in Å.

mod grid;
pub mod profiles;
mod search;
pub mod surface;
pub mod track;

use std::collections::HashMap;

use lin_alg::f32::Vec3;
pub use search::find;

pub const MAX_PATHS: usize = 8;

#[derive(Clone, Copy, PartialEq)]
pub struct Settings {
    pub probe: f32,
    pub shell: f32,
    pub step: f32,
    pub max_paths: usize,
    pub hetero: bool,
    pub hydrogen: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            probe: 0.9,
            shell: 4.,
            step: 0.5,
            max_paths: 5,
            hetero: false,
            hydrogen: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ball {
    pub center: Vec3,
    pub radius: f32,
}

#[derive(Clone, Copy)]
pub struct Obstacle {
    pub ball: Ball,
    pub atom: usize,
}

pub struct Sample {
    pub ball: Ball,
    pub distance: f32,
    pub contacts: Vec<usize>,
}

pub struct Tunnel {
    pub name: String,
    pub samples: Vec<Sample>,
    pub throat: usize,
}

impl Tunnel {
    fn new(name: String, balls: Vec<Ball>, atoms: &Neighbors) -> Self {
        let mut samples = Vec::with_capacity(balls.len());
        let mut last = balls[0].center;
        let mut distance = 0.;
        let mut throat = 0;

        for ball in balls {
            distance += (ball.center - last).magnitude();
            last = ball.center;
            let mut contacts = Vec::new();
            atoms.visit(ball.center, ball.radius + 1., |a| {
                if (a.ball.center - ball.center).magnitude() <= ball.radius + a.ball.radius + 1. {
                    contacts.push(a.atom);
                }
            });
            samples.push(Sample {
                ball,
                distance,
                contacts,
            });
            if ball.radius < samples[throat].ball.radius {
                throat = samples.len() - 1;
            }
        }

        Self {
            name,
            samples,
            throat,
        }
    }

    pub fn bottleneck(&self) -> f32 {
        self.samples[self.throat].ball.radius
    }

    pub fn length(&self) -> f32 {
        self.samples.last().unwrap().distance
    }
}

pub fn valid(p: Vec3) -> bool {
    p.to_arr().iter().all(|v| v.abs() < 1e6)
}

const CELL: f32 = 6.;

#[derive(Default)]
struct Neighbors {
    bins: HashMap<[i32; 3], Vec<Obstacle>>,
    largest: f32,
}

fn cell(p: Vec3) -> [i32; 3] {
    p.to_arr().map(|v| (v / CELL).floor() as i32)
}

impl Neighbors {
    fn new(atoms: &[Obstacle]) -> Self {
        let mut result = Self::default();

        for &atom in atoms {
            result.largest = result.largest.max(atom.ball.radius);
            result
                .bins
                .entry(cell(atom.ball.center))
                .or_default()
                .push(atom);
        }

        result
    }

    fn visit(&self, p: Vec3, radius: f32, mut f: impl FnMut(&Obstacle)) {
        if radius > 20. {
            self.bins.values().flatten().for_each(f);

            return;
        }

        let pad = Vec3::splat(radius + self.largest);
        let lo = cell(p - pad);
        let hi = cell(p + pad);

        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    if let Some(atoms) = self.bins.get(&[x, y, z]) {
                        atoms.iter().for_each(&mut f);
                    }
                }
            }
        }
    }

    fn clearance(&self, a: Vec3, b: Vec3) -> Ball {
        let best = self.segment(a, b, 6.);
        if best.radius < 6. {
            return best;
        }

        self.segment(a, b, f32::INFINITY)
    }

    /// Minimum clearance along the whole segment, capped at limit.
    fn segment(&self, a: Vec3, b: Vec3, limit: f32) -> Ball {
        let mut best = Ball {
            center: a,
            radius: limit,
        };
        let delta = b - a;
        let d2 = delta.magnitude_squared().max(1e-12);

        self.visit((a + b) * 0.5, limit + d2.sqrt() * 0.5, |atom| {
            let t = ((atom.ball.center - a).dot(delta) / d2).clamp(0., 1.);
            let center = a + delta * t;
            let radius = (atom.ball.center - center).magnitude() - atom.ball.radius;
            if radius < best.radius {
                best = Ball { center, radius };
            }
        });

        best
    }
}
