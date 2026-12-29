//! Clearance along a fitted reference centerline.

use std::sync::{
    Arc, Weak,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use dynamics::snapshot::Snapshot;
use lin_alg::{f32::Vec3, f64::Vec3 as Point};

use super::{Ball, Neighbors, Obstacle};
use crate::superposition;

pub struct Frame {
    pub snapshot: Weak<Snapshot>,
    pub balls: Vec<Ball>,
    pub throat: Ball,
    pub distance: f32,
    pub rmsd: f32,
}

fn measure(
    snap: &Arc<Snapshot>,
    atoms: &[Obstacle],
    reference: &[Point],
    axis: &[Vec3],
) -> Result<Frame, String> {
    let mut current = Vec::with_capacity(atoms.len());
    let mut positions = Vec::with_capacity(atoms.len());
    for &atom in atoms {
        let Some(&p) = snap
            .atom_posits
            .get(atom.atom)
            .filter(|&&p| super::valid(p))
        else {
            return Err("Invalid or missing MD coordinates.".into());
        };

        current.push(Point::from(p));
        positions.push(Obstacle {
            ball: Ball {
                center: p,
                ..atom.ball
            },
            ..atom
        });
    }

    let transform = superposition::fit(&current, reference)?;
    let error = reference
        .iter()
        .zip(&current)
        .map(|(&a, &b)| (transform.apply(a) - b).magnitude_squared())
        .sum::<f64>();
    let rmsd = (error / reference.len() as f64).sqrt() as f32;
    if rmsd > 8. {
        return Err(format!(
            "Poor fit ({rmsd:.1} Å RMSD). Check atom order and unwrap the trajectory."
        ));
    }

    let neighbors = Neighbors::new(&positions);
    let mut balls: Vec<Ball> = Vec::with_capacity(axis.len());
    let mut throat = Ball {
        center: Vec3::new_zero(),
        radius: f32::MAX,
    };
    let mut distance = 0.;
    let mut length = 0.;

    for &p in axis {
        let center: Vec3 = transform.apply(p.into()).into();
        let radius = neighbors.clearance(center, center).radius;
        let ball = Ball {
            center,
            radius: radius.max(0.),
        };

        if let Some(prev) = balls.last() {
            let minimum = neighbors.segment(prev.center, center, throat.radius);
            if minimum.radius < throat.radius {
                distance = length + (minimum.center - prev.center).magnitude();
                throat = minimum;
                throat.radius = throat.radius.max(0.);
            }
            length += (center - prev.center).magnitude();
        }
        if ball.radius < throat.radius {
            distance = length;
            throat = ball;
        }
        balls.push(ball);
    }

    Ok(Frame {
        snapshot: Arc::downgrade(snap),
        balls,
        throat,
        distance,
        rmsd,
    })
}

pub fn measure_all(
    snaps: &[Arc<Snapshot>],
    atoms: &[Obstacle],
    axis: &[Vec3],
    cancel: &AtomicBool,
    progress: &AtomicUsize,
) -> Result<Vec<Frame>, String> {
    if snaps.len().saturating_mul(axis.len()) > 8_000_000 {
        return Err("Load fewer frames to keep the tunnel profiles under 8 million points.".into());
    }

    let reference: Vec<_> = atoms.iter().map(|a| Point::from(a.ball.center)).collect();
    let mut frames = Vec::with_capacity(snaps.len());

    for (i, snap) in snaps.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }

        frames.push(
            measure(snap, atoms, &reference, axis)
                .map_err(|e| format!("Loaded frame {i} · {e}"))?,
        );
        progress.store(i + 1, Ordering::Relaxed);
    }

    Ok(frames)
}
