//! Cartesian L-BFGS geometry optimization in atomic units. Each trial geometry requires a new SCF calculation.

use std::{collections::VecDeque, io};

use serde::{Deserialize, Serialize};

use super::{
    Settings, System,
    scf::{self, Energy, Iteration},
};

/// Step limit and gradient tolerance for geometry optimization.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Optimization {
    pub max_steps: u32,
    /// Maximum absolute Cartesian gradient component, Hartree/bohr.
    pub max_gradient: f64,
}

impl Default for Optimization {
    fn default() -> Self {
        Self {
            max_steps: 100,
            max_gradient: 4.5e-4,
        }
    }
}

impl Optimization {
    pub fn validate(self) -> io::Result<()> {
        if self.max_steps == 0 || !self.max_gradient.is_finite() || self.max_gradient <= 0. {
            return Err(io::Error::other(
                "Enter a positive optimization step limit and gradient tolerance.",
            ));
        }

        Ok(())
    }
}

/// Reports an SCF iteration at a trial geometry or the energy and gradient of an accepted geometry.
pub enum OptimizationEvent<'a> {
    Scf {
        step: u32,
        trial: u32,
        iteration: Iteration,
    },
    Accepted {
        step: u32,
        energy: &'a Energy,
        gradient: &'a [f64],
    },
}

/// Last accepted energy and gradient. Check `converged` in case the step limit was reached.
pub struct Minimum {
    pub energy: Energy,
    pub gradient: Vec<f64>,
    pub initial_energy: f64,
    pub steps: u32,
    pub converged: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Position and gradient changes from an accepted step, used to choose the next L-BFGS direction.
struct Update {
    dx: Vec<f64>,
    dg: Vec<f64>,
    curvature: f64,
}

fn direction(history: &VecDeque<Update>, gradient: &[f64]) -> Vec<f64> {
    // Two-loop inverse Hessian product.
    let mut p = gradient.to_vec();
    let mut alpha = Vec::with_capacity(history.len());
    for h in history.iter().rev() {
        let a = dot(&h.dx, &p) / h.curvature;
        alpha.push(a);
        for (v, y) in p.iter_mut().zip(&h.dg) {
            *v -= a * y;
        }
    }

    let scale = history
        .back()
        .map_or(2.0, |h| h.curvature / dot(&h.dg, &h.dg));
    for v in &mut p {
        *v *= scale;
    }
    for (h, a) in history.iter().zip(alpha.into_iter().rev()) {
        let b = dot(&h.dg, &p) / h.curvature;
        for (v, x) in p.iter_mut().zip(&h.dx) {
            *v += (a - b) * x;
        }
    }

    // Cap each atom's displacement at 0.3 bohr.
    let max = p
        .chunks_exact(3)
        .map(|v| dot(v, v).sqrt())
        .fold(0.0, f64::max);
    let factor = -0.3 / max.max(0.3);
    for v in &mut p {
        *v *= factor;
    }

    p
}

pub fn optimize(
    system: &System,
    settings: &Settings,
    options: Optimization,
    mut progress: impl FnMut(OptimizationEvent<'_>) -> io::Result<()>,
) -> io::Result<Minimum> {
    options.validate()?;
    let mut history = VecDeque::new();
    let (mut energy, mut gradient) = scf::gradient(system, settings, |iteration| {
        progress(OptimizationEvent::Scf {
            step: 0,
            trial: 0,
            iteration,
        })
    })?;
    let initial_energy = energy.total;
    let mut steps = 0;

    loop {
        progress(OptimizationEvent::Accepted {
            step: steps,
            energy: &energy,
            gradient: &gradient,
        })?;
        let rms = (dot(&gradient, &gradient) / gradient.len() as f64).sqrt();
        let converged = gradient.iter().all(|g| g.abs() <= options.max_gradient)
            && rms <= options.max_gradient * (2.0 / 3.0);
        if converged || steps == options.max_steps {
            return Ok(Minimum {
                energy,
                gradient,
                initial_energy,
                steps,
                converged,
            });
        }

        let mut dx = direction(&history, &gradient);
        let mut trial = 0;
        let (next, g) = loop {
            trial += 1;
            let mut candidate = energy.properties.system.clone();
            for (x, delta) in candidate.xyz.iter_mut().zip(&dx) {
                *x += delta;
            }

            let result = scf::gradient_from(
                &candidate,
                settings,
                Some(&energy.properties),
                |iteration| {
                    progress(OptimizationEvent::Scf {
                        step: steps + 1,
                        trial,
                        iteration,
                    })
                },
            );

            // Armijo backtracking. Never accept an unconverged SCF.
            match result {
                Ok((e, g)) if e.total <= energy.total + 1e-4 * dot(&gradient, &dx) => break (e, g),
                Ok(_) => {}
                Err(e) if scf::is_unconverged(&e) => {}
                Err(e) => return Err(e),
            }

            if trial == 10 {
                return Err(io::Error::other(format!(
                    "Geometry step {} failed to find a lower energy with a converged SCF.",
                    steps + 1
                )));
            }

            for x in &mut dx {
                *x *= 0.5;
            }
        };

        let dg: Vec<_> = g.iter().zip(&gradient).map(|(a, b)| a - b).collect();
        let curvature = dot(&dx, &dg);
        if curvature > 1e-10 * (dot(&dx, &dx) * dot(&dg, &dg)).sqrt() {
            if history.len() == 10 {
                history.pop_front();
            }

            history.push_back(Update { dx, dg, curvature });
        }

        energy = next;
        gradient = g;
        steps += 1;
    }
}
