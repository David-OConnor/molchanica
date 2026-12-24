//! Normal modes in their own Cartesian reference frame.

mod carthess;
mod g98;
mod orca;

use std::{
    fmt::Write,
    fs, io,
    path::{Path, PathBuf},
};

use bio_files::orca::output::{
    VibrationalMode,
    hessian::{FullGeometry, Hess},
    index::Output,
};
use hartree::core::units::BOHR_TO_ANGSTROM;
use lin_alg::f64::Vec3;
use na_seq::Element;
pub(crate) use orca::companion_files;

use super::KCAL_PER_HARTREE;

/// Atom in the vibrational reference geometry, with mass and radius for analysis and bonding.
pub(crate) struct Atom {
    pub label: String,
    pub element: Element,
    pub pos: Vec3,
    mass: f64,
    radius: f64,
}

impl Atom {
    pub fn new(label: &str, pos: Vec3, mass: Option<f64>) -> Self {
        let element = Element::from_letter(label).unwrap_or(Element::Other);
        let chemical = hartree::core::Element::from_symbol(label).ok();

        Self {
            label: label.to_owned(),
            element,
            pos,
            mass: mass.unwrap_or_else(|| chemical.map_or(0., |el| el.mass())),
            radius: chemical.map_or(0., |el| el.covalent_radius() * BOHR_TO_ANGSTROM),
        }
    }
}

pub(crate) fn infer_bonds(atoms: &[Atom]) -> Vec<[usize; 2]> {
    let mut bonds = Vec::new();
    for (i, a) in atoms.iter().enumerate() {
        for (j, b) in atoms[..i].iter().enumerate() {
            let r = a.radius + b.radius;
            let d2 = (a.pos - b.pos).magnitude_squared();
            if d2 > 0.04 && d2 < (1.22 * r).powi(2) {
                bonds.push([j, i]);
            }
        }
    }

    bonds
}

/// One vibrational mode and its normalized atomic displacements for display.
pub(crate) struct Mode {
    pub data: VibrationalMode,
    /// Scaled so the largest displacement has unit length.
    pub direction: Vec<Vec3>,
}

/// Quadratic energy model for displacements along two selected vibrational modes.
#[derive(Clone, Copy)]
pub(crate) struct HarmonicPlane {
    pub xx: f64,
    pub yy: f64,
    pub xy: f64,
}

impl HarmonicPlane {
    pub fn energy(self, x: f64, y: f64) -> f64 {
        0.5 * (self.xx * x * x + self.yy * y * y) + self.xy * x * y
    }
}

/// Normal modes, their reference geometry and any available matrix of energy second derivatives.
pub(crate) struct Analysis {
    pub source: PathBuf,
    pub atoms: Vec<Atom>,
    pub bonds: Vec<[usize; 2]>,
    pub modes: Vec<Mode>,
    pub hessian: Option<Vec<Vec<f64>>>,
    full: Option<FullGeometry>,
    pub warning: Option<String>,
}

impl Analysis {
    fn new(
        path: &Path,
        atoms: Vec<Atom>,
        mut modes: Vec<Mode>,
        hessian: Option<Vec<Vec<f64>>>,
    ) -> io::Result<Self> {
        modes.retain(|m| m.data.frequency_cm1.abs() > 1e-6);
        if modes.is_empty() {
            return Err(io::Error::other("No nonzero frequencies found."));
        }

        modes.sort_by_key(|m| !m.data.imaginary);
        for mode in &mut modes {
            let max = mode
                .direction
                .iter()
                .map(Vec3::magnitude)
                .fold(0., f64::max);
            if max > 0. && max.is_finite() && mode.direction.len() == atoms.len() {
                for d in &mut mode.direction {
                    *d = *d / max;
                }
            } else {
                mode.direction.clear();
            }
        }

        // Keep connectivity fixed throughout the oscillation.
        let bonds = infer_bonds(&atoms);

        Ok(Self {
            source: path.to_owned(),
            atoms,
            bonds,
            modes,
            hessian,
            full: None,
            warning: None,
        })
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        if is_carthess(path) {
            return carthess::load(path);
        }

        if is_g98(path) {
            return g98::parse(path, &fs::read_to_string(path)?);
        }

        orca::from_hess(Hess::load(path)?, path)
    }

    pub fn from_output(path: &Path, out: &Output, index: usize) -> io::Result<Self> {
        orca::from_output(path, out, index)
    }

    pub fn full_count(&self) -> Option<usize> {
        self.full.as_ref().map(|full| full.atoms.len())
    }

    pub fn xyz(&self, mode: &Mode, amplitude: f64, full_system: bool) -> String {
        let full = self.full.as_ref().filter(|_| full_system);
        let mut xyz = format!(
            "{}\nMode {} ({:.4} cm^-1), peak displacement {amplitude:+.6} Angstrom\n",
            full.map_or(self.atoms.len(), |f| f.atoms.len()),
            mode.data.mode,
            mode.data.frequency_cm1
        );
        let mut write = |label: &str, p: Vec3| {
            writeln!(xyz, "{label:<3} {:16.10} {:16.10} {:16.10}", p.x, p.y, p.z).unwrap();
        };

        if let Some(full) = full {
            let mut atoms = full.atoms.clone();
            for (&i, &d) in full.map.iter().zip(&mode.direction) {
                atoms[i].1 += d * amplitude;
            }

            for (el, p) in atoms {
                write(&el.to_letter(), p);
            }
        } else {
            for (a, &d) in self.atoms.iter().zip(&mode.direction) {
                write(&a.label, a.pos + d * amplitude);
            }
        }

        xyz
    }

    /// Curvature in kcal/mol/Å² along the displayed displacement.
    pub fn curvature(&self, mode: &Mode) -> Option<f64> {
        if mode.direction.is_empty() {
            return None;
        }

        if self.hessian.is_some() {
            return self.project(mode, mode);
        }

        if self.atoms.iter().any(|a| a.mass <= 0.) {
            return None;
        }

        let mass: f64 = self
            .atoms
            .iter()
            .zip(&mode.direction)
            .map(|(a, d)| a.mass * d.magnitude_squared())
            .sum();
        let omega = std::f64::consts::TAU * 2.997_924_58e10 * mode.data.frequency_cm1;
        let sign = if mode.data.imaginary { -1. } else { 1. };

        Some(sign * mass * omega.powi(2) * 1e-23 / 4184.)
    }

    fn project(&self, x: &Mode, y: &Mode) -> Option<f64> {
        let h = self.hessian.as_ref()?;
        let d: Vec<_> = y.direction.iter().flat_map(|v| v.to_arr()).collect();
        let k: f64 = h
            .iter()
            .zip(x.direction.iter().flat_map(|v| v.to_arr()))
            .map(|(col, x)| x * col.iter().zip(&d).map(|(h, y)| h * y).sum::<f64>())
            .sum();

        Some(k * KCAL_PER_HARTREE / BOHR_TO_ANGSTROM.powi(2))
    }

    pub fn plane(&self, i: usize, j: usize) -> Option<HarmonicPlane> {
        let (x, y) = (&self.modes[i], &self.modes[j]);
        let xx = self.curvature(x)?;
        let yy = self.curvature(y)?;
        // Without the Cartesian matrix, assume orthogonal normal modes.
        let xy = self.project(x, y).unwrap_or(0.);

        (i != j && xx.is_finite() && yy.is_finite() && xy.is_finite()).then_some(HarmonicPlane {
            xx,
            yy,
            xy,
        })
    }

    /// Favor independent fractional changes in two nearby heavy-atom distances.
    pub fn surface_partner(&self, i: usize) -> Option<usize> {
        let x = &self.modes[i];
        let candidates = self
            .modes
            .iter()
            .enumerate()
            .filter(|(j, m)| i != *j && !m.direction.is_empty());

        if !x.data.imaginary
            && let Some((j, _)) = candidates.clone().find(|(_, m)| m.data.imaginary)
        {
            return Some(j);
        }

        let mut pairs = [(0.0_f64, 0, 0, Vec3::default()); 2];
        for (p, a) in self
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element != Element::Hydrogen)
        {
            for (q, b) in self.atoms[..p].iter().enumerate() {
                let r = a.pos - b.pos;
                let d2 = r.magnitude_squared();
                if b.element == Element::Hydrogen || !(0.04..=9.).contains(&d2) {
                    continue;
                }

                let axis = r / d2;
                let change = axis.dot(x.direction[p] - x.direction[q]);
                if change.abs() > pairs[1].0.abs() {
                    pairs[1] = (change, p, q, axis);
                    if change.abs() > pairs[0].0.abs() {
                        pairs.swap(0, 1);
                    }
                }
            }
        }

        // Area spanned by the two modes in the distance plane.
        let score = |m: &Mode| {
            let [u, v] = pairs.map(|(_, p, q, axis)| axis.dot(m.direction[p] - m.direction[q]));

            (pairs[0].0 * v - pairs[1].0 * u).abs()
        };

        let mut best = None;
        let mut max = 0.;
        for (j, m) in candidates
            .clone()
            .filter(|(_, m)| !m.data.imaginary && m.data.frequency_cm1 >= 10.)
        {
            let s = score(m);
            if s > max {
                max = s;
                best = Some(j);
            }
        }

        best.or_else(|| {
            candidates
                .min_by(|(_, a), (_, b)| {
                    let distance =
                        |m: &Mode| (m.data.frequency_cm1 - x.data.frequency_cm1.abs()).abs();

                    distance(a).total_cmp(&distance(b))
                })
                .map(|(j, _)| j)
        })
    }
}

fn is_g98(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
        let name = n.to_ascii_lowercase();

        name == "g98.out" || name.ends_with(".g98.out")
    })
}

pub(crate) fn is_carthess(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("carthess"))
}

pub(crate) fn standalone(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("hess"))
        || is_g98(path)
        || is_carthess(path)
}

fn number(s: &str) -> io::Result<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| io::Error::other("Invalid normal mode data."))
}

fn vector(values: &[&str]) -> io::Result<Vec3> {
    let [x, y, z] = values else {
        return Err(io::Error::other("Expected three Cartesian coordinates."));
    };

    Ok(Vec3::new(number(x)?, number(y)?, number(z)?))
}

fn mode(index: usize, frequency: f64, ir: Option<f64>, direction: Vec<Vec3>) -> Mode {
    Mode {
        data: VibrationalMode {
            mode: index,
            frequency_cm1: frequency,
            imaginary: frequency < 0.,
            ir_intensity_km_mol: ir,
        },
        direction,
    }
}
