//! Casts the cursor ray against the shapes atoms and bonds are drawn with.

use bio_files::BondType;
use graphics::Scene;
use lin_alg::f32::Vec3;
use mol_defs::molecules::{Atom, MolType};
use na_seq::Element::Hydrogen;

use crate::drawing::{
    MoleculeView,
    atoms_bonds::{BALL_STICK_RADIUS, BALL_STICK_RADIUS_H, bond_extent_radius},
};

/// If nothing is hit directly, an item whose edge is within this many pixels of the cursor is.
const MISS_TOLERANCE_PX: f32 = 6.;

// Invisible pick spheres for atoms in views that don't draw them. Sticks: these mark the joints;
// the rest of each stick picks its bond.
const RADIUS_STICKS: f32 = 0.35;
const RADIUS_STICKS_H: f32 = 0.25;
/// Backbone atoms only; covers the ribbon's width.
const RADIUS_RIBBON: f32 = 1.0;

/// Ranks pick candidates; lower is better. Direct hits come first, nearest the camera first.
#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
pub struct PickScore {
    /// Gap between the cursor and the item's drawn edge, in pixels. 0 for a hit.
    pub miss_px: f32,
    /// Distance along the ray to the item's surface.
    pub depth: f32,
}

impl PickScore {
    pub const NONE: Self = Self {
        miss_px: f32::INFINITY,
        depth: f32::INFINITY,
    };
}

#[derive(Clone, Copy, Debug)]
pub struct PickRay {
    pub origin: Vec3,
    /// Unit length.
    pub dir: Vec3,
    pub len: f32,
    /// Camera to `origin`, along the ray.
    cam_dist: f32,
    /// Size of a pixel, per unit distance from the camera.
    px_size: f32,
}

impl PickRay {
    pub fn new(scene: &Scene, ray: (Vec3, Vec3)) -> Self {
        let diff = ray.1 - ray.0;
        let dir = diff.to_normalized();

        let viewport_height = (scene.window_size.1 - scene.gui_size.1).max(1.);

        Self {
            origin: ray.0,
            dir,
            len: diff.magnitude(),
            cam_dist: (ray.0 - scene.camera.position).dot(dir).max(0.),
            px_size: 2. * (scene.camera.fov_y / 2.).tan() / viewport_height,
        }
    }

    fn near_miss(&self, gap: f32, t: f32) -> Option<PickScore> {
        let miss_px = gap / ((self.cam_dist + t).max(1e-3) * self.px_size);

        (miss_px <= MISS_TOLERANCE_PX).then_some(PickScore { miss_px, depth: t })
    }

    /// Distance along the ray to where it enters the sphere, if it does.
    fn sphere_entry(&self, center: Vec3, radius: f32) -> Option<f32> {
        let to_center = center - self.origin;
        let t = to_center.dot(self.dir);
        let h = radius * radius - (to_center.magnitude_squared() - t * t);

        (h >= 0.).then(|| t - h.sqrt())
    }

    pub fn sphere(&self, center: Vec3, radius: f32) -> Option<PickScore> {
        let to_center = center - self.origin;
        let t = to_center.dot(self.dir);

        if t + radius < 0. || t > self.len {
            return None;
        }

        let perp = (to_center - self.dir * t).magnitude();

        if perp <= radius {
            let depth = self.sphere_entry(center, radius).unwrap_or(t).max(0.);
            return Some(PickScore { miss_px: 0., depth });
        }

        if t < 0. {
            return None;
        }

        self.near_miss(perp - radius, t)
    }

    /// A cylinder from `p0` to `p1` with rounded ends.
    pub fn capsule(&self, p0: Vec3, p1: Vec3, radius: f32) -> Option<PickScore> {
        let axis = p1 - p0;
        let axis_len = axis.magnitude();

        if axis_len < 1e-6 {
            return self.sphere(p0, radius);
        }

        // Components perpendicular to the ray.
        let perp = |v: Vec3| v - self.dir * v.dot(self.dir);
        let to_p0 = p0 - self.origin;
        let (perp_p0, perp_axis) = (perp(to_p0), perp(axis));

        // The point on the segment nearest the ray.
        let perp_axis_sq = perp_axis.magnitude_squared();
        let u = if perp_axis_sq > 1e-12 {
            (-perp_p0.dot(perp_axis) / perp_axis_sq).clamp(0., 1.)
        } else {
            0.5
        };

        let t = (to_p0 + axis * u).dot(self.dir);
        let dist = (perp_p0 + perp_axis * u).magnitude();

        if dist > radius {
            if t < 0. || t > self.len {
                return None;
            }
            return self.near_miss(dist - radius, t);
        }

        // Entry: the nearer of the body and the end caps.
        let axis_unit = axis / axis_len;
        let w = self.origin - p0;
        let dir_perp = self.dir - axis_unit * self.dir.dot(axis_unit);
        let w_perp = w - axis_unit * w.dot(axis_unit);

        let a = dir_perp.magnitude_squared();
        let b = dir_perp.dot(w_perp);
        let h = b * b - a * (w_perp.magnitude_squared() - radius * radius);

        let body = (a > 1e-12 && h >= 0.)
            .then(|| (-b - h.sqrt()) / a)
            .filter(|&t_body| (0. ..=axis_len).contains(&(w + self.dir * t_body).dot(axis_unit)));

        let entry = [
            body,
            self.sphere_entry(p0, radius),
            self.sphere_entry(p1, radius),
        ]
        .into_iter()
        .flatten()
        .fold(f32::INFINITY, f32::min);

        let entry = if entry.is_finite() { entry } else { t };

        let behind = to_p0.dot(self.dir).max((p1 - self.origin).dot(self.dir)) + radius < 0.;
        if behind || entry > self.len {
            return None;
        }

        Some(PickScore {
            miss_px: 0.,
            depth: entry.max(0.),
        })
    }
}

/// Radius to pick an atom with: its drawn radius, or an invisible proxy in views that don't draw
/// atoms. None if the view hides it.
pub fn atom_radius(view: MoleculeView, atom: &Atom) -> Option<f32> {
    let h = atom.element == Hydrogen;

    let result = match view {
        // Surfaces enclose the VDW spheres.
        MoleculeView::SpaceFill | MoleculeView::Surface | MoleculeView::Dots => {
            let vdw = atom.element.vdw_radius();
            if vdw > 0. { vdw } else { BALL_STICK_RADIUS }
        }
        MoleculeView::BallAndStick if h => BALL_STICK_RADIUS_H,
        MoleculeView::BallAndStick => BALL_STICK_RADIUS,
        MoleculeView::Sticks | MoleculeView::Backbone if h => RADIUS_STICKS_H,
        MoleculeView::Sticks | MoleculeView::Backbone => RADIUS_STICKS,
        MoleculeView::Ribbon if atom.is_backbone() => RADIUS_RIBBON,
        MoleculeView::Ribbon => return None,
    };

    Some(result)
}

/// Radius to pick a bond with, enclosing its drawn cylinders. None if the view doesn't draw it.
pub fn bond_radius(
    view: MoleculeView,
    bond_type: BondType,
    is_backbone: bool,
    mol_type: MolType,
    to_hydrogen: bool,
) -> Option<f32> {
    match view {
        MoleculeView::SpaceFill | MoleculeView::Ribbon => None,
        MoleculeView::Backbone if !is_backbone => None,
        _ => Some(bond_extent_radius(bond_type, mol_type, to_hydrogen)),
    }
}
