//! Superposition and comparison of two molecules: proteins by Cα atoms, small molecules by atoms.
//!
//! A correspondence pairs fitting sites; Horn's method fits them, with optional iterative outlier
//! rejection. The reference never moves. The mobile object moves as a whole: rigidly, or, for
//! small molecules, also flexibly (see `flexible`).

pub mod flexible;
pub mod protein;
pub mod small;

use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    path::Path,
};

use lin_alg::f64::{Quaternion, Vec3};
use mol_defs::molecules::{
    MolGenericRef, MolType,
    common::{MolVisibility, MoleculeCommon},
};

use crate::{
    drawing::{MoleculeView, representations::Representation},
    mol_manip::{ManipMode, ManipTarget, RigidTransform},
    selection::{MoleculeAtoms, Selection, expression},
    state::{OperatingMode, State},
    util::RedrawFlags,
};

/// Below this, the fitting atoms are taken as coincident or collinear.
const MIN_SPREAD: f64 = 1e-12;

const OUTLIER_CYCLES: usize = 5;

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub enum Kind {
    #[default]
    Protein,
    Small,
}

impl Kind {
    pub fn mol_type(self) -> MolType {
        match self {
            Self::Protein => MolType::Peptide,
            Self::Small => MolType::Ligand,
        }
    }

    /// What one fitting site is.
    pub fn site_name(self) -> &'static str {
        match self {
            Self::Protein => "Cα",
            Self::Small => "atom",
        }
    }
}

/// How sites of the reference and mobile objects are paired.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Correspondence {
    Sequence,
    ResidueNumber,
    ResidueOrder,
    Substructure,
    AtomOrder,
    Shape,
}

impl Correspondence {
    pub fn options(kind: Kind) -> &'static [Self] {
        match kind {
            Kind::Protein => &[Self::Sequence, Self::ResidueNumber, Self::ResidueOrder],
            Kind::Small => &[Self::Substructure, Self::AtomOrder, Self::Shape],
        }
    }

    pub fn default_for(kind: Kind) -> Self {
        Self::options(kind)[0]
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Sequence => "Sequence alignment",
            Self::ResidueNumber => "Residue numbers",
            Self::ResidueOrder => "Selected residue order",
            Self::Substructure => "Common substructure",
            Self::AtomOrder => "Atom order",
            Self::Shape => "Shape and element",
        }
    }

    pub fn help(self) -> &'static str {
        match self {
            Self::Sequence => "Global alignment of the chains' sequences. For related proteins.",
            Self::ResidueNumber => "Pair residues with equal serial numbers.",
            Self::ResidueOrder => "Pair equal-length selections in residue order.",
            Self::Substructure => {
                "Pair the atoms of the largest connected substructure the molecules share. Works \
                 for any atom order, and for analogs. Of symmetry-equivalent matches, keeps the \
                 one that fits best."
            }
            Self::AtomOrder => {
                "Pair atoms by index. For conformers or poses of one molecule, from one file \
                 layout."
            }
            Self::Shape => {
                "No graph match: search orientations for the best element-aware shape overlap, \
                 then refine by pairing nearby atoms of the same element. For dissimilar \
                 scaffolds."
            }
        }
    }
}

/// One fitting site: a protein's Cα, or a small molecule's atom.
#[derive(Clone)]
pub struct Site {
    pub atom: usize,
    /// Proteins only. Selecting a site selects its whole residue.
    pub residue: Option<usize>,
    /// The residue's serial number for proteins; the atom's for small molecules.
    pub number: u32,
    /// One-letter amino acid code, or element symbol.
    pub code: String,
    pub position: Vec3,
}

impl Site {
    pub fn label(&self, kind: Kind) -> String {
        match kind {
            Kind::Protein => format!("{} {}", self.number, self.code),
            Kind::Small => format!("{}{}", self.code, self.number),
        }
    }
}

#[derive(Clone)]
pub struct Source {
    pub kind: Kind,
    /// The molecule's index when this was made. Molecules may share a key, e.g. conformers loaded
    /// from one file; this tells them apart.
    pub index: usize,
    pub key: String,
    pub label: String,
    /// The fitted chain, for proteins. Empty for small molecules.
    pub chain: String,
    pub positions: Vec<Vec3>,
    topology: u64,
    pub sites: Vec<Site>,
    /// Small molecules: elements, bonds and rings, for atom matching.
    pub graph: Option<small::Graph>,
}

impl Source {
    /// "1UBQ / A" for proteins; the name for small molecules.
    pub fn title(&self) -> String {
        if self.chain.is_empty() {
            self.label.clone()
        } else {
            format!("{} / {}", self.label, self.chain)
        }
    }
}

/// Matching and fitting settings.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub method: Correspondence,
    /// Reject pairs farther apart than this after a fit, and refit.
    pub cutoff: Option<f64>,
    /// Small molecules: fit hydrogens too.
    pub hydrogens: bool,
    /// Small molecules, substructure matching: bond orders must match, not only bonds.
    pub bond_orders: bool,
}

pub fn count(state: &State, kind: Kind) -> usize {
    match kind {
        Kind::Protein => state.peptides.len(),
        Kind::Small => state.ligands.len(),
    }
}

pub fn mol(state: &State, kind: Kind, i: usize) -> Option<MolGenericRef<'_>> {
    match kind {
        Kind::Protein => state.peptides.get(i).map(MolGenericRef::Peptide),
        Kind::Small => state.ligands.get(i).map(MolGenericRef::Small),
    }
}

fn common_mut(state: &mut State, kind: Kind, i: usize) -> Option<&mut MoleculeCommon> {
    match kind {
        Kind::Protein => state.peptides.get_mut(i).map(|m| &mut m.common),
        Kind::Small => state.ligands.get_mut(i).map(|m| &mut m.common),
    }
}

pub fn resolve(state: &State, kind: Kind, key: &str) -> Result<usize, String> {
    let mut matches = (0..count(state, kind))
        .filter(|&i| mol(state, kind, i).is_some_and(|m| expression::object_key(&m) == key));

    let Some(i) = matches.next() else {
        return Err("A compared molecule is no longer open".into());
    };
    if matches.next().is_some() {
        return Err("Compared molecules must have distinct source paths or identifiers".into());
    }

    Ok(i)
}

/// The molecule at `index` if it still has `key`; else the only one with `key`.
pub fn locate(state: &State, kind: Kind, key: &str, index: usize) -> Result<usize, String> {
    if mol(state, kind, index).is_some_and(|m| expression::object_key(&m) == key) {
        return Ok(index);
    }

    resolve(state, kind, key)
}

/// Whether another open object has this molecule's key. Selection expressions, layers and
/// default-view hiding can't tell such objects apart.
pub fn key_shared(state: &State, kind: Kind, i: usize) -> bool {
    let Some(m) = mol(state, kind, i) else {
        return false;
    };
    let key = expression::object_key(&m);

    expression::objects(state)
        .iter()
        .filter(|(_, _, o)| expression::object_key(o) == key)
        .count()
        > 1
}

fn topology(mol: &MolGenericRef) -> u64 {
    let common = mol.common();
    let mut hash = DefaultHasher::new();

    for atom in &common.atoms {
        atom.serial_number.hash(&mut hash);
        atom.element.hash(&mut hash);
        atom.residue.hash(&mut hash);
        atom.chain.hash(&mut hash);
        atom.role.map(|r| r as u8).hash(&mut hash);
        atom.type_in_res
            .as_ref()
            .map(std::mem::discriminant)
            .hash(&mut hash);
    }
    for bond in &common.bonds {
        bond.atom_0.hash(&mut hash);
        bond.atom_1.hash(&mut hash);
    }
    if let MolGenericRef::Peptide(p) = mol {
        for residue in &p.residues {
            residue.serial_number.hash(&mut hash);
            residue.res_type.to_string().hash(&mut hash);
        }
        for chain in &p.chains {
            chain.id.hash(&mut hash);
        }
    }

    hash.finish()
}

fn check_coords(common: &MoleculeCommon) -> Result<(), String> {
    if common.atom_posits.len() != common.atoms.len() {
        return Err("Atom coordinates are incomplete".into());
    }
    if common
        .atom_posits
        .iter()
        .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
    {
        return Err("The molecule contains nonfinite coordinates".into());
    }

    Ok(())
}

/// Atoms of molecule `i` that `selection` picks; all of them when it's blank.
fn selected_atoms(
    state: &State,
    kind: Kind,
    i: usize,
    selection: &str,
    blank: &str,
) -> Result<Vec<usize>, String> {
    let expr = if selection.trim().is_empty() {
        blank
    } else {
        selection
    };

    Ok(expression::evaluate(state, expr)?
        .into_iter()
        .find(|s| s.mol_type == kind.mol_type() && s.mol_i == i)
        .map(|s| s.atoms)
        .unwrap_or_default())
}

/// The source an expression selects. Cα atoms from one protein chain make a protein source;
/// otherwise, atoms from one small molecule make a small-molecule one.
pub fn source_expression(
    state: &State,
    selection: &str,
    hydrogens: bool,
) -> Result<Source, String> {
    let selected = expression::evaluate(state, selection)?;

    if selected.iter().any(|s| s.mol_type == MolType::Peptide) {
        return protein::source_expression(state, selection, &selected);
    }

    let mut ligands = selected
        .iter()
        .filter(|s| s.mol_type == MolType::Ligand && !s.atoms.is_empty());
    let Some(target) = ligands.next() else {
        return Err("The expression selects no protein Cα or small-molecule atoms".into());
    };
    if ligands.next().is_some() {
        return Err("Each alignment expression must select atoms from one molecule".into());
    }

    small::source(state, target.mol_i, selection, hydrogens)
}

#[derive(Clone, Debug)]
pub struct Transform {
    pub rotation: [[f64; 3]; 3],
    pub translation: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            translation: Vec3::new_zero(),
        }
    }
}

impl Transform {
    pub fn from_rotation(q: Quaternion, translation: Vec3) -> Self {
        let (w, x, y, z) = (q.w, q.x, q.y, q.z);

        Self {
            rotation: [
                [
                    1. - 2. * (y * y + z * z),
                    2. * (x * y - z * w),
                    2. * (x * z + y * w),
                ],
                [
                    2. * (x * y + z * w),
                    1. - 2. * (x * x + z * z),
                    2. * (y * z - x * w),
                ],
                [
                    2. * (x * z - y * w),
                    2. * (y * z + x * w),
                    1. - 2. * (x * x + y * y),
                ],
            ],
            translation,
        }
    }

    /// Rotate by `q` about `pivot`, then move `pivot` to `to`.
    pub fn about(q: Quaternion, pivot: Vec3, to: Vec3) -> Self {
        let mut result = Self::from_rotation(q, Vec3::new_zero());
        result.translation = to - result.rotate(pivot);

        result
    }

    pub fn rotate(&self, p: Vec3) -> Vec3 {
        let r = self.rotation;
        Vec3::new(
            r[0][0] * p.x + r[0][1] * p.y + r[0][2] * p.z,
            r[1][0] * p.x + r[1][1] * p.y + r[1][2] * p.z,
            r[2][0] * p.x + r[2][1] * p.y + r[2][2] * p.z,
        )
    }

    pub fn apply(&self, p: Vec3) -> Vec3 {
        self.rotate(p) + self.translation
    }

    /// This transform, followed by `next`.
    pub fn then(&self, next: &Self) -> Self {
        let (a, b) = (self.rotation, next.rotation);
        let mut rotation = [[0.; 3]; 3];
        for (i, row) in rotation.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (0..3).map(|k| b[i][k] * a[k][j]).sum();
            }
        }

        Self {
            rotation,
            translation: next.apply(self.translation),
        }
    }

    /// A 4×4 row-major homogeneous matrix, as CSV.
    pub fn text(&self) -> String {
        let (r, t) = (self.rotation, self.translation);
        format!(
            "{},{},{},{}\n{},{},{},{}\n{},{},{},{}\n0,0,0,1\n",
            r[0][0],
            r[0][1],
            r[0][2],
            t.x,
            r[1][0],
            r[1][1],
            r[1][2],
            t.y,
            r[2][0],
            r[2][1],
            r[2][2],
            t.z
        )
    }
}

pub fn centroid(points: &[Vec3]) -> Vec3 {
    points.iter().copied().fold(Vec3::new_zero(), |a, b| a + b) / points.len() as f64
}

/// Horn's quaternion solution, using Jacobi diagonalization of the symmetric 4×4 matrix.
/// A unit quaternion always produces a proper rotation, never a reflection or a scale change.
pub fn fit(reference: &[Vec3], mobile: &[Vec3]) -> Result<Transform, String> {
    let q = fit_rotation(reference, mobile)?;

    Ok(Transform::about(q, centroid(mobile), centroid(reference)))
}

/// The rotation, about the centroids, that best maps `mobile` onto `reference` in the
/// least-squares sense. See `fit`.
pub fn fit_rotation(reference: &[Vec3], mobile: &[Vec3]) -> Result<Quaternion, String> {
    if reference.len() != mobile.len() || reference.len() < 3 {
        return Err("A fit needs at least three paired sites".into());
    }

    let (cr, cm) = (centroid(reference), centroid(mobile));
    for points in [reference, mobile] {
        let origin = points[0];
        let axis = points
            .iter()
            .map(|&p| p - origin)
            .max_by(|a, b| a.magnitude_squared().total_cmp(&b.magnitude_squared()))
            .unwrap();
        let area = points
            .iter()
            .map(|&p| axis.cross(p - origin).magnitude_squared())
            .fold(0., f64::max);
        if !area.is_finite() || area <= MIN_SPREAD * axis.magnitude_squared().powi(2).max(1.) {
            return Err(
                "The fitting atoms are coincident or collinear; choose a larger region".into(),
            );
        }
    }

    let mut s = [[0.; 3]; 3];
    for (&r, &m) in reference.iter().zip(mobile) {
        let r = r - cr;
        let m = m - cm;
        let (r, m) = ([r.x, r.y, r.z], [m.x, m.y, m.z]);
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += m[i] * r[j];
            }
        }
    }

    let trace = s[0][0] + s[1][1] + s[2][2];
    let mut a = [
        [
            trace,
            s[1][2] - s[2][1],
            s[2][0] - s[0][2],
            s[0][1] - s[1][0],
        ],
        [
            s[1][2] - s[2][1],
            s[0][0] - s[1][1] - s[2][2],
            s[0][1] + s[1][0],
            s[2][0] + s[0][2],
        ],
        [
            s[2][0] - s[0][2],
            s[0][1] + s[1][0],
            -s[0][0] + s[1][1] - s[2][2],
            s[1][2] + s[2][1],
        ],
        [
            s[0][1] - s[1][0],
            s[2][0] + s[0][2],
            s[1][2] + s[2][1],
            -s[0][0] - s[1][1] + s[2][2],
        ],
    ];

    let mut v = [[0.; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.;
    }

    for _ in 0..80 {
        let (mut p, mut q) = (0, 1);
        for i in 0..4 {
            for j in i + 1..4 {
                if a[i][j].abs() > a[p][q].abs() {
                    p = i;
                    q = j;
                }
            }
        }
        if a[p][q].abs() < 1e-14 * trace.abs().max(1.) {
            break;
        }

        let angle = 0.5 * (2. * a[p][q]).atan2(a[q][q] - a[p][p]);
        let (sn, cs) = angle.sin_cos();
        let (pp, qq, pq) = (a[p][p], a[q][q], a[p][q]);
        for k in 0..4 {
            if k != p && k != q {
                let (kp, kq) = (a[k][p], a[k][q]);
                a[k][p] = cs * kp - sn * kq;
                a[p][k] = a[k][p];
                a[k][q] = sn * kp + cs * kq;
                a[q][k] = a[k][q];
            }
            let (kp, kq) = (v[k][p], v[k][q]);
            v[k][p] = cs * kp - sn * kq;
            v[k][q] = sn * kp + cs * kq;
        }
        a[p][p] = cs * cs * pp - 2. * sn * cs * pq + sn * sn * qq;
        a[q][q] = sn * sn * pp + 2. * sn * cs * pq + cs * cs * qq;
        a[p][q] = 0.;
        a[q][p] = 0.;
    }

    let best = (0..4).max_by(|&i, &j| a[i][i].total_cmp(&a[j][j])).unwrap();

    Ok(Quaternion::new(v[0][best], v[1][best], v[2][best], v[3][best]).to_normalized())
}

/// Fit the paired sites, then, given a cutoff, drop pairs beyond it and refit, until stable.
/// Returns the transform, and which pairs it retains.
fn fit_pairs(
    reference: &[Site],
    mobile: &[Site],
    indices: &[(usize, usize)],
    cutoff: Option<f64>,
) -> Result<(Transform, Vec<bool>), String> {
    let solve = |retained: &[bool]| {
        let (r, m): (Vec<_>, Vec<_>) = indices
            .iter()
            .zip(retained)
            .filter(|(_, keep)| **keep)
            .map(|(&(r, m), _)| (reference[r].position, mobile[m].position))
            .unzip();
        fit(&r, &m)
    };

    let mut retained = vec![true; indices.len()];
    let mut transform = solve(&retained)?;

    if let Some(cutoff) = cutoff {
        for _ in 0..OUTLIER_CYCLES {
            let next: Vec<_> = indices
                .iter()
                .zip(&retained)
                .map(|(&(r, m), &keep)| {
                    keep && (reference[r].position - transform.apply(mobile[m].position))
                        .magnitude()
                        <= cutoff
                })
                .collect();
            if next == retained {
                break;
            }
            if next.iter().filter(|&&v| v).count() < 3 {
                return Err(
                    "Outlier rejection leaves fewer than three pairs; increase the \
                    cutoff or disable rejection"
                        .into(),
                );
            }

            transform = solve(&next)?;
            retained = next;
        }
    }

    Ok((transform, retained))
}

fn rmsd(distances: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = distances.fold((0., 0), |(s, n), d| (s + d * d, n + 1));

    (sum / n.max(1) as f64).sqrt()
}

pub struct Pair {
    /// Index into the reference's sites.
    pub reference: usize,
    /// Index into the mobile's sites.
    pub mobile: usize,
    pub distance: f64,
    pub retained: bool,
}

/// Flexible-fit details.
pub struct Flexible {
    /// Retained-pair RMSD of the rigid fit, before relaxation.
    pub rigid_rmsd: f64,
    /// Mobile potential energy, before and after relaxation; kcal/mol.
    pub energy: Option<(f64, f64)>,
}

pub struct Comparison {
    pub kind: Kind,
    pub reference: Source,
    pub mobile: Source,
    /// Every mobile atom, fitted.
    pub transformed: Vec<Vec3>,
    /// The overall rigid placement. After flexible relaxation, the mobile also changes shape.
    pub transform: Transform,
    pub pairs: Vec<Pair>,
    pub before_rmsd: f64,
    pub all_rmsd: f64,
    pub fit_rmsd: f64,
    pub method: Correspondence,
    /// Small molecules: Gaussian shape Tanimoto of the heavy atoms, after the fit.
    pub shape_tanimoto: Option<f64>,
    pub flexible: Option<Flexible>,
    /// Caveats, e.g. a truncated substructure search.
    pub notes: Vec<String>,
    pub applied: bool,
}

/// One fitted correspondence.
struct Candidate {
    indices: Vec<(usize, usize)>,
    transform: Transform,
    retained: Vec<bool>,
    rmsd: f64,
}

pub fn compare(reference: Source, mobile: Source, opts: Options) -> Result<Comparison, String> {
    let kind = reference.kind;
    let site = kind.site_name();

    if reference.index == mobile.index {
        return Err("Choose different reference and mobile objects".into());
    }
    if opts.cutoff.is_some_and(|c| !c.is_finite() || c <= 0.) {
        return Err("Outlier cutoff must be positive and finite".into());
    }

    let mut notes = Vec::new();
    let candidates = match kind {
        Kind::Protein => vec![protein::correspondence(
            &reference.sites,
            &mobile.sites,
            opts.method,
        )?],
        Kind::Small => small::correspondence(&reference, &mobile, opts, &mut notes)?,
    };

    // Of equivalent matches, e.g. symmetric rings flipped, keep the one that fits best: most
    // retained pairs, then the lowest RMSD.
    let mut best: Option<Candidate> = None;
    let mut error = None;
    for indices in candidates {
        if indices.len() < 3 {
            error = Some(format!("Fewer than three corresponding {site}s were found"));
            continue;
        }

        let (transform, retained) =
            match fit_pairs(&reference.sites, &mobile.sites, &indices, opts.cutoff) {
                Ok(v) => v,
                Err(e) => {
                    error = Some(e);
                    continue;
                }
            };

        let score = rmsd(
            indices
                .iter()
                .zip(&retained)
                .filter(|(_, keep)| **keep)
                .map(|(&(r, m), _)| {
                    (reference.sites[r].position - transform.apply(mobile.sites[m].position))
                        .magnitude()
                }),
        );
        let kept = retained.iter().filter(|&&k| k).count();

        let better = best.as_ref().is_none_or(|b| {
            let b_kept = b.retained.iter().filter(|&&k| k).count();
            kept > b_kept || kept == b_kept && score < b.rmsd
        });
        if better {
            best = Some(Candidate {
                indices,
                transform,
                retained,
                rmsd: score,
            });
        }
    }

    let Some(Candidate {
        indices,
        transform,
        retained,
        ..
    }) = best
    else {
        return Err(error.unwrap_or_else(|| format!("No corresponding {site}s were found")));
    };

    let before_rmsd = rmsd(
        indices
            .iter()
            .map(|&(r, m)| (reference.sites[r].position - mobile.sites[m].position).magnitude()),
    );
    let transformed = mobile
        .positions
        .iter()
        .map(|&p| transform.apply(p))
        .collect();
    let pairs = indices
        .into_iter()
        .zip(retained)
        .map(|((reference, mobile), retained)| Pair {
            reference,
            mobile,
            distance: 0.,
            retained,
        })
        .collect();

    let mut result = Comparison {
        kind,
        reference,
        mobile,
        transformed,
        transform,
        pairs,
        before_rmsd,
        all_rmsd: 0.,
        fit_rmsd: 0.,
        method: opts.method,
        shape_tanimoto: None,
        flexible: None,
        notes,
        applied: false,
    };
    result.measure();

    Ok(result)
}

/// The object key of a layer made by `Comparison::comparison_view`.
pub fn comparison_layer_key(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("Comparison ")?;

    rest.strip_prefix("Reference: ")
        .or_else(|| rest.strip_prefix("Mobile: "))
}

/// Removes an object's comparison layers, and restores the default view they replaced.
pub fn clear_comparison_view_of(state: &mut State, key: &str) {
    let to_save = &mut state.to_save;

    let count = to_save.representations.len();
    to_save
        .representations
        .retain(|l| comparison_layer_key(&l.name) != Some(key));

    if to_save.representations.len() == count {
        return;
    }

    to_save.hidden_default_objects.retain(|k| k != key);
    to_save.save_flag = true;

    state.volatile.flags.update_ss_mesh = true;
}

/// As `clear_comparison_view_of`, for every object.
pub fn clear_comparison_view(state: &mut State) {
    let keys: Vec<String> = state
        .to_save
        .representations
        .iter()
        .filter_map(|l| comparison_layer_key(&l.name).map(str::to_owned))
        .collect();

    for key in keys {
        clear_comparison_view_of(state, &key);
    }
}

impl Comparison {
    /// Recompute pair distances and RMSDs from `transformed`.
    pub fn measure(&mut self) {
        for pair in &mut self.pairs {
            let r = self.reference.sites[pair.reference].position;
            let m = self.transformed[self.mobile.sites[pair.mobile].atom];
            pair.distance = (r - m).magnitude();
        }

        self.all_rmsd = rmsd(self.pairs.iter().map(|p| p.distance));
        self.fit_rmsd = rmsd(self.pairs.iter().filter(|p| p.retained).map(|p| p.distance));

        if self.kind == Kind::Small {
            self.shape_tanimoto =
                small::shape_tanimoto(&self.reference, &self.mobile, &self.transformed);
        }
    }

    pub fn retained(&self) -> usize {
        self.pairs.iter().filter(|p| p.retained).count()
    }

    /// Pairs whose sites have the same residue or element.
    pub fn identical(&self) -> usize {
        self.pairs
            .iter()
            .filter(|p| self.reference.sites[p.reference].code == self.mobile.sites[p.mobile].code)
            .count()
    }

    pub fn validate(&self, state: &State) -> Result<(usize, usize), String> {
        let (r, m) = (
            locate(state, self.kind, &self.reference.key, self.reference.index)?,
            locate(state, self.kind, &self.mobile.key, self.mobile.index)?,
        );
        let (Some(ref_mol), Some(mob_mol)) = (mol(state, self.kind, r), mol(state, self.kind, m))
        else {
            return Err("A compared molecule is no longer open".into());
        };

        let mobile_positions = if self.applied {
            &self.transformed
        } else {
            &self.mobile.positions
        };
        if topology(&ref_mol) != self.reference.topology
            || topology(&mob_mol) != self.mobile.topology
            || ref_mol.common().atom_posits != self.reference.positions
            || mob_mol.common().atom_posits != *mobile_positions
        {
            return Err("Structures changed since this comparison; run it again".into());
        }

        Ok((r, m))
    }

    pub fn apply(
        &mut self,
        state: &mut State,
        redraw: &mut RedrawFlags,
        undo: bool,
    ) -> Result<(), String> {
        if state.volatile.operating_mode != OperatingMode::Primary
            || state.volatile.md_local.running()
            || state.volatile.md_local.draw_md_mols
        {
            return Err("Return to the main molecule view and pause MD before superposing".into());
        }
        let (_, m) = self.validate(state)?;
        if undo != self.applied {
            return Err("This fit is already in the requested state".into());
        }

        let mol_type = self.kind.mol_type();
        let before =
            crate::mol_manip::Pose::capture(state, ManipMode::Move(ManipTarget::Mol(mol_type, m)));

        if let Some(common) = common_mut(state, self.kind, m) {
            common.atom_posits = if undo {
                self.mobile.positions.clone()
            } else {
                self.transformed.clone()
            };
        }
        self.applied = !undo;

        if let Some(before) = before
            && let Some(after) = crate::mol_manip::Pose::capture(state, before.mode)
        {
            state
                .volatile
                .history
                .push(crate::edit_history::Operation::Pose {
                    before,
                    after,
                    label: if undo {
                        "Undo superposition"
                    } else {
                        "Superposition"
                    },
                });
        }

        state.volatile.mol_manip.mode = ManipMode::None;
        if self.kind == Kind::Protein {
            state.volatile.mol_manip.ribbon_mesh_transform = RigidTransform::default();
            state.volatile.mol_manip.surface_mesh_transform = RigidTransform::default();
            state.volatile.flags.ss_mesh_created = false;
            state.volatile.flags.update_ss_mesh = true;
            state.volatile.flags.sas_mesh_created = false;
            state.volatile.thread_receivers.peptide_mesh_coloring = None;
            if matches!(
                state.ui.mol_view_peptide,
                MoleculeView::Surface | MoleculeView::Dots
            ) {
                state.volatile.flags.update_sas_mesh = true;
            }
        }
        state.to_save.save_flag = true;
        redraw.set_all();

        Ok(())
    }

    /// Selects the sites of these pairs, in both molecules: whole residues for proteins.
    pub fn selection(&self, state: &State, pair_indices: &[usize]) -> Result<Selection, String> {
        let (r, m) = self.validate(state)?;
        let mut selected = Vec::new();

        for (index, source, reference) in [(r, &self.reference, true), (m, &self.mobile, false)] {
            let Some(mol) = mol(state, self.kind, index) else {
                continue;
            };
            let atoms_all = &mol.common().atoms;

            let mut atoms = Vec::new();
            for &i in pair_indices {
                let pair = &self.pairs[i];
                let site = &source.sites[if reference {
                    pair.reference
                } else {
                    pair.mobile
                }];

                match site.residue {
                    Some(res) => atoms.extend(
                        atoms_all
                            .iter()
                            .enumerate()
                            .filter(|(_, a)| a.residue == Some(res))
                            .map(|(i, _)| i),
                    ),
                    None => atoms.push(site.atom),
                }
            }
            atoms.sort_unstable();
            atoms.dedup();

            selected.push(MoleculeAtoms {
                mol_type: self.kind.mol_type(),
                mol_i: index,
                atoms,
            });
        }

        Ok(Selection::Atoms(selected))
    }

    /// Blue reference and orange mobile layers, replacing the two objects' default views. Layers
    /// select objects by key, so if another object shares either key, colors by molecule instead,
    /// and returns false.
    pub fn comparison_view(
        &self,
        state: &mut State,
        redraw: &mut RedrawFlags,
    ) -> Result<bool, String> {
        let (r, m) = self.validate(state)?;

        if key_shared(state, self.kind, r) || key_shared(state, self.kind, m) {
            for i in [r, m] {
                if let Some(common) = common_mut(state, self.kind, i) {
                    common.visibility = MolVisibility::Visible;
                }
            }
            state.ui.color_by_mol = true;
            redraw.set_all();

            return Ok(false);
        }

        for (i, label, color) in [
            (r, "Reference", [0.2, 0.65, 1.]),
            (m, "Mobile", [1., 0.55, 0.15]),
        ] {
            let Some(mol) = mol(state, self.kind, i) else {
                continue;
            };
            let key = expression::object_key(&mol);
            let obj = expression::object_expression(&mol);

            let mut layer = match self.kind {
                Kind::Protein => {
                    Representation::new(format!("({obj}) and protein"), MoleculeView::Ribbon)
                }
                Kind::Small => Representation::new(obj, MoleculeView::BallAndStick),
            };
            layer.name = format!("Comparison {label}: {key}");
            layer.color = Some(color);

            if let Some(existing) = state
                .to_save
                .representations
                .iter_mut()
                .find(|l| l.name == layer.name)
            {
                *existing = layer;
            } else {
                state.to_save.representations.push(layer);
            }
            if !state.to_save.hidden_default_objects.contains(&key) {
                state.to_save.hidden_default_objects.push(key);
            }
            if let Some(common) = common_mut(state, self.kind, i) {
                common.visibility = MolVisibility::Visible;
            }
        }

        state.volatile.flags.update_ss_mesh = true;
        state.to_save.save_flag = true;
        redraw.set_all();

        Ok(true)
    }

    pub fn csv(&self) -> String {
        let quote = |s: &str| format!("\"{}\"", s.replace('"', "\"\""));

        let mut out = match self.kind {
            Kind::Protein => String::from(
                "reference_object,reference_chain,reference_residue,reference_aa,mobile_object,\
                 mobile_chain,mobile_residue,mobile_aa,distance_angstrom,retained_in_fit\n",
            ),
            Kind::Small => String::from(
                "reference_object,reference_atom,reference_element,mobile_object,mobile_atom,\
                 mobile_element,distance_angstrom,retained_in_fit\n",
            ),
        };

        for pair in &self.pairs {
            let (r, m) = (
                &self.reference.sites[pair.reference],
                &self.mobile.sites[pair.mobile],
            );
            let line = match self.kind {
                Kind::Protein => format!(
                    "{},{},{},{},{},{},{},{},{:.6},{}\n",
                    quote(&self.reference.key),
                    quote(&self.reference.chain),
                    r.number,
                    r.code,
                    quote(&self.mobile.key),
                    quote(&self.mobile.chain),
                    m.number,
                    m.code,
                    pair.distance,
                    pair.retained
                ),
                Kind::Small => format!(
                    "{},{},{},{},{},{},{:.6},{}\n",
                    quote(&self.reference.key),
                    r.number,
                    r.code,
                    quote(&self.mobile.key),
                    m.number,
                    m.code,
                    pair.distance,
                    pair.retained
                ),
            };
            out.push_str(&line);
        }

        out
    }

    /// The default file name for `export`.
    pub fn export_name(&self) -> &'static str {
        match self.kind {
            Kind::Protein => "aligned_protein.cif",
            Kind::Small => "aligned_molecule.sdf",
        }
    }

    /// Write every mobile atom at its fitted coordinate: mmCIF for proteins, SDF for small
    /// molecules.
    pub fn export(&self, state: &State, path: &Path) -> Result<(), String> {
        match self.kind {
            Kind::Protein => {
                let text = protein::aligned_cif(self, state)?;
                std::fs::write(path, text).map_err(|e| e.to_string())
            }
            Kind::Small => small::save_aligned(self, state, path),
        }
    }
}
