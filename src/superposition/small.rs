//! Small-molecule fitting sites (atoms) and atom correspondence: atom order, the largest common
//! connected substructure, or an element-aware shape search refined by iterative closest points.
//! Also a Gaussian shape Tanimoto, and the quick shape score used for alignment screening.

use std::{
    cmp::Reverse,
    collections::HashMap,
    f64::consts::{PI, TAU},
    path::Path,
};

use bio_files::{BondType, SdfFormat};
use lin_alg::f64::{Quaternion, Vec3};
use mol_defs::molecules::{Bond, MolGenericRef, small::MoleculeSmall};
use na_seq::{Element, Element::Hydrogen};

use super::{
    Comparison, Correspondence, Kind, Options, Site, Source, Transform, check_coords, fit, topology,
};
use crate::state::State;

/// Search steps before the substructure search settles for the largest match found.
const MCS_BUDGET: usize = 2_000_000;
/// Search steps spent enumerating other matches of that size, e.g. symmetric rings flipped.
const MCS_EQUIVALENT_BUDGET: usize = 300_000;
const MAX_EQUIVALENT: usize = 256;
const MAX_MCS_ATOMS: usize = 300;

/// Rotation steps about each feature axis in the shape search.
const SHAPE_ROT_STEPS: u16 = 120;
/// Orientations about the centroids, for molecules without matching features.
const SHAPE_GLOBAL_SEEDS: usize = 300;
/// Best-scoring seeds refined with iterative closest points.
const SHAPE_REFINED: usize = 12;
const ICP_ITERS: usize = 40;
/// Pairing cutoffs (Å) for successive ICP iterations; the last repeats.
const ICP_CUTOFFS: [f64; 4] = [3., 2.5, 2., 1.5];

/// Chamfer penalty per atom whose element the other molecule lacks; Å².
const MISSING_ELEMENT_PENALTY: f64 = 25. * 25.;

/// Grant and Pickup's atom Gaussian exponent factor: α = κ / r².
const KAPPA: f64 = 2.41798;

const BOND_AROMATIC: u8 = 5;

/// Elements, bonds and rings of a small molecule, indexed by atom.
#[derive(Clone)]
pub struct Graph {
    pub elements: Vec<Element>,
    /// Bonded neighbors, with the bond class: 1–4 for orders, `BOND_AROMATIC`.
    pub neighbors: Vec<Vec<(usize, u8)>>,
    /// Atoms in an aromatic or delocalized bond.
    pub aromatic: Vec<bool>,
    pub rings: Vec<Vec<usize>>,
}

fn bond_class(bond: &Bond) -> Option<u8> {
    use BondType::*;

    Some(match bond.bond_type {
        NotConnected | Dummy => return None,
        Double => 2,
        Triple => 3,
        Quadruple => 4,
        Aromatic | Delocalized => BOND_AROMATIC,
        NonInteger => {
            let order = bond.order();
            if order >= 2.5 {
                3
            } else if order >= 1.75 {
                2
            } else if order >= 1.25 {
                BOND_AROMATIC
            } else {
                1
            }
        }
        _ => 1,
    })
}

impl Graph {
    pub fn new(mol: &MoleculeSmall) -> Self {
        let n = mol.common.atoms.len();
        let mut neighbors = vec![Vec::new(); n];
        let mut aromatic = vec![false; n];

        for bond in &mol.common.bonds {
            let (a, b) = (bond.atom_0, bond.atom_1);
            if a >= n || b >= n || a == b {
                continue;
            }
            let Some(class) = bond_class(bond) else {
                continue;
            };

            neighbors[a].push((b, class));
            neighbors[b].push((a, class));
            if class == BOND_AROMATIC {
                aromatic[a] = true;
                aromatic[b] = true;
            }
        }

        let rings = mol
            .characterization
            .as_ref()
            .map(|c| {
                c.rings
                    .iter()
                    .map(|r| r.atoms.clone())
                    .filter(|r| r.len() >= 3 && r.iter().all(|&a| a < n))
                    .collect()
            })
            .unwrap_or_default();

        Self {
            elements: mol.common.atoms.iter().map(|a| a.element).collect(),
            neighbors,
            aromatic,
            rings,
        }
    }

    fn heavy_neighbors(&self, atom: usize) -> impl Iterator<Item = usize> + '_ {
        self.neighbors[atom]
            .iter()
            .map(|&(n, _)| n)
            .filter(|&n| self.elements[n] != Hydrogen)
    }
}

/// Positions of the molecule's atoms: current ones if complete, else those from its file.
fn positions(mol: &MoleculeSmall) -> Vec<Vec3> {
    if mol.common.atom_posits.len() == mol.common.atoms.len() {
        mol.common.atom_posits.clone()
    } else {
        mol.common.atoms.iter().map(|a| a.posit).collect()
    }
}

/// The fitting sites are the atoms `selection` picks (all if blank); hydrogens only if asked.
pub fn source(state: &State, i: usize, selection: &str, hydrogens: bool) -> Result<Source, String> {
    let mol = state
        .ligands
        .get(i)
        .ok_or("A compared molecule is no longer open")?;
    check_coords(&mol.common)?;

    let atoms = if selection.trim().is_empty() {
        (0..mol.common.atoms.len()).collect()
    } else {
        super::selected_atoms(state, Kind::Small, i, selection, "")?
    };

    let sites: Vec<_> = atoms
        .into_iter()
        .filter(|&a| hydrogens || mol.common.atoms[a].element != Hydrogen)
        .map(|a| {
            let atom = &mol.common.atoms[a];
            Site {
                atom: a,
                residue: None,
                number: atom.serial_number,
                code: atom.element.to_letter(),
                position: mol.common.atom_posits[a],
            }
        })
        .collect();
    if sites.len() < 3 {
        return Err("Select at least three atoms in each molecule".into());
    }

    let mol_ref = MolGenericRef::Small(mol);

    Ok(Source {
        kind: Kind::Small,
        index: i,
        key: crate::selection::expression::object_key(&mol_ref),
        label: mol_ref.name().into_owned(),
        chain: String::new(),
        positions: mol.common.atom_posits.clone(),
        topology: topology(&mol_ref),
        sites,
        graph: Some(Graph::new(mol)),
    })
}

/// Candidate pairings of site indices. Several, when equivalent by symmetry; the fit keeps the
/// best.
pub(super) fn correspondence(
    reference: &Source,
    mobile: &Source,
    opts: Options,
    notes: &mut Vec<String>,
) -> Result<Vec<Vec<(usize, usize)>>, String> {
    let (Some(rg), Some(mg)) = (&reference.graph, &mobile.graph) else {
        return Err("Missing molecule bonds".into());
    };

    match opts.method {
        Correspondence::AtomOrder => Ok(vec![atom_order(reference, mobile)?]),
        Correspondence::Shape => Ok(vec![shape(reference, rg, mobile, mg)?]),
        _ => {
            let matches = substructure(reference, rg, mobile, mg, opts.bond_orders, notes)?;
            if !opts.hydrogens {
                return Ok(matches);
            }

            Ok(matches
                .into_iter()
                .map(|m| with_hydrogens(reference, rg, mobile, mg, m))
                .collect())
        }
    }
}

fn atom_order(reference: &Source, mobile: &Source) -> Result<Vec<(usize, usize)>, String> {
    let (r, m) = (&reference.sites, &mobile.sites);
    if r.len() != m.len() {
        return Err(format!(
            "Atom-order fitting needs equal atom counts; these have {} and {}. Try common \
             substructure",
            r.len(),
            m.len()
        ));
    }

    for (a, b) in r.iter().zip(m) {
        if a.code != b.code {
            return Err(format!(
                "Atom orders differ: {} pairs with {}. Try common substructure",
                a.label(Kind::Small),
                b.label(Kind::Small)
            ));
        }
    }

    Ok((0..r.len()).map(|i| (i, i)).collect())
}

/// Site index of each atom.
fn site_index(src: &Source) -> HashMap<usize, usize> {
    src.sites
        .iter()
        .enumerate()
        .map(|(i, s)| (s.atom, i))
        .collect()
}

/// Heavy-atom fitting sites as a graph for the substructure search.
struct McsGraph {
    /// Site index of each vertex.
    sites: Vec<usize>,
    labels: Vec<u32>,
    /// Bond class between vertices; 0 if none.
    adj: Vec<Vec<u8>>,
    degree: Vec<usize>,
}

impl McsGraph {
    fn new(src: &Source, graph: &Graph, bond_orders: bool) -> Self {
        let sites: Vec<_> = src
            .sites
            .iter()
            .enumerate()
            .filter(|(_, s)| graph.elements[s.atom] != Hydrogen)
            .map(|(i, _)| i)
            .collect();

        let vertex_of: HashMap<_, _> = sites
            .iter()
            .enumerate()
            .map(|(v, &s)| (src.sites[s].atom, v))
            .collect();

        let n = sites.len();
        let mut adj = vec![vec![0; n]; n];
        for (v, &s) in sites.iter().enumerate() {
            for &(nbr, class) in &graph.neighbors[src.sites[s].atom] {
                if let Some(&u) = vertex_of.get(&nbr) {
                    adj[v][u] = if bond_orders { class } else { 1 };
                }
            }
        }

        let labels = sites
            .iter()
            .map(|&s| {
                let a = src.sites[s].atom;
                let el = graph.elements[a] as u32;
                if bond_orders {
                    el * 2 + graph.aromatic[a] as u32
                } else {
                    el
                }
            })
            .collect();

        let degree = adj
            .iter()
            .map(|row| row.iter().filter(|&&b| b != 0).count())
            .collect();

        Self {
            sites,
            labels,
            adj,
            degree,
        }
    }
}

/// Vertices of each graph that may still match each other: same label, and the same bonds to
/// every matched vertex.
#[derive(Clone)]
struct LabelClass {
    left: Vec<usize>,
    right: Vec<usize>,
    /// Bonded to the match so far, so matching from here keeps it connected.
    adjacent: bool,
}

/// McSplit (McCreesh et al, 2017): maximum common connected induced subgraph, by branch and
/// bound over label classes.
struct Mcs<'a> {
    g0: &'a McsGraph,
    g1: &'a McsGraph,
    best: Vec<(usize, usize)>,
    /// When set, collect matches of exactly this size instead of growing the best.
    target: Option<usize>,
    found: Vec<Vec<(usize, usize)>>,
    nodes: usize,
    budget: usize,
    truncated: bool,
}

impl Mcs<'_> {
    fn done(&self) -> bool {
        self.truncated || self.found.len() >= MAX_EQUIVALENT
    }

    fn search(&mut self, classes: &[LabelClass], mapping: &mut Vec<(usize, usize)>) {
        self.nodes += 1;
        if self.nodes > self.budget {
            self.truncated = true;
            return;
        }

        match self.target {
            None if mapping.len() > self.best.len() => self.best = mapping.clone(),
            Some(target) if mapping.len() >= target => {
                self.found.push(mapping.clone());
                return;
            }
            _ => (),
        }

        let bound = mapping.len()
            + classes
                .iter()
                .map(|c| c.left.len().min(c.right.len()))
                .sum::<usize>();
        let prune = match self.target {
            None => bound <= self.best.len(),
            Some(target) => bound < target,
        };
        if prune {
            return;
        }

        let Some(c) = classes
            .iter()
            .enumerate()
            .filter(|(_, c)| mapping.is_empty() || c.adjacent)
            .min_by_key(|(_, c)| c.left.len().max(c.right.len()))
            .map(|(i, _)| i)
        else {
            return;
        };

        let class = &classes[c];
        let v = *class
            .left
            .iter()
            .max_by_key(|&&v| self.g0.degree[v])
            .unwrap();
        let mut candidates = class.right.clone();
        candidates.sort_by_key(|&w| Reverse(self.g1.degree[w]));

        for w in candidates {
            let next = self.split(classes, v, w);
            mapping.push((v, w));
            self.search(&next, mapping);
            mapping.pop();

            if self.done() {
                return;
            }
        }

        // Leave `v` unmatched.
        let mut rest = classes.to_vec();
        rest[c].left.retain(|&x| x != v);
        if rest[c].left.is_empty() {
            rest.remove(c);
        }
        self.search(&rest, mapping);
    }

    /// Classes after matching `v` to `w`: each splits by bond class to `v` and `w`.
    fn split(&self, classes: &[LabelClass], v: usize, w: usize) -> Vec<LabelClass> {
        let mut result = Vec::with_capacity(classes.len() + 2);

        for class in classes {
            let mut bonds: Vec<u8> = class
                .left
                .iter()
                .filter(|&&u| u != v)
                .map(|&u| self.g0.adj[v][u])
                .collect();
            bonds.sort_unstable();
            bonds.dedup();

            for bond in bonds {
                let left: Vec<_> = class
                    .left
                    .iter()
                    .copied()
                    .filter(|&u| u != v && self.g0.adj[v][u] == bond)
                    .collect();
                let right: Vec<_> = class
                    .right
                    .iter()
                    .copied()
                    .filter(|&x| x != w && self.g1.adj[w][x] == bond)
                    .collect();

                if !left.is_empty() && !right.is_empty() {
                    result.push(LabelClass {
                        left,
                        right,
                        adjacent: class.adjacent || bond != 0,
                    });
                }
            }
        }

        result
    }
}

fn substructure(
    reference: &Source,
    rg: &Graph,
    mobile: &Source,
    mg: &Graph,
    bond_orders: bool,
    notes: &mut Vec<String>,
) -> Result<Vec<Vec<(usize, usize)>>, String> {
    let g0 = McsGraph::new(reference, rg, bond_orders);
    let g1 = McsGraph::new(mobile, mg, bond_orders);
    if g0.sites.len() > MAX_MCS_ATOMS || g1.sites.len() > MAX_MCS_ATOMS {
        return Err(format!(
            "Substructure matching takes at most {MAX_MCS_ATOMS} heavy atoms per molecule; \
             restrict the fitting regions"
        ));
    }

    let mut initial = Vec::new();
    let mut labels: Vec<u32> = g0.labels.clone();
    labels.sort_unstable();
    labels.dedup();
    for label in labels {
        let left: Vec<_> = (0..g0.labels.len())
            .filter(|&v| g0.labels[v] == label)
            .collect();
        let right: Vec<_> = (0..g1.labels.len())
            .filter(|&w| g1.labels[w] == label)
            .collect();
        if !right.is_empty() {
            initial.push(LabelClass {
                left,
                right,
                adjacent: false,
            });
        }
    }

    let mut mcs = Mcs {
        g0: &g0,
        g1: &g1,
        best: Vec::new(),
        target: None,
        found: Vec::new(),
        nodes: 0,
        budget: MCS_BUDGET,
        truncated: false,
    };
    mcs.search(&initial, &mut Vec::new());

    let size = mcs.best.len();
    if size < 3 {
        return Err(
            "The molecules share fewer than three connected heavy atoms. Try shape and \
            element matching"
                .into(),
        );
    }

    let mut matches = vec![mcs.best.clone()];
    if mcs.truncated {
        notes.push("The substructure search hit its step limit; a larger match may exist.".into());
    } else {
        mcs.target = Some(size);
        mcs.nodes = 0;
        mcs.budget = MCS_EQUIVALENT_BUDGET;
        mcs.search(&initial, &mut Vec::new());

        if !mcs.found.is_empty() {
            matches = std::mem::take(&mut mcs.found);
        }
    }

    notes.push(format!(
        "Common substructure: {size} of {} reference and {} mobile heavy atoms.",
        g0.sites.len(),
        g1.sites.len()
    ));
    if matches.len() > 1 {
        notes.push(format!(
            "Tried {} symmetry-equivalent matches; kept the best fit.",
            matches.len()
        ));
    }

    Ok(matches
        .into_iter()
        .map(|m| {
            let mut pairs: Vec<_> = m
                .into_iter()
                .map(|(v, w)| (g0.sites[v], g1.sites[w]))
                .collect();
            pairs.sort_unstable();
            pairs
        })
        .collect())
}

/// Add the hydrogens on matched heavy atoms, paired by distance after a heavy-atom fit.
fn with_hydrogens(
    reference: &Source,
    rg: &Graph,
    mobile: &Source,
    mg: &Graph,
    pairs: Vec<(usize, usize)>,
) -> Vec<(usize, usize)> {
    let (r, m): (Vec<_>, Vec<_>) = pairs
        .iter()
        .map(|&(a, b)| (reference.sites[a].position, mobile.sites[b].position))
        .unzip();
    let Ok(transform) = fit(&r, &m) else {
        return pairs;
    };

    let (ref_sites, mob_sites) = (site_index(reference), site_index(mobile));
    let hydrogens = |src: &Source, graph: &Graph, sites: &HashMap<usize, usize>, s: usize| {
        graph.neighbors[src.sites[s].atom]
            .iter()
            .filter(|&&(n, _)| graph.elements[n] == Hydrogen)
            .filter_map(|(n, _)| sites.get(n).copied())
            .collect::<Vec<_>>()
    };

    let mut result = pairs.clone();
    for &(a, b) in &pairs {
        let hr = hydrogens(reference, rg, &ref_sites, a);
        let hm = hydrogens(mobile, mg, &mob_sites, b);

        let mut options = Vec::new();
        for &i in &hr {
            for &j in &hm {
                let d = (reference.sites[i].position - transform.apply(mobile.sites[j].position))
                    .magnitude_squared();
                options.push((d, i, j));
            }
        }
        options.sort_by(|x, y| x.0.total_cmp(&y.0));

        let (mut used_r, mut used_m) = (Vec::new(), Vec::new());
        for (_, i, j) in options {
            if !used_r.contains(&i) && !used_m.contains(&j) {
                used_r.push(i);
                used_m.push(j);
                result.push((i, j));
            }
        }
    }
    result.sort_unstable();

    result
}

fn chamfer_dir(a: &[Vec3], b: &[Vec3]) -> f64 {
    if a.is_empty() {
        return 0.;
    }
    if b.is_empty() {
        return a.len() as f64 * MISSING_ELEMENT_PENALTY;
    }

    let sum: f64 = a
        .iter()
        .map(|&pa| {
            b.iter()
                .map(|&pb| (pa - pb).magnitude_squared())
                .fold(f64::INFINITY, f64::min)
        })
        .sum();

    sum / a.len() as f64
}

/// Atoms grouped by element, for an element-aware chamfer distance: per element, the mean
/// squared distance from each atom to the nearest same-element atom of the other molecule, both
/// ways. Lower is better.
struct ShapePoints {
    /// (reference, mobile) per element.
    groups: Vec<(Vec<Vec3>, Vec<Vec3>)>,
}

impl ShapePoints {
    fn new(reference: &[(Element, Vec3)], mobile: &[(Element, Vec3)]) -> Self {
        let mut elements: Vec<Element> = Vec::new();
        for &(el, _) in reference.iter().chain(mobile) {
            if !elements.contains(&el) {
                elements.push(el);
            }
        }

        let of = |pts: &[(Element, Vec3)], el| -> Vec<Vec3> {
            pts.iter().filter(|p| p.0 == el).map(|p| p.1).collect()
        };

        Self {
            groups: elements
                .into_iter()
                .map(|el| (of(reference, el), of(mobile, el)))
                .collect(),
        }
    }

    fn score(&self, t: &Transform) -> f64 {
        let mut moved = Vec::new();

        self.groups
            .iter()
            .map(|(r, m)| {
                moved.clear();
                moved.extend(m.iter().map(|&p| t.apply(p)));
                chamfer_dir(r, &moved) + chamfer_dir(&moved, r)
            })
            .sum()
    }
}

/// The shortest rotation taking unit vector `a` to `b`, also when they're opposite.
fn rotation_between(a: Vec3, b: Vec3) -> Quaternion {
    if a.dot(b) < -1. + 1e-9 {
        let other = if a.x.abs() < 0.9 {
            Vec3::new(1., 0., 0.)
        } else {
            Vec3::new(0., 1., 0.)
        };
        return Quaternion::from_axis_angle(a.cross(other).to_normalized(), PI);
    }

    Quaternion::from_unit_vecs(a, b)
}

/// A ring's center and unit normal. Works for any atom order.
fn ring_frame(positions: &[Vec3], ring: &[usize]) -> Option<(Vec3, Vec3)> {
    let pts: Vec<_> = ring.iter().map(|&a| positions[a]).collect();
    let center = super::centroid(&pts);

    let mut normal = Vec3::new_zero();
    for i in 0..pts.len() {
        for j in i + 1..pts.len() {
            let n = (pts[i] - center).cross(pts[j] - center);
            normal = if normal.dot(n) < 0. {
                normal - n
            } else {
                normal + n
            };
        }
    }

    (normal.magnitude_squared() > 1e-12).then(|| (center, normal.to_normalized()))
}

/// The heavy atom with at least two heavy neighbors nearest the heavy-atom centroid.
fn central_atom(graph: &Graph, positions: &[Vec3]) -> Option<usize> {
    let heavy: Vec<_> = (0..graph.elements.len())
        .filter(|&a| graph.elements[a] != Hydrogen)
        .collect();
    if heavy.is_empty() {
        return None;
    }
    let center = super::centroid(&heavy.iter().map(|&a| positions[a]).collect::<Vec<_>>());

    heavy
        .into_iter()
        .filter(|&a| graph.heavy_neighbors(a).count() >= 2)
        .min_by(|&a, &b| {
            (positions[a] - center)
                .magnitude_squared()
                .total_cmp(&(positions[b] - center).magnitude_squared())
        })
}

/// Deterministic, roughly uniform rotations (Shoemake's method over an R3 low-discrepancy
/// sequence).
fn spread_rotation(k: usize) -> Quaternion {
    const ALPHA: [f64; 3] = [0.819_172_513_4, 0.671_043_606_7, 0.549_700_477_9];

    let u: Vec<f64> = ALPHA
        .iter()
        .map(|a| (0.5 + a * (k + 1) as f64).fract())
        .collect();
    let (s1, s2) = ((1. - u[0]).sqrt(), u[0].sqrt());

    Quaternion::new(
        s2 * (TAU * u[2]).cos(),
        s1 * (TAU * u[1]).sin(),
        s1 * (TAU * u[1]).cos(),
        s2 * (TAU * u[2]).sin(),
    )
    .to_normalized()
}

/// Coarse placements of the mobile onto the reference, each with its shape score. Overlays ring
/// pairs (centers and planes) and central bonds, spinning about each overlaid axis; with
/// `global`, also tries that many orientations about the centroids.
#[allow(clippy::too_many_arguments)]
fn shape_seeds(
    ref_positions: &[Vec3],
    rg: &Graph,
    mob_positions: &[Vec3],
    mg: &Graph,
    points: &ShapePoints,
    rot_steps: u16,
    global: usize,
) -> Vec<(f64, Transform)> {
    // (mobile pivot, mobile axis, reference pivot, reference axis)
    let mut axes = Vec::new();

    for ring_t in &rg.rings {
        for ring_m in &mg.rings {
            let (Some((ct, nt)), Some((cm, nm))) = (
                ring_frame(ref_positions, ring_t),
                ring_frame(mob_positions, ring_m),
            ) else {
                continue;
            };
            axes.push((cm, nm, ct, nt));
            axes.push((cm, nm, ct, nt * -1.));
        }
    }

    if let (Some(at), Some(am)) = (
        central_atom(rg, ref_positions),
        central_atom(mg, mob_positions),
    ) {
        let (pt, pm) = (ref_positions[at], mob_positions[am]);
        for nt in rg.heavy_neighbors(at) {
            for nm in mg.heavy_neighbors(am) {
                let dt = (ref_positions[nt] - pt).to_normalized();
                let dm = (mob_positions[nm] - pm).to_normalized();
                axes.push((pm, dm, pt, dt));
                axes.push((pm, dm, pt, dt * -1.));
            }
        }
    }

    let mut result = Vec::with_capacity(axes.len() + global);

    for (cm, nm, ct, nt) in axes {
        let align = Transform::about(rotation_between(nm, nt), cm, ct);

        let mut best = (f64::INFINITY, Transform::default());
        for k in 0..rot_steps {
            let angle = TAU * k as f64 / rot_steps as f64;
            let t = align.then(&Transform::about(
                Quaternion::from_axis_angle(nt, angle),
                ct,
                ct,
            ));

            let score = points.score(&t);
            if score < best.0 {
                best = (score, t);
            }
        }
        result.push(best);
    }

    let heavy = |graph: &Graph, positions: &[Vec3]| -> Vec<Vec3> {
        (0..graph.elements.len())
            .filter(|&a| graph.elements[a] != Hydrogen)
            .map(|a| positions[a])
            .collect()
    };
    let (ht, hm) = (heavy(rg, ref_positions), heavy(mg, mob_positions));
    if !ht.is_empty() && !hm.is_empty() {
        let (ct, cm) = (super::centroid(&ht), super::centroid(&hm));
        for k in 0..global {
            let t = Transform::about(spread_rotation(k), cm, ct);
            result.push((points.score(&t), t));
        }
    }

    result
}

/// Pair each reference point with an unpaired mobile point of the same element, nearest first,
/// within `cutoff`.
fn assign(
    reference: &[(Element, Vec3)],
    mobile: &[(Element, Vec3)],
    moved: &[Vec3],
    cutoff: f64,
) -> Vec<(usize, usize)> {
    let c2 = cutoff * cutoff;

    let mut options = Vec::new();
    for (i, (er, pr)) in reference.iter().enumerate() {
        for (j, (em, _)) in mobile.iter().enumerate() {
            if er != em {
                continue;
            }
            let d = (*pr - moved[j]).magnitude_squared();
            if d <= c2 {
                options.push((d, i, j));
            }
        }
    }
    options.sort_by(|a, b| a.0.total_cmp(&b.0));

    let (mut used_r, mut used_m) = (vec![false; reference.len()], vec![false; mobile.len()]);
    let mut result = Vec::new();
    for (_, i, j) in options {
        if !used_r[i] && !used_m[j] {
            used_r[i] = true;
            used_m[j] = true;
            result.push((i, j));
        }
    }
    result.sort_unstable();

    result
}

/// Iterative closest points: pair same-element neighbors, fit, repeat.
fn icp(
    reference: &[(Element, Vec3)],
    mobile: &[(Element, Vec3)],
    init: &Transform,
) -> Option<(Transform, Vec<(usize, usize)>)> {
    let mut transform = init.clone();
    let mut pairs = Vec::new();

    for iter in 0..ICP_ITERS {
        let cutoff = ICP_CUTOFFS[iter.min(ICP_CUTOFFS.len() - 1)];
        let moved: Vec<_> = mobile.iter().map(|&(_, p)| transform.apply(p)).collect();

        let next = assign(reference, mobile, &moved, cutoff);
        if next.len() < 3 {
            break;
        }
        if next == pairs && iter >= ICP_CUTOFFS.len() - 1 {
            break;
        }

        let (r, m): (Vec<_>, Vec<_>) = next
            .iter()
            .map(|&(i, j)| (reference[i].1, mobile[j].1))
            .unzip();
        let Ok(t) = fit(&r, &m) else {
            break;
        };
        transform = t;
        pairs = next;
    }

    (pairs.len() >= 3).then_some((transform, pairs))
}

fn shape(
    reference: &Source,
    rg: &Graph,
    mobile: &Source,
    mg: &Graph,
) -> Result<Vec<(usize, usize)>, String> {
    let points = |src: &Source, graph: &Graph| -> Vec<(Element, Vec3)> {
        src.sites
            .iter()
            .map(|s| (graph.elements[s.atom], s.position))
            .collect()
    };
    let (ref_pts, mob_pts) = (points(reference, rg), points(mobile, mg));

    let heavy = |pts: &[(Element, Vec3)]| -> Vec<(Element, Vec3)> {
        pts.iter().copied().filter(|p| p.0 != Hydrogen).collect()
    };
    let shape_points = ShapePoints::new(&heavy(&ref_pts), &heavy(&mob_pts));

    let mut seeds = shape_seeds(
        &reference.positions,
        rg,
        &mobile.positions,
        mg,
        &shape_points,
        SHAPE_ROT_STEPS,
        SHAPE_GLOBAL_SEEDS,
    );
    seeds.sort_by(|a, b| a.0.total_cmp(&b.0));

    seeds
        .iter()
        .take(SHAPE_REFINED)
        .filter_map(|(_, seed)| icp(&ref_pts, &mob_pts, seed))
        .min_by(|a, b| {
            shape_points
                .score(&a.0)
                .total_cmp(&shape_points.score(&b.0))
        })
        .map(|(_, pairs)| pairs)
        .ok_or_else(|| "Shape matching found no orientation pairing three atoms".into())
}

/// Atom Gaussians (exponent, center) of the heavy atoms.
fn gaussians(src: &Source, positions: &[Vec3]) -> Vec<(f64, Vec3)> {
    let Some(graph) = &src.graph else {
        return Vec::new();
    };

    graph
        .elements
        .iter()
        .zip(positions)
        .filter(|(el, _)| **el != Hydrogen)
        .map(|(el, &p)| {
            let r = el.vdw_radius() as f64;
            (KAPPA / (r * r), p)
        })
        .collect()
}

/// First-order overlap volume of two sets of atom Gaussians, up to a constant factor.
fn overlap(a: &[(f64, Vec3)], b: &[(f64, Vec3)]) -> f64 {
    let mut sum = 0.;
    for &(ai, pi) in a {
        for &(aj, pj) in b {
            let s = ai + aj;
            sum += (PI / s).powf(1.5) * (-(ai * aj / s) * (pi - pj).magnitude_squared()).exp();
        }
    }

    sum
}

/// Gaussian shape Tanimoto of the heavy atoms (Grant and Pickup): overlap / (self overlap A +
/// self overlap B − overlap). 1 for identical shapes in identical places.
pub fn shape_tanimoto(
    reference: &Source,
    mobile: &Source,
    mobile_positions: &[Vec3],
) -> Option<f64> {
    let a = gaussians(reference, &reference.positions);
    let b = gaussians(mobile, mobile_positions);
    if a.is_empty() || b.is_empty() {
        return None;
    }

    let ab = overlap(&a, &b);
    let denom = overlap(&a, &a) + overlap(&b, &b) - ab;

    (denom > 0.).then(|| ab / denom)
}

/// A quick, rigid shape score of `query` placed onto `template`, for screening. Lower is better.
pub fn screen_score(
    template: &MoleculeSmall,
    query: &MoleculeSmall,
    rot_steps: u16,
) -> Option<f32> {
    let (tg, qg) = (Graph::new(template), Graph::new(query));
    let (tp, qp) = (positions(template), positions(query));

    let heavy = |graph: &Graph, positions: &[Vec3]| -> Vec<(Element, Vec3)> {
        graph
            .elements
            .iter()
            .zip(positions)
            .filter(|(el, _)| **el != Hydrogen)
            .map(|(el, p)| (*el, *p))
            .collect()
    };
    let points = ShapePoints::new(&heavy(&tg, &tp), &heavy(&qg, &qp));

    shape_seeds(&tp, &tg, &qp, &qg, &points, rot_steps, 0)
        .into_iter()
        .map(|(score, _)| score)
        .min_by(f64::total_cmp)
        .map(|s| s as f32)
}

/// Save the mobile molecule at its fitted coordinates, as SDF.
pub(super) fn save_aligned(c: &Comparison, state: &State, path: &Path) -> Result<(), String> {
    let (_, m) = c.validate(state)?;

    let mut mol = state.ligands[m].clone();
    for (atom, &p) in mol.common.atoms.iter_mut().zip(&c.transformed) {
        atom.posit = p;
    }
    mol.common.atom_posits = c.transformed.clone();

    mol.to_sdf()
        .save(path, SdfFormat::V2000)
        .map_err(|e| e.to_string())
}
