//! Matches a NEB product's atoms to the reactant's. ORCA pairs the ends by row, so each product
//! row must be the same atom as the reactant row. The best order forms or breaks the fewest bonds;
//! keep the local orientation of equivalent hydrogens before minimizing displacement.

use std::{
    cmp::Reverse,
    collections::{HashMap, VecDeque},
    hash::{DefaultHasher, Hash, Hasher},
};

use lin_alg::f64::{Quaternion, Vec3};
use na_seq::Element;

use crate::{mol_placement::neb, superposition::fit_rotation};

/// Larger structures aren't checked.
pub(crate) const MAX_ATOMS: usize = 250;
/// Search steps per pass, before settling for the best order found.
const MAX_NODES: usize = 300_000;
/// Work allowed comparing tied orders: tied orders × H count³.
const MAX_TIE_WORK: usize = 50_000_000;
const MAX_TIED: usize = 1_000;
/// Minimum displacement gain in Å² for reordering when connectivity and H orientation tie.
const MIN_DISPLACEMENT_GAIN: f64 = 1.;
/// Outweighs any displacement, so each H stays on its heavy atom's match where it can.
const PARENT_MISMATCH: f64 = 1e6;
/// Label refinement rounds, for ordering candidates.
const MAX_LABEL_ROUNDS: usize = 40;

const UNSET: usize = usize::MAX;

/// How the product's rows line up with the reactant's.
#[derive(Clone, Debug, PartialEq)]
pub struct AtomOrder {
    /// For each reactant atom, the product row to put there.
    pub order: Vec<usize>,
    /// Bonds formed or broken with the rows as listed; `None` if their elements don't line up.
    pub listed_changes: Option<usize>,
    /// Unchanged tetrahedral sites where the listed hydrogen order is reversed.
    pub reversed_sites: Vec<usize>,
    /// Bonds formed or broken with `order`.
    pub changes: usize,
    /// Reactant rows and whether the bond forms (true) or breaks (false).
    pub edits: Vec<(usize, usize, bool)>,
    /// Whether the search finished, so no order changes fewer bonds.
    pub proven: bool,
    /// Whether the rows should be reordered.
    pub reorder: bool,
}

/// Whether both have the same atoms, in any order.
pub fn same_atoms(a: &[Option<Element>], b: &[Option<Element>]) -> bool {
    let mut counts: HashMap<Option<Element>, i32> = HashMap::new();
    for el in a {
        *counts.entry(*el).or_default() += 1;
    }
    for el in b {
        *counts.entry(*el).or_default() -= 1;
    }

    counts.values().all(|&count| count == 0)
}

/// `None` if the atoms differ, or there are too many to check.
pub fn match_atoms(reactant: &[(Element, Vec3)], product: &[(Element, Vec3)]) -> Option<AtomOrder> {
    match_products(reactant, product, &[])
}

/// Separate product molecules need not share a coordinate frame. Sizes are in input order.
pub(crate) fn match_products(
    reactant: &[(Element, Vec3)],
    product: &[(Element, Vec3)],
    sizes: &[usize],
) -> Option<AtomOrder> {
    let n = reactant.len();
    let elements = |atoms: &[(Element, Vec3)]| atoms.iter().map(|a| Some(a.0)).collect::<Vec<_>>();
    if n == 0 || n > MAX_ATOMS || !same_atoms(&elements(reactant), &elements(product)) {
        return None;
    }

    if (!sizes.is_empty() && (sizes.contains(&0) || sizes.iter().sum::<usize>() != n))
        || reactant
            .iter()
            .chain(product)
            .any(|(_, v)| !v.magnitude_squared().is_finite())
    {
        return None;
    }

    let owners: Vec<_> = sizes
        .iter()
        .enumerate()
        .flat_map(|(i, &size)| std::iter::repeat_n(i, size))
        .collect();
    let r = Side::new(reactant, &[]);
    let p = Side::new(product, &owners);
    let identity: Vec<usize> = (0..n).collect();
    let listed = reactant.iter().zip(product).all(|(a, b)| a.0 == b.0);

    let mut search = Search::new(&r, &p);
    // Elements match row by row, so the heavy atoms do too.
    let listed_heavy = listed.then(|| (0..search.m).collect::<Vec<_>>());
    let bound = listed_heavy
        .as_ref()
        .map_or(usize::MAX, |map| search.cost(map));
    search.best = listed_heavy.clone();
    search.run(Pass::Improve, bound);
    let proven = !search.cut;
    let best = search.best.take()?;

    let optimum = search.cost(&best);
    let h = r.hydrogens.len().max(1);
    search.max_tied = (MAX_TIE_WORK / (h * h * h)).clamp(1, MAX_TIED);
    search.run(Pass::Collect, optimum);
    let mut tied = std::mem::take(&mut search.tied);
    tied.push(best);
    if let Some(map) = listed_heavy.filter(|map| search.cost(map) == optimum) {
        tied.push(map);
    }

    let (order, changes, displaced) = tied
        .iter()
        .map(|heavy| {
            // Fit each molecule before resolving equivalent atoms and transferring hydrogens.
            let mut aligned = std::borrow::Cow::Borrowed(&p.posits);
            if sizes.len() > 1 {
                let mut targets = vec![None; n];
                for (a, &q) in heavy.iter().enumerate() {
                    targets[p.heavy[q]] = Some(r.posits[r.heavy[a]]);
                }

                neb::fit_parts(aligned.to_mut(), &targets, sizes);
            }

            let map = with_hydrogens(&r, &p, heavy, &aligned);
            let changes = bond_changes(&r, &p, &map).count();
            let displaced = displacement(&r, &aligned, &map);

            (map, changes, displaced)
        })
        .min_by(|a, b| a.1.cmp(&b.1).then(a.2.total_cmp(&b.2)))?;

    let listed_changes = listed.then(|| bond_changes(&r, &p, &identity).count());
    let reversed_sites = if listed {
        reversed_hydrogens(&r, &p, &identity)
            .into_iter()
            .map(|(center, _)| center)
            .collect()
    } else {
        Vec::new()
    };
    let reorder = match listed_changes {
        None => true,
        Some(c) if changes < c => true,
        Some(c) if changes == c && (sizes.len() > 1 || !reversed_sites.is_empty()) => {
            order != identity
        }
        Some(c) if changes == c => {
            displacement(&r, &p.posits, &identity) - displaced > MIN_DISPLACEMENT_GAIN
        }
        Some(_) => false,
    };
    let (order, changes) = match listed_changes {
        Some(listed) if !reorder => (identity, listed),
        _ => (order, changes),
    };

    Some(AtomOrder {
        edits: bond_changes(&r, &p, &order).collect(),
        order,
        listed_changes,
        reversed_sites,
        changes,
        proven,
        reorder,
    })
}

/// One end's atoms and bonds. Heavy atoms are numbered by their place in `heavy`.
struct Side {
    n: usize,
    posits: Vec<Vec3>,
    /// `n` × `n`.
    bonds: Vec<bool>,
    /// Atom indices of non-H atoms.
    heavy: Vec<usize>,
    heavy_elements: Vec<Element>,
    /// Bonds between heavy atoms, `heavy.len()` square.
    heavy_bonds: Vec<bool>,
    /// Each heavy atom's H's.
    h_counts: Vec<i32>,
    /// Atom indices of H's.
    hydrogens: Vec<usize>,
    /// Each H's nearest bonded heavy atom.
    parents: Vec<Option<usize>>,
}

impl Side {
    fn new(atoms: &[(Element, Vec3)], owners: &[usize]) -> Self {
        let n = atoms.len();
        let posits: Vec<Vec3> = atoms.iter().map(|a| a.1).collect();
        let distance = |i: usize, j: usize| (posits[i] - posits[j]).magnitude_squared();

        let mut bonds = vec![false; n * n];
        for i in 0..n {
            for j in i + 1..n {
                if !owners.is_empty() && owners[i] != owners[j] {
                    continue;
                }

                let cutoff = neb::bond_cutoff(atoms[i].0, atoms[j].0);
                if distance(i, j) < cutoff * cutoff {
                    bonds[i * n + j] = true;
                    bonds[j * n + i] = true;
                }
            }
        }

        let (hydrogens, heavy): (Vec<usize>, Vec<usize>) =
            (0..n).partition(|&i| atoms[i].0 == Element::Hydrogen);
        let m = heavy.len();

        let mut heavy_bonds = vec![false; m * m];
        for (a, &i) in heavy.iter().enumerate() {
            for (b, &j) in heavy.iter().enumerate() {
                heavy_bonds[a * m + b] = bonds[i * n + j];
            }
        }

        let parents: Vec<Option<usize>> = hydrogens
            .iter()
            .map(|&h| {
                (0..m)
                    .filter(|&a| bonds[h * n + heavy[a]])
                    .min_by(|&a, &b| distance(h, heavy[a]).total_cmp(&distance(h, heavy[b])))
            })
            .collect();
        let mut h_counts = vec![0; m];
        for &a in parents.iter().flatten() {
            h_counts[a] += 1;
        }

        Self {
            n,
            heavy_elements: heavy.iter().map(|&i| atoms[i].0).collect(),
            posits,
            bonds,
            heavy,
            heavy_bonds,
            h_counts,
            hydrogens,
            parents,
        }
    }
}

/// Bonds formed or broken when each reactant atom `i` becomes product atom `map[i]`.
fn bond_changes<'a>(
    r: &'a Side,
    p: &'a Side,
    map: &'a [usize],
) -> impl Iterator<Item = (usize, usize, bool)> + 'a {
    let n = r.n;

    (0..n).flat_map(move |i| {
        (i + 1..n).filter_map(move |j| {
            let formed = p.bonds[map[i] * n + map[j]];

            (r.bonds[i * n + j] != formed).then_some((i, j, formed))
        })
    })
}

/// Chooses whether to improve the best atom mapping or collect equally good mappings.
#[derive(Clone, Copy, PartialEq)]
enum Pass {
    /// Find an order cheaper than the bound.
    Improve,
    /// Collect orders costing the bound.
    Collect,
}

/// Branch and bound over heavy-atom orders. Cost: heavy-atom bonds formed or broken, plus changes
/// in each heavy atom's H count, which is what the H's then cost when matched well.
struct Search<'a> {
    r: &'a Side,
    p: &'a Side,
    m: usize,
    /// Reactant heavy atoms, in the order they're assigned.
    visit: Vec<usize>,
    /// Each reactant heavy atom's same-element product heavy atoms.
    candidates: Vec<Vec<usize>>,
    /// Each product heavy atom's same-element reactant heavy atoms.
    sources: Vec<Vec<usize>>,
    /// For reactant atom `a` and product atom `q`: refinement rounds their labels agree for.
    /// Orders candidates, so the first orders tried are good ones. `m` × `m`.
    likeness: Vec<usize>,
    map: Vec<usize>,
    used: Vec<bool>,
    /// For unassigned reactant atom `a` placed at unused product atom `q`: its bond mismatches
    /// with assigned atoms. `m` × `m`.
    known: Vec<i32>,
    /// Bonds to unassigned heavy atoms.
    free_r: Vec<i32>,
    free_p: Vec<i32>,
    pass: Pass,
    bound: usize,
    best: Option<Vec<usize>>,
    tied: Vec<Vec<usize>>,
    max_tied: usize,
    nodes: usize,
    /// Whether the node limit cut the pass short.
    cut: bool,
}

impl<'a> Search<'a> {
    fn new(r: &'a Side, p: &'a Side) -> Self {
        let m = r.heavy.len();
        let same = |a: usize, q: usize| r.heavy_elements[a] == p.heavy_elements[q];
        let candidates: Vec<Vec<usize>> = (0..m)
            .map(|a| (0..m).filter(|&q| same(a, q)).collect())
            .collect();
        let sources = (0..m)
            .map(|q| (0..m).filter(|&a| same(a, q)).collect())
            .collect();
        let degrees = |side: &Side| {
            (0..m)
                .map(|a| (0..m).filter(|&b| side.heavy_bonds[a * m + b]).count() as i32)
                .collect::<Vec<_>>()
        };

        let (labels_r, labels_p) = (labels(r), labels(p));
        let mut likeness = vec![0; m * m];
        for a in 0..m {
            for q in 0..m {
                likeness[a * m + q] = labels_r
                    .iter()
                    .zip(&labels_p)
                    .take_while(|(r, p)| r[a] == p[q])
                    .count();
            }
        }

        Self {
            visit: visit_order(r, &candidates),
            likeness,
            candidates,
            sources,
            map: vec![UNSET; m],
            used: vec![false; m],
            known: vec![0; m * m],
            free_r: degrees(r),
            free_p: degrees(p),
            pass: Pass::Improve,
            bound: usize::MAX,
            best: None,
            tied: Vec::new(),
            max_tied: MAX_TIED,
            nodes: 0,
            cut: false,
            r,
            p,
            m,
        }
    }

    /// The cost of a whole heavy-atom order.
    fn cost(&self, map: &[usize]) -> usize {
        let (r, p, m) = (self.r, self.p, self.m);
        let mut cost = 0;
        for a in 0..m {
            cost += r.h_counts[a].abs_diff(p.h_counts[map[a]]) as usize;
            for b in a + 1..m {
                if r.heavy_bonds[a * m + b] != p.heavy_bonds[map[a] * m + map[b]] {
                    cost += 1;
                }
            }
        }

        cost
    }

    fn run(&mut self, pass: Pass, bound: usize) {
        self.pass = pass;
        self.bound = bound;
        self.nodes = 0;
        self.cut = false;
        self.descend(0, 0);
    }

    fn descend(&mut self, depth: usize, cost: usize) {
        if depth == self.m {
            match self.pass {
                Pass::Improve => {
                    self.bound = cost;
                    self.best = Some(self.map.clone());
                }
                Pass::Collect => self.tied.push(self.map.clone()),
            }
            return;
        }

        let a = self.visit[depth];
        let mut options: Vec<(usize, Reverse<usize>, usize)> = self.candidates[a]
            .iter()
            .filter(|&&q| !self.used[q])
            .map(|&q| (self.step(a, q), Reverse(self.likeness[a * self.m + q]), q))
            .collect();
        options.sort_unstable();

        for (step, _, q) in options {
            if self.stopped() {
                return;
            }
            let cost = cost + step;
            // Options are sorted, so the rest cost more.
            let over = match self.pass {
                Pass::Improve => cost >= self.bound,
                Pass::Collect => cost > self.bound,
            };
            if over {
                return;
            }

            self.nodes += 1;
            self.assign(a, q);
            if !self.prune(depth + 1, cost) {
                self.descend(depth + 1, cost);
            }
            self.unassign(a, q);
        }
    }

    fn stopped(&mut self) -> bool {
        if self.nodes >= MAX_NODES {
            self.cut = true;
        }

        self.cut || (self.pass == Pass::Collect && self.tied.len() >= self.max_tied)
    }

    /// The cost added by placing reactant atom `a` at product atom `q`.
    fn step(&self, a: usize, q: usize) -> usize {
        self.known[a * self.m + q] as usize
            + self.r.h_counts[a].abs_diff(self.p.h_counts[q]) as usize
    }

    /// Twice a lower bound on placing `a` at `q`: its known and H mismatches, plus half its
    /// difference in bonds to unassigned atoms, as each mismatched bond between them shows at
    /// both ends.
    fn floor2(&self, a: usize, q: usize) -> usize {
        2 * self.step(a, q) + self.free_r[a].abs_diff(self.free_p[q]) as usize
    }

    /// Whether no completion of the assignment, at `cost` so far, can meet the bound.
    fn prune(&self, depth: usize, cost: usize) -> bool {
        let rest = &self.visit[depth..];
        let mut rows = 0;
        for &a in rest {
            let floor = self.candidates[a]
                .iter()
                .filter(|&&q| !self.used[q])
                .map(|&q| self.floor2(a, q))
                .min();
            let Some(floor) = floor else {
                return true;
            };
            rows += floor;
        }

        let mut columns = 0;
        for q in (0..self.m).filter(|&q| !self.used[q]) {
            let floor = self.sources[q]
                .iter()
                .filter(|&&a| self.map[a] == UNSET)
                .map(|&a| self.floor2(a, q))
                .min();
            let Some(floor) = floor else {
                return true;
            };
            columns += floor;
        }

        let floor = 2 * cost + rows.max(columns);
        match self.pass {
            Pass::Improve => floor >= self.bound.saturating_mul(2),
            Pass::Collect => floor > self.bound.saturating_mul(2),
        }
    }

    fn assign(&mut self, a: usize, q: usize) {
        self.update(a, q, 1);
        self.map[a] = q;
        self.used[q] = true;
    }

    fn unassign(&mut self, a: usize, q: usize) {
        self.map[a] = UNSET;
        self.used[q] = false;
        self.update(a, q, -1);
    }

    /// Add `sign` times placing `a` at `q`'s effect on the unassigned atoms. Backtracking is last
    /// in, first out, so entries skipped while assigned are never stale.
    fn update(&mut self, a: usize, q: usize, sign: i32) {
        let (r, p, m) = (self.r, self.p, self.m);
        for b in 0..m {
            if b == a || self.map[b] != UNSET {
                continue;
            }

            let bonded = r.heavy_bonds[b * m + a];
            if bonded {
                self.free_r[b] -= sign;
            }
            for &s in &self.candidates[b] {
                if s != q && !self.used[s] && bonded != p.heavy_bonds[s * m + q] {
                    self.known[b * m + s] += sign;
                }
            }
        }

        for s in 0..m {
            if s != q && !self.used[s] && p.heavy_bonds[s * m + q] {
                self.free_p[s] -= sign;
            }
        }
    }
}

/// Each round's label for each heavy atom: its element, H count and bond count, then its last
/// label with its neighbors'. Labels compare between ends; atoms far from bonds that change keep
/// matching for more rounds.
fn labels(side: &Side) -> Vec<Vec<u64>> {
    let m = side.heavy.len();
    let hash = |value: &dyn Fn(&mut DefaultHasher)| {
        let mut hasher = DefaultHasher::new();
        value(&mut hasher);
        hasher.finish()
    };
    let neighbors: Vec<Vec<usize>> = (0..m)
        .map(|a| (0..m).filter(|&b| side.heavy_bonds[a * m + b]).collect())
        .collect();

    let first: Vec<u64> = (0..m)
        .map(|a| {
            hash(&|h| {
                side.heavy_elements[a].atomic_number().hash(h);
                side.h_counts[a].hash(h);
                neighbors[a].len().hash(h);
            })
        })
        .collect();

    let mut rounds = vec![first];
    for _ in 0..m.min(MAX_LABEL_ROUNDS) {
        let last = rounds.last().unwrap();
        let next = (0..m)
            .map(|a| {
                let mut around: Vec<u64> = neighbors[a].iter().map(|&b| last[b]).collect();
                around.sort_unstable();
                hash(&|h| {
                    last[a].hash(h);
                    around.hash(h);
                })
            })
            .collect();
        rounds.push(next);
    }

    rounds
}

/// Reactant heavy atoms breadth first, each component from its rarest, most bonded atom, so each
/// placement is soon constrained by bonds to earlier ones.
fn visit_order(r: &Side, candidates: &[Vec<usize>]) -> Vec<usize> {
    let m = r.heavy.len();
    let degree = |a: usize| (0..m).filter(|&b| r.heavy_bonds[a * m + b]).count();

    let mut seen = vec![false; m];
    let mut order = Vec::with_capacity(m);
    while let Some(start) = (0..m)
        .filter(|&a| !seen[a])
        .min_by_key(|&a| (candidates[a].len(), std::cmp::Reverse(degree(a))))
    {
        seen[start] = true;
        let mut queue = VecDeque::from([start]);
        while let Some(a) = queue.pop_front() {
            order.push(a);
            for b in 0..m {
                if !seen[b] && r.heavy_bonds[a * m + b] {
                    seen[b] = true;
                    queue.push_back(b);
                }
            }
        }
    }

    order
}

/// The whole order from a heavy-atom one. Each H goes to an H on its heavy atom's match where it
/// can, then to the nearest, once the heavy atoms are superposed.
fn with_hydrogens(r: &Side, p: &Side, heavy_map: &[usize], aligned: &[Vec3]) -> Vec<usize> {
    let mut map = vec![0; r.n];
    for (a, &q) in heavy_map.iter().enumerate() {
        map[r.heavy[a]] = p.heavy[q];
    }

    let k = r.hydrogens.len();
    if k == 0 {
        return map;
    }

    let mobile: Vec<Vec3> = r.heavy.iter().map(|&i| r.posits[i]).collect();
    let target: Vec<Vec3> = heavy_map.iter().map(|&q| aligned[p.heavy[q]]).collect();
    let fit = Fit::new(&mobile, &target);

    let mut cost = vec![0.; k * k];
    for (i, &h) in r.hydrogens.iter().enumerate() {
        let posit = fit.apply(r.posits[h]);
        let parent = r.parents[i].map(|a| heavy_map[a]);
        for (j, &g) in p.hydrogens.iter().enumerate() {
            let mismatch = if parent == p.parents[j] {
                0.
            } else {
                PARENT_MISMATCH
            };
            cost[i * k + j] = mismatch + (posit - aligned[g]).magnitude_squared();
        }
    }
    for (i, j) in assign(&cost, k).into_iter().enumerate() {
        map[r.hydrogens[i]] = p.hydrogens[j];
    }

    // A global superposition can put a CH2 pair on opposite sides of its local plane.
    // Of the swaps that restore the handedness, take the cheapest in the fitted frame.
    for (_, hydrogens) in reversed_hydrogens(r, p, &map) {
        let mut best = f64::INFINITY;
        let mut swap = None;
        for (index, &i) in hydrogens.iter().enumerate() {
            for &j in &hydrogens[..index] {
                let a = fit.apply(r.posits[i]) - fit.apply(r.posits[j]);
                let b = aligned[map[i]] - aligned[map[j]];
                let cost = a.dot(b);
                if cost < best {
                    best = cost;
                    swap = Some((i, j));
                }
            }
        }

        if let Some((i, j)) = swap {
            map.swap(i, j);
        }
    }

    map
}

/// Require the same four neighbors on both sides. Transferred H's, planar sites and
/// genuine stereocenters with only one H are left alone.
fn reversed_hydrogens(r: &Side, p: &Side, map: &[usize]) -> Vec<(usize, Vec<usize>)> {
    let mut groups = Vec::new();
    for (idx, &center) in r.heavy.iter().enumerate() {
        if r.h_counts[idx] < 2 {
            continue;
        }

        let bonded = |i| r.bonds[center * r.n + i];
        if (0..r.n).any(|i| bonded(i) != p.bonds[map[center] * p.n + map[i]]) {
            continue;
        }

        let neighbors: Vec<_> = (0..r.n).filter(|&i| bonded(i)).collect();
        let &[a, b, c, d] = neighbors.as_slice() else {
            continue;
        };

        let before = neb::orientation(r.posits[center], [a, b, c, d].map(|i| r.posits[i]));
        let after = neb::orientation(
            p.posits[map[center]],
            [a, b, c, d].map(|i| p.posits[map[i]]),
        );
        if before.abs() < 0.1 || after.abs() < 0.1 || before.signum() == after.signum() {
            continue;
        }

        let hydrogens = r
            .hydrogens
            .iter()
            .copied()
            .filter(|&i| bonded(i))
            .collect::<Vec<_>>();
        if hydrogens.iter().any(|&h| {
            (0..r.n)
                .any(|i| i != center && (r.bonds[h * r.n + i] || p.bonds[map[h] * p.n + map[i]]))
        }) {
            continue;
        }

        groups.push((center, hydrogens));
    }

    groups
}

/// Summed squared distance between paired atoms once superposed, in Å².
fn displacement(r: &Side, aligned: &[Vec3], map: &[usize]) -> f64 {
    let target: Vec<Vec3> = map.iter().map(|&j| aligned[j]).collect();
    let fit = Fit::new(&r.posits, &target);

    r.posits
        .iter()
        .zip(&target)
        .map(|(&x, &y)| (fit.apply(x) - y).magnitude_squared())
        .sum()
}

/// A rigid motion taking points onto their pairs. Translation alone if they're collinear, or
/// fewer than three.
struct Fit {
    rotation: Quaternion,
    from: Vec3,
    to: Vec3,
}

impl Fit {
    fn new(mobile: &[Vec3], target: &[Vec3]) -> Self {
        Self {
            rotation: fit_rotation(target, mobile).unwrap_or_else(|_| Quaternion::new_identity()),
            from: centroid(mobile),
            to: centroid(target),
        }
    }

    fn apply(&self, p: Vec3) -> Vec3 {
        self.rotation.rotate_vec(p - self.from) + self.to
    }
}

fn centroid(points: &[Vec3]) -> Vec3 {
    if points.is_empty() {
        return Vec3::new_zero();
    }

    points.iter().fold(Vec3::new_zero(), |sum, &p| sum + p) / points.len() as f64
}

/// The Hungarian method: each row's column, minimizing the summed cost. `cost` is `n` × `n`.
fn assign(cost: &[f64], n: usize) -> Vec<usize> {
    // 1-based, with row and column 0 as sentinels.
    let mut u = vec![0.; n + 1];
    let mut v = vec![0.; n + 1];
    let mut row_of = vec![0; n + 1];
    let mut way = vec![0; n + 1];

    for i in 1..=n {
        row_of[0] = i;
        let mut j0 = 0;
        let mut min_v = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = row_of[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let reduced = cost[(i0 - 1) * n + j - 1] - u[i0] - v[j];
                if reduced < min_v[j] {
                    min_v[j] = reduced;
                    way[j] = j0;
                }
                if min_v[j] < delta {
                    delta = min_v[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[row_of[j]] += delta;
                    v[j] -= delta;
                } else {
                    min_v[j] -= delta;
                }
            }
            j0 = j1;
            if row_of[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            row_of[j0] = row_of[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut columns = vec![0; n];
    for j in 1..=n {
        if row_of[j] != 0 {
            columns[row_of[j] - 1] = j - 1;
        }
    }

    columns
}
