//! Grow a partial correspondence from user-selected atom pairs.

use std::collections::HashMap;

use mol_defs::molecules::common::MoleculeCommon;
use na_seq::Element;

use super::{Placement, conformation, pocket::usable};

#[derive(Debug)]
pub(crate) struct Fit {
    pub placement: Placement,
    pub inferred: Vec<(usize, usize)>,
}

struct Graph<'a> {
    mol: &'a MoleculeCommon,
    // Each entry lists the heavy neighbors within the chosen fragment only.
    neighbors: HashMap<usize, Vec<usize>>,
}

impl<'a> Graph<'a> {
    fn new(mol: &'a MoleculeCommon, subset: Option<&[usize]>) -> Result<Self, String> {
        let ids = subset.map_or_else(|| (0..mol.atoms.len()).collect(), <[usize]>::to_vec);
        let mut neighbors = HashMap::new();

        for i in ids {
            if i >= mol.atoms.len() || !mol.atom_posits.get(i).is_some_and(|&p| usable(p)) {
                return Err("Check the coordinates of the selected atoms.".into());
            }
            neighbors.insert(i, Vec::new());
        }

        for (&i, list) in &mut neighbors {
            if let Some(adj) = mol.adjacency_list.get(i) {
                list.extend(adj.iter().copied().filter(|&j| {
                    mol.atoms
                        .get(j)
                        .is_some_and(|a| a.element != Element::Hydrogen)
                        && subset.is_none_or(|ids| ids.contains(&j))
                }));
            }
        }

        Ok(Self { mol, neighbors })
    }

    fn shell(&self, i: usize) -> Vec<u8> {
        let mut elements: Vec<_> = self.neighbors[&i]
            .iter()
            .map(|&j| self.mol.atoms[j].element.atomic_number())
            .collect();
        elements.sort_unstable();

        elements
    }
}

/// Best candidate in one direction. Leave equivalent branches unresolved.
#[derive(Default)]
struct Choice {
    best: Option<(usize, usize)>,
    tied: bool,
}

impl Choice {
    fn consider(&mut self, index: usize, cost: usize) {
        match self.best {
            Some((_, old)) if cost > old => (),
            Some((other, old)) if cost == old => self.tied |= other != index,
            _ => {
                self.best = Some((index, cost));
                self.tied = false;
            }
        }
    }

    fn unique(&self, index: usize) -> bool {
        !self.tied && self.best.is_some_and(|(best, _)| best == index)
    }
}

fn grow(a: &Graph<'_>, b: &Graph<'_>, pairs: &mut Vec<(usize, usize)>) {
    let mut forward: HashMap<_, _> = pairs.iter().copied().collect();
    let mut reverse: HashMap<_, _> = pairs.iter().map(|&(i, j)| (j, i)).collect();

    loop {
        let mut left = HashMap::<usize, Choice>::new();
        let mut right = HashMap::<usize, Choice>::new();
        let mut candidates = Vec::new();

        for &(i, j) in pairs.iter() {
            for &x in &a.neighbors[&i] {
                if forward.contains_key(&x) {
                    continue;
                }
                for &y in &b.neighbors[&j] {
                    if reverse.contains_key(&y) || a.mol.atoms[x].element != b.mol.atoms[y].element
                    {
                        continue;
                    }

                    // Every bond to the matched fragment must agree in both directions.
                    let ax = &a.neighbors[&x];
                    let by = &b.neighbors[&y];
                    if ax
                        .iter()
                        .filter_map(|k| forward.get(k))
                        .any(|k| !by.contains(k))
                        || by
                            .iter()
                            .filter_map(|k| reverse.get(k))
                            .any(|k| !ax.contains(k))
                    {
                        continue;
                    }

                    let cost =
                        ax.len().abs_diff(by.len()) * 2 + usize::from(a.shell(x) != b.shell(y));
                    left.entry(x).or_default().consider(y, cost);
                    right.entry(y).or_default().consider(x, cost);
                    candidates.push((x, y));
                }
            }
        }

        let start = pairs.len();
        for (x, y) in candidates {
            if left[&x].unique(y)
                && right[&y].unique(x)
                && !forward.contains_key(&x)
                && pairs[start..]
                    .iter()
                    .all(|&(u, v)| a.neighbors[&x].contains(&u) == b.neighbors[&y].contains(&v))
            {
                pairs.push((x, y));
                forward.insert(x, y);
                reverse.insert(y, x);
            }
        }

        if start == pairs.len() {
            break;
        }
    }
}

pub(crate) fn fit(
    mobile: &MoleculeCommon,
    target: &MoleculeCommon,
    subset: Option<&[usize]>,
    explicit: &[(usize, usize)],
    infer: bool,
    flexible: bool,
) -> Result<Fit, String> {
    if explicit.is_empty() {
        return Err("Choose at least one atom pair.".into());
    }
    if mobile.is_2d || target.is_2d || mobile.atom_posits.len() != mobile.atoms.len() {
        return Err("Choose two molecules with 3D coordinates.".into());
    }

    if flexible
        && (mobile
            .bonds
            .iter()
            .any(|b| b.atom_0 >= mobile.atoms.len() || b.atom_1 >= mobile.atoms.len())
            || mobile
                .adjacency_list
                .iter()
                .flatten()
                .any(|&i| i >= mobile.atoms.len()))
    {
        return Err("Check the moving molecule's bonds.".into());
    }

    let a = Graph::new(mobile, None)?;
    let b = Graph::new(target, subset)?;
    for (k, &(i, j)) in explicit.iter().enumerate() {
        if !a.neighbors.contains_key(&i) || !b.neighbors.contains_key(&j) {
            return Err("An anchor is outside the selected molecule or residue.".into());
        }
        if explicit[..k].iter().any(|&(x, y)| x == i || y == j) {
            return Err("Use each atom only once on each side.".into());
        }
    }

    let mut pairs = explicit.to_vec();
    if infer {
        grow(&a, &b, &mut pairs);
    }

    let anchors: Vec<_> = pairs
        .iter()
        .map(|&(i, j)| (i, target.atom_posits[j]))
        .collect();
    let hinges = if flexible {
        conformation::hinges(mobile)
    } else {
        Vec::new()
    };
    let n = explicit.len();
    let mut placement = conformation::fit(mobile, &anchors, &hinges);

    // Inferred atoms orient the free axes and torsions. Always finish in the explicit frame.
    if pairs.len() > n {
        let (ids, points): (Vec<_>, Vec<_>) = anchors[..n].iter().copied().unzip();
        let base = conformation::fit(mobile, &anchors[..n], &hinges);
        let rmsd = conformation::superpose(&mut placement.positions, &ids, &points);
        if rmsd > base.rmsd + 1e-4 {
            placement = base;
        } else {
            placement.rmsd = rmsd;
            placement.rigid_rmsd = base.rigid_rmsd;
        }
        placement.matched = n;
    }
    if !placement.positions.iter().copied().all(usable) {
        return Err("Could not fit the selected atom pairs.".into());
    }

    Ok(Fit {
        placement,
        inferred: pairs.split_off(n),
    })
}
