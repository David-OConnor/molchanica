use std::collections::BTreeSet;

use chematic::{
    core::{AtomIdx, Molecule},
    fp::{self, BitVec2048},
};

use super::{Report, Request, Structure};

type Fingerprint = fn(&Molecule) -> BitVec2048;
pub const METHODS: [(&str, Fingerprint); 6] = [
    ("ECFP6", fp::ecfp6),
    ("FCFP6", fp::fcfp6),
    ("MACCS", fp::maccs),
    ("Atom pairs", fp::atom_pair_fp),
    ("Torsions", fp::torsion_fp),
    ("Paths", fp::rdkit_path_fp),
];

fn coverage(a: &BitVec2048, b: &BitVec2048) -> String {
    if a.popcount() == 0 {
        return "—".into();
    }

    format!(
        "{:.3}",
        a.intersection_popcount(b) as f64 / a.popcount() as f64
    )
}

fn environments(item: &mut Structure, other: &BitVec2048) {
    let (_, info) = fp::ecfp_with_bitinfo(
        &item.mol,
        &fp::EcfpConfig {
            radius: 3,
            ..Default::default()
        },
    );
    let mut bits: Vec<_> = info.into_iter().collect();
    bits.sort_unstable_by_key(|(bit, _)| *bit);

    for (bit, centers) in bits {
        let mut atoms = BTreeSet::new();
        for (center, radius) in centers {
            let mut shell = BTreeSet::from([center]);
            for _ in 0..radius {
                shell.extend(
                    shell
                        .iter()
                        .flat_map(|&i| item.mol.neighbors(AtomIdx(i)).map(|(a, _)| a.0))
                        .collect::<Vec<_>>(),
                );
            }
            atoms.extend(shell);
        }
        if atoms.is_empty() {
            continue;
        }

        let group = if other.get(bit) { "Shared" } else { "Unique" };
        item.mark(format!("{group} {bit}"), atoms.into_iter().map(AtomIdx));
        if let Some(mark) = item.marks.last_mut() {
            mark.bit = Some(bit);
        }
    }
}

pub fn compare(mols: &[Molecule], req: &Request) -> Result<Report, String> {
    if mols.len() < 2 {
        return Err("Add a second molecule to compare.".into());
    }

    let mut report = Report::default();
    let mut a = Structure::input("A · reference", &mols[0], 0);
    let mut b = Structure::input("B · comparison", &mols[1], 1);
    report.table.push(
        [
            "A vs B",
            "Tanimoto",
            "Dice",
            "A in B",
            "B in A",
            "Bits A / B",
        ]
        .map(String::from)
        .to_vec(),
    );
    for (name, method) in METHODS {
        let (x, y) = (method(&mols[0]), method(&mols[1]));
        let (t, d) = if x.popcount() + y.popcount() == 0 {
            ("—".into(), "—".into())
        } else {
            (
                format!("{:.3}", x.tanimoto(&y)),
                format!("{:.3}", x.dice(&y)),
            )
        };
        report.table.push(vec![
            name.into(),
            t,
            d,
            coverage(&x, &y),
            coverage(&y, &x),
            format!("{} / {}", x.popcount(), y.popcount()),
        ]);
        if name == "ECFP6" {
            environments(&mut a, &y);
            environments(&mut b, &x);
        }
    }
    report.notes.push("A in B = fraction of A’s bits shared with B. Select ECFP6 bits to see contributing environments. Hash collisions can occur.".into());
    report.structures.extend([a, b]);
    if mols.len() == 2 {
        return Ok(report);
    }

    let (name, method) = METHODS[req.fingerprint];
    let fps: Vec<_> = mols.iter().map(method).collect();
    if fps[0].popcount() == 0 {
        return Err("The reference has no bits for this fingerprint.".into());
    }

    let similarity = |i: usize, j: usize| fps[i].tanimoto(&fps[j]);
    let mut ranked: Vec<_> = (1..mols.len()).filter(|&i| fps[i].popcount() > 0).collect();
    ranked.sort_by(|&i, &j| similarity(0, j).total_cmp(&similarity(0, i)));

    // Greedy sphere exclusion, highest remaining neighbor count first.
    let mut remaining = ranked.clone();
    let mut clusters = vec![0; mols.len()];
    let mut count = 0;
    while !remaining.is_empty() {
        let &center = remaining
            .iter()
            .max_by_key(|&&i| {
                remaining
                    .iter()
                    .filter(|&&j| similarity(i, j) >= req.threshold)
                    .count()
            })
            .unwrap();
        count += 1;
        remaining.retain(|&i| {
            if i == center || similarity(i, center) >= req.threshold {
                clusters[i] = count;
                false
            } else {
                true
            }
        });
    }
    // MaxMin diversity seeded by A.
    let mut picked = vec![0];
    while picked.len() <= req.picks {
        let distance = |i| {
            picked
                .iter()
                .map(|&j| 1. - similarity(i, j))
                .fold(1., f64::min)
        };
        let Some(&next) = ranked
            .iter()
            .filter(|i| !picked.contains(i))
            .max_by(|&&i, &&j| distance(i).total_cmp(&distance(j)))
        else {
            break;
        };
        picked.push(next);
    }

    report.notes.push(format!("{name} library    {} candidates, {count} clusters, {} hits ≥ {:.2}, {} empty fingerprints skipped",ranked.len(),ranked.iter().filter(|&&i|similarity(0,i)>=req.threshold).count(),req.threshold,mols.len()-1-ranked.len()));
    report.table.push(
        [
            "Rank",
            "Input",
            "Tanimoto",
            "Cluster",
            "Diverse pick",
            "Hit",
        ]
        .map(String::from)
        .to_vec(),
    );
    for (rank, &i) in ranked.iter().enumerate() {
        let score = similarity(0, i);
        let pick = picked
            .iter()
            .position(|&p| p == i)
            .map(|n| n.to_string())
            .unwrap_or_default();
        report.table.push(vec![
            (rank + 1).to_string(),
            (i + 1).to_string(),
            format!("{score:.3}"),
            clusters[i].to_string(),
            pick,
            if score >= req.threshold {
                "yes".into()
            } else {
                String::new()
            },
        ]);
        if i > 1 && (rank < 10 || picked.contains(&i)) {
            report.structures.push(Structure::input(
                format!("Input {} · {score:.3}", i + 1),
                &mols[i],
                i,
            ));
        }
    }

    Ok(report)
}
