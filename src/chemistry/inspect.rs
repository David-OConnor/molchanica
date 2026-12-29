use std::collections::{BTreeSet, VecDeque};

use chematic::{
    chem,
    core::{self, AtomIdx, Molecule},
    perception, smiles,
};

use super::{Report, Structure, matches};

// Pauling electronegativity × 100, and main-group valence electrons.
fn electron_data(z: u8) -> Option<(i16, i16)> {
    Some(match z {
        1 => (220, 1),
        5 => (204, 3),
        6 => (255, 4),
        7 => (304, 5),
        8 => (344, 6),
        9 => (398, 7),
        14 => (190, 4),
        15 => (219, 5),
        16 => (258, 6),
        17 => (316, 7),
        34 => (255, 6),
        35 => (296, 7),
        53 => (266, 7),
        _ => return None,
    })
}

fn electrons(m: &Molecule, i: AtomIdx) -> Option<String> {
    let a = m.atom(i);
    let (en, valence) = electron_data(a.element.atomic_number())?;
    let h = core::implicit_hcount(m, i) as i16;
    let mut oxidation = a.charge as i16 + h * (220 - en).signum();
    let mut free = valence - a.charge as i16 - h;
    for (j, b) in m.neighbors(i) {
        let order = m.bond(b).order.order_int() as i16;
        let (other, _) = electron_data(m.atom(j).element.atomic_number())?;
        oxidation += (other - en).signum() * order;
        free -= order;
    }
    if free < 0 || free % 2 != 0 {
        return None;
    }

    Some(format!(
        "χ {:.2}    oxidation {oxidation:+}    lone pairs {}",
        en as f32 / 100.,
        free / 2
    ))
}

pub fn describe(m: &Molecule, query: &str) -> Result<Report, String> {
    let mut item = Structure::input("Molecular properties", m, 0);
    let (logp, mr) = chem::logp_and_mr(m);
    let mw = chem::rdkit_molecular_weight(m);
    let qed = chem::qed(m);
    let fsp3 = chem::fsp3(m);
    let donors = chem::hbd_count(m);
    let acceptors = chem::rdkit_hba_count(m);
    let r = chem::ring_bundle(m);
    let hetero = r.num_aliphatic_heterocycles + r.num_aromatic_heterocycles;
    let stereo = chem::potential_stereocenter_indices(m);
    let ez = chem::assign_ez_bonds(m);
    let violations = [mw > 500., logp > 5., donors > 5, acceptors > 10]
        .into_iter()
        .filter(|b| *b)
        .count();

    let composition = format!(
        "{}    •    formal charge {:+}    •    exact mass {:.5} Da",
        chem::calc_mol_formula_with_isotopes(m),
        chem::formal_charge_sum(m),
        chem::exact_mass(m)
    );
    let summary = vec![
        composition.clone(),
        format!("Crippen logP {logp:.2}    •    QED {qed:.3}    •    C(sp³) fraction {fsp3:.2}"),
        format!(
            "Lipinski violations {violations}/4    •    {} stereocenters",
            stereo.len()
        ),
    ];

    item.notes = vec![
        composition,
        format!(
            "MW {mw:.2}    •    TPSA {:.1} Å²    •    C(sp³) fraction {fsp3:.2}",
            chem::rdkit_tpsa(m)
        ),
        format!("Crippen logP {logp:.2}    •    molar refractivity {mr:.2}    •    QED {qed:.3}"),
        format!(
            "Lipinski violations {violations}/4    •    MW ≤500, logP ≤5, HBD {donors}/5, HBA {acceptors}/10"
        ),
        format!(
            "{} rings in {} systems    •    {} aromatic, {} aliphatic ({} saturated)",
            r.ring_count,
            r.ring_system_count,
            r.aromatic_ring_count,
            r.num_aliphatic_rings,
            r.num_saturated_rings
        ),
        format!(
            "{hetero} heterocycles, {} carbocycles    •    {} spiro, {} bridgehead atoms",
            r.ring_count.saturating_sub(hetero),
            r.num_spiro_atoms,
            r.num_bridgehead_atoms
        ),
        format!(
            "{} tetrahedral centers ({} unspecified)    •    {} E/Z assignments",
            stereo.len(),
            chem::num_unspecified_stereocenters(m),
            ez.len()
        ),
        format!("Canonical SMILES    {}", smiles::canonical_smiles(m)),
    ];

    if !query.trim().is_empty() {
        let mut seen = BTreeSet::new();
        for site in matches(query.trim(), m)? {
            let mut key: Vec<_> = site.iter().map(|i| i.0).collect();
            key.sort_unstable();
            if seen.insert(key) {
                item.mark(format!("Match {}", seen.len()), site);
            }
        }
        item.notes.push(format!(
            "SMARTS sites found    {} (bounded search)",
            seen.len()
        ));
    }

    let hybrid = chem::hybridization_per_atom(m);
    let charges = chem::gasteiger::gasteiger_charges_strict(m);
    let kekule = core::kekulize(m).ok().map(|k| core::apply_kekule(m, &k));
    for (i, a) in m.atoms() {
        let j = i.0 as usize;
        let h = core::implicit_hcount(m, i);
        let hyb = match hybrid[j] {
            1 => "sp",
            2 => "sp²",
            3 => "sp³",
            _ => "—",
        };
        let partial = charges
            .as_ref()
            .and_then(|q| q.get(j))
            .filter(|q| q.is_finite())
            .map(|q| format!("{q:+.3}"))
            .unwrap_or_else(|| "—".into());
        let extra = kekule
            .as_ref()
            .and_then(|k| electrons(k, i))
            .unwrap_or_default();
        item.atom_info.push(format!(
            "{}{}    {hyb}    H {h}    formal {:+}    Gasteiger {partial}\n{extra}",
            a.element.symbol(),
            j + 1,
            a.charge
        ));
    }
    for (kind, label) in [
        (perception::FeatureType::Donor, "Donor sites"),
        (perception::FeatureType::Acceptor, "Acceptor sites"),
    ] {
        let sites = perception::detect_features(m)
            .into_iter()
            .filter(|f| f.ftype == kind)
            .map(|f| f.atom);
        item.mark(label, sites);
    }
    item.mark(
        "sp³ carbon",
        m.atoms()
            .filter(|(i, a)| a.element.atomic_number() == 6 && hybrid[i.0 as usize] == 3)
            .map(|(i, _)| i),
    );
    let rotations = chem::rotatable_bond_atom_pairs(m);
    item.mark(
        format!("Rotatable bonds ({})", rotations.len()),
        rotations.into_iter().flat_map(|(a, b)| [a, b]),
    );
    for g in chem::detect_named_functional_groups(m) {
        item.mark(g.name, g.atoms);
    }
    for (i, ring) in perception::find_sssr(m).rings().iter().enumerate() {
        item.mark(
            format!("Ring {} · {} atoms", i + 1, ring.len()),
            ring.iter().copied(),
        );
    }
    let cip = chem::assign_cip(m);
    for a in stereo {
        let label = cip
            .assignments
            .iter()
            .find(|(i, _)| *i == a)
            .map(|(_, code)| format!("{code:?}"))
            .unwrap_or_else(|| "unassigned".into());
        item.mark(format!("Atom {} · {label}", a.0 + 1), [a]);
    }
    for (b, label) in ez {
        let bond = m.bond(b);
        item.mark(format!("{label:?}"), [bond.atom1, bond.atom2]);
    }

    Ok(Report {
        summary,
        structures: vec![item],
        ..Default::default()
    })
}

// First query atom is the site. Selectivity and reaction conditions are not modeled.
const SITES: &[(&str, &str)] = &[
    ("Nucleophile · amine", "[N;H1,H2;+0;!$(N-C=O);!$(N-S=O)]"),
    ("Nucleophile · alcohol / phenol", "[O;H1;!$(O-C=O)]"),
    ("Nucleophile · thiol", "[S;H1]"),
    ("Nucleophile · anion", "[O-,S-,N-]"),
    ("Electrophile · carbonyl", "[C]=O"),
    ("Electrophile · alkyl halide", "[C;X4]-[Cl,Br,I]"),
    ("Leaving group · halide", "[Cl,Br,I]-[C,c]"),
    ("Leaving group · sulfonate", "[O]S(=O)=O"),
    ("Base · aromatic N", "[n;H0;+0]"),
    ("Acid · carboxyl", "[O;H1]C(=O)"),
    ("Coupling site · aryl halide", "[c]-[Cl,Br,I]"),
    ("Coupling site · boronic acid", "[B]([O;H1])[O;H1]"),
    ("Ortho / para director", "[c]-[O,N,S,F,Cl,Br,I,CX4]"),
    ("Meta director", "[c]-[C,N+,S](=O)"),
];

fn known_role(m: &Molecule) -> Option<&'static str> {
    use std::{collections::HashMap, sync::LazyLock};

    static ROLES: LazyLock<HashMap<String, &str>> = LazyLock::new(|| {
        [
            ("O", "Water · solvent / weak nucleophile"),
            ("CO", "Methanol · protic solvent / alcohol"),
            ("CCO", "Ethanol · protic solvent / alcohol"),
            ("CC#N", "Acetonitrile · polar aprotic solvent"),
            ("CS(=O)C", "DMSO · polar aprotic solvent"),
            ("CN(C)C=O", "DMF · polar aprotic solvent"),
            ("C1CCOC1", "THF · ether solvent"),
            ("ClCCl", "Dichloromethane · solvent"),
            ("Cc1ccccc1", "Toluene · aromatic solvent"),
            ("CCN(CC)CC", "Triethylamine · tertiary amine base"),
            ("CCN(C(C)C)C(C)C", "DIPEA · hindered base"),
            ("c1ccncc1", "Pyridine · weak base / nucleophile"),
            ("[OH-]", "Hydroxide · strong base / hard nucleophile"),
            ("CC(C)(C)[O-]", "tert-Butoxide · strong hindered base"),
            ("C[O-]", "Methoxide · strong base / hard nucleophile"),
            ("[H][H]", "Hydrogen · reductant"),
            ("[BH4-]", "Borohydride · hydride donor"),
            ("[AlH4-]", "Aluminum hydride anion · strong hydride donor"),
            ("OO", "Hydrogen peroxide · oxidant"),
            ("O=O", "Oxygen · oxidant"),
            ("CC(O)=O", "Acetic acid · weak acid"),
            ("OS(=O)(=O)O", "Sulfuric acid · strong acid"),
            ("[Na+]", "Sodium · possible spectator"),
            ("[K+]", "Potassium · possible spectator"),
            ("[Li+]", "Lithium · possible counterion"),
            ("[Cl-]", "Chloride · possible spectator / nucleophile"),
            ("[Br-]", "Bromide · possible spectator / nucleophile"),
            ("[I-]", "Iodide · soft nucleophile"),
        ]
        .into_iter()
        .filter_map(|(s, role)| {
            smiles::parse(s)
                .ok()
                .map(|mol| (smiles::canonical_smiles(&mol), role))
        })
        .collect()
    });

    ROLES.get(&smiles::canonical_smiles(m)).copied()
}

fn distance(m: &Molecule, start: AtomIdx, end: AtomIdx) -> Option<usize> {
    let mut queue = VecDeque::from([(start, 0)]);
    let mut seen = vec![false; m.atom_count()];
    while let Some((a, d)) = queue.pop_front() {
        if a == end {
            return Some(d);
        }
        if seen[a.0 as usize] || d == 6 {
            continue;
        }

        seen[a.0 as usize] = true;
        queue.extend(m.neighbors(a).map(|(b, _)| (b, d + 1)));
    }

    None
}

pub fn reagent(m: &Molecule, ph: f64) -> Result<Report, String> {
    let mut item = Structure::input("Reagent profile", m, 0);
    item.notes.push(format!(
        "Estimated logD at pH {ph:.1}    {:.2}",
        chem::logd_simple(m, ph)
    ));
    for s in chem::predict_pka(m) {
        let fraction = 100. / (1. + 10f64.powf(s.pka - ph));
        item.mark(
            format!(
                "{} · {:?} pKa ≈ {:.1} · {fraction:.0}% deprotonated",
                s.group_name, s.site_type, s.pka
            ),
            [s.atom_idx],
        );
    }

    let mut nucleophiles = BTreeSet::new();
    let mut electrophiles = BTreeSet::new();
    for &(label, pattern) in SITES {
        let mut seen = BTreeSet::new();
        for hit in matches(pattern, m)? {
            let Some(&a) = hit.first() else { continue };
            if !seen.insert(a.0) {
                continue;
            }

            if label.starts_with("Nucleophile") {
                nucleophiles.insert(a.0);
            }
            if label.starts_with("Electrophile") {
                electrophiles.insert(a.0);
            }
            item.mark(format!("{label} · {}", a.0 + 1), [a]);
            if label.ends_with("director") {
                for ring in perception::find_sssr(m).rings().iter().filter(|r| {
                    r.len() == 6 && r.contains(&a) && r.iter().all(|&j| m.atom(j).aromatic)
                }) {
                    let open = ring.iter().copied().filter(|&j| {
                        m.atom(j).element.atomic_number() == 6 && core::implicit_hcount(m, j) > 0
                    });
                    let sites = open.filter(|&j| match distance(m, a, j) {
                        Some(1 | 3) => label.starts_with("Ortho"),
                        Some(2) => label.starts_with("Meta"),
                        _ => false,
                    });
                    item.mark(format!("Directed positions from {}", a.0 + 1), sites);
                }
            }
        }
    }
    for &a in &nucleophiles {
        for &b in &electrophiles {
            let (a, b) = (AtomIdx(a), AtomIdx(b));
            if let Some(d @ 4..=6) = distance(m, a, b) {
                item.mark(format!("Possible {}-member closure", d + 1), [a, b]);
            }
        }
    }
    for (part, indices) in m.fragments_with_source_atoms() {
        if let Some(role) = known_role(&part) {
            item.mark(role, indices);
        }
    }
    if item.marks.is_empty() {
        item.notes
            .push("No sites recognized by the current rules.".into());
    }
    item.notes.push("Site rules and independent pKa estimates are approximate. Closure sizes use graph distance only.".into());

    Ok(Report {
        structures: vec![item],
        ..Default::default()
    })
}

pub fn standardize(m: &Molecule) -> Result<Report, String> {
    type Stage = (&'static str, fn(&Molecule) -> Molecule);

    let mut report = Report::default();
    let mut current = m.clone();
    report.structures.push(Structure::input("Original", m, 0));

    let stages: [Stage; 6] = [
        ("Clean up and disconnect metals", chem::cleanup),
        ("Normalize functional groups", chem::normalize_groups),
        ("Reionize", chem::reionize),
        ("Remove recognized salts", chem::standardize::remove_salts),
        ("Largest component", chem::largest_fragment),
        ("Neutralize where possible", chem::rdkit_uncharge),
    ];
    for (label, step) in stages {
        let next = step(&current);
        if next.atom_count() == 0
            || smiles::canonical_smiles(&next) == smiles::canonical_smiles(&current)
        {
            report.notes.push(format!("{label} — unchanged"));
            continue;
        }

        let mut item = Structure::new(label, &next);
        item.notes.push(format!(
            "{} → {} atoms    •    charge {:+} → {:+}",
            current.atom_count(),
            next.atom_count(),
            chem::formal_charge_sum(&current),
            chem::formal_charge_sum(&next)
        ));
        report.structures.push(item);
        current = next;
    }

    let config = chem::TautomerConfig {
        max_iter: 64,
        max_tautomers: 24,
        ..Default::default()
    };
    let canonical = chem::canonical_tautomer_with_config(&current, &config);
    let key = smiles::canonical_smiles(&canonical);
    let mut parent = Structure::new("Canonical tautomer", &canonical);
    parent.notes.push(format!("Canonical SMILES    {key}"));
    report.structures.push(parent);
    let plain = chem::remove_stereo(&chem::remove_isotopes(&canonical));
    if smiles::canonical_smiles(&plain) != key {
        report.structures.push(Structure::new(
            "Optional parent without stereo or isotopes",
            &plain,
        ));
    }
    for tautomer in chem::enumerate_tautomers_with_config(&current, &config) {
        if smiles::canonical_smiles(&tautomer) != key {
            report
                .structures
                .push(Structure::new("Alternative tautomer", &tautomer));
        }
    }
    report.notes.push("Sequential previews. Review discarded components before using a parent. Tautomer search capped at 24.".into());

    Ok(report)
}
