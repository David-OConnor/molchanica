use std::{
    fmt::Write as _,
    fs,
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{BASE, keyword_enum, parse_atom_range};

pub(crate) const ENSEMBLE_INPUT: &str = "goat-ensemble.xyz";

keyword_enum! {
    /// Selects the goal of the GOAT search, such as finding conformers or reaction products.
    GoatKind {
        #[default]
        Default => ("GOAT", "GOAT", "Search for the global minimum and low-energy conformers."),
        Entropy => ("GOAT-ENTROPY", "GOAT-ENTROPY", "Also converge the conformational entropy."),
        Explore => ("GOAT-EXPLORE", "GOAT-EXPLORE", "Allow connectivity to change, for example in atomic clusters."),
        React => ("GOAT-REACT", "GOAT-REACT", "Search for products with different bond connectivity."),
        Diversity => ("GOAT-DIVERSITY", "GOAT-DIVERSITY", "Sample distinct geometries with loose energy filtering."),
        Coarse => ("GOAT-COARSE", "GOAT-COARSE", "Search with rigid fragments. Define them in an additional %frag block."),
    }
}

keyword_enum! {
    /// Method used to move uphill from a local minimum during a GOAT search.
    GoatUphill {
        #[default]
        Default => ("ORCA default", "", "Use ORCA's default uphill method."),
        GfnFf => ("GFN-FF", "gfnff", "Force-field uphill steps."),
        Gfn2 => ("GFN2-xTB", "gfn2xtb", "GFN2-xTB uphill steps."),
        Gfn1 => ("GFN1-xTB", "gfn1xtb", "GFN1-xTB uphill steps."),
        Gfn0 => ("GFN0-xTB", "gfn0xtb", "GFN0-xTB uphill steps."),
    }
}

keyword_enum! {
    /// How GOAT compares geometries when deciding whether structures are distinct.
    GoatMetric {
        #[default]
        Default => ("ORCA default", "", "Use the metric for the selected GOAT mode."),
        Positions => ("Atomic positions", "atompos", "Compare aligned atom positions."),
        Eigenvalue => ("Distance-matrix eigenvalues", "eigenvalue", "Compare independently of atom order."),
    }
}

/// Unset overrides preserve each GOAT variant's defaults.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GoatParams {
    pub kind: GoatKind,
    pub read_ensemble: Option<PathBuf>,
    pub normal_opt: bool,
    pub strict_convergence: Option<bool>,
    pub max_iter: Option<u32>,
    pub max_opt_iter: Option<u32>,
    pub skip_initial_opt: Option<bool>,
    pub random_seed: Option<bool>,
    pub auto_wall: Option<bool>,
    pub temp_list: String,
    pub max_cores_opt: Option<u32>,
    pub print_internals: Option<bool>,
    pub max_ring_atoms: Option<u32>,
    pub workers: Option<u32>,
    pub max_iter_mult: Option<f64>,
    pub min_global_iter: Option<u32>,
    pub max_global_iter: Option<u32>,
    pub keep_worker_data: Option<bool>,
    pub worker_random_start: Option<bool>,
    pub uphill_atoms: String,
    pub uphill_method: GoatUphill,
    pub max_en_per_atom: Option<f64>,
    pub align: Option<bool>,
    pub en_diff: Option<f64>,
    pub max_en: Option<f64>,
    pub rmsd: Option<f64>,
    pub rot_const_diff: Option<f64>,
    pub rmsd_metric: GoatMetric,
    pub bond_factor: Option<f64>,
    pub max_entropy: Option<bool>,
    pub conf_temp: Option<f64>,
    pub min_del_s: Option<f64>,
    pub conf_degen: String,
    pub free_hetero_atoms: Option<bool>,
    pub free_non_h_atoms: Option<bool>,
    pub free_fragments: Option<bool>,
    pub topo_break: String,
    pub freeze_bonds: Option<bool>,
    pub freeze_angles: Option<bool>,
    pub freeze_cis_trans: Option<bool>,
    pub freeze_amides: Option<bool>,
    pub max_coord_number: String,
    pub max_topo_diff: Option<u32>,
    pub reactive_atoms: String,
}

impl GoatParams {
    pub(super) fn block(&self) -> Option<String> {
        let mut block = String::new();
        macro_rules! overrides {
            ($($key:literal => $field:ident),+ $(,)?) => {
                $(if let Some(value) = self.$field {
                    let _ = writeln!(block, "  {} {value}", $key);
                })+
            };
        }

        overrides!(
            "MaxIter" => max_iter, "MaxOptIter" => max_opt_iter,
            "SkipInitialOpt" => skip_initial_opt, "RandomSeed" => random_seed,
            "AutoWall" => auto_wall, "MaxCoresOpt" => max_cores_opt,
            "PrintInternals" => print_internals, "MaxNatomsRing" => max_ring_atoms,
            "NWorkers" => workers, "MaxIterMult" => max_iter_mult,
            "MinGlobalIter" => min_global_iter, "MaxGlobalIter" => max_global_iter,
            "KeepWorkerData" => keep_worker_data, "WorkerRandomStart" => worker_random_start,
            "MaxEnPerAtom" => max_en_per_atom, "Align" => align, "EnDiff" => en_diff,
            "MaxEn" => max_en, "RMSD" => rmsd, "RotConstDiff" => rot_const_diff,
            "BondFactor" => bond_factor, "MaxEntropy" => max_entropy,
            "ConfTemp" => conf_temp, "MinDelS" => min_del_s,
            "FreeHeteroAtoms" => free_hetero_atoms, "FreeNonHAtoms" => free_non_h_atoms,
            "FreeFragments" => free_fragments, "FreezeBonds" => freeze_bonds,
            "FreezeAngles" => freeze_angles, "FreezeCisTrans" => freeze_cis_trans,
            "FreezeAmides" => freeze_amides,
        );
        if self.kind == GoatKind::React {
            overrides!("MaxTopoDiff" => max_topo_diff);
        }

        if self.read_ensemble.is_some() {
            let _ = writeln!(block, "  ReadEnsemble \"{ENSEMBLE_INPUT}\"");
        }
        if self.kind == GoatKind::React && !self.reactive_atoms.trim().is_empty() {
            let atoms = comma_list(&self.reactive_atoms)
                .collect::<Vec<_>>()
                .join(" ");
            let _ = writeln!(block, "  ReactiveAtoms {{{atoms}}} end");
        }
        for (key, value) in [
            ("TempList", self.temp_list.trim()),
            ("GFNUphill", self.uphill_method.keyword()),
            ("RMSDMetric", self.rmsd_metric.keyword()),
            ("ConfDegen", self.conf_degen.trim()),
            ("MaxCoordNumber", self.max_coord_number.trim()),
        ] {
            if !value.is_empty() {
                let _ = writeln!(block, "  {key} {value}");
            }
        }
        for (key, value) in [
            ("UphillAtoms", self.uphill_atoms.trim()),
            ("TopoBreak", self.topo_break.trim()),
        ] {
            if !value.is_empty() {
                let _ = writeln!(block, "  {key} {{{value}}} end");
            }
        }

        (!block.is_empty()).then(|| format!("%goat\n{block}end"))
    }

    pub(super) fn error(&self, atom_count: usize) -> Option<&'static str> {
        if self
            .read_ensemble
            .as_ref()
            .is_some_and(|path| !path.is_file())
        {
            return Some("Choose an existing GOAT ensemble file.");
        }
        if matches!(self.kind, GoatKind::Explore | GoatKind::React)
            && self.uphill_method == GoatUphill::GfnFf
        {
            return Some("Choose an uphill method that supports bond breaking.");
        }
        if matches!((self.min_global_iter, self.max_global_iter), (Some(min), Some(max)) if min > max)
        {
            return Some("The minimum number of global iterations exceeds the maximum.");
        }

        let temperatures = self.temp_list.trim();
        if !temperatures.is_empty()
            && comma_list(temperatures)
                .any(|value| !matches!(value.parse::<f64>(), Ok(n) if n.is_finite() && n > 0.0))
        {
            return Some("Enter positive worker temperatures separated by commas.");
        }
        let base_workers = if temperatures.is_empty() {
            4
        } else {
            comma_list(temperatures).count()
        };
        if self
            .workers
            .is_some_and(|n| n == 0 || n as usize % base_workers != 0)
        {
            return Some("The worker count must be a multiple of the number of temperatures.");
        }

        for list in [&self.uphill_atoms, &self.topo_break] {
            if list.split_whitespace().any(
                |token| !matches!(parse_atom_range(token), Some((_, last)) if last < atom_count),
            ) {
                return Some(
                    "Use zero-based atom indices or inclusive ranges within this geometry.",
                );
            }
        }
        let degeneracy = self.conf_degen.trim();
        if !degeneracy.is_empty()
            && !degeneracy.eq_ignore_ascii_case("auto")
            && !degeneracy.eq_ignore_ascii_case("automax")
            && !matches!(degeneracy.parse::<u32>(), Ok(n) if n > 0)
        {
            return Some("Enter a positive conformer degeneracy, auto, or automax.");
        }

        let coordination = self.max_coord_number.trim();
        if !coordination.is_empty() {
            let mut count = 0;
            for (i, value) in comma_list(coordination).enumerate() {
                if !matches!(value.parse::<usize>(), Ok(n) if i % 2 == 1 || n < atom_count) {
                    return Some(
                        "Enter coordination limits as comma-separated atom index and coordination number pairs.",
                    );
                }
                count += 1;
            }
            if count % 2 == 1 {
                return Some("Every atom index needs a coordination number.");
            }
        }
        let reactive = self.reactive_atoms.trim();
        if self.kind == GoatKind::React
            && !reactive.is_empty()
            && (comma_list(reactive).count() < 2
                || comma_list(reactive)
                    .any(|value| !matches!(value.parse::<usize>(), Ok(n) if n < atom_count)))
        {
            return Some("Enter at least two reactive atom indices separated by commas.");
        }

        None
    }
}

fn comma_list(text: &str) -> impl Iterator<Item = &str> {
    text.split(',').map(str::trim)
}

pub(super) fn input_kind(input: &str) -> Option<GoatKind> {
    input
        .lines()
        .filter_map(|line| line.split('#').next()?.trim_start().strip_prefix('!'))
        .flat_map(str::split_whitespace)
        .find_map(|word| {
            GoatKind::ALL
                .iter()
                .copied()
                .find(|mode| word.eq_ignore_ascii_case(mode.keyword()))
        })
}

pub(super) fn read_results(
    directory: &Path,
    base: &str,
    kind: GoatKind,
    text: &str,
    details: &mut Value,
) {
    details["goat_kind"] = json!(kind.keyword());
    let mut summary = json!({});

    if let Some((_, table)) = text.rsplit_once("Final ensemble info") {
        let mut conformers = Vec::new();
        for line in table.lines() {
            let words: Vec<_> = line.split_whitespace().collect();
            if let [id, energy, degeneracy, population, cumulative] = words.as_slice()
                && let (Ok(id), Ok(energy), Ok(degeneracy), Ok(population), Ok(cumulative)) = (
                    id.parse::<u32>(),
                    energy.parse::<f64>(),
                    degeneracy.parse::<u64>(),
                    population.parse::<f64>(),
                    cumulative.parse::<f64>(),
                )
            {
                conformers.push(json!([id, energy, degeneracy, population, cumulative]));
            } else if !conformers.is_empty() && !line.trim().is_empty() {
                break;
            }
        }
        summary["conformers"] = json!(conformers);
        for line in table.lines() {
            let Some((label, value)) = line.trim().split_once(':') else {
                continue;
            };
            let Some(value) = value
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<f64>().ok())
            else {
                continue;
            };
            if label.starts_with("Lowest energy conformer") {
                details["energy_hartree"] = json!(value);
            } else if label.starts_with("Sconf at") {
                summary["entropy_cal_mol_k"] = json!(value);
                summary["temperature"] = json!(
                    label
                        .split_whitespace()
                        .nth(2)
                        .and_then(|v| v.parse::<f64>().ok())
                );
            } else if label.starts_with("Gconf at") {
                summary["free_energy_kcal_mol"] = json!(value);
            }
        }
    }

    for (key, suffixes) in [
        (
            "ensemble",
            &["finalensemble.xyz", "finalensemble.new.xyz"][..],
        ),
        (
            "rotamers",
            &[
                "finalensemble.confrot.xyz",
                "finalensemble.confrot.new.xyz",
                "confrot.xyz",
            ][..],
        ),
        ("products", &["products.unique.xyz"][..]),
    ] {
        if let Some(path) = suffixes
            .iter()
            .map(|suffix| directory.join(format!("{base}.{suffix}")))
            .find(|path| path.is_file())
        {
            summary[key] = json!(path);
        }
    }
    if let Some(path) = summary["products"].as_str() {
        match bio_files::xyz::load_xyz_trajectory(Path::new(path)) {
            Ok(frames) => {
                let comments: Vec<_> = frames
                    .into_iter()
                    .skip(1)
                    .map(|frame| frame.comment)
                    .collect();
                summary["product_comments"] = json!(comments);
            }
            Err(error) => {
                summary["warning"] =
                    json!(format!("Couldn't read unique GOAT-REACT products: {error}"))
            }
        }
    }
    summary["hit_iteration_limit"] =
        json!(text.contains("Reached the maximum number of global iterations"));
    details["goat"] = summary;
}

pub(super) fn minimum_file(directory: &Path, text: &str) -> Option<PathBuf> {
    let reported = text.lines().rev().find_map(|line| {
        let name = line.trim().strip_prefix("Writing structure to ")?.trim();
        (name.ends_with(".globalminimum.xyz") && super::is_bare_file_name(name))
            .then(|| directory.join(name))
            .filter(|path| path.is_file())
    });
    let default = directory.join(format!("{BASE}.globalminimum.xyz"));

    reported.or_else(|| default.is_file().then_some(default))
}

pub(super) fn ensemble_base(text: &str) -> Option<&str> {
    text.lines().rev().find_map(|line| {
        let line = line.trim();
        let name = line
            .strip_prefix("Writing final ensemble to ")
            .or_else(|| line.strip_prefix("Writing new final ensemble to "))?
            .trim();
        if !super::is_bare_file_name(name) {
            return None;
        }

        name.strip_suffix(".finalensemble.xyz")
            .or_else(|| name.strip_suffix(".finalensemble.new.xyz"))
    })
}

/// Extract the first (lowest-energy) frame without loading the whole ensemble.
pub(super) fn best_ensemble_frame(ensemble: &Path, path: &Path) -> io::Result<()> {
    let mut lines = BufReader::new(fs::File::open(ensemble)?).lines();
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid first frame in GOAT ensemble",
        )
    };
    let count = lines
        .next()
        .transpose()?
        .and_then(|line| line.trim().parse::<usize>().ok())
        .filter(|&count| count > 0)
        .ok_or_else(invalid)?;
    let mut frame = format!("{count}\n");

    for _ in 0..=count {
        let line = lines.next().transpose()?.ok_or_else(invalid)?;
        let _ = writeln!(frame, "{line}");
    }
    bio_files::xyz::Xyz::new(&frame)?;

    fs::write(path, frame)
}
