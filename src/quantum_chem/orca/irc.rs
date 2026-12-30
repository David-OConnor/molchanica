//! IRC from a completed ORCA transition state or frequency job.

use std::{fmt::Write as _, path::Path};

use bio_files::orca::output::{self, hessian::Hess};
use serde_json::{Value, json};

use super::{IrcDirection, OrcaParams, OrcaTask, is_bare_file_name, keyword_enum};
use crate::quantum_chem::{
    input_geometry::{self, OrcaGeometry, geometry_atoms},
    runs::{SavedInput, xyz_rows},
};

/// Distinct from the new calculation's own input.hess.
pub(crate) const START_HESSIAN: &str = "irc_start.hess";

keyword_enum! {
    /// The path integrator, independent of the electronic structure method.
    Method {
        #[default]
        Default => ("Default", "", "Use ORCA's IRC algorithm. ORCA 7 defaults to LQA."),
        Lqa => ("LQA", "LQA", "Local quadratic approximation using Hessian updates."),
        Morokuma => ("Morokuma", "Morokuma", "Follow the gradient by steepest descent."),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub(crate) struct Settings {
    #[serde(rename = "irc_direction")]
    pub direction: IrcDirection,
    #[serde(rename = "irc_method")]
    pub method: Method,
    /// Zero omits MaxIter.
    #[serde(rename = "irc_max_iter")]
    pub max_iter: u32,
}

impl Settings {
    pub(super) fn block(self, read_hessian: bool, bonds: &[[u32; 2]]) -> String {
        let mut block = format!("%irc\n  Direction {}\n", self.direction.keyword());
        if self.max_iter > 0 {
            let _ = writeln!(block, "  MaxIter {}", self.max_iter);
        }
        if self.method != Method::Default {
            let _ = writeln!(block, "  Method {}", self.method.keyword());
        }
        if read_hessian {
            let _ = writeln!(
                block,
                "  InitHess read\n  Hess_Filename \"{START_HESSIAN}\""
            );
        }
        if !bonds.is_empty() {
            block.push_str("  Monitor_Internals\n");
            for [a, b] in bonds {
                let _ = writeln!(block, "    {{ B {a} {b} }}");
            }
            block.push_str("  end\n");
        }
        block.push_str("end");

        block
    }
}

pub(crate) struct Setup {
    pub params: OrcaParams,
    /// Keep custom methods and basis sets verbatim for jobs submitted as text.
    pub text: Option<String>,
    pub stationary: bool,
    ts_search: bool,
}

/// Normal ORCA termination can still leave one or both IRC branches unfinished.
pub(crate) fn read_status(output: &str, details: &mut Value) {
    let mut branch = None;
    let mut stopped = Vec::new();
    let mut limit = None;
    for line in output.lines() {
        if line.contains("Max. no of cycles (MaxIter)") {
            limit = line
                .split_whitespace()
                .last()
                .and_then(|s| s.parse::<u32>().ok());
        } else if line.contains("FORWARD IRC") {
            branch = Some("forward");
        } else if line.contains("BACKWARD IRC") {
            branch = Some("backward");
        } else if line.contains("MAXIMUM NUMBER OF ITERATIONS REACHED - STOPPING IRC RUN") {
            stopped.push(branch.take().unwrap_or("IRC"));
        }
    }

    // The IRC and NEB path summaries have different column layouts.
    if output
        .rsplit_once("PATH SUMMARY")
        .is_some_and(|(before, _)| before.trim_end().ends_with("IRC"))
        && let Some(object) = details.as_object_mut()
    {
        object.remove("neb_path");
    }

    details["irc_stopped_directions"] = json!(stopped);
    if !stopped.is_empty() {
        let cap = limit
            .map(|n| format!(" of {n} steps per direction"))
            .unwrap_or_default();
        let branches = stopped.join(" and ");
        details["irc_warning"] = json!(format!(
            "IRC incomplete · Reached the limit{cap} ({branches}) before convergence."
        ));
    }
}

fn keywords(input: &str) -> impl Iterator<Item = &str> {
    input
        .lines()
        .filter_map(|line| line.trim().strip_prefix('!'))
        .flat_map(|line| {
            line.split('#')
                .next()
                .unwrap_or_default()
                .split_whitespace()
        })
}

fn ts_search(word: &str) -> bool {
    matches!(word, "SCANTS" | "OPTTS" | "NEB-TS") || word.ends_with("-NEB-TS")
}

fn frequency(word: &str) -> bool {
    matches!(word, "FREQ" | "NUMFREQ" | "ANFREQ")
}

fn task_keyword(word: &str) -> bool {
    let word = word.to_ascii_uppercase();

    ts_search(&word)
        || frequency(&word)
        || matches!(
            word.as_str(),
            "IRC"
                | "OPT"
                | "TIGHTOPT"
                | "LOOSEOPT"
                | "NORMALOPT"
                | "VERYTIGHTOPT"
                | "ENGRAD"
                | "SP"
        )
}

/// Remove job-specific blocks, including nested scans in %geom.
fn model_blocks(input: &str) -> String {
    let mut keep = false;
    let mut lines = Vec::new();
    for line in input.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('*') || trimmed.starts_with('!') {
            keep = false;
        }
        if let Some(block) = trimmed.strip_prefix('%') {
            let name = block
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            keep = !matches!(
                name.as_str(),
                "geom" | "neb" | "freq" | "irc" | "plots" | "base"
            );
        }

        if keep {
            lines.push(line);
        }
    }

    lines.join("\n")
}

/// Text inputs may use methods not represented in the parameter form.
fn text_input(input: &str, geometry: &str, settings: Settings) -> Result<String, String> {
    let mut headers = input
        .lines()
        .map(str::trim)
        .filter_map(|line| line.strip_prefix('*'))
        .filter(|line| !line.trim().is_empty());
    let mut header = headers
        .next()
        .ok_or("Missing ORCA geometry.")?
        .split_whitespace();
    let format = header.next().unwrap_or_default().to_ascii_lowercase();
    if !matches!(format.as_str(), "xyz" | "xyzfile") || headers.next().is_some() {
        return Err("IRC needs a single Cartesian input.".into());
    }

    let charge = header
        .next()
        .and_then(|s| s.parse::<i32>().ok())
        .ok_or("Missing charge.")?;
    let mult = header
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .ok_or("Missing multiplicity.")?;
    let model = keywords(input)
        .filter(|word| !task_keyword(word))
        .collect::<Vec<_>>()
        .join(" ");
    let blocks = model_blocks(input);
    let irc = settings.block(true, &[]);

    Ok(format!(
        "# IRC from transition state\n! {model}\n! IRC\n{blocks}\n{irc}\n\n* xyz {charge} {mult}\n{}\n*\n",
        geometry.trim()
    ))
}

fn frequency_geometry(saved: &SavedInput, input: &str) -> Result<String, String> {
    match input_geometry::orca(input)? {
        OrcaGeometry::Rows(body) => Ok(input[body].to_owned()),
        OrcaGeometry::File(file) if is_bare_file_name(&file) => saved
            .geometry(&[&file])
            .ok_or_else(|| "Missing frequency calculation geometry.".to_owned()),
        _ => Err("The frequency job needs its original Cartesian geometry.".into()),
    }
}

/// Analytical Hessians can be translated to the center of mass. Atom order and axes must match.
fn check_hessian(directory: &Path, rows: &str, output: &str) -> Result<(), String> {
    let atoms = geometry_atoms(rows)
        .filter(|a| !a.is_empty())
        .ok_or("Invalid TS geometry.")?;
    let hess = Hess::load(&directory.join("input.hess"))
        .map_err(|e| format!("Cannot read input.hess. {e}"))?;
    let shift = atoms[0].1 - hess.atoms[0].pos;
    if atoms.len() != hess.atoms.len()
        || !atoms.iter().zip(&hess.atoms).all(|((el, pos), atom)| {
            el.to_letter().eq_ignore_ascii_case(&atom.label)
                && (atom.pos + shift - *pos).magnitude_squared() < 1e-8
        })
    {
        return Err("The Hessian and TS coordinates or atom order differ.".into());
    }

    let modes = output::vibrational_modes(output).ok_or("The run has no final spectrum.")?;
    let mut printed = modes.iter();
    let mut imaginary = 0;
    for (index, &frequency) in hess.frequencies.iter().enumerate() {
        if frequency.abs() < 0.005 {
            continue;
        }

        if !printed
            .next()
            .is_some_and(|m| m.mode == index && (m.frequency_cm1 - frequency).abs() < 0.006)
        {
            return Err("The Hessian spectrum does not match the selected run.".into());
        }

        if frequency < 0. {
            imaginary += 1;
        }
    }

    if printed.next().is_some() || imaginary != 1 {
        return Err("IRC requires exactly one imaginary mode.".into());
    }
    if hess
        .hessian()
        .map_err(|e| format!("Invalid Hessian. {e}"))?
        .is_none()
    {
        return Err("Missing Cartesian force constants in input.hess.".into());
    }

    Ok(())
}

/// A standalone frequency job may include a gradient, without an optimization log.
fn small_gradient(output: &str, count: usize) -> bool {
    let Some((_, table)) = output.rsplit_once("CARTESIAN GRADIENT") else {
        return false;
    };

    let mut components = Vec::with_capacity(count * 3);
    for (i, line) in table
        .lines()
        .skip_while(|s| !s.contains(':'))
        .take(count)
        .enumerate()
    {
        let Some((atom, xyz)) = line.split_once(':') else {
            return false;
        };
        if atom
            .split_whitespace()
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            != Some(i)
        {
            return false;
        }

        let values = xyz
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>();
        let Ok(values) = values else {
            return false;
        };
        if values.len() != 3 {
            return false;
        }

        components.extend(values);
    }

    // ORCA's normal maximum and RMS gradient tolerances, in Eh/bohr.
    components.len() == count * 3
        && components.iter().all(|g| g.abs() <= 3e-4)
        && components.iter().map(|g| g * g).sum::<f64>() <= components.len() as f64 * 1e-8
}

impl Setup {
    /// NEB can write the refined TS and the final geometry to separate XYZ files.
    pub(crate) fn matches_ts(&self, path: &Path) -> bool {
        if !self.ts_search {
            return false;
        }

        let geometry = std::fs::read_to_string(path)
            .ok()
            .and_then(|xyz| xyz_rows(&xyz));
        let Some(atoms) = geometry.as_deref().and_then(geometry_atoms) else {
            return false;
        };
        let Some(ts) = geometry_atoms(&self.params.geometry) else {
            return false;
        };

        atoms.len() == ts.len()
            && atoms
                .iter()
                .zip(&ts)
                .all(|((a, p), (b, q))| a == b && (*p - *q).magnitude_squared() < 1e-8)
    }

    pub(crate) fn read(directory: &Path, settings: Settings) -> Result<Self, String> {
        let saved = SavedInput::read(directory);
        let input = saved
            .file("input.inp")
            .ok_or("Missing original ORCA input.")?;
        let words: Vec<_> = keywords(&input).map(str::to_ascii_uppercase).collect();
        let search = words.iter().any(|s| ts_search(s));
        let standalone = !search && words.iter().any(|s| frequency(s));
        let lower = input
            .lines()
            .map(|line| line.split('#').next().unwrap_or_default())
            .collect::<Vec<_>>()
            .join("\n")
            .to_ascii_lowercase();
        if (!search && !standalone)
            || words.iter().any(|s| {
                s == "IRC"
                    || s.starts_with("QM/")
                    || s.starts_with("GOAT")
                    || (s.contains("NEB") && !ts_search(s))
            })
            || ["$new_job", "%compound", "%qmmm"]
                .iter()
                .any(|s| lower.contains(s))
            || (!search && lower.split_whitespace().any(|s| s == "scan"))
        {
            return Err("Choose a TS optimization or a frequency calculation on a TS.".into());
        }

        let output = saved
            .file("input.out")
            .ok_or("Missing original ORCA output.")?;
        if !output::terminated_normally(&output) {
            return Err("The selected ORCA job did not finish normally.".into());
        }

        // Earlier endpoint and scan optimizations cannot establish TS convergence.
        let last = output
            .rsplit_once("GEOMETRY OPTIMIZATION CYCLE")
            .map(|(_, s)| s);
        let neb = words.iter().any(|word| word.ends_with("NEB-TS"));
        let optimized = last.is_some_and(|s| {
            s.contains("THE TS OPTIMIZATION HAS CONVERGED")
                || (!neb && s.contains("THE OPTIMIZATION HAS CONVERGED"))
        });
        if (search || last.is_some()) && !optimized {
            return Err("The final geometry optimization did not converge.".into());
        }

        let geometry = if optimized {
            let files: &[&str] = if neb {
                &["input_NEB-TS_converged.xyz", "input.xyz"]
            } else {
                &["input.xyz"]
            };

            saved
                .geometry(files)
                .ok_or("Missing optimized TS geometry.")?
        } else {
            frequency_geometry(&saved, &input)?
        };
        check_hessian(directory, &geometry, &output)?;
        let stationary = optimized
            || small_gradient(
                &output,
                geometry.lines().filter(|l| !l.trim().is_empty()).count(),
            );

        let saved_params = saved
            .params::<OrcaParams>()
            .filter(|_| saved.input_mode() == Some("parameters"));
        let text = if saved_params.is_none() {
            Some(text_input(&input, &geometry, settings)?)
        } else {
            None
        };

        let mut params = saved_params.unwrap_or_default();
        params.task = OrcaTask::Irc;
        params.geometry = geometry;
        params.irc_hessian = Some(directory.join("input.hess"));
        params.irc = settings;
        params.irc_bonds.clear();
        params.neb_product.clear();
        params.neb_guide = None;
        params.extra_keywords = params
            .extra_keywords
            .split_whitespace()
            .filter(|s| !task_keyword(s))
            .collect::<Vec<_>>()
            .join(" ");
        params.extra_blocks = model_blocks(&params.extra_blocks);

        Ok(Self {
            params,
            text,
            stationary,
            ts_search: search,
        })
    }
}
