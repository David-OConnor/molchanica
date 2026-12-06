//! The program, method, and basis set a wavefunction came from, read from its run's files.

use std::{fs, path::Path, sync::LazyLock};

use regex::Regex;
use serde_json::Value;

use crate::quantum_chem::orca;

/// Fields are `None` when unknown.
#[derive(Clone, Default)]
pub(crate) struct Origin {
    pub program: Option<&'static str>,
    pub method: Option<String>,
    pub basis: Option<String>,
}

impl Origin {
    /// From the run files next to the Molden file at `path`, else from the Molden text.
    pub fn read(path: &Path, molden: &str) -> Self {
        let dir = path.parent();

        dir.and_then(from_result)
            .or_else(|| dir.and_then(from_run_log))
            .unwrap_or_else(|| from_molden(molden))
    }

    /// E.g. "ORCA · B3LYP · def2-SVP". Empty when nothing is known.
    pub fn summary(&self) -> String {
        [
            self.program.map(str::to_owned),
            self.method.clone(),
            self.basis.clone(),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" · ")
    }
}

fn program(slug: &str) -> Option<&'static str> {
    Some(match slug {
        "orca" => "ORCA",
        "xtb" => "xtb",
        "gxtb" => "g-xTB",
        "axtb" => "axtb",
        "psi4" => "Psi4",
        "pyscf" => "PySCF",
        _ => return None,
    })
}

const BUILT_IN: &str = "Built-in basis";

/// ORCA, xtb, g-xTB, and axtb runs: `result.json` beside the Molden file.
fn from_result(dir: &Path) -> Option<Origin> {
    let envelope: Value = serde_json::from_slice(&fs::read(dir.join("result.json")).ok()?).ok()?;
    let result = &envelope["result"];
    let slug = result["tool_slug"].as_str()?;
    let summary = &result["summary"];

    let text = |key: &str| {
        summary[key]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let method = text("method");

    let basis = match slug {
        "xtb" | "gxtb" | "axtb" if method.as_deref().is_some_and(|m| m.starts_with("g-xTB")) => {
            Some("q-vSZP".to_owned())
        }
        "xtb" | "gxtb" | "axtb" => Some(BUILT_IN.to_owned()),
        "orca" => text("basis").or_else(|| {
            method
                .as_deref()
                .filter(|m| !orca::method_has_basis(m))
                .map(|_| BUILT_IN.to_owned())
        }),
        _ => text("basis"),
    };

    // ORCA keywords, e.g. "XTB2", read better as their dropdown labels.
    let method = match slug {
        "orca" => method.map(|m| {
            orca::METHODS
                .iter()
                .find(|c| c.value.eq_ignore_ascii_case(&m))
                .map_or(m, |c| c.label.to_owned())
        }),
        _ => method,
    };

    Some(Origin {
        program: program(slug),
        method,
        basis,
    })
}

/// Psi4 and PySCF runs: `<run>/outputs/<step>/<file>`, with inputs in `<run>/inputs`, and the
/// program's slug naming the run's parent folder.
fn from_run_log(dir: &Path) -> Option<Origin> {
    static PSI4_METHOD: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r#"\b(?:energy|optimize|opt|gradient|frequency|frequencies|freq|hessian|properties|prop)\(\s*['"]([^'"]+)['"]"#,
        )
        .unwrap()
    });
    static PSI4_BASIS: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"(?im)^\s*(?:set\s+)?basis\s+([^\s{}]+)|['"]basis['"]\s*:\s*['"]([^'"]+)['"]"#)
            .unwrap()
    });
    static PYSCF_METHOD: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\b(?:scf|dft)\.(\w+)\(").unwrap());
    static PYSCF_XC: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"\.xc\s*=\s*['"]([^'"]+)['"]"#).unwrap());
    static PYSCF_BASIS: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"\bbasis\s*=\s*['"]([^'"]+)['"]"#).unwrap());

    let outputs = dir.parent()?;
    if outputs.file_name()? != "outputs" {
        return None;
    }

    let run = outputs.parent()?;
    let slug = run.parent()?.file_name()?.to_str()?;
    let program = program(slug)?;

    // Small text inputs, e.g. `inputs/00-psi4/input.dat`.
    let mut input = String::new();
    for step in fs::read_dir(run.join("inputs")).ok()?.flatten() {
        for file in fs::read_dir(step.path()).into_iter().flatten().flatten() {
            if file
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() < 1 << 20)
                && let Ok(text) = fs::read_to_string(file.path())
            {
                input.push_str(&text);
                input.push('\n');
            }
        }
    }

    let first = |re: &Regex| {
        re.captures(&input)
            .and_then(|c| c.iter().skip(1).flatten().next())
            .map(|m| m.as_str().to_owned())
    };

    let (method, basis) = match slug {
        "psi4" => {
            let method = first(&PSI4_METHOD);
            // E.g. `energy('b3lyp/def2-svp')`.
            match method.as_deref().and_then(|m| m.split_once('/')) {
                Some((m, b)) => (Some(m.to_owned()), Some(b.to_owned())),
                None => (method, first(&PSI4_BASIS)),
            }
        }
        "pyscf" => (
            first(&PYSCF_XC).or_else(|| first(&PYSCF_METHOD)),
            first(&PYSCF_BASIS),
        ),
        _ => (None, None),
    };

    // Inputs often spell methods in lowercase, e.g. "hf" or "b3lyp".
    let method = method.map(|m| {
        if m.chars().any(|c| c.is_ascii_uppercase()) {
            m
        } else {
            m.to_ascii_uppercase()
        }
    });

    Some(Origin {
        program: Some(program),
        method,
        basis,
    })
}

/// Files without run records. Only the program is recognizable, and only for some.
fn from_molden(text: &str) -> Origin {
    let head = text
        .lines()
        .take(5)
        .collect::<Vec<_>>()
        .join("\n")
        .to_ascii_lowercase();

    let program = if head.contains("orca_2mkl") || head.contains("[program] orca") {
        Some("ORCA")
    } else if head.contains("pyscf") {
        Some("PySCF")
    } else {
        None
    };

    Origin {
        program,
        ..Default::default()
    }
}
