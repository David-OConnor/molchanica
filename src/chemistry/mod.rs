//! Local small-molecule workflows. Atom indices in a result refer to its own graph.

use chematic::{
    core::{self, AtomIdx, Molecule},
    depict, perception, smarts, smiles,
};

pub mod bridge;
mod fragments;
mod inspect;
pub mod reaction;
mod route;
pub mod similarity;

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Tool {
    #[default]
    Rhea,
    Inspect,
    Standardize,
    Reagent,
    Fragments,
    Similarity,
    Apply,
    Predict,
    Route,
}

impl Tool {
    pub fn input_limit(self) -> usize {
        match self {
            Self::Similarity | Self::Fragments => 128,
            Self::Predict | Self::Apply => 8,
            Self::Route => 65,
            _ => 1,
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct Request {
    pub tool: Tool,
    pub query: String,
    pub core: String,
    pub transform: String,
    pub family: Option<reaction::Family>,
    pub steps: usize,
    pub threshold: f64,
    pub fingerprint: usize,
    pub picks: usize,
    pub ph: f64,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            tool: Tool::Rhea,
            query: String::new(),
            core: String::new(),
            transform: reaction::RULES[0].forward.into(),
            family: None,
            steps: 3,
            threshold: 0.5,
            fingerprint: 0,
            picks: 3,
            ph: 7.4,
        }
    }
}

pub struct Mark {
    pub label: String,
    pub atoms: Vec<usize>,
    pub bit: Option<usize>,
}

pub struct Structure {
    pub title: String,
    pub mol: Molecule,
    pub smiles: String,
    pub notes: Vec<String>,
    pub marks: Vec<Mark>,
    pub atom_info: Vec<String>,
    pub xy: Vec<[f32; 2]>,
    pub input: Option<usize>,
    pub reaction: Option<String>,
    pub attachment: Option<String>,
    pub focus: Vec<usize>,
}

impl Structure {
    fn new(title: impl Into<String>, mol: &Molecule) -> Self {
        let xy = depict::compute_layout(mol)
            .coords
            .into_iter()
            .map(|p| [p.x as f32, p.y as f32])
            .collect();

        Self {
            title: title.into(),
            smiles: smiles::write(mol),
            mol: mol.clone(),
            notes: Vec::new(),
            marks: Vec::new(),
            atom_info: Vec::new(),
            xy,
            input: None,
            reaction: None,
            attachment: None,
            focus: Vec::new(),
        }
    }

    fn input(title: impl Into<String>, mol: &Molecule, i: usize) -> Self {
        Self {
            input: Some(i),
            ..Self::new(title, mol)
        }
    }

    fn mark(&mut self, label: impl Into<String>, atoms: impl IntoIterator<Item = AtomIdx>) {
        let mut atoms: Vec<_> = atoms.into_iter().map(|a| a.0 as usize).collect();
        atoms.sort_unstable();
        atoms.dedup();

        if !atoms.is_empty() {
            self.marks.push(Mark {
                label: label.into(),
                atoms,
                bit: None,
            });
        }
    }
}

#[derive(Default)]
pub struct Report {
    pub summary: Vec<String>,
    pub notes: Vec<String>,
    pub table: Vec<Vec<String>>,
    pub structures: Vec<Structure>,
}

pub const MAX_ATOMS: usize = 256;

fn check_pattern(s: &str) -> Result<(), String> {
    if s.len() > 4096 || s.matches('(').count() > 128 {
        return Err("Expression exceeds the small-molecule limits.".into());
    }

    Ok(())
}

pub fn parse(s: &str) -> Result<Molecule, String> {
    check_pattern(s)?;
    if s.is_empty() || s.contains(char::is_whitespace) {
        return Err("Unable to read this molecular structure.".into());
    }

    let m = smiles::parse(s).map_err(|e| e.to_string())?;
    if !(1..=MAX_ATOMS).contains(&m.atom_count()) {
        return Err(format!("Enter 1 to {MAX_ATOMS} atoms per molecule."));
    }

    if m.atoms().any(|(_, atom)| atom.wildcard) {
        return Err("Replace wildcard atoms with elements before analysis.".into());
    }

    if let Some(e) = core::validate_valence(&m).first() {
        return Err(e.to_string());
    }

    Ok(perception::apply_aromaticity(&m))
}

fn matches(pattern: &str, mol: &Molecule) -> Result<Vec<Vec<AtomIdx>>, String> {
    check_pattern(pattern)?;
    let q = smarts::parse_smarts(pattern).map_err(|e| e.to_string())?;
    let mut sites = Vec::new();
    for m in smarts::find_matches_with_config(
        &q,
        mol,
        &smarts::MatchConfig {
            max_matches: Some(256),
            max_visit_budget: Some(250_000),
            ..Default::default()
        },
    ) {
        let mut indices: Vec<_> = m.into_iter().collect();
        indices.sort_unstable_by_key(|(i, _)| *i);
        sites.push(indices.into_iter().map(|(_, a)| a).collect::<Vec<_>>());
    }
    sites.sort_by_key(|s| s.iter().map(|a| a.0).collect::<Vec<_>>());
    sites.dedup();

    Ok(sites)
}

pub fn run(req: &Request, inputs: &[String]) -> Result<Report, String> {
    use Tool::*;

    let limit = req.tool.input_limit();
    if inputs.is_empty() || inputs.len() > limit {
        return Err(format!("Select 1 to {limit} molecules."));
    }

    let mols: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, s)| parse(s).map_err(|e| format!("Molecule {} — {e}", i + 1)))
        .collect::<Result<_, _>>()?;
    let m = &mols[0];

    match req.tool {
        Inspect => inspect::describe(m, &req.query),
        Reagent => inspect::reagent(m, req.ph),
        Standardize => inspect::standardize(m),
        Fragments => fragments::analyze(&mols, req.core.trim()),
        Similarity => similarity::compare(&mols, req),
        Apply | Predict => reaction::products(&mols, req),
        Route => route::search(m, &mols[1..], req.steps),
        Rhea => Err("Select a local analysis.".into()),
    }
}
