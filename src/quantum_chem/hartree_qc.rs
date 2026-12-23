//! Hartree's HF, DFT, MP2, and coupled cluster, run in-process, with results in a kept run folder.
//! The UI is in `ui::popup::quantum_chem_native::hartree`.
//!
//! Hartree has no input-file format: its CLI takes an XYZ file and flags. So there's only "Set
//! parameters here", and the equivalent CLI command is shown and logged.

use std::{
    fs::{self, File},
    io::{self, Write as _},
    path::Path,
    thread,
    time::{Duration, Instant},
};

use hartree::{
    Job, JobOptions, JobResult, Method, Molecule,
    composite::{self, Composite},
    core::{
        Atom,
        units::{BOHR_TO_ANGSTROM, HARTREE_TO_EV},
    },
    dft::FunctionalSpec,
    disp::Dispersion,
    scf::{Reference, ScfResult},
    solv,
};
use na_seq::Element;
use serde_json::{Value, json};

use crate::{
    external_tools::{RunControl, shared_adapter::AdapterResult},
    quantum_chem::{
        orca::{
            Choice, MolTarget, collect_files, create_results_dir, electron_count, keyword_enum,
            overridden,
        },
        runs, xtb_qc,
    },
};

pub const DOCS: &str = "https://docs.rs/hartree/0.2.3/hartree/";

const GEOMETRY: &str = "molecule.xyz";
const FINAL_GEOMETRY: &str = "final.xyz";
const OUTPUT: &str = "hartree.out";

const COMPOSITE: &str = "Composite (built-in basis)";

const fn c(
    value: &'static str,
    label: &'static str,
    group: &'static str,
    help: &'static str,
) -> Choice {
    Choice {
        value,
        label,
        group,
        help,
    }
}

/// Methods offered in the dropdown, by their CLI keywords. Any other functional name can be typed.
#[rustfmt::skip]
pub const METHODS: &[Choice] = &[
    c("r2scan-3c", "r2SCAN-3c", COMPOSITE, "Meta-GGA composite. A robust, fast default for geometries and energies."),
    c("b97-3c", "B97-3c", COMPOSITE, "GGA composite. Faster than r2SCAN-3c."),
    c("pbeh-3c", "PBEh-3c", COMPOSITE, "Hybrid composite."),
    c("b3lyp-3c", "B3LYP-3c", COMPOSITE, "Hybrid composite."),
    c("hf", "Hartree–Fock", "Hartree–Fock", "RHF for singlets, UHF otherwise. No electron correlation."),
    c("rhf", "RHF", "Hartree–Fock", "Restricted. Closed-shell singlets only."),
    c("uhf", "UHF", "Hartree–Fock", "Unrestricted. For open shells."),
    c("rohf", "ROHF", "Hartree–Fock", "Restricted open-shell. No frequencies."),
    c("svwn", "SVWN", "LDA", ""),
    c("pbe", "PBE", "GGA", ""),
    c("blyp", "BLYP", "GGA", ""),
    c("tpss", "TPSS", "Meta-GGA", ""),
    c("r2scan", "r2SCAN", "Meta-GGA", ""),
    c("b97m-v", "B97M-V", "Meta-GGA", "Includes VV10 dispersion, added after the SCF. Single points only."),
    c("b3lyp", "B3LYP", "Hybrid", ""),
    c("pbe0", "PBE0", "Hybrid", ""),
    c("m06-2x", "M06-2X", "Hybrid", ""),
    c("pw6b95", "PW6B95", "Hybrid", ""),
    c("wb97x-v", "ωB97X-V", "Range-separated hybrid", "Includes VV10 dispersion, added after the SCF. Single points only."),
    c("wb97m-v", "ωB97M-V", "Range-separated hybrid", "Includes VV10 dispersion, added after the SCF. Single points only."),
    c("b2plyp", "B2PLYP", "Double hybrid", "Closed-shell single points."),
    c("revdsd-pbep86", "revDSD-PBEP86", "Double hybrid", "Closed-shell single points."),
    c("pwpb95", "PWPB95", "Double hybrid", "Closed-shell single points."),
    c("wb97m(2)", "ωB97M(2)", "Double hybrid", "Closed-shell single points."),
    c("mp2", "MP2", "Wavefunction", "On an RHF or UHF reference, by multiplicity. Single points."),
    c("ccsd", "CCSD", "Wavefunction", "Closed-shell single points. Slow."),
    c("ccsd(t)", "CCSD(T)", "Wavefunction", "Closed-shell single points. The accuracy reference; very slow."),
];

/// The bundled basis sets: the only ones Hartree loads.
#[rustfmt::skip]
pub const BASIS_SETS: &[Choice] = &[
    c("sto-3g", "STO-3G", "Pople", "Minimal. Fast; qualitative only."),
    c("6-31g", "6-31G", "Pople", "Split valence, unpolarized."),
    c("6-31g(d)", "6-31G(d)", "Pople", "Polarization on heavy atoms."),
    c("6-311g", "6-311G", "Pople", "Triple-zeta valence. No He."),
    c("6-311g(d,p)", "6-311G(d,p)", "Pople", "Triple-zeta, polarized. No He."),
    c("6-311+g(d,p)", "6-311+G(d,p)", "Pople", "Diffuse on heavy atoms. No He."),
    c("6-311++g(d,p)", "6-311++G(d,p)", "Pople", "Diffuse on all atoms. No He."),
    c("cc-pvdz", "cc-pVDZ", "Dunning (H–Ar)", "Correlation-consistent double-zeta. Made for MP2 and CC."),
    c("cc-pvtz", "cc-pVTZ", "Dunning (H–Ar)", "Triple-zeta. Slow."),
    c("cc-pvqz", "cc-pVQZ", "Dunning (H–Ar)", "Quadruple-zeta. Very slow."),
    c("aug-cc-pvtz", "aug-cc-pVTZ", "Dunning (H–Ar)", "Diffuse triple-zeta, for anions and weak interactions."),
    c("def2-svp", "def2-SVP", "Karlsruhe (H–Kr)", "Double-zeta, polarized. ECPs for Ag, Sn, I, and Au."),
    c("def2-svpd", "def2-SVPD", "Karlsruhe (H–Kr)", "def2-SVP with diffuse functions."),
    c("ma-def2-svp", "ma-def2-SVP", "Karlsruhe (H–Kr)", "def2-SVP, minimally augmented, for anions."),
    c("def2-tzvp", "def2-TZVP", "Karlsruhe (H–Kr)", "Triple-zeta, polarized. ECPs for Ag, Sn, I, and Au."),
    c("def2-tzvpp", "def2-TZVPP", "Karlsruhe (H–Kr)", "Triple-zeta, doubly polarized."),
    c("def2-tzvpd", "def2-TZVPD", "Karlsruhe (H–Kr)", "def2-TZVP with diffuse functions."),
    c("def2-tzvppd", "def2-TZVPPD", "Karlsruhe (H–Kr)", "def2-TZVPP with diffuse functions."),
    c("ma-def2-tzvp", "ma-def2-TZVP", "Karlsruhe (H–Kr)", "def2-TZVP, minimally augmented, for anions."),
    c("def2-qzvp", "def2-QZVP", "Karlsruhe (H–Kr)", "Quadruple-zeta. Very slow."),
    c("def2-qzvpp", "def2-QZVPP", "Karlsruhe (H–Kr)", "Quadruple-zeta. Very slow."),
    c("def2-msvp", "def2-mSVP", "Karlsruhe (H–Kr)", "The PBEh-3c and B3LYP-3c basis."),
    c("def2-mtzvp", "def2-mTZVP", "Karlsruhe (H–Kr)", "The B97-3c basis."),
    c("def2-mtzvpp", "def2-mTZVPP", "Karlsruhe (H–Kr)", "The r2SCAN-3c basis."),
];

keyword_enum! {
    /// What Hartree computes. The keyword is the CLI flag.
    HartreeTask {
        #[default]
        SinglePoint => ("Single-point energy", "", "Energy and orbitals at this geometry."),
        Optimize => ("Optimize geometry", "--opt", "Minimize the energy with respect to atom positions."),
        OptFreq => ("Optimize, then frequencies", "--opt", "Optimize, then compute vibrational frequencies at the result to confirm a minimum, and thermochemistry."),
        Frequencies => ("Vibrational frequencies", "--freq", "Harmonic frequencies from a numerical Hessian, and thermochemistry at 298.15 K. Use an optimized geometry."),
        TransitionState => ("Transition state search", "--ts", "Climb to a first-order saddle point by P-RFO, then verify its one imaginary mode. Start from a guess near the TS."),
    }
}

impl HartreeTask {
    pub fn moves_atoms(self) -> bool {
        matches!(self, Self::Optimize | Self::OptFreq | Self::TransitionState)
    }

    pub fn frequencies(self) -> bool {
        matches!(self, Self::Frequencies | Self::OptFreq)
    }
}

keyword_enum! {
    /// An empirical dispersion correction. The keyword is the method suffix.
    DispersionKind {
        #[default]
        Off => ("None", "", "No dispersion correction."),
        D3 => ("D3(BJ)", "-d3", "Grimme's D3, with Becke–Johnson damping."),
        D4 => ("D4", "-d4", "Grimme's D4, with charge-dependent coefficients."),
    }
}

keyword_enum! {
    /// How the two-electron integrals are handled. The keyword is the CLI flag.
    IntegralBackend {
        #[default]
        Auto => ("Auto", "", "In-core or integral-direct, by estimated cost."),
        Ri => ("RI-JK", "--ri", "Density-fitted Coulomb and exchange. Faster for larger molecules. HF and DFT single points."),
        Direct => ("Integral-direct", "--direct", "Recompute integrals each iteration instead of storing them: less memory, slower. HF single points."),
    }
}

keyword_enum! {
    /// Implicit solvation. The keyword is the CLI flag.
    HartreeSolvation {
        #[default]
        Gas => ("None (gas phase)", "", ""),
        Cpcm => ("C-PCM", "--solvent", "Conductor-like polarizable continuum: electrostatics only. H–Ar."),
        Smd => ("SMD", "--smd", "C-PCM electrostatics plus cavity and dispersion terms, for solvation free energies. H–Ar."),
        Alpb => ("ALPB", "--alpb", "Analytical linearized Poisson–Boltzmann, with xTB's parameters, on the SCF charges. Single points."),
        Gbsa => ("GBSA", "--gbsa", "Generalized Born with surface area, with xTB's parameters, on the SCF charges. Single points."),
    }
}

impl HartreeSolvation {
    /// The solvents this model knows.
    pub fn solvents(self) -> Vec<&'static str> {
        match self {
            Self::Gas => Vec::new(),
            Self::Cpcm => solv::SOLVENTS.iter().map(|(name, _)| *name).collect(),
            Self::Smd => solv::SMD_SOLVENTS
                .iter()
                .map(|solvent| solvent.name)
                .collect(),
            Self::Alpb => solv::alpb_solvent_names(),
            Self::Gbsa => solv::gbsa_solvent_names(),
        }
    }

    /// Whether Hartree supports it for this task.
    pub fn supports(self, task: HartreeTask) -> bool {
        match self {
            Self::Gas => true,
            Self::Cpcm | Self::Smd => {
                matches!(task, HartreeTask::SinglePoint | HartreeTask::Optimize)
            }
            Self::Alpb | Self::Gbsa => task == HartreeTask::SinglePoint,
        }
    }
}

/// The broad kind of a method keyword, for what the form offers with it.
#[derive(Clone, Copy, PartialEq)]
pub enum MethodKind {
    Composite,
    Hf,
    Dft,
    /// MP2 and coupled cluster.
    Correlated,
}

// ---------------------------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------------------------

/// Everything "Set parameters here" sets.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct HartreeParams {
    pub task: HartreeTask,
    /// A CLI method keyword.
    pub method: String,
    pub method_custom: String,
    pub dispersion: DispersionKind,
    pub basis: String,
    pub charge: i32,
    pub multiplicity: u32,
    /// The DFT grid level, 0–4. `None` is Hartree's choice for the functional.
    pub grid: Option<usize>,
    pub integrals: IntegralBackend,
    pub cosx: bool,
    pub ri_mp2: bool,
    pub x2c: bool,
    /// Correlate core electrons too, for MP2 and CC.
    pub all_electron: bool,
    pub solvation: HartreeSolvation,
    pub solvent: String,
    /// For the rotational entropy.
    pub symmetry_number: u32,
    /// Set from the saved prefs, or the cores, when the quantum chemistry window first opens.
    pub threads: u32,
    /// 0 is 75% of the memory available at the start of the run.
    pub memory_gib: f32,
    /// Rows of element, then x, y, z in Å.
    pub geometry: String,
}

impl Default for HartreeParams {
    fn default() -> Self {
        Self {
            task: HartreeTask::default(),
            method: "r2scan-3c".into(),
            method_custom: String::new(),
            dispersion: DispersionKind::default(),
            basis: "def2-svp".into(),
            charge: 0,
            multiplicity: 1,
            grid: None,
            integrals: IntegralBackend::default(),
            cosx: false,
            ri_mp2: false,
            x2c: false,
            all_electron: false,
            solvation: HartreeSolvation::default(),
            solvent: "water".into(),
            symmetry_number: 1,
            threads: 1,
            memory_gib: 0.,
            geometry: String::new(),
        }
    }
}

/// A method, resolved to what a job runs.
#[derive(Clone)]
struct Resolved {
    method: Method,
    basis: String,
    composite: Option<Composite>,
    dispersion: Option<Dispersion>,
    grid_level: usize,
    /// For the summary, e.g. `B3LYP-D3(BJ)`.
    label: String,
    basis_label: String,
}

/// One calculation of a run.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Single,
    Optimize,
    TransitionState,
    Frequencies,
}

impl Stage {
    fn note(self) -> &'static str {
        match self {
            Self::Single => "Single point",
            Self::Optimize => "Optimizing the geometry",
            Self::TransitionState => "Searching for the transition state",
            Self::Frequencies => "Frequencies",
        }
    }
}

impl HartreeParams {
    /// The method keyword, lowercase.
    pub fn method(&self) -> String {
        overridden(&self.method, &self.method_custom)
            .trim()
            .to_ascii_lowercase()
    }

    pub fn composite(&self) -> Option<&'static Composite> {
        composite::composite(&self.method())
    }

    pub fn kind(&self) -> MethodKind {
        if self.composite().is_some() {
            return MethodKind::Composite;
        }

        match self.method().as_str() {
            "hf" | "rhf" | "uhf" | "rohf" => MethodKind::Hf,
            "mp2" | "ccsd" | "ccsd(t)" | "ccsdt" => MethodKind::Correlated,
            _ => MethodKind::Dft,
        }
    }

    /// The solvation model, if Hartree supports it for the task.
    pub fn solvation(&self) -> HartreeSolvation {
        if self.solvation.supports(self.task) {
            self.solvation
        } else {
            HartreeSolvation::Gas
        }
    }

    /// Whether the single-point-only integral options apply.
    fn single_point(&self) -> bool {
        self.task == HartreeTask::SinglePoint
    }

    fn integrals(&self) -> IntegralBackend {
        if self.single_point() {
            self.integrals
        } else {
            IntegralBackend::Auto
        }
    }

    fn resolve(&self) -> Result<Resolved, String> {
        let name = self.method();
        if name.is_empty() {
            return Err("Choose a method.".into());
        }

        let choice = METHODS.iter().find(|choice| choice.value == name);

        if let Some(composite) = self.composite() {
            let spec = FunctionalSpec::parse(composite.functional).map_err(|e| e.to_string())?;
            let grid_level = self
                .grid
                .or(spec.grid_sensitive().then(|| spec.recommended_grid_level()))
                .unwrap_or(composite.grid_level);

            return Ok(Resolved {
                method: Method::Dft(spec),
                basis: composite.basis.into(),
                composite: Some(*composite),
                dispersion: Some(composite.dispersion),
                grid_level,
                label: choice
                    .map_or(composite.keyword, |choice| choice.label)
                    .to_owned(),
                basis_label: String::new(),
            });
        }

        let method = match name.as_str() {
            "hf" if self.multiplicity > 1 => Method::Uhf,
            "hf" | "rhf" => Method::Rhf,
            "uhf" => Method::Uhf,
            "rohf" => Method::Rohf,
            "mp2" => Method::Mp2,
            "ccsd" => Method::Ccsd,
            "ccsd(t)" | "ccsdt" => Method::CcsdT,
            other => Method::Dft(
                FunctionalSpec::parse(other)
                    .map_err(|error| format!("Unknown method \"{other}\": {error}"))?,
            ),
        };

        let dispersion = match self.dispersion {
            DispersionKind::Off => None,
            kind => {
                let key = match &method {
                    Method::Rhf | Method::Uhf | Method::Rohf => "hf".to_owned(),
                    Method::Dft(spec) => spec
                        .d4_param_set()
                        .unwrap_or_else(|| spec.name())
                        .to_owned(),
                    _ => return Err("Dispersion corrections are for HF and DFT.".into()),
                };
                let dispersion = Dispersion::for_method(kind == DispersionKind::D4, &key)
                    .ok_or_else(|| {
                        format!("Hartree has no {} parameters for {key}.", kind.label())
                    })?;

                Some(dispersion)
            }
        };

        let grid_level = match &method {
            Method::Dft(spec) => self
                .grid
                .or(spec.grid_sensitive().then(|| spec.recommended_grid_level()))
                .unwrap_or(3),
            _ => 3,
        };

        let mut label = choice.map_or_else(|| name.clone(), |choice| choice.label.to_owned());
        if dispersion.is_some() {
            label = format!("{label}-{}", self.dispersion.label());
        }
        let basis_label = BASIS_SETS
            .iter()
            .find(|choice| choice.value == self.basis)
            .map_or(self.basis.as_str(), |choice| choice.label)
            .to_owned();

        Ok(Resolved {
            method,
            basis: self.basis.clone(),
            composite: None,
            dispersion,
            grid_level,
            label,
            basis_label,
        })
    }

    fn job(&self, resolved: &Resolved, molecule: Molecule, stage: Stage) -> Job {
        let solvent = self.solvent.trim().to_owned();
        let solvation = match stage {
            // Hartree computes frequencies in the gas phase only.
            Stage::Frequencies | Stage::TransitionState => HartreeSolvation::Gas,
            _ => self.solvation(),
        };
        let integrals = self.integrals();

        // No `compute_properties`: Hartree forces the in-core backend for them, which stores the
        // full nao⁴ ERI tensor, too large for most molecules.
        Job {
            molecule,
            basis: resolved.basis.clone(),
            method: resolved.method.clone(),
            options: JobOptions {
                all_electron: self.all_electron,
                direct: integrals == IntegralBackend::Direct,
                ri: integrals == IntegralBackend::Ri,
                compute_frequencies: stage == Stage::Frequencies,
                optimize_geometry: stage == Stage::Optimize,
                transition_state: stage == Stage::TransitionState,
                symmetry_number: self.symmetry_number.max(1),
                grid_level: resolved.grid_level,
                dispersion: resolved.dispersion,
                solvent_eps: (solvation == HartreeSolvation::Cpcm)
                    .then(|| solv::solvent_epsilon(&solvent))
                    .flatten(),
                smd: (solvation == HartreeSolvation::Smd).then(|| solvent.clone()),
                alpb: (solvation == HartreeSolvation::Alpb).then(|| solvent.clone()),
                gbsa: (solvation == HartreeSolvation::Gbsa).then(|| solvent.clone()),
                gcp: resolved.composite.and_then(|c| c.gcp),
                srb: resolved.composite.and_then(|c| c.srb),
                ri_mp2: self.ri_mp2 && matches!(resolved.method, Method::Mp2),
                cosx: self.cosx && self.single_point(),
                x2c: self.x2c && self.single_point(),
                n_threads: Some(self.threads.max(1) as usize),
                mem_budget_bytes: Some(self.memory_budget()),
                ..JobOptions::default()
            },
        }
    }

    /// In bytes.
    fn memory_budget(&self) -> u64 {
        if self.memory_gib > 0. {
            return (self.memory_gib as f64 * 1024_f64.powi(3)) as u64;
        }

        let Ok(mut system) = sysinfo::System::new() else {
            return 0;
        };

        system.refresh_memory();

        system.available_memory() / 4 * 3
    }

    /// The hartree CLI commands that run the same calculation.
    pub fn commands(&self) -> Vec<String> {
        let arg = |text: &str| {
            if text.contains(['(', ')', ',', ' ']) {
                format!("\"{text}\"")
            } else {
                text.to_owned()
            }
        };

        let kind = self.kind();
        let method = match kind {
            MethodKind::Hf | MethodKind::Dft => {
                format!("{}{}", self.method(), self.dispersion.keyword())
            }
            _ => self.method(),
        };
        let mut words = vec!["--method".to_owned(), arg(&method)];
        if kind != MethodKind::Composite {
            words.extend(["--basis".into(), arg(&self.basis)]);
        }
        if self.charge != 0 {
            words.push(format!("--charge {}", self.charge));
        }
        if self.multiplicity != 1 {
            words.push(format!("--multiplicity {}", self.multiplicity));
        }

        if let Some(grid) = self.grid
            && matches!(kind, MethodKind::Dft | MethodKind::Composite)
        {
            words.push(format!("--grid {grid}"));
        }
        let integrals = self.integrals().keyword();
        if !integrals.is_empty() {
            words.push(integrals.into());
        }
        if self.cosx && self.single_point() {
            words.push("--cosx".into());
        }
        if self.x2c && self.single_point() {
            words.push("--x2c".into());
        }
        if kind == MethodKind::Correlated {
            if self.ri_mp2 && self.method() == "mp2" {
                words.push("--ri-mp2".into());
            }
            if self.all_electron {
                words.push("--all-electron".into());
            }
        }

        let solvation = self.solvation();
        if solvation != HartreeSolvation::Gas {
            words.push(format!(
                "{} {}",
                solvation.keyword(),
                arg(self.solvent.trim())
            ));
        }
        if self.task.frequencies() && self.symmetry_number > 1 {
            words.push(format!("--symmetry-number {}", self.symmetry_number));
        }
        let options = words.join(" ");

        match self.task {
            HartreeTask::SinglePoint => vec![format!("hartree {GEOMETRY} {options}")],
            HartreeTask::OptFreq => vec![
                format!("hartree {GEOMETRY} {options} --opt"),
                format!("hartree {FINAL_GEOMETRY} {options} --freq"),
            ],
            task => vec![format!("hartree {GEOMETRY} {options} {}", task.keyword())],
        }
    }

    /// These parameters, with what a run log's equivalent CLI command sets, e.g. `hartree
    /// molecule.xyz --method b3lyp-d3 --basis def2-svp`. For runs saved without their form; the
    /// task isn't read, as optimize-then-frequencies runs two commands.
    pub fn with_command(&self, command: &str) -> Self {
        fn words(command: &str) -> Vec<String> {
            let mut words = Vec::new();
            let mut word = String::new();
            let mut quoted = false;
            for c in command.chars() {
                match c {
                    '"' => quoted = !quoted,
                    c if c.is_whitespace() && !quoted => {
                        if !word.is_empty() {
                            words.push(std::mem::take(&mut word));
                        }
                    }
                    c => word.push(c),
                }
            }
            if !word.is_empty() {
                words.push(word);
            }

            words
        }

        fn parse<T: std::str::FromStr>(value: Option<String>) -> Option<T> {
            value?.parse().ok()
        }

        let words = words(command);
        let has = |flag: &str| words.iter().any(|word| word == flag);
        let value = |flag: &str| {
            let i = words.iter().position(|word| word == flag)?;
            words.get(i + 1).cloned()
        };
        let mut params = self.clone();

        if let Some(method) = value("--method") {
            let (method, dispersion) = DispersionKind::ALL
                .iter()
                .copied()
                .filter(|_| !METHODS.iter().any(|choice| choice.value == method))
                .find_map(|kind| {
                    let suffix = Some(kind.keyword()).filter(|suffix| !suffix.is_empty())?;
                    Some((method.strip_suffix(suffix)?.to_owned(), kind))
                })
                .unwrap_or((method, DispersionKind::Off));

            params.dispersion = dispersion;
            match METHODS.iter().find(|choice| choice.value == method) {
                Some(choice) => {
                    params.method = choice.value.to_owned();
                    params.method_custom.clear();
                }
                None => params.method_custom = method,
            }
        }
        if let Some(basis) = value("--basis") {
            params.basis = basis;
        }

        params.charge = parse(value("--charge")).unwrap_or(0);
        params.multiplicity = parse(value("--multiplicity")).unwrap_or(1);
        params.grid = parse(value("--grid"));
        params.integrals = IntegralBackend::ALL
            .iter()
            .copied()
            .find(|backend| !backend.keyword().is_empty() && has(backend.keyword()))
            .unwrap_or_default();
        params.cosx = has("--cosx");
        params.x2c = has("--x2c");
        params.ri_mp2 = has("--ri-mp2");
        params.all_electron = has("--all-electron");
        params.symmetry_number = parse(value("--symmetry-number")).unwrap_or(1);

        let solvation = HartreeSolvation::ALL
            .iter()
            .copied()
            .find(|model| !model.keyword().is_empty() && has(model.keyword()));
        if let Some(model) = solvation {
            params.solvation = model;
            params.solvent = value(model.keyword()).unwrap_or_default();
        }

        params
    }

    /// The CLI commands and the geometry, with rows past `max_atoms` left out.
    pub fn preview(&self, title: &str, max_atoms: usize) -> String {
        format!(
            "# Equivalent hartree CLI command\n{}\n\n# {GEOMETRY}\n{}",
            self.commands().join("\n"),
            xtb_qc::xyz(&self.geometry, title, max_atoms),
        )
    }

    /// Problems Hartree would reject, or that make for a poor run. `elements`: the geometry's.
    pub fn warnings(&self, elements: &[Option<Element>]) -> Vec<String> {
        let mut warnings = Vec::new();
        let kind = self.kind();
        let method = self.method();
        let electrons = elements
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .and_then(electron_count)
            .map(|electrons| electrons - self.charge as i64);

        if let Some(electrons) = electrons {
            let unpaired = self.multiplicity as i64 - 1;
            if electrons <= 0 {
                warnings.push("The charge leaves no electrons.".to_owned());
            } else if electrons % 2 != unpaired % 2 || unpaired > electrons {
                warnings.push(format!(
                    "{electrons} electrons is incompatible with multiplicity {}.",
                    self.multiplicity
                ));
            }
        }

        if let Err(error) = self.resolve() {
            warnings.push(error);
        }

        let closed_shell = matches!(
            method.as_str(),
            "rhf"
                | "ccsd"
                | "ccsd(t)"
                | "ccsdt"
                | "b2plyp"
                | "revdsd-pbep86"
                | "pwpb95"
                | "wb97m(2)"
        );
        if closed_shell && self.multiplicity != 1 {
            warnings.push("This method needs a closed-shell singlet.".to_owned());
        }

        let single_point_only = kind == MethodKind::Correlated
            || matches!(
                method.as_str(),
                "b97m-v"
                    | "wb97x-v"
                    | "wb97m-v"
                    | "b2plyp"
                    | "revdsd-pbep86"
                    | "pwpb95"
                    | "wb97m(2)"
            );
        if single_point_only && !self.single_point() {
            warnings.push("This method runs single points only.".to_owned());
        }
        if method == "rohf" && self.task.frequencies() {
            warnings.push("ROHF has no frequencies.".to_owned());
        }

        if self.solvation != self.solvation() {
            warnings.push(format!(
                "{} isn't available for this task; it runs in the gas phase.",
                self.solvation.label()
            ));
        } else if matches!(
            self.solvation,
            HartreeSolvation::Cpcm | HartreeSolvation::Smd
        ) && elements
            .iter()
            .any(|element| element.is_some_and(|e| e.atomic_number() > 18))
        {
            warnings.push(format!("{} covers H–Ar only.", self.solvation.label()));
        }

        if kind == MethodKind::Correlated && elements.len() > 20 {
            warnings
                .push("Large for MP2 or coupled cluster in-core. Expect a long run.".to_owned());
        }

        warnings
    }
}

// ---------------------------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------------------------

/// One Hartree run, ready to start.
pub struct HartreeJob {
    params: HartreeParams,
    xyz: String,
    target: Option<MolTarget>,
    pub(crate) inputs: crate::project::qc::Inputs,
    /// For the computation status display.
    pub activity: String,
    /// Saved in the run folder, to restore the form.
    pub form: Option<Value>,
}

impl HartreeJob {
    /// `target`: the molecule the geometry came from, if it still matches it.
    pub fn new(params: &HartreeParams, title: &str, target: Option<MolTarget>) -> io::Result<Self> {
        if xtb_qc::geometry_rows(&params.geometry).next().is_none() {
            return Err(io::Error::other("Enter a geometry."));
        }
        if let Some(error) = xtb_qc::geometry_error(&params.geometry) {
            return Err(io::Error::other(error));
        }

        let resolved = params.resolve().map_err(io::Error::other)?;
        let job = Self {
            params: params.clone(),
            xyz: xtb_qc::xyz(&params.geometry, title, usize::MAX),
            target,
            inputs: Default::default(),
            activity: format!("{} of {title}", resolved.label),
            form: runs::params_form(params, title),
        };
        job.molecule()?;

        Ok(job)
    }

    fn molecule(&self) -> io::Result<Molecule> {
        let molecule = Molecule::from_xyz(&self.xyz)
            .map_err(|error| io::Error::other(format!("Invalid geometry: {error}")))?
            .with_charge(self.params.charge)
            .with_multiplicity(self.params.multiplicity);
        molecule
            .validate()
            .map_err(|error| io::Error::other(error.to_string()))?;

        Ok(molecule)
    }
}

/// The run log, and the status note.
struct Progress<'a> {
    log: File,
    control: &'a RunControl,
}

impl Progress<'_> {
    fn line(&mut self, text: impl AsRef<str>) {
        let _ = writeln!(self.log, "{}", text.as_ref());
        let _ = self.log.flush();
    }
}

/// Run Hartree to completion, keeping its files. Blocking; call it from a worker thread.
pub fn run(job: HartreeJob, control: &RunControl) -> io::Result<AdapterResult> {
    let directory = create_results_dir("hartree")?;
    control.set_directory(&directory);
    runs::save_form(&directory, job.form.as_ref());
    crate::project::qc::save(&directory, GEOMETRY, &job.inputs)?;
    fs::write(directory.join(GEOMETRY), &job.xyz)?;

    let mut progress = Progress {
        log: File::create(directory.join(OUTPUT))?,
        control,
    };
    progress.line(format!(
        "Hartree {}, in Molchanica\nCPU threads: {}\nMemory limit: {:.1} GiB\n\nEquivalent CLI:\n{}",
        hartree::VERSION,
        job.params.threads.max(1),
        job.params.memory_budget() as f64 / 1024_f64.powi(3),
        job.params.commands().join("\n"),
    ));

    let mut details = match compute(&job, &directory, &mut progress) {
        Ok(details) => details,
        Err(error) => {
            progress.line(format!("\nError: {error}"));
            if error.kind() == io::ErrorKind::Interrupted {
                return Err(error);
            }

            return Err(io::Error::other(format!(
                "{error}\nRun files: {}",
                directory.display()
            )));
        }
    };
    drop(progress);

    let mut files = Vec::new();
    collect_files(&directory, &mut files)?;
    files.retain(|path| runs::is_output(path));
    files.sort();

    details["tool_slug"] = json!("hartree");
    details["input_mode"] = json!("parameters");
    details["run_log_dir"] = json!(directory);
    details["output_files"] = json!(files);
    details["input_geometry"] = json!(directory.join(GEOMETRY));
    if let Some(target) = &job.target {
        details["molecule"] = target.to_json();
    }

    fs::write(
        directory.join("result.json"),
        serde_json::to_vec_pretty(&json!({ "result": details }))?,
    )?;

    Ok(AdapterResult {
        archive: directory.join("raw-results.zip"),
        directory,
        files,
        details,
    })
}

/// Run one job on its own thread, so an abort returns at once. Hartree can't be interrupted: an
/// aborted job finishes in the background, and its result is dropped.
fn solve(job: Job, stage: Stage, progress: &mut Progress) -> io::Result<JobResult> {
    let start = Instant::now();
    progress.line(format!("\n== {} ==", stage.note()));

    let handle = thread::Builder::new()
        .name("hartree".into())
        .spawn(move || job.run())?;
    while !handle.is_finished() {
        if progress.control.is_abort_requested() {
            progress.line("Aborted. The calculation finishes in the background, unused.");
            return Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"));
        }

        progress.control.set_note(format!(
            "{} · {:.0} s",
            stage.note(),
            start.elapsed().as_secs_f64()
        ));
        thread::sleep(Duration::from_millis(100));
    }

    let result = handle.join().map_err(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_default();

        io::Error::other(format!("Hartree stopped unexpectedly. {message}"))
    })?;
    let result = result.map_err(io::Error::other)?;
    progress.line(format!(
        "Finished in {:.1} s ({} backend: {})",
        start.elapsed().as_secs_f64(),
        result.resolved_backend,
        result.backend_selection_reason
    ));

    Ok(result)
}

/// The calculation, and its analysis, as the run details.
fn compute(job: &HartreeJob, directory: &Path, progress: &mut Progress) -> io::Result<Value> {
    let params = &job.params;
    let resolved = params.resolve().map_err(io::Error::other)?;
    let mut molecule = job.molecule()?;
    let mut warnings = Vec::new();

    let solvation = params.solvation();
    let mut summary = json!({
        "task": params.task.label(),
        "method": resolved.label,
        "basis": resolved.basis_label,
        "charge": params.charge,
        "multiplicity": params.multiplicity,
    });
    if solvation != HartreeSolvation::Gas {
        summary["solvation"] = json!(format!("{} ({})", solvation.label(), params.solvent.trim()));
    }
    let mut details = json!({ "summary": summary });

    // A geometry stage first, for the tasks that move atoms.
    let geometry_stage = match params.task {
        HartreeTask::Optimize | HartreeTask::OptFreq => Some(Stage::Optimize),
        HartreeTask::TransitionState => Some(Stage::TransitionState),
        _ => None,
    };
    let mut last = None;
    if let Some(stage) = geometry_stage {
        let result = solve(
            params.job(&resolved, molecule.clone(), stage),
            stage,
            progress,
        )?;

        let positions = if let Some(opt) = &result.optimized_geometry {
            if let Some(first) = opt.history.first() {
                details["initial_energy_hartree"] = json!(first.energy);
            }
            write_steps(progress, &opt.history);
            details["optimization_steps"] = json!(opt.iterations);
            if !opt.converged {
                warnings.push(format!(
                    "The optimization didn't converge in {} steps; the geometry is the last one.",
                    opt.iterations
                ));
            }
            opt.positions.clone()
        } else if let Some(ts) = &result.transition_state {
            write_steps(progress, &ts.history);
            details["optimization_steps"] = json!(ts.iterations);
            if let Some(frequency) = ts
                .verification
                .as_ref()
                .and_then(|verification| verification.imaginary_frequency_cm1)
            {
                details["ts_imaginary_cm1"] = json!(frequency);
                progress.line(format!("Imaginary frequency: {frequency:.2}i cm^-1"));
            }
            if !ts.converged() {
                let reason = ts.diagnostic.as_deref().unwrap_or_default();
                warnings.push(format!(
                    "No verified transition state ({:?}). {reason}",
                    ts.status
                ));
            }
            ts.positions.clone()
        } else {
            return Err(io::Error::other("Hartree returned no geometry."));
        };

        molecule = moved(&molecule, &positions);
        let path = directory.join(FINAL_GEOMETRY);
        fs::write(&path, molecule_xyz(&molecule, "Hartree final geometry"))?;
        details["final_geometry"] = json!(path);
        last = Some(result);
    }

    // Then the energy, or frequencies, at the final geometry.
    let follow_up = match params.task {
        HartreeTask::SinglePoint => Some(Stage::Single),
        HartreeTask::Frequencies | HartreeTask::OptFreq => Some(Stage::Frequencies),
        HartreeTask::Optimize | HartreeTask::TransitionState => None,
    };
    if let Some(stage) = follow_up {
        last = Some(solve(
            params.job(&resolved, molecule.clone(), stage),
            stage,
            progress,
        )?);
    }
    let Some(result) = last else {
        return Err(io::Error::other("Nothing was run."));
    };

    details["moves_atoms"] = json!(params.task.moves_atoms());
    if !params.task.moves_atoms() {
        details["final_geometry"] = json!(directory.join(GEOMETRY));
    }

    report(&result, &mut details, &mut warnings, progress);

    for note in &result.method_warnings {
        progress.line(format!("Note: {note}"));
    }
    if !result.method_warnings.is_empty() {
        details["method_notes"] = json!(result.method_warnings);
    }
    if !warnings.is_empty() {
        for warning in &warnings {
            progress.line(format!("Warning: {warning}"));
        }
        details["warnings"] = json!(warnings);
    }

    Ok(details)
}

/// Energies, orbitals, and frequencies, into the details and the log.
fn report(
    result: &JobResult,
    details: &mut Value,
    warnings: &mut Vec<String>,
    progress: &mut Progress,
) {
    let scf = &result.scf;
    let energy = result.best_energy();

    write_scf(progress, scf);
    if !scf.converged {
        warnings.push(format!(
            "The SCF didn't converge in {} iterations; these results aren't reliable.",
            scf.iterations
        ));
    }
    if let Some(post) = &result.post_hf
        && !post.converged()
    {
        warnings.push("The correlation treatment didn't converge.".to_owned());
    }
    if let Some(downgrade) = &result.backend_downgrade {
        warnings.push(format!(
            "Switched from the {} to the {} backend to fit the memory limit.",
            downgrade.from, downgrade.to
        ));
    }

    details["energy_hartree"] = json!(energy);
    details["scf_energy_hartree"] = json!(scf.energy);
    details["nuclear_repulsion_hartree"] = json!(scf.nuclear_repulsion);
    details["scf_iterations"] = json!(scf.iterations);
    details["converged"] = json!(result.converged());
    details["basis_functions"] = json!(scf.n_basis);
    details["backend"] = json!(result.resolved_backend.to_string());
    if scf.reference != Reference::Rhf {
        details["s_squared"] = json!(scf.spin_squared);
    }

    let mut terms = vec![("SCF energy", scf.energy)];
    if let Some(post) = &result.post_hf {
        terms.push(("Correlation energy", post.total_energy() - scf.energy));
        details["correlation_hartree"] = json!(post.total_energy() - scf.energy);
        details["frozen_orbitals"] = json!(post.n_frozen());
    }
    if let Some(dh) = &result.double_hybrid {
        terms.push(("PT2 correlation", dh.pt2_energy()));
        details["correlation_hartree"] = json!(dh.pt2_energy());
    }
    for (label, key, value) in [
        ("Dispersion", "dispersion_hartree", result.dispersion_energy),
        ("gCP", "gcp_hartree", result.gcp_energy),
        ("SRB", "srb_hartree", result.srb_energy),
        ("VV10", "vv10_hartree", result.vv10_energy),
    ] {
        if let Some(value) = value {
            terms.push((label, value));
            details[key] = json!(value);
        }
    }
    if let Some(solvation) = scf.solvation_energy {
        details["solvation_hartree"] = json!(solvation);
    }
    if let Some(smd) = &result.smd {
        details["solvation_hartree"] = json!(smd.dg_solv);
    }
    if let Some(gbsa) = &result.gbsa {
        details["solvation_hartree"] = json!(gbsa.g_solv);
    }
    if let Some(dft) = &result.dft {
        details["grid_level"] = json!(dft.grid_level);
        details["grid_points"] = json!(dft.n_grid_points);
    }

    progress.line("");
    for (label, value) in terms {
        progress.line(format!("{label:<22}{value:>22.12} E_h"));
    }
    progress.line(format!("{:<22}{energy:>22.12} E_h", "Final energy"));

    let channels = channels(scf);
    if let Some((homo, lumo)) = frontier_orbitals(&channels) {
        details["homo_ev"] = json!(homo);
        details["lumo_ev"] = json!(lumo);
    }
    details["orbital_energies"] = orbital_energies(&channels);

    if let Some(frequencies) = &result.frequencies {
        let thermo = &frequencies.thermochemistry;
        details["enthalpy_hartree"] = json!(thermo.enthalpy);
        details["gibbs_hartree"] = json!(thermo.gibbs_qrrho);
        details["zpe_hartree"] = json!(thermo.zpe);

        // Translations and rotations, projected out, are the ones nearest zero.
        let mut all = frequencies.frequencies.frequencies_cm1.clone();
        let external = if thermo.is_linear { 5 } else { 6 };
        let mut by_size: Vec<usize> = (0..all.len()).collect();
        by_size.sort_by(|&a, &b| all[a].abs().total_cmp(&all[b].abs()));
        for &i in by_size.iter().take(external.min(all.len())) {
            all[i] = f64::NAN;
        }
        let modes: Vec<Value> = all
            .iter()
            .filter(|frequency| !frequency.is_nan())
            .enumerate()
            .map(|(i, &frequency)| {
                json!({
                    "mode": i + 1,
                    "frequency_cm1": frequency,
                    "imaginary": frequency < 0.,
                })
            })
            .collect();

        progress.line(format!(
            "\nFrequencies (cm^-1): {}",
            all.iter()
                .filter(|frequency| !frequency.is_nan())
                .map(|frequency| format!("{frequency:.1}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        progress.line(format!(
            "ZPE {:.8} E_h · H(298 K) {:.10} E_h · G(298 K, quasi-RRHO) {:.10} E_h",
            thermo.zpe, thermo.enthalpy, thermo.gibbs_qrrho
        ));
        details["vibrational_modes"] = json!(modes);
    }
}

/// `molecule`, with its atoms at `positions`, in bohr.
fn moved(molecule: &Molecule, positions: &[[f64; 3]]) -> Molecule {
    let atoms = molecule
        .atoms
        .iter()
        .zip(positions)
        .map(|(atom, &position)| Atom::new(atom.element, position))
        .collect();

    Molecule::new(atoms, molecule.charge, molecule.multiplicity)
}

fn molecule_xyz(molecule: &Molecule, title: &str) -> String {
    let mut text = format!("{}\n{title}\n", molecule.len());
    for atom in &molecule.atoms {
        let [x, y, z] = atom.position.map(|v| v * BOHR_TO_ANGSTROM);
        text.push_str(&format!(
            "{:<2} {x:>14.8} {y:>14.8} {z:>14.8}\n",
            atom.element.symbol()
        ));
    }

    text
}

fn write_scf(progress: &mut Progress, scf: &ScfResult) {
    progress.line(format!(
        "\n{:>5}  {:>22}  {:>12}",
        "Iter", "Energy (E_h)", "Error"
    ));
    for step in &scf.history {
        progress.line(format!(
            "{:>5}  {:>22.12}  {:>12.3e}",
            step.iteration, step.energy, step.error_norm
        ));
    }

    let state = if scf.converged {
        "converged"
    } else {
        "didn't converge"
    };
    progress.line(format!(
        "SCF {state} in {} iterations. {} basis functions.",
        scf.iterations, scf.n_basis
    ));
}

fn write_steps(progress: &mut Progress, steps: &[hartree::opt::OptStep]) {
    progress.line(format!(
        "\n{:>5}  {:>20}  {:>10}  {:>10}",
        "Step", "Energy (E_h)", "Max force", "Max step"
    ));
    for step in steps {
        progress.line(format!(
            "{:>5}  {:>20.10}  {:>10.2e}  {:>10.2e}",
            step.iteration, step.energy, step.max_force, step.max_disp
        ));
    }
}

/// One set of orbital energies: all of a restricted reference's, or UHF's α or β.
struct Channel<'a> {
    spin: &'static str,
    energies: &'a [f64],
    /// Electrons in each orbital, by index; 0 past the end.
    occupations: Vec<f64>,
}

fn channels(scf: &ScfResult) -> Vec<Channel<'_>> {
    let occupied = |count: usize, per: f64| vec![per; count];

    match scf.reference {
        Reference::Rhf => vec![Channel {
            spin: "",
            energies: &scf.orbital_energies_alpha,
            occupations: occupied(scf.n_alpha, 2.),
        }],
        Reference::Rohf => {
            let mut occupations = occupied(scf.n_beta, 2.);
            occupations.resize(scf.n_alpha.max(scf.n_beta), 1.);

            vec![Channel {
                spin: "",
                energies: &scf.orbital_energies_alpha,
                occupations,
            }]
        }
        Reference::Uhf => vec![
            Channel {
                spin: "α",
                energies: &scf.orbital_energies_alpha,
                occupations: occupied(scf.n_alpha, 1.),
            },
            Channel {
                spin: "β",
                energies: &scf.orbital_energies_beta,
                occupations: occupied(scf.n_beta, 1.),
            },
        ],
    }
}

/// HOMO and LUMO energies in eV, over both spins.
fn frontier_orbitals(channels: &[Channel]) -> Option<(f64, f64)> {
    let homo = channels
        .iter()
        .filter_map(|channel| {
            let index = channel.occupations.len().checked_sub(1)?;
            channel.energies.get(index).copied()
        })
        .reduce(f64::max)?;
    let lumo = channels
        .iter()
        .filter_map(|channel| channel.energies.get(channel.occupations.len()).copied())
        .reduce(f64::min)?;

    Some((homo * HARTREE_TO_EV, lumo * HARTREE_TO_EV))
}

fn orbital_energies(channels: &[Channel]) -> Value {
    let orbitals: Vec<Value> = channels
        .iter()
        .flat_map(|channel| {
            channel
                .energies
                .iter()
                .enumerate()
                .map(move |(i, &energy)| {
                    json!({
                        "index": i + 1,
                        "spin": channel.spin,
                        "occupation": channel.occupations.get(i).copied().unwrap_or_default(),
                        "energy_hartree": energy,
                    })
                })
        })
        .collect();

    Value::Array(orbitals)
}
