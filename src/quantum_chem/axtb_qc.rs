//! GFN2-xTB and g-xTB in-process, through axtb and axtb-gxtb: Rust ports of xtb and g-xTB that
//! reproduce their numbers. No xTB or g-xTB install. Results go in a kept run folder, as xTB's do.
//! The UI is in `ui::popup::quantum_chem::axtb`.
//!
//! axtb has no input format, so there's only "Set parameters here"; the equivalent xtb command is
//! shown and logged. axtb has no geometry optimizer, so Hartree's (RFO in redundant internal
//! coordinates) drives it. g-xTB has no implicit solvent; GFN2-xTB's solvation energy is added to
//! it.

use std::{
    fmt::Write as _,
    fs::{self, File},
    io::{self, Write as _},
    path::Path,
    thread,
    time::{Duration, Instant},
};

use axtb::{
    Calculator, Hamiltonian, HessianOptions, Method, Options, ReferenceState, SolvationModel,
    SolvationSpec,
    method::{ScfSettings, SinglePoint, TermKind, Want},
    molden::{MoldenFunctions, ToMolden},
    units::{AATOAU, AUTOAA, HARTREE_TO_EV},
    vibrations::{self, ThermoOptions, VibAnalysis, VibOptions},
};
use hartree::{
    core::{Atom, Element as HartreeElement, units::AU_DIPOLE_TO_DEBYE},
    opt::{self, OptError, OptOptions, OptResult, OptStep},
};
use na_seq::Element;
use serde_json::{Value, json};

use crate::{
    external_tools::{RunControl, shared_adapter::AdapterResult},
    quantum_chem::{
        orca::{
            MolTarget, collect_files, create_results_dir, electron_count, keyword_enum, overridden,
        },
        runs,
        xtb_qc::{self, OptLevel, XtbMethod, XtbParams, XtbProgram, XtbSolvation, XtbTask},
    },
};

pub const DOCS: &str = "https://docs.rs/axtb/latest/axtb/";
pub const GXTB_DOCS: &str = "https://docs.rs/axtb-gxtb/latest/axtb_gxtb/";

const GEOMETRY: &str = "geometry.xyz";
const FINAL_GEOMETRY: &str = "final.xyz";
const OUTPUT: &str = "axtb.out";
const MOLDEN: &str = "orbitals.molden";

const CANCELLED: &str = "Run cancelled";

/// Wiberg bond orders below this aren't reported.
pub(super) const BOND_ORDER_THRESHOLD: f64 = 0.1;

/// GFN2-xTB's parameters end at radon.
const MAX_GFN2_ATOMIC_NUMBER: u8 = 86;
/// g-xTB's end at lawrencium.
const MAX_GXTB_ATOMIC_NUMBER: u8 = 103;

/// In cm⁻¹. An optimized geometry with a mode below this is a saddle: step off it and optimize
/// again. xTB's optimizer usually rolls off on its own, from its energy criterion; Hartree's has
/// none.
const SADDLE_FREQUENCY: f64 = -50.;
/// Bohr, along the unit normal mode.
const SADDLE_STEP: f64 = 0.5;
const MAX_SADDLE_ESCAPES: usize = 2;

keyword_enum! {
    /// What axtb computes. The keyword is the equivalent xtb flag.
    AxtbTask {
        #[default]
        SinglePoint => ("Single-point energy", "--sp", "Energy and properties at this geometry."),
        Optimize => ("Optimize geometry", "--opt", "Minimize the energy with respect to atom positions."),
        OptFreq => ("Optimize, then frequencies", "--ohess", "Optimize, then compute vibrational frequencies to confirm a minimum, and thermochemistry."),
        Frequencies => ("Vibrational frequencies", "--hess", "Harmonic frequencies from the analytic Hessian, IR intensities, and thermochemistry at 298.15 K. Use an optimized geometry."),
        Fukui => ("Fukui indices", "--vfukui", "Per-atom Fukui functions, from the charges with one electron more and one fewer: where the molecule is attacked by nucleophiles, electrophiles, and radicals."),
    }
}

keyword_enum! {
    /// The method. The keyword is its axtb name.
    AxtbMethod {
        #[default]
        Gfn2 => ("GFN2-xTB", "gfn2", "xTB's default. Multipole electrostatics and D4 dispersion. H–Rn."),
        Gxtb => ("g-xTB 2.0.1", "gxtb-v2.0.1", "The current g-xTB, as the g-xTB 2.0.1 program runs it. Approximates ωB97M-V/def2-TZVPPD, H–Lr. Costlier and more accurate than GFN2-xTB."),
        GxtbV11 => ("g-xTB v1.1", "gxtb-v1.1", "The preprint's g-xTB, as the g-xTB 1.1.0 program runs it. Numerical Hessians."),
    }
}

impl AxtbMethod {
    fn gxtb_version(self) -> Option<axtb_gxtb::Version> {
        match self {
            Self::Gfn2 => None,
            Self::Gxtb => Some(axtb_gxtb::Version::V2_0_1),
            Self::GxtbV11 => Some(axtb_gxtb::Version::V1_1),
        }
    }

    pub fn is_gxtb(self) -> bool {
        self.gxtb_version().is_some()
    }

    /// In K. g-xTB uses integer occupations.
    pub fn default_etemp(self) -> f32 {
        match self {
            Self::Gfn2 => 300.,
            _ => axtb_gxtb::calculator::ETEMP as f32,
        }
    }

    pub fn default_scc_iters(self) -> u32 {
        match self {
            Self::Gfn2 => 250,
            Self::Gxtb => axtb_gxtb::scf::MAX_ITER as u32,
            Self::GxtbV11 => axtb_gxtb::options::MAX_ITER_V1_1 as u32,
        }
    }

    fn max_atomic_number(self) -> u8 {
        match self {
            Self::Gfn2 => MAX_GFN2_ATOMIC_NUMBER,
            _ => MAX_GXTB_ATOMIC_NUMBER,
        }
    }
}

keyword_enum! {
    /// Numerical conventions.
    AxtbConventions {
        #[default]
        Axtb => ("axtb", "", "CODATA 2022 constants, with the bugs found in the reference programs fixed."),
        Program => ("Reference program", "", "Reproduces the reference program's numbers, quirks included: xtb 6.8.0 for GFN2-xTB; g-xTB 2.0.1 or 1.1.0 for g-xTB."),
    }
}

impl From<AxtbConventions> for axtb::Conventions {
    fn from(conventions: AxtbConventions) -> Self {
        match conventions {
            AxtbConventions::Axtb => Self::Axtb,
            AxtbConventions::Program => Self::Xtb,
        }
    }
}

impl From<AxtbConventions> for axtb_gxtb::Conventions {
    fn from(conventions: AxtbConventions) -> Self {
        match conventions {
            AxtbConventions::Axtb => Self::Axtb,
            AxtbConventions::Program => Self::Gxtb,
        }
    }
}

/// Everything "Set parameters here" sets.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AxtbParams {
    pub method: AxtbMethod,
    pub task: AxtbTask,
    pub opt_level: OptLevel,
    /// Maximum optimization steps. 0 for automatic.
    pub opt_cycles: u32,
    pub charge: i32,
    pub multiplicity: u32,
    pub solvation: XtbSolvation,
    pub solvent: String,
    pub solvent_custom: String,
    pub conventions: AxtbConventions,
    /// In K. Smears orbital occupations; raise it for SCCs that don't converge.
    pub electronic_temp: f32,
    /// Lower is tighter.
    pub accuracy: f32,
    pub max_scc_iters: u32,
    /// Set from the saved prefs, or the cores, when the quantum chemistry window first opens.
    pub threads: u32,
    pub molden: bool,
    /// Rows of element, then x, y, z in Å.
    pub geometry: String,
}

impl Default for AxtbParams {
    fn default() -> Self {
        Self {
            method: AxtbMethod::default(),
            task: AxtbTask::default(),
            opt_level: OptLevel::default(),
            opt_cycles: 0,
            charge: 0,
            multiplicity: 1,
            solvation: XtbSolvation::default(),
            solvent: "water".to_owned(),
            solvent_custom: String::new(),
            conventions: AxtbConventions::default(),
            electronic_temp: 300.,
            accuracy: 1.,
            max_scc_iters: 250,
            threads: 1,
            molden: true,
            geometry: String::new(),
        }
    }
}

impl AxtbParams {
    /// Change the method, moving settings left at the old one's defaults to the new one's.
    pub fn set_method(&mut self, method: AxtbMethod) {
        if self.electronic_temp == self.method.default_etemp() {
            self.electronic_temp = method.default_etemp();
        }
        if self.max_scc_iters == self.method.default_scc_iters() {
            self.max_scc_iters = method.default_scc_iters();
        }

        self.method = method;
    }

    pub fn solvent(&self) -> &str {
        overridden(&self.solvent, &self.solvent_custom)
    }

    pub fn optimizes(&self) -> bool {
        matches!(self.task, AxtbTask::Optimize | AxtbTask::OptFreq)
    }

    fn frequencies(&self) -> bool {
        matches!(self.task, AxtbTask::Frequencies | AxtbTask::OptFreq)
    }

    /// Why the geometry can't be written as XYZ, if it can't.
    pub fn geometry_error(&self) -> Option<String> {
        xtb_qc::geometry_error(&self.geometry)
    }

    /// The same calculation as GFN2-xTB parameters, for the equivalent command and its checks.
    /// With g-xTB, the GFN2-xTB that adds the solvation.
    fn as_xtb(&self) -> XtbParams {
        XtbParams {
            program: XtbProgram::Xtb,
            method: XtbMethod::Gfn2,
            task: match self.task {
                AxtbTask::SinglePoint => XtbTask::SinglePoint,
                AxtbTask::Optimize => XtbTask::Optimize,
                AxtbTask::OptFreq => XtbTask::OptFreq,
                AxtbTask::Frequencies => XtbTask::Frequencies,
                AxtbTask::Fukui => XtbTask::Fukui,
            },
            opt_level: self.opt_level,
            opt_cycles: self.opt_cycles,
            charge: self.charge,
            multiplicity: self.multiplicity,
            solvation: self.solvation,
            solvent: self.solvent.clone(),
            solvent_custom: self.solvent_custom.clone(),
            electronic_temp: self.electronic_temp,
            accuracy: self.accuracy,
            max_scc_iters: self.max_scc_iters,
            threads: self.threads,
            molden: self.molden,
            ..Default::default()
        }
    }

    /// The xtb command that runs the same calculation, if one does: xTB's for GFN2-xTB, g-xTB's
    /// for g-xTB 2.0.1, in the gas phase. Its numbers match with the reference program's
    /// conventions.
    pub fn command(&self) -> Option<String> {
        let mut params = self.as_xtb();
        match self.method {
            AxtbMethod::Gfn2 => {}
            AxtbMethod::Gxtb => {
                params.program = XtbProgram::Gxtb;
                params.method = XtbMethod::Gxtb;
                params.solvation = XtbSolvation::None;
            }
            AxtbMethod::GxtbV11 => return None,
        }

        let args: Vec<String> = params
            .args()
            .into_iter()
            .filter(|arg| arg != "--json")
            .collect();

        Some(format!("xtb {}", args.join(" ")))
    }

    /// How g-xTB is solvated, where it is.
    fn solvation_note(&self) -> Option<String> {
        if !self.method.is_gxtb() || self.solvation == XtbSolvation::None {
            return None;
        }

        let model = format!("{} ({})", self.solvation.label(), self.solvent().trim());
        Some(format!(
            "Solvation: g-xTB has none, so GFN2-xTB's is added at each step: \
             E(GFN2-xTB, {model}) − E(GFN2-xTB)."
        ))
    }

    /// What the run log and preview say about the equivalent program run.
    fn equivalent(&self) -> String {
        let mut text = match self.command() {
            Some(command) => format!("Equivalent xtb command:\n{command}"),
            None => "No xtb build runs g-xTB v1.1; the g-xTB 1.1.0 program does.".to_owned(),
        };
        if let Some(note) = self.solvation_note() {
            text.push('\n');
            text.push_str(&note);
        }

        text
    }

    /// The equivalent xtb command and the geometry, with rows past `max_atoms` left out.
    pub fn preview(&self, title: &str, max_atoms: usize) -> String {
        let equivalent: String = self
            .equivalent()
            .lines()
            .map(|line| format!("# {line}\n"))
            .collect();

        format!(
            "{equivalent}\n# {GEOMETRY}\n{}",
            xtb_qc::xyz(&self.geometry, title, max_atoms),
        )
    }

    /// Problems axtb would reject, or that make for a poor run. `elements`: the geometry's.
    pub fn warnings(&self, elements: &[Option<Element>]) -> Vec<String> {
        let electrons = elements
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .and_then(electron_count);
        let mut warnings = self.as_xtb().warnings(electrons);

        let max_z = |max| {
            elements
                .iter()
                .flatten()
                .any(|element| element.atomic_number() > max)
        };
        if max_z(self.method.max_atomic_number()) {
            warnings.push(match self.method {
                AxtbMethod::Gfn2 => "GFN2-xTB has parameters for H–Rn only.".to_owned(),
                _ => "g-xTB has parameters for H–Lr only.".to_owned(),
            });
        } else if self.solvation_note().is_some() && max_z(MAX_GFN2_ATOMIC_NUMBER) {
            warnings
                .push("Solvation uses GFN2-xTB, which has parameters for H–Rn only.".to_owned());
        }
        if !xtb_qc::GFN_SOLVATIONS.contains(&self.solvation) {
            warnings.push(format!("axtb has no {} solvation.", self.solvation.label()));
        }

        warnings
    }
}

/// Hartree's convergence criteria for an xTB level. xTB's threshold is on the gradient's norm, so
/// it bounds the RMS force at threshold / √(3N). Displacements use Gaussian's, scaled with it.
fn opt_options(level: OptLevel, cycles: u32, atoms: usize) -> OptOptions {
    let gradient = match level {
        OptLevel::Crude => 1e-2,
        OptLevel::Sloppy => 6e-3,
        OptLevel::Loose => 4e-3,
        OptLevel::Lax => 2.5e-3,
        OptLevel::Normal => 1e-3,
        OptLevel::Tight => 8e-4,
        OptLevel::VeryTight => 2e-4,
        OptLevel::Extreme => 5e-5,
    };

    OptOptions {
        max_iter: if cycles > 0 {
            cycles as usize
        } else {
            (3 * atoms).max(200)
        },
        max_force: gradient,
        rms_force: gradient / ((3 * atoms.max(1)) as f64).sqrt(),
        max_disp: gradient * 1.8,
        rms_disp: gradient * 1.2,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------------------------

/// One axtb run, ready to start.
pub struct AxtbJob {
    params: AxtbParams,
    xyz: String,
    symbols: Vec<String>,
    numbers: Vec<usize>,
    /// Bohr.
    positions: Vec<[f64; 3]>,
    target: Option<MolTarget>,
    /// For the computation status display.
    pub activity: String,
    /// Saved in the run folder, to restore the form.
    pub form: Option<Value>,
}

impl AxtbJob {
    /// `target`: the molecule the geometry came from, if it still matches it.
    pub fn new(params: &AxtbParams, title: &str, target: Option<MolTarget>) -> io::Result<Self> {
        if xtb_qc::geometry_rows(&params.geometry).next().is_none() {
            return Err(io::Error::other("Enter a geometry."));
        }
        if let Some(error) = params.geometry_error() {
            return Err(io::Error::other(error));
        }

        let mut symbols = Vec::new();
        let mut numbers = Vec::new();
        let mut positions = Vec::new();
        for row in xtb_qc::geometry_rows(&params.geometry) {
            let words: Vec<&str> = row.split_whitespace().collect();
            let letters: String = words[0]
                .chars()
                .take_while(char::is_ascii_alphabetic)
                .collect();
            let element = Element::from_letter(&letters)
                .map_err(|_| io::Error::other(format!("Unknown element \"{}\".", words[0])))?;
            let coord = |i: usize| words[i].parse::<f64>().unwrap_or_default() * AATOAU;

            symbols.push(element.to_letter());
            numbers.push(element.atomic_number() as usize);
            positions.push([coord(1), coord(2), coord(3)]);
        }

        Ok(Self {
            params: params.clone(),
            xyz: xtb_qc::xyz(&params.geometry, title, usize::MAX),
            symbols,
            numbers,
            positions,
            target,
            activity: format!("{} of {title}", params.task.label().to_lowercase()),
            form: runs::params_form(params, title),
        })
    }

    /// GFN2-xTB, g-xTB, or g-xTB with GFN2-xTB's solvation energy added.
    fn calculator(&self, charge: i32, uhf: usize) -> io::Result<Box<dyn Method>> {
        let params = &self.params;
        let model = match params.solvation {
            XtbSolvation::None => None,
            XtbSolvation::Alpb => Some(SolvationModel::Alpb),
            XtbSolvation::Gbsa => Some(SolvationModel::Gbsa),
            other => {
                return Err(io::Error::other(format!(
                    "axtb has no {} solvation.",
                    other.label()
                )));
            }
        };
        let solvation = model.map(|model| SolvationSpec {
            model,
            solvent: params.solvent().trim().to_owned(),
            state: ReferenceState::Gsolv,
        });
        let scf = ScfSettings {
            accuracy: params.accuracy as f64,
            max_iter: Some(params.max_scc_iters.max(1) as usize),
            etemp: Some(params.electronic_temp as f64),
            restart: None,
        };
        let threads = params.threads.max(1) as usize;
        let (numbers, positions, charge) = (&self.numbers, &self.positions, charge as f64);

        let Some(version) = params.method.gxtb_version() else {
            let options = Options {
                scf,
                threads,
                conventions: params.conventions.into(),
                solvation,
                ..Options::default()
            };
            let calculator = Calculator::new(
                Hamiltonian::Gfn2,
                numbers,
                positions,
                charge,
                Some(uhf),
                options,
            );

            return Ok(Box::new(calculator.map_err(axtb_error)?));
        };

        let Some(solvation) = solvation else {
            let options = axtb_gxtb::Options {
                scf,
                conventions: params.conventions.into(),
                threads,
                ..Default::default()
            };
            let calculator =
                axtb_gxtb::Calculator::new(version, numbers, positions, charge, Some(uhf), options);

            return Ok(Box::new(calculator.map_err(axtb_error)?));
        };

        // Left at a default, each part keeps its own: g-xTB's, and GFN2-xTB's for the solvation.
        let method = params.method;
        let options = axtb_gxtb::CompositeOptions {
            version,
            solvation,
            scf: ScfSettings {
                etemp: scf
                    .etemp
                    .filter(|_| params.electronic_temp != method.default_etemp()),
                max_iter: scf
                    .max_iter
                    .filter(|_| params.max_scc_iters != method.default_scc_iters()),
                ..scf
            },
            threads,
            conventions: params.conventions.into(),
            ..Default::default()
        };
        let calculator =
            axtb_gxtb::CompositeCalculator::new(numbers, positions, charge, Some(uhf), options);

        Ok(Box::new(calculator.map_err(axtb_error)?))
    }

    /// For Hartree's optimizer, which builds internal coordinates from it.
    fn hartree_molecule(&self, positions: &[[f64; 3]]) -> io::Result<hartree::Molecule> {
        let atoms = self
            .numbers
            .iter()
            .zip(positions)
            .map(|(&z, &position)| {
                let element = HartreeElement::from_z(z as u32)
                    .map_err(|error| io::Error::other(error.to_string()))?;

                Ok(Atom::new(element, position))
            })
            .collect::<io::Result<Vec<_>>>()?;

        Ok(hartree::Molecule::new(
            atoms,
            self.params.charge,
            self.params.multiplicity,
        ))
    }
}

fn axtb_error(error: axtb::Error) -> io::Error {
    io::Error::other(error.to_string())
}

fn cancelled() -> io::Error {
    io::Error::new(io::ErrorKind::Interrupted, CANCELLED)
}

fn check(control: &RunControl) -> io::Result<()> {
    if control.is_abort_requested() {
        return Err(cancelled());
    }

    Ok(())
}

/// The run log.
struct Log(File);

impl Log {
    fn line(&mut self, text: impl AsRef<str>) {
        let _ = writeln!(self.0, "{}", text.as_ref());
        let _ = self.0.flush();
    }

    fn stage(&mut self, stage: &str, control: &RunControl) {
        self.line(format!("\n== {stage} =="));
        control.set_note(stage);
    }
}

/// Run axtb to completion, keeping its files. Blocking; call it from a worker thread.
pub fn run(job: AxtbJob, control: &RunControl) -> io::Result<AdapterResult> {
    run_in(job, control, create_results_dir("axtb")?)
}

pub(super) fn run_in(
    job: AxtbJob,
    control: &RunControl,
    directory: std::path::PathBuf,
) -> io::Result<AdapterResult> {
    control.set_directory(&directory);
    runs::save_form(&directory, job.form.as_ref());
    fs::write(directory.join(GEOMETRY), &job.xyz)?;

    let mut log = Log(File::create(directory.join(OUTPUT))?);
    log.line(format!(
        "axtb {}, in Molchanica\nConventions: {}\nCPU threads: {}\n\n{}",
        job.params.method.label(),
        job.params.conventions.label(),
        job.params.threads.max(1),
        job.params.equivalent(),
    ));

    // On its own thread, so an abort returns at once; the calculation stops at its next check.
    let target = job.target.clone();
    let worker = {
        let directory = directory.clone();
        let control = control.clone();
        thread::Builder::new().name("axtb".into()).spawn(move || {
            let start = Instant::now();
            let result = compute(&job, &directory, &control, &mut log);
            match &result {
                Ok(_) => log.line(format!(
                    "\nFinished in {:.1} s",
                    start.elapsed().as_secs_f64()
                )),
                Err(error) => log.line(format!("\nError: {error}")),
            }

            result
        })?
    };
    while !worker.is_finished() {
        if control.is_abort_requested() {
            return Err(cancelled());
        }
        thread::sleep(Duration::from_millis(100));
    }

    let mut details = match worker.join() {
        Ok(Ok(details)) => details,
        Ok(Err(error)) if error.kind() == io::ErrorKind::Interrupted => return Err(error),
        Ok(Err(error)) => {
            return Err(io::Error::other(format!(
                "{error}\nRun files: {}",
                directory.display()
            )));
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_default();

            return Err(io::Error::other(format!(
                "axtb stopped unexpectedly. {message}\nRun files: {}",
                directory.display()
            )));
        }
    };

    let mut files = Vec::new();
    collect_files(&directory, &mut files)?;
    files.retain(|path| runs::is_output(path));
    files.sort();

    details["tool_slug"] = json!("axtb");
    details["input_mode"] = json!("parameters");
    details["run_log_dir"] = json!(directory);
    details["output_files"] = json!(files);
    details["input_geometry"] = json!(directory.join(GEOMETRY));
    if let Some(target) = &target {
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

/// The potential energy surface, for Hartree's optimizer.
struct OptSurface<'a> {
    calculator: &'a mut dyn Method,
    control: &'a RunControl,
    /// The last evaluation's positions and gradient: the optimizer asks for the gradient after the
    /// energy at the same positions.
    last: Option<(Vec<[f64; 3]>, Vec<[f64; 3]>)>,
    evaluations: usize,
}

impl opt::Surface for OptSurface<'_> {
    fn energy(&mut self, positions: &[[f64; 3]]) -> Result<f64, OptError> {
        if self.control.is_abort_requested() {
            return Err(OptError::Evaluation(CANCELLED.into()));
        }

        self.evaluations += 1;
        self.control.set_note(format!(
            "Optimizing the geometry · evaluation {}",
            self.evaluations
        ));

        let sp = self
            .calculator
            .singlepoint(positions, &Want::GRADIENT)
            .map_err(|error| OptError::Evaluation(error.to_string()))?;
        let gradient = sp
            .gradient
            .ok_or_else(|| OptError::Evaluation("axtb returned no gradient".into()))?;
        self.last = Some((positions.to_vec(), gradient));

        Ok(sp.energy)
    }

    fn analytic_gradient(
        &mut self,
        positions: &[[f64; 3]],
    ) -> Option<Result<Vec<[f64; 3]>, OptError>> {
        if let Some((at, gradient)) = &self.last
            && at.as_slice() == positions
        {
            return Some(Ok(gradient.clone()));
        }

        Some(
            self.energy(positions)
                .map(|_| self.last.as_ref().unwrap().1.clone()),
        )
    }
}

/// The calculation, and its analysis, as the run details.
fn compute(
    job: &AxtbJob,
    directory: &Path,
    control: &RunControl,
    log: &mut Log,
) -> io::Result<Value> {
    let params = &job.params;
    let uhf = params.multiplicity.saturating_sub(1) as usize;
    let mut calculator = job.calculator(params.charge, uhf)?;
    let mut positions = job.positions.clone();
    let mut warnings = Vec::new();

    let mut summary = json!({
        "task": params.task.label(),
        "method": params.method.label(),
        "conventions": params.conventions.label(),
        "charge": params.charge,
        "multiplicity": params.multiplicity,
    });
    if params.solvation != XtbSolvation::None {
        summary["solvation"] = json!(format!(
            "{} ({})",
            params.solvation.label(),
            params.solvent().trim()
        ));
    }
    let mut details = json!({ "summary": summary, "moves_atoms": params.optimizes() });
    let mut analysis = None;

    if params.optimizes() {
        let mut steps = 0;
        let mut converged = false;
        for escape in 0..=MAX_SADDLE_ESCAPES {
            log.stage("Optimizing the geometry", control);
            let result = optimize(job, calculator.as_mut(), &positions, control)?;
            write_steps(log, &result.history);
            steps += result.iterations;
            converged = result.converged;
            positions = result.positions;

            if !params.frequencies() {
                break;
            }

            let vib = vib_analysis(job, calculator.as_mut(), &positions, control, log)?;
            let lowest = vib.frequencies.first().copied().unwrap_or_default();
            if lowest > SADDLE_FREQUENCY || escape == MAX_SADDLE_ESCAPES {
                analysis = Some(vib);
                break;
            }

            log.line(format!(
                "
Imaginary mode at {lowest:.0} cm^-1: stepping along it, then optimizing again."
            ));
            for (position, d) in positions.iter_mut().zip(&vib.normal_modes[0]) {
                for k in 0..3 {
                    position[k] += SADDLE_STEP * d[k];
                }
            }
        }

        details["optimization_steps"] = json!(steps);
        if !converged {
            warnings.push(format!(
                "The optimization didn't converge in {steps} steps; the final geometry is its last step."
            ));
        }

        let path = directory.join(FINAL_GEOMETRY);
        fs::write(
            &path,
            xyz_text(&job.symbols, &positions, "axtb final geometry"),
        )?;
        details["final_geometry"] = json!(path);
    } else {
        details["final_geometry"] = json!(directory.join(GEOMETRY));
    }

    check(control)?;
    log.stage("Single point", control);
    let want = Want {
        orbitals: params.molden,
        bond_orders: true,
        ..Want::ENERGY
    };
    let sp = calculator
        .singlepoint(&positions, &want)
        .map_err(axtb_error)?;
    report(
        &sp,
        &job.symbols,
        params.method,
        params.solvation != XtbSolvation::None,
        &mut details,
        log,
    );

    if let Some(orbitals) = sp.electronic.as_ref().and_then(|e| e.orbitals.as_ref()) {
        let title = format!("axtb {}", params.method.label());
        let text = orbitals
            .to_molden(MoldenFunctions::Spherical, &title)
            .map_err(axtb_error)?;
        fs::write(directory.join(MOLDEN), text)?;
    }

    if params.frequencies() {
        let analysis = match analysis {
            Some(analysis) => analysis,
            None => vib_analysis(job, calculator.as_mut(), &positions, control, log)?,
        };

        frequencies(&analysis, sp.energy, &mut details, log);
        if params.task == AxtbTask::OptFreq && analysis.n_imaginary > 0 {
            warnings.push(format!(
                "{} imaginary frequencies: this isn't a minimum.",
                analysis.n_imaginary
            ));
        }
    }

    if params.task == AxtbTask::Fukui {
        check(control)?;
        log.stage("Fukui indices", control);
        details["fukui"] = fukui(job, &positions, uhf, &sp.charges, log)?;
    }

    if !warnings.is_empty() {
        for warning in &warnings {
            log.line(format!("Warning: {warning}"));
        }
        details["warnings"] = json!(warnings);
    }

    Ok(details)
}

/// Hartree's optimizer on the axtb surface, from `positions`.
fn optimize(
    job: &AxtbJob,
    calculator: &mut dyn Method,
    positions: &[[f64; 3]],
    control: &RunControl,
) -> io::Result<OptResult> {
    let params = &job.params;
    let molecule = job.hartree_molecule(positions)?;
    let options = opt_options(params.opt_level, params.opt_cycles, job.numbers.len());
    let mut surface = OptSurface {
        calculator,
        control,
        last: None,
        evaluations: 0,
    };

    opt::optimize(&molecule, &mut surface, &options).map_err(|error| {
        if control.is_abort_requested() {
            cancelled()
        } else {
            io::Error::other(format!("The optimization failed: {error}"))
        }
    })
}

/// The Hessian, and the normal modes and thermochemistry from it.
fn vib_analysis(
    job: &AxtbJob,
    calculator: &mut dyn Method,
    positions: &[[f64; 3]],
    control: &RunControl,
    log: &mut Log,
) -> io::Result<VibAnalysis> {
    check(control)?;
    log.stage("Frequencies", control);

    let hessian = calculator
        .hessian(positions, &HessianOptions::default())
        .map_err(axtb_error)?;

    vibrations::analyze(
        &job.numbers,
        positions,
        &hessian.hessian,
        hessian.dipole_derivatives.as_deref(),
        &VibOptions {
            conventions: calculator.info().analysis.conventions,
            masses: None,
            thermo: Some(ThermoOptions::default()),
        },
    )
    .map_err(axtb_error)
}

/// Energies, orbitals, charges, and bond orders, into the details and the log.
fn report(
    sp: &SinglePoint,
    symbols: &[String],
    method: AxtbMethod,
    solvated: bool,
    details: &mut Value,
    log: &mut Log,
) {
    details["energy_hartree"] = json!(sp.energy);
    details["energy_terms"] = Value::Array(
        sp.terms
            .iter()
            .map(|term| {
                json!({
                    "name": term.name,
                    "value": term.value,
                    "subtotal": term.kind == TermKind::Subtotal,
                })
            })
            .collect(),
    );
    // g-xTB's is GFN2-xTB's, added.
    let solvation = sp
        .term("solvation")
        .or_else(|| sp.term("solvation_correction"));
    if solvated && let Some(solvation) = solvation {
        details["solvation_hartree"] = json!(solvation);
    }

    if let Some(scf) = sp.scf() {
        details["scf_iterations"] = json!(scf.iterations);
        log.line(format!(
            "SCF converged in {} iterations ({}).",
            scf.iterations,
            scf.mixer_used.unwrap_or(scf.start)
        ));
    }

    log.line("");
    for term in &sp.terms {
        log.line(format!("{:<22}{:>22.12} E_h", term.name, term.value));
    }
    log.line(format!("{:<22}{:>22.12} E_h", "Total energy", sp.energy));

    let [x, y, z] = sp.dipole;
    let dipole = (x * x + y * y + z * z).sqrt() * AU_DIPOLE_TO_DEBYE;
    details["dipole_debye"] = json!(dipole);
    log.line(format!("\nDipole moment: {dipole:.4} D"));

    if let Some(electronic) = &sp.electronic {
        details["electronic_temperature_k"] = json!(electronic.electronic_temperature);
        if let Some(gap) = electronic.homo_lumo_gap {
            log.line(format!("HOMO–LUMO gap: {:.4} eV", gap * HARTREE_TO_EV));
        }

        orbitals(&electronic.levels, details);

        if let Some(orders) = &electronic.bond_orders {
            let n = symbols.len();
            let mut pairs = Vec::new();
            log.line("\nWiberg bond orders");
            for i in 0..n {
                for j in i + 1..n {
                    let order = orders[i * n + j];
                    if order >= BOND_ORDER_THRESHOLD {
                        pairs.push(json!([i, j, order]));
                        log.line(format!(
                            "{}{}–{}{}: {order:.3}",
                            symbols[i],
                            i + 1,
                            symbols[j],
                            j + 1
                        ));
                    }
                }
            }
            details["wiberg_bond_orders"] = Value::Array(pairs);
        }
    }

    let mut charges = serde_json::Map::new();
    charges.insert(
        method.label().into(),
        json!({ "elements": symbols, "values": sp.charges }),
    );
    details["charges"] = Value::Object(charges);
    log.line(format!("\n{:>6}  {:>10}", "Atom", "Charge"));
    for (i, (symbol, charge)) in symbols.iter().zip(&sp.charges).enumerate() {
        log.line(format!(
            "{:>6}  {charge:>+10.5}",
            format!("{symbol}{}", i + 1)
        ));
    }
}

/// Orbital energies, and HOMO and LUMO energies in eV, over both spins. The HOMO is each channel's
/// highest orbital more than half occupied, as for xTB.
fn orbitals(levels: &[axtb::OrbitalLevels], details: &mut Value) {
    let spins: &[&str] = if levels.len() > 1 {
        &["α", "β"]
    } else {
        &[""]
    };

    let mut homo = None::<f64>;
    let mut lumo = None::<f64>;
    let mut all = Vec::new();
    for (channel, spin) in levels.iter().zip(spins) {
        let occupied = channel.occupations.iter().rposition(|&occ| occ > 0.5);
        if let Some(energy) = occupied.and_then(|i| channel.energies.get(i)) {
            homo = Some(homo.map_or(*energy, |h| h.max(*energy)));
        }
        if let Some(energy) = channel.energies.get(occupied.map_or(0, |i| i + 1)) {
            lumo = Some(lumo.map_or(*energy, |l| l.min(*energy)));
        }

        for (i, (energy, occupation)) in channel
            .energies
            .iter()
            .zip(&channel.occupations)
            .enumerate()
        {
            all.push(json!({
                "index": i + 1,
                "spin": spin,
                "occupation": occupation,
                "energy_hartree": energy,
            }));
        }
    }

    if let (Some(homo), Some(lumo)) = (homo, lumo) {
        details["homo_ev"] = json!(homo * HARTREE_TO_EV);
        details["lumo_ev"] = json!(lumo * HARTREE_TO_EV);
    }
    details["orbital_energies"] = Value::Array(all);
}

/// Vibrational modes and thermochemistry. `energy`: the electronic energy, in Eₕ.
fn frequencies(analysis: &VibAnalysis, energy: f64, details: &mut Value, log: &mut Log) {
    let modes: Vec<Value> = analysis
        .frequencies
        .iter()
        .enumerate()
        .map(|(i, &frequency)| {
            let mut mode = json!({
                "mode": i + 1,
                "frequency_cm1": frequency,
                "imaginary": frequency < 0.,
            });
            if let Some(intensity) = analysis.ir_intensities.as_ref().and_then(|ir| ir.get(i)) {
                mode["ir_intensity_km_mol"] = json!(intensity);
            }

            mode
        })
        .collect();
    details["vibrational_modes"] = Value::Array(modes);

    log.line(format!(
        "Frequencies (cm^-1): {}",
        analysis
            .frequencies
            .iter()
            .map(|frequency| format!("{frequency:.1}"))
            .collect::<Vec<_>>()
            .join(", ")
    ));

    if let Some(thermo) = &analysis.thermo {
        let point = thermo.last();
        details["zpe_hartree"] = json!(thermo.zpve);
        details["enthalpy_hartree"] = json!(energy + point.enthalpy);
        details["gibbs_hartree"] = json!(energy + point.g_rrho);
        details["point_group"] = json!(thermo.point_group);

        log.line(format!(
            "Point group {} · ZPE {:.8} E_h · H({:.2} K) {:.10} E_h · G(RRHO) {:.10} E_h",
            thermo.point_group,
            thermo.zpve,
            point.temperature,
            energy + point.enthalpy,
            energy + point.g_rrho,
        ));
    }
}

/// Fukui functions from the charges of the molecule with one electron more and one fewer, at the
/// same geometry: f⁺ = q(N) − q(N+1), f⁻ = q(N−1) − q(N), f⁰ their mean.
fn fukui(
    job: &AxtbJob,
    positions: &[[f64; 3]],
    uhf: usize,
    charges: &[f64],
    log: &mut Log,
) -> io::Result<Value> {
    // One electron more or fewer flips the parity of the unpaired ones.
    let uhf_ion = if uhf == 0 { 1 } else { uhf - 1 };
    let ion_charges = |charge: i32| -> io::Result<Vec<f64>> {
        let mut calculator = job.calculator(charge, uhf_ion)?;
        let sp = calculator
            .singlepoint(positions, &Want::ENERGY)
            .map_err(axtb_error)?;

        Ok(sp.charges)
    };
    let anion = ion_charges(job.params.charge - 1)?;
    let cation = ion_charges(job.params.charge + 1)?;

    let plus: Vec<f64> = charges.iter().zip(&anion).map(|(q, a)| q - a).collect();
    let minus: Vec<f64> = cation.iter().zip(charges).map(|(c, q)| c - q).collect();
    let zero: Vec<f64> = plus.iter().zip(&minus).map(|(p, m)| (p + m) / 2.).collect();

    log.line(format!(
        "{:>6}  {:>9}  {:>9}  {:>9}",
        "Atom", "f(+)", "f(-)", "f(0)"
    ));
    for (i, symbol) in job.symbols.iter().enumerate() {
        log.line(format!(
            "{:>6}  {:>9.5}  {:>9.5}  {:>9.5}",
            format!("{symbol}{}", i + 1),
            plus[i],
            minus[i],
            zero[i]
        ));
    }

    Ok(json!({
        "elements": job.symbols,
        "f_plus": plus,
        "f_minus": minus,
        "f_zero": zero,
    }))
}

fn write_steps(log: &mut Log, steps: &[OptStep]) {
    log.line(format!(
        "{:>5}  {:>20}  {:>10}  {:>10}",
        "Step", "Energy (E_h)", "Max force", "Max step"
    ));
    for step in steps {
        log.line(format!(
            "{:>5}  {:>20.10}  {:>10.2e}  {:>10.2e}",
            step.iteration, step.energy, step.max_force, step.max_disp
        ));
    }
}

/// `positions` in bohr, as an XYZ file in Å.
fn xyz_text(symbols: &[String], positions: &[[f64; 3]], title: &str) -> String {
    let mut text = format!("{}\n{title}\n", symbols.len());
    for (symbol, position) in symbols.iter().zip(positions) {
        let [x, y, z] = position.map(|v| v * AUTOAA);
        let _ = writeln!(text, "{symbol:<2} {x:>14.8} {y:>14.8} {z:>14.8}");
    }

    text
}
