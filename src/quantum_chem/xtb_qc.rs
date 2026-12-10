//! xTB quantum chemistry with the GFN-xTB methods: inputs built from parameters, runs in a kept
//! results folder, and reading results back. GFN-FF MD is in [`crate::quantum_chem::xtb`]; the UI is in
//! `ui::popup::quantum_chem::xtb`.
//!
//! Also runs g-xTB's release: a modified xtb build, run with `--gxtb`, which keeps (older)
//! GFNn-xTB methods.
//!
//! [xTB docs](https://xtb-docs.readthedocs.io/en/latest/)

use std::{env, fmt::Write as _, fs, io, path::Path, process::Command};

use bio_files::xyz::load_xyz_trajectory;
use serde_json::{Value, json};

use super::{
    ScanPeak,
    progress::{self, ProgressWatcher},
    runs,
};
use crate::{
    external_tools::{
        RunControl, Tool, find_executable, run_tool_logged, shared_adapter::AdapterResult,
    },
    quantum_chem::orca::{
        Choice, MolTarget, collect_files, create_results_dir, keyword_enum, last_number_after,
        last_section, overridden,
    },
};

pub const DOCS: &str = "https://xtb-docs.readthedocs.io/en/latest";
pub const GXTB_DOCS: &str = "https://github.com/grimme-lab/g-xtb#usage";

const GEOMETRY: &str = "geometry.xyz";
const OUTPUT: &str = "xtb.out";
/// Detailed input, in xcontrol syntax.
const XCONTROL: &str = "xcontrol.inp";
/// `molden.input` is moved here, so it's recognized as Molden.
const MOLDEN: &str = "orbitals.molden";
const FINAL_GEOMETRY: &str = "xtbopt.xyz";

const DEBYE_PER_AU: f64 = 2.541_746_5;

/// Vibrational modes below this, in cm⁻¹, are the projected-out translations and rotations.
const ZERO_FREQUENCY: f64 = 0.1;

/// Which xtb build runs: xTB's release, or g-xTB's. Both executables are named `xtb`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum XtbProgram {
    #[default]
    Xtb,
    Gxtb,
}

impl XtbProgram {
    pub fn tool(self) -> Tool {
        match self {
            Self::Xtb => Tool::Xtb,
            Self::Gxtb => Tool::Gxtb,
        }
    }

    /// The results folder's name, and the run's `tool_slug`.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Xtb => "xtb",
            Self::Gxtb => "gxtb",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Xtb => "xTB",
            Self::Gxtb => "g-xTB",
        }
    }

    /// The methods this build runs. g-xTB's GFNn-xTB are older than xTB's.
    pub fn methods(self) -> &'static [XtbMethod] {
        match self {
            Self::Xtb => &[XtbMethod::Gfn2, XtbMethod::Gfn1, XtbMethod::Gfn0],
            Self::Gxtb => &[
                XtbMethod::Gxtb,
                XtbMethod::Gfn2,
                XtbMethod::Gfn1,
                XtbMethod::Gfn0,
            ],
        }
    }
}

keyword_enum! {
    /// The parametrization. The keyword is `--gfn`'s value; g-xTB's is its own flag.
    XtbMethod {
        #[default]
        Gfn2 => ("GFN2-xTB", "2", "xTB's default, and its most accurate. Multipole electrostatics and D4 dispersion."),
        Gfn1 => ("GFN1-xTB", "1", "The first parametrization. Also reports CM5 charges."),
        Gfn0 => ("GFN0-xTB", "0", "Not self-consistent. The fastest, and least accurate."),
        Gxtb => ("g-xTB", "--gxtb", "Approximates ωB97M-V/def2-TZVPPD, H–Lr. Costlier and more accurate than GFN2-xTB. Preliminary: results change between versions."),
    }
}

impl XtbMethod {
    /// In K. g-xTB's program uses integer occupations.
    pub fn default_etemp(self) -> f32 {
        match self {
            Self::Gxtb => 0.,
            _ => 300.,
        }
    }

    /// The implicit solvent models this method has.
    pub fn solvations(self) -> &'static [XtbSolvation] {
        match self {
            Self::Gxtb => &[XtbSolvation::None, XtbSolvation::Gbe, XtbSolvation::Cosmo],
            _ => GFN_SOLVATIONS,
        }
    }
}

keyword_enum! {
    /// The calculation xTB runs. The keyword is its run-type flag.
    XtbTask {
        #[default]
        SinglePoint => ("Single-point energy", "--sp", "Energy and properties at this geometry."),
        Optimize => ("Optimize geometry", "--opt", "Minimize the energy with respect to atom positions."),
        OptFreq => ("Optimize, then frequencies", "--ohess", "Optimize, then compute vibrational frequencies to confirm a minimum, and thermochemistry."),
        Frequencies => ("Vibrational frequencies", "--hess", "Harmonic frequencies, IR intensities, and thermochemistry at this geometry. Use an optimized geometry."),
        IpEa => ("Ionization potential and electron affinity", "--vipea", "Vertical IP and EA, from the cation's and anion's energies. Uses GFN1-xTB."),
        Electrophilicity => ("Electrophilicity index", "--vomega", "Global electrophilicity index, from the vertical IP and EA. Uses GFN1-xTB."),
        Fukui => ("Fukui indices", "--vfukui", "Per-atom Fukui functions: where the molecule is attacked by nucleophiles, electrophiles, and radicals."),
    }
}

keyword_enum! {
    /// Optimization convergence. The keyword is `--opt`'s value.
    OptLevel {
        Crude => ("Crude", "crude", "ΔE 5e-4 E_h, gradient 1e-2 E_h/a₀."),
        Sloppy => ("Sloppy", "sloppy", "ΔE 1e-4 E_h, gradient 6e-3 E_h/a₀."),
        Loose => ("Loose", "loose", "ΔE 5e-5 E_h, gradient 4e-3 E_h/a₀."),
        Lax => ("Lax", "lax", "ΔE 2e-5 E_h, gradient 2.5e-3 E_h/a₀."),
        #[default]
        Normal => ("Normal", "normal", "ΔE 5e-6 E_h, gradient 1e-3 E_h/a₀."),
        Tight => ("Tight", "tight", "ΔE 1e-6 E_h, gradient 8e-4 E_h/a₀. For frequencies."),
        VeryTight => ("Very tight", "vtight", "ΔE 1e-7 E_h, gradient 2e-4 E_h/a₀."),
        Extreme => ("Extreme", "extreme", "ΔE 5e-8 E_h, gradient 5e-5 E_h/a₀."),
    }
}

keyword_enum! {
    /// Implicit solvation. The keyword is its flag.
    XtbSolvation {
        #[default]
        None => ("None (gas phase)", "", ""),
        Alpb => ("ALPB", "--alpb", "Analytical linearized Poisson–Boltzmann. Recommended."),
        Gbsa => ("GBSA", "--gbsa", "Generalized Born with surface area. Fewer solvents than ALPB."),
        Gbe => ("GBE", "--gbe", "g-xTB's generalized Born electrostatics. Preliminary: electrostatics only, and can be unstable in optimizations."),
        Cosmo => ("COSMO", "--cosmo", "g-xTB's COSMO. Preliminary: without the solute's response, so gradients are inconsistent."),
    }
}

/// GFN2-xTB's models, which axtb has.
pub const GFN_SOLVATIONS: &[XtbSolvation] =
    &[XtbSolvation::None, XtbSolvation::Alpb, XtbSolvation::Gbsa];

const fn solvent(value: &'static str, label: &'static str) -> Choice {
    Choice {
        value,
        label,
        group: "",
        help: "",
    }
}

/// The solvents xTB has ALPB parameters for.
#[rustfmt::skip]
pub const SOLVENTS: &[Choice] = &[
    solvent("water", "Water"),
    solvent("acetone", "Acetone"),
    solvent("acetonitrile", "Acetonitrile"),
    solvent("aniline", "Aniline"),
    solvent("benzaldehyde", "Benzaldehyde"),
    solvent("benzene", "Benzene"),
    solvent("cs2", "Carbon disulfide"),
    solvent("chcl3", "Chloroform"),
    solvent("ch2cl2", "Dichloromethane"),
    solvent("ether", "Diethyl ether"),
    solvent("dioxane", "Dioxane"),
    solvent("dmf", "DMF"),
    solvent("dmso", "DMSO"),
    solvent("ethanol", "Ethanol"),
    solvent("ethylacetate", "Ethyl acetate"),
    solvent("furane", "Furan"),
    solvent("hexadecane", "Hexadecane"),
    solvent("hexane", "Hexane"),
    solvent("methanol", "Methanol"),
    solvent("nitromethane", "Nitromethane"),
    solvent("octanol", "Octanol"),
    solvent("woctanol", "Octanol (wet)"),
    solvent("phenol", "Phenol"),
    solvent("thf", "THF"),
    solvent("toluene", "Toluene"),
];

/// The solvents GBSA has parameters for.
const GBSA_SOLVENTS: &[&str] = &[
    "water",
    "acetone",
    "acetonitrile",
    "benzene",
    "cs2",
    "chcl3",
    "ch2cl2",
    "ether",
    "dmf",
    "dmso",
    "hexane",
    "methanol",
    "thf",
    "toluene",
];

/// GBSA solvents with GFN2-xTB parameters only.
const GBSA_GFN2_ONLY: &[&str] = &["dmf", "hexane"];

/// Everything "Set parameters here" sets.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct XtbParams {
    pub program: XtbProgram,
    pub method: XtbMethod,
    pub task: XtbTask,
    pub opt_level: OptLevel,
    /// Maximum optimization cycles. 0 for xTB's choice.
    pub opt_cycles: u32,
    pub charge: i32,
    pub multiplicity: u32,
    pub solvation: XtbSolvation,
    pub solvent: String,
    pub solvent_custom: String,
    /// In K. Smears orbital occupations; raise it for SCCs that don't converge.
    pub electronic_temp: f32,
    /// Lower is tighter.
    pub accuracy: f32,
    pub max_scc_iters: u32,
    /// Set from the saved prefs, or the cores, when the quantum chemistry window first opens.
    pub threads: u32,
    pub molden: bool,
    pub density_cube: bool,
    /// Bohr.
    pub cube_step: f32,
    /// More command-line arguments, separated by spaces.
    pub extra_args: String,
    /// Detailed input in xcontrol syntax, e.g. `$constrain` or `$fix` blocks.
    pub detailed_input: String,
    /// Rows of element, then x, y, z in Å.
    pub geometry: String,
}

impl Default for XtbParams {
    fn default() -> Self {
        Self {
            program: XtbProgram::default(),
            method: XtbMethod::default(),
            task: XtbTask::default(),
            opt_level: OptLevel::default(),
            opt_cycles: 0,
            charge: 0,
            multiplicity: 1,
            solvation: XtbSolvation::default(),
            solvent: "water".to_owned(),
            solvent_custom: String::new(),
            electronic_temp: 300.,
            accuracy: 1.,
            max_scc_iters: 250,
            threads: 1,
            molden: true,
            density_cube: false,
            cube_step: 0.3,
            extra_args: String::new(),
            detailed_input: String::new(),
            geometry: String::new(),
        }
    }
}

impl XtbParams {
    /// Defaults for `program`, with its own method first.
    pub fn for_program(program: XtbProgram) -> Self {
        let method = program.methods()[0];

        Self {
            program,
            method,
            electronic_temp: method.default_etemp(),
            ..Default::default()
        }
    }

    /// Change the method, moving settings left at the old one's defaults to the new one's.
    pub fn set_method(&mut self, method: XtbMethod) {
        if self.electronic_temp == self.method.default_etemp() {
            self.electronic_temp = method.default_etemp();
        }
        if !method.solvations().contains(&self.solvation) {
            self.solvation = XtbSolvation::None;
        }

        self.method = method;
    }

    pub fn solvent(&self) -> &str {
        overridden(&self.solvent, &self.solvent_custom)
    }

    /// g-xTB has no cube output.
    pub fn writes_cube(&self) -> bool {
        self.density_cube && self.method() != XtbMethod::Gxtb
    }

    pub fn optimizes(&self) -> bool {
        matches!(self.task, XtbTask::Optimize | XtbTask::OptFreq)
    }

    /// Whether the task sets the method. xTB computes IPs and EAs with GFN1-xTB; with GFN2-xTB,
    /// its empirical shift gives meaningless results.
    pub fn task_sets_method(&self) -> bool {
        matches!(self.task, XtbTask::IpEa | XtbTask::Electrophilicity)
    }

    /// The method the run uses.
    pub fn method(&self) -> XtbMethod {
        if self.task_sets_method() {
            XtbMethod::Gfn1
        } else {
            self.method
        }
    }

    /// Why the geometry can't be written as XYZ, if it can't.
    pub fn geometry_error(&self) -> Option<String> {
        geometry_error(&self.geometry)
    }

    /// The xcontrol input, if one is needed.
    pub fn xcontrol(&self) -> Option<String> {
        let mut text = String::new();
        if self.writes_cube() {
            let spin = if self.multiplicity > 1 {
                "\n   spin density=true"
            } else {
                ""
            };
            let _ = writeln!(
                text,
                "$write\n   density=true{spin}\n$cube\n   step={}",
                self.cube_step
            );
        }

        let extra = self.detailed_input.trim();
        if !extra.is_empty() {
            text.push_str(extra);
            text.push('\n');
        }

        (!text.is_empty()).then_some(text)
    }

    /// Command-line arguments, after the program.
    pub fn args(&self) -> Vec<String> {
        let method = self.method();
        let mut args = vec![GEOMETRY.to_owned()];
        if method == XtbMethod::Gxtb {
            args.push(method.keyword().into());
        } else {
            args.extend(["--gfn".into(), method.keyword().into()]);
        }
        args.push(self.task.keyword().into());

        if self.optimizes() {
            args.push(self.opt_level.keyword().into());
            if self.opt_cycles > 0 {
                args.extend(["--cycles".into(), self.opt_cycles.to_string()]);
            }
        }

        args.extend(["--chrg".into(), self.charge.to_string()]);
        // Any `--uhf` makes g-xTB's wavefunction unrestricted.
        if method != XtbMethod::Gxtb || self.multiplicity != 1 {
            args.extend([
                "--uhf".into(),
                self.multiplicity.saturating_sub(1).to_string(),
            ]);
        }
        if self.solvation != XtbSolvation::None {
            args.extend([self.solvation.keyword().into(), self.solvent().into()]);
        }

        if self.electronic_temp != method.default_etemp() {
            args.extend(["--etemp".into(), self.electronic_temp.to_string()]);
        }
        if self.accuracy != 1. {
            args.extend(["--acc".into(), self.accuracy.to_string()]);
        }
        if self.max_scc_iters != 250 {
            args.extend(["--iterations".into(), self.max_scc_iters.to_string()]);
        }

        args.extend([
            "--parallel".into(),
            self.threads.max(1).to_string(),
            "--json".into(),
        ]);
        if self.molden {
            args.push("--molden".into());
        }
        if self.xcontrol().is_some() {
            args.extend(["--input".into(), XCONTROL.into()]);
        }
        args.extend(self.extra_args.split_whitespace().map(str::to_owned));

        args
    }

    /// The command line and files a run uses, with geometry rows past `max_atoms` left out.
    pub fn preview(&self, title: &str, max_atoms: usize) -> String {
        let args: Vec<String> = self
            .args()
            .into_iter()
            .map(|arg| {
                if arg.contains(char::is_whitespace) {
                    format!("\"{arg}\"")
                } else {
                    arg
                }
            })
            .collect();

        let mut text = format!("# Command\nxtb {}\n\n# {GEOMETRY}\n", args.join(" "));
        text.push_str(&xyz(&self.geometry, title, max_atoms));
        if let Some(xcontrol) = self.xcontrol() {
            let _ = write!(text, "\n# {XCONTROL}\n{xcontrol}");
        }

        text
    }

    /// Problems with these parameters that xTB would reject or misread.
    /// `electrons`: of the neutral molecule, where known.
    pub fn warnings(&self, electrons: Option<i64>) -> Vec<String> {
        let mut warnings = Vec::new();

        let method = self.method();
        if !self.program.methods().contains(&method) {
            warnings.push(format!(
                "{} doesn't run {}.",
                self.program.name(),
                method.label()
            ));
        }
        if !method.solvations().contains(&self.solvation) {
            warnings.push(format!(
                "{} has no {} solvation.",
                method.label(),
                self.solvation.label()
            ));
        }
        if self.density_cube && !self.writes_cube() {
            warnings.push("g-xTB doesn't write cube files.".to_owned());
        }

        let solvent = self.solvent().trim().to_ascii_lowercase();
        if self.solvation == XtbSolvation::Gbsa {
            if !GBSA_SOLVENTS.contains(&solvent.as_str()) && self.solvent_custom.trim().is_empty() {
                warnings.push(format!(
                    "GBSA has no parameters for {}. Use ALPB.",
                    self.solvent()
                ));
            } else if self.method() == XtbMethod::Gfn1 && GBSA_GFN2_ONLY.contains(&solvent.as_str())
            {
                warnings.push(format!(
                    "GBSA has {} parameters for GFN2-xTB only. Use ALPB.",
                    self.solvent()
                ));
            }
        }

        if let Some(electrons) = electrons {
            let electrons = electrons - self.charge as i64;
            let unpaired_odd = self.multiplicity % 2 == 0;
            if electrons < 0 {
                warnings.push("The charge removes more electrons than there are.".to_owned());
            } else if (electrons % 2 == 1) != unpaired_odd {
                warnings.push(format!(
                    "{electrons} electrons is incompatible with multiplicity {}.",
                    self.multiplicity
                ));
            }
        }

        warnings
    }
}

/// A form geometry's rows of element, then x, y, z in Å, less blank and comment lines.
pub fn geometry_rows(geometry: &str) -> impl Iterator<Item = &str> {
    geometry
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
}

/// Why a form geometry can't be written as XYZ, if it can't.
pub fn geometry_error(geometry: &str) -> Option<String> {
    geometry_rows(geometry).enumerate().find_map(|(i, row)| {
        let words: Vec<&str> = row.split_whitespace().collect();
        let valid = match words.as_slice() {
            [symbol, coords @ ..] if coords.len() == 3 => {
                symbol.starts_with(|c: char| c.is_ascii_alphabetic())
                    && coords
                        .iter()
                        .all(|v| v.parse::<f64>().is_ok_and(f64::is_finite))
            }
            _ => false,
        };

        (!valid).then(|| format!("Row {} isn't an element, then x, y, z.", i + 1))
    })
}

/// A form geometry as an XYZ file, with rows past `max_atoms` left out.
pub fn xyz(geometry: &str, title: &str, max_atoms: usize) -> String {
    let count = geometry_rows(geometry).count();
    let title = title.lines().next().unwrap_or_default();
    let mut text = format!("{count}\n{title}\n");

    for row in geometry_rows(geometry).take(max_atoms) {
        text.push_str(row);
        text.push('\n');
    }
    if count > max_atoms {
        let _ = writeln!(text, "…and {} more atoms", count - max_atoms);
    }

    text
}

/// One xTB run, ready to start.
pub struct XtbJob {
    program: XtbProgram,
    args: Vec<String>,
    xyz: String,
    xcontrol: Option<String>,
    threads: u32,
    method: XtbMethod,
    target: Option<MolTarget>,
    /// Shown in the results; e.g. the task and method.
    summary: Value,
    /// For the computation status display.
    pub activity: String,
    /// Saved in the run folder, to restore the form.
    pub form: Option<Value>,
}

impl XtbJob {
    /// `target`: the molecule the geometry came from, if it still matches it.
    pub fn new(params: &XtbParams, title: &str, target: Option<MolTarget>) -> io::Result<Self> {
        if geometry_rows(&params.geometry).next().is_none() {
            return Err(io::Error::other("Enter a geometry."));
        }
        if let Some(error) = params.geometry_error() {
            return Err(io::Error::other(error));
        }

        let mut summary = json!({
            "task": params.task.label(),
            "method": params.method().label(),
            "charge": params.charge,
            "multiplicity": params.multiplicity,
        });
        if params.solvation != XtbSolvation::None {
            summary["solvation"] = json!(format!(
                "{} ({})",
                params.solvation.label(),
                params.solvent()
            ));
        }

        Ok(Self {
            program: params.program,
            args: params.args(),
            xyz: xyz(&params.geometry, title, usize::MAX),
            xcontrol: params.xcontrol(),
            threads: params.threads.max(1),
            method: params.method(),
            target,
            summary,
            activity: format!("{} of {title}", params.task.label().to_lowercase()),
            form: runs::params_form(params, title),
        })
    }

    /// The geometry's element symbols, as written.
    fn elements(&self) -> Vec<String> {
        self.xyz
            .lines()
            .skip(2)
            .filter_map(|row| {
                let symbol = row.split_whitespace().next()?;
                Some(
                    symbol
                        .chars()
                        .take_while(char::is_ascii_alphabetic)
                        .collect(),
                )
            })
            .collect()
    }
}

/// GFN0 needs its separately distributed parameter file, beside xTB's install.
pub(super) fn gfn0_data_path(command: &mut Command) {
    if let Ok(exe) = find_executable(Tool::Xtb) {
        gfn0_data_path_for(command, &exe);
    }
}

/// GFN0's parameter file, from the install `executable` is in.
fn gfn0_data_path_for(command: &mut Command, executable: &Path) {
    if env::var_os("XTBPATH").is_some() {
        return;
    }

    if let Some(root) = executable.parent().and_then(Path::parent) {
        let dir = root.join("share").join("xtb");
        if dir.join("param_gfn0-xtb.txt").is_file() {
            command.env("XTBPATH", dir);
        }
    }
}

/// Run xTB or g-xTB to completion, keeping its files. Blocking; call it from a worker thread.
pub fn run(job: XtbJob, control: &RunControl) -> io::Result<AdapterResult> {
    let program = job.program;

    run_in(
        job,
        control,
        create_results_dir(program.slug())?,
        &find_executable(program.tool())?,
    )
}

pub(super) fn run_in(
    job: XtbJob,
    control: &RunControl,
    directory: std::path::PathBuf,
    executable: &Path,
) -> io::Result<AdapterResult> {
    control.set_directory(&directory);
    runs::save_form(&directory, job.form.as_ref());

    fs::write(directory.join(GEOMETRY), &job.xyz)?;
    if let Some(xcontrol) = &job.xcontrol {
        fs::write(directory.join(XCONTROL), xcontrol)?;
    }

    let mut command = Command::new(executable);
    if job.method == XtbMethod::Gfn0 {
        gfn0_data_path_for(&mut command, executable);
    }

    command
        .args(&job.args)
        .current_dir(&directory)
        .env("OMP_NUM_THREADS", job.threads.to_string())
        .env("OMP_MAX_ACTIVE_LEVELS", "1");
    // Large molecules overflow OpenMP's default stack.
    if env::var_os("OMP_STACKSIZE").is_none() {
        command.env("OMP_STACKSIZE", "500M");
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }

    let output = directory.join(OUTPUT);
    let log = output.clone();
    let watcher =
        ProgressWatcher::start(control, progress::Xtb::default(), move || Some(log.clone()));
    let execution = run_tool_logged(
        &mut command,
        job.program.tool(),
        "a quantum chemistry calculation",
        Some(control),
        Some(&output),
    );
    drop(watcher);
    if control.is_abort_requested() {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"));
    }

    let text = fs::read_to_string(&output).unwrap_or_default();
    if let Err(error) = execution {
        let reason = xtb_error(&text).unwrap_or_else(|| error.to_string());
        return Err(io::Error::other(format!(
            "{reason}\nRun files: {}",
            directory.display()
        )));
    }

    let molden = directory.join("molden.input");
    if molden.is_file() {
        fs::rename(&molden, directory.join(MOLDEN))?;
    }

    let mut details = parse_output(&text, &directory, job.method, &job.elements());
    if let Some(peak) = read_scan_peak(&directory) {
        details["scan_peak"] = peak;
    }

    let geometry = directory.join(FINAL_GEOMETRY);
    let geometry = geometry.is_file().then_some(geometry);

    let mut files = Vec::new();
    collect_files(&directory, &mut files)?;
    files.retain(|path| runs::is_output(path));
    files.sort();

    details["tool_slug"] = json!(job.program.slug());
    details["input_mode"] = json!("parameters");
    details["summary"] = job.summary;
    details["run_log_dir"] = json!(directory);
    details["output_files"] = json!(files);
    details["final_geometry"] = json!(geometry);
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

/// The messages of xTB's last block headed `marker`, e.g. `[ERROR]`, innermost first. Each is on
/// a row like `-1- routine: message`.
fn messages<'a>(text: &'a str, marker: &str) -> Vec<&'a str> {
    let Some((_, rest)) = text.rsplit_once(marker) else {
        return Vec::new();
    };

    let mut messages: Vec<&str> = rest
        .lines()
        .skip(1)
        .take_while(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let (number, message) = line.trim().strip_prefix('-')?.split_once("- ")?;
            number.parse::<u32>().ok()?;

            Some(message.trim())
        })
        .collect();
    messages.reverse();

    messages
}

/// xTB's own explanation of a failure.
fn xtb_error(text: &str) -> Option<String> {
    let messages = messages(text, "[ERROR]");

    (!messages.is_empty()).then(|| messages.join("\n"))
}

// ---------------------------------------------------------------------------------------------
// Output parsing
// ---------------------------------------------------------------------------------------------

/// Extract the highest-energy frame from xTB's relaxed-scan trajectory.
fn read_scan_peak(directory: &Path) -> Option<Value> {
    let frames = load_xyz_trajectory(&directory.join("xtbscan.log")).ok()?;
    let energies = frames
        .iter()
        .map(|frame| {
            let comment = frame.comment.trim();
            let value = comment
                .strip_prefix("energy:")
                .or_else(|| comment.strip_prefix("SCF done"))?
                .split_whitespace()
                .next()?;

            value
                .parse::<f64>()
                .ok()
                .filter(|energy| energy.is_finite())
        })
        .collect::<Option<Vec<_>>>()?;
    let peak = ScanPeak::from_energies(energies.into_iter())?;

    let filename = format!("xtbscan.{:03}.xyz", peak.step);
    let path = directory.join(&filename);
    frames[peak.step - 1].save(&path).ok()?;
    let xyz = fs::read_to_string(path).ok();

    Some(peak.details(&filename, xyz))
}

/// Results read from xTB's output and files, as the run details. Keys match ORCA's where they
/// mean the same, so the two share a results summary.
fn parse_output(text: &str, directory: &Path, method: XtbMethod, elements: &[String]) -> Value {
    let mut details = json!({});
    let report = read_report(&directory.join("xtbout.json"));

    let energy = report["total energy"]
        .as_f64()
        .or_else(|| last_number_after(text, "TOTAL ENERGY"));
    if let Some(energy) = energy {
        details["energy_hartree"] = json!(energy);
    }
    for (key, marker) in [
        ("enthalpy_hartree", "TOTAL ENTHALPY"),
        ("gibbs_hartree", "TOTAL FREE ENERGY"),
        ("solvation_hartree", "-> Gsolv"),
        ("ip_ev", "delta SCC IP (eV):"),
        ("ea_ev", "delta SCC EA (eV):"),
        ("electrophilicity_ev", "Global electrophilicity index (eV):"),
    ] {
        if let Some(value) = last_number_after(text, marker) {
            details[key] = json!(value);
        }
    }

    if let Some(dipole) = report["dipole / a.u."].as_array() {
        let norm = dipole
            .iter()
            .filter_map(Value::as_f64)
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        details["dipole_debye"] = json!(norm * DEBYE_PER_AU);
    }
    if let Some((homo, lumo)) = frontier_orbitals(&report) {
        details["homo_ev"] = json!(homo);
        details["lumo_ev"] = json!(lumo);
    }

    let mut charges = serde_json::Map::new();
    if let Ok(file) = fs::read_to_string(directory.join("charges")) {
        let values: Vec<f64> = file
            .split_whitespace()
            .filter_map(|v| v.parse().ok())
            .collect();
        if values.len() == elements.len() {
            charges.insert(
                method.label().into(),
                json!({ "elements": elements, "values": values }),
            );
        }
    }
    if let Some(values) = cm5_charges(text).filter(|values| values.len() == elements.len()) {
        charges.insert(
            "CM5".into(),
            json!({ "elements": elements, "values": values }),
        );
    }
    if !charges.is_empty() {
        details["charges"] = Value::Object(charges);
    }

    let orders = wiberg_bond_orders(&directory.join("wbo"));
    if !orders.is_empty() || fs::metadata(directory.join("wbo")).is_ok_and(|m| m.len() == 0) {
        details["wiberg_bond_orders"] = json!(orders);
    }
    if let Some(modes) = frequencies(&report) {
        details["vibrational_modes"] = Value::Array(modes);
    }
    if let Some(fukui) = fukui(text) {
        details["fukui"] = fukui;
    }

    let mut warnings: Vec<String> = messages(text, "[WARNING]")
        .into_iter()
        .map(str::to_owned)
        .collect();
    if directory.join("NOT_CONVERGED").is_file() {
        warnings
            .push("The optimization didn't converge; the final geometry is its last step.".into());
    }
    if !warnings.is_empty() {
        details["warnings"] = json!(warnings);
    }
    if let Some(version) = report["xtb version"].as_str() {
        details["xtb_version"] = json!(version);
    }

    details
}

/// `xtbout.json`. xTB writes the program's path unescaped, which on Windows isn't valid JSON, so
/// that line is left out.
fn read_report(path: &Path) -> Value {
    let Ok(text) = fs::read_to_string(path) else {
        return Value::Null;
    };
    let text: String = text
        .lines()
        .filter(|line| !line.trim_start().starts_with("\"program call\""))
        .collect::<Vec<_>>()
        .join("\n");

    serde_json::from_str(&text).unwrap_or(Value::Null)
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .map(|values| values.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default()
}

/// HOMO and LUMO energies in eV: the highest orbital more than half occupied, and the next.
fn frontier_orbitals(report: &Value) -> Option<(f64, f64)> {
    let energies = numbers(&report["orbital energies / eV"]);
    let occupations = numbers(&report["fractional occupation"]);
    let homo = occupations
        .iter()
        .rposition(|&occupation| occupation > 0.5)?;

    Some((*energies.get(homo)?, *energies.get(homo + 1)?))
}

/// Non-zero vibrational modes, with IR intensities.
fn frequencies(report: &Value) -> Option<Vec<Value>> {
    let frequencies = numbers(&report["vibrational frequencies / rcm"]);
    let intensities = numbers(&report["IR intensities / km/mol"]);

    let modes: Vec<Value> = frequencies
        .iter()
        .enumerate()
        .filter(|(_, frequency)| frequency.abs() > ZERO_FREQUENCY)
        .map(|(i, &frequency)| {
            let mut mode = json!({
                "mode": i + 1,
                "frequency_cm1": frequency,
                "imaginary": frequency < 0.,
            });
            if let Some(intensity) = intensities.get(i) {
                mode["ir_intensity_km_mol"] = json!(intensity);
            }

            mode
        })
        .collect();

    (!modes.is_empty()).then_some(modes)
}

/// GFN1-xTB's CM5 charges, from the table of rows like `1C  -0.08770 -0.23472  1.008 …`.
fn cm5_charges(text: &str) -> Option<Vec<f64>> {
    let values: Vec<f64> = last_section(text, "Mulliken/CM5 charges")?
        .map_while(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            match words.as_slice() {
                [atom, _, cm5, ..] if atom.starts_with(|c: char| c.is_ascii_digit()) => {
                    cm5.parse().ok()
                }
                _ => None,
            }
        })
        .collect();

    (!values.is_empty()).then_some(values)
}

/// Wiberg bond orders from the `wbo` file's rows of `i j order`, 1-based, as 0-based pairs.
fn wiberg_bond_orders(path: &Path) -> Vec<(usize, usize, f32)> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };

    text.lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            let a = words.next()?.parse::<usize>().ok()?.checked_sub(1)?;
            let b = words.next()?.parse::<usize>().ok()?.checked_sub(1)?;
            let order = words.next()?.parse::<f32>().ok()?;

            (a != b && order.is_finite()).then_some((a, b, order))
        })
        .collect()
}

/// Fukui functions, from the table of rows like `1C  -0.045  -0.027  -0.036`.
fn fukui(text: &str) -> Option<Value> {
    let mut elements = Vec::new();
    let mut columns = [Vec::new(), Vec::new(), Vec::new()];

    for line in last_section(text, "Fukui functions:")?.skip(1) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let [atom, values @ ..] = words.as_slice() else {
            break;
        };
        let element: String = atom.chars().skip_while(char::is_ascii_digit).collect();
        let values: Vec<f64> = values.iter().filter_map(|v| v.parse().ok()).collect();
        if element.is_empty() || values.len() != 3 {
            break;
        }

        elements.push(element);
        for (column, value) in columns.iter_mut().zip(values) {
            column.push(value);
        }
    }

    let [plus, minus, zero] = columns;
    (!elements.is_empty())
        .then(|| json!({ "elements": elements, "f_plus": plus, "f_minus": minus, "f_zero": zero }))
}
