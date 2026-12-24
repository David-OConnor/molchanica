//! RustiQ's Hartree–Fock and MP2, run in-process: runfiles made from parameters or given as text,
//! basis sets from the Basis Set Exchange, and results in a kept run folder. The UI is in
//! `ui::popup::quantum_chem::rustiq`.
//!
//! [RustiQ manual](https://mveril.github.io/RustiQ/)

use std::{
    collections::HashSet,
    fmt::Write as _,
    fs::{self, File},
    io::{self, Read, Write as _},
    num::{NonZeroU8, NonZeroUsize},
    panic::{self, AssertUnwindSafe},
    path::Path,
    time::Duration,
};

use bytesize::ByteSize;
use hartree::core::units::HARTREE_TO_EV;
use na_seq::Element;
use rustiq_core::{
    basis::{BasisFile, BasisId},
    calculation::{
        AnyHfSolution, CalculationBuilder, CalculationEvent, HfOutcome, MoCoefficients,
        OrbitalEnergies, PreparedCalculation, Restricted, ScfSetupStep,
    },
    config::{
        DensityGuessConfig, DiisSize, DistributionConfig, GuessPerturbationConfig, HfConfig,
        HfMethod, IntegralConfig, MemoryLimit, MoleculeConfig, Mp2Config, NonNegativeFiniteF64,
        NormalDistributionConfig, PositiveFiniteF64, RandomConfig, RandomGuessConfig,
        UniformDistributionConfig,
    },
    molecules::{Geometry, Units},
    persistence::{ConvergedHfArtifact, ExportFormat, RustiQData},
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    external_tools::{
        RunControl,
        paths::require_data_root,
        shared_adapter::{AdapterResult, collect_files},
    },
    quantum_chem::{
        Choice, electron_count, input_geometry, keyword_enum, overridden,
        runs::{self, MolTarget, create_results_dir},
    },
};

/// The released RustiQ manual.
pub const DOCS: &str = "https://mveril.github.io/RustiQ/v0.1.0-beta.2";
/// The Basis Set Exchange, which basis sets are downloaded from.
pub const BSE: &str = "https://www.basissetexchange.org";

const RUNFILE: &str = "calculation.toml";
const GEOMETRY: &str = "molecule.xyz";
/// Enter input and Choose input file's runfile, as given.
const SOURCE: &str = "input.toml";
const OUTPUT: &str = "rustiq.out";
const MOLDEN: &str = "orbitals.molden";

const MAX_BASIS_BYTES: u64 = 200 * 1024 * 1024;

keyword_enum! {
    /// The calculation RustiQ runs.
    RustiqMethod {
        #[default]
        Hf => ("Hartree–Fock", "HF", "Mean field, without electron correlation."),
        Mp2 => ("MP2", "MP2", "Second-order Møller–Plesset correlation on the HF orbitals. Includes dispersion; much slower."),
    }
}

keyword_enum! {
    /// Restricted or unrestricted orbitals. The keyword is the runfile's.
    Reference {
        #[default]
        Auto => ("Auto", "Auto", "RHF for closed-shell singlets; UHF otherwise."),
        Rhf => ("RHF", "Rhf", "Restricted. Closed-shell singlets only."),
        Uhf => ("UHF", "Uhf", "Unrestricted. For open shells."),
    }
}

keyword_enum! {
    /// The SCF's starting point. The keyword is the runfile's.
    Guess {
        #[default]
        CoreHamiltonian => ("Core Hamiltonian", "CoreHamiltonian", "RustiQ's default."),
        OneElectron => ("One-electron", "OneElectron", "Orbitals of the one-electron Hamiltonian."),
        Zero => ("Zero density", "Zero", "Start from an empty density."),
    }
}

const fn basis(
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

/// Common basis sets, by their Basis Set Exchange names. Any other BSE name can be typed.
#[rustfmt::skip]
pub const BASIS_SETS: &[Choice] = &[
    basis("sto-3g", "STO-3G", "Pople", "Minimal. Fast; qualitative only."),
    basis("3-21g", "3-21G", "Pople", "Split valence. Small."),
    basis("6-31g", "6-31G", "Pople", "Split valence, unpolarized."),
    basis("6-31g*", "6-31G*", "Pople", "Polarization on heavy atoms. A common HF choice."),
    basis("6-31g**", "6-31G**", "Pople", "Polarization on all atoms."),
    basis("6-31+g*", "6-31+G*", "Pople", "Diffuse functions on heavy atoms, for anions."),
    basis("6-311g**", "6-311G**", "Pople", "Triple-zeta valence, polarized."),
    basis("6-311+g**", "6-311+G**", "Pople", "Triple-zeta, diffuse and polarized."),
    basis("cc-pvdz", "cc-pVDZ", "Dunning", "Correlation-consistent double-zeta. Made for MP2."),
    basis("cc-pvtz", "cc-pVTZ", "Dunning", "Triple-zeta. Slow."),
    basis("aug-cc-pvdz", "aug-cc-pVDZ", "Dunning", "Diffuse; for anions and weak interactions."),
    basis("aug-cc-pvtz", "aug-cc-pVTZ", "Dunning", "Large. Slow."),
    basis("def2-svp", "def2-SVP", "Karlsruhe", "Double-zeta, polarized."),
    basis("def2-svpd", "def2-SVPD", "Karlsruhe", "def2-SVP with diffuse functions."),
    basis("def2-tzvp", "def2-TZVP", "Karlsruhe", "Triple-zeta, polarized."),
];

// ---------------------------------------------------------------------------------------------
// Runfiles
// ---------------------------------------------------------------------------------------------

/// A RustiQ runfile: the CLI's TOML input, with its defaults. Its geometry may also be the XYZ
/// itself, as a multi-line string.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Runfile {
    #[serde(default)]
    molecule: MoleculeSection,
    basis: BasisSection,
    #[serde(default)]
    method: MethodSection,
    #[serde(default)]
    integrals: IntegralsSection,
    #[serde(default)]
    cache: CacheSection,
}

/// Geometry, coordinate units, charge and spin multiplicity from the runfile.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct MoleculeSection {
    geometry: String,
    units: String,
    charge: i32,
    multiplicity: u8,
}

impl Default for MoleculeSection {
    fn default() -> Self {
        Self {
            geometry: "./molecule.xyz".into(),
            units: "Angstrom".into(),
            charge: 0,
            multiplicity: 1,
        }
    }
}

/// Name of the orbital basis to load for the molecule.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BasisSection {
    name: String,
}

/// Hartree–Fock settings and an optional MP2 calculation using the resulting orbitals.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct MethodSection {
    hf: HfSection,
    mp2: Option<Mp2Section>,
}

/// Reference orbitals, initial guess and convergence settings for the Hartree–Fock calculation.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct HfSection {
    method: String,
    max_iterations: usize,
    convergence_threshold: f64,
    guess: GuessSection,
    diis: DiisSection,
    orthogonalization: OrthogonalizationSection,
}

impl Default for HfSection {
    fn default() -> Self {
        Self {
            method: "Auto".into(),
            max_iterations: 100,
            convergence_threshold: 1e-8,
            guess: GuessSection::default(),
            diis: DiisSection::default(),
            orthogonalization: OrthogonalizationSection::default(),
        }
    }
}

/// Initial SCF guess. A random guess stores its distribution beside `type`. A perturbation uses its own table.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct GuessSection {
    #[serde(rename = "type")]
    kind: String,
    perturbation: Option<Distribution>,
    distribution: Option<String>,
    mean: Option<f64>,
    std_dev: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
    seed: Option<u64>,
}

impl Default for GuessSection {
    fn default() -> Self {
        Self {
            kind: "CoreHamiltonian".into(),
            perturbation: None,
            distribution: None,
            mean: None,
            std_dev: None,
            min: None,
            max: None,
            seed: None,
        }
    }
}

/// Random distribution and seed for perturbing the initial SCF guess.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Distribution {
    distribution: Option<String>,
    mean: Option<f64>,
    std_dev: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
    seed: Option<u64>,
}

/// Whether to accelerate SCF convergence with DIIS and how many iterations to retain.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct DiisSection {
    enabled: bool,
    max_history: usize,
}

impl Default for DiisSection {
    fn default() -> Self {
        Self {
            enabled: false,
            max_history: 6,
        }
    }
}

/// Threshold for discarding nearly linearly dependent combinations of basis functions.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct OrthogonalizationSection {
    linear_dependency_threshold: f64,
}

impl Default for OrthogonalizationSection {
    fn default() -> Self {
        Self {
            linear_dependency_threshold: 1e-8,
        }
    }
}

/// Number of frozen orbitals and memory limit for the MP2 calculation.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Mp2Section {
    frozen_orbitals: usize,
    memory_limit: String,
}

impl Default for Mp2Section {
    fn default() -> Self {
        Self {
            frozen_orbitals: 0,
            memory_limit: "auto".into(),
        }
    }
}

/// Schwarz screening threshold for skipping small electron repulsion integrals.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct IntegralsSection {
    schwarz_threshold: f64,
}

impl Default for IntegralsSection {
    fn default() -> Self {
        Self {
            schwarz_threshold: 1e-12,
        }
    }
}

/// Reads the runfile's cache setting so Molchanica can warn when caching is requested.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct CacheSection {
    enabled: bool,
}

/// RustiQ's settings for a runfile.
struct Settings {
    molecule: MoleculeConfig,
    hf: HfConfig,
    integrals: IntegralConfig,
    mp2: Option<Mp2Config>,
    /// Parts of the runfile not used here.
    warnings: Vec<String>,
}

impl Runfile {
    pub fn parse(text: &str) -> io::Result<Self> {
        toml::from_str(text).map_err(|error| io::Error::other(format!("Invalid runfile: {error}")))
    }

    pub fn uses_mp2(&self) -> bool {
        self.method.mp2.is_some()
    }

    /// As TOML, with `geometry` as the molecule's: a path, or the XYZ itself.
    pub fn to_toml(&self, geometry: &str) -> String {
        let molecule = &self.molecule;
        let hf = &self.method.hf;
        let mut text = String::new();

        let _ = writeln!(
            text,
            "[molecule]\ngeometry = {}\nunits = {}\ncharge = {}\nmultiplicity = {}\n",
            toml_string(geometry),
            toml_string(&molecule.units),
            molecule.charge,
            molecule.multiplicity,
        );
        let _ = writeln!(text, "[basis]\nname = {}\n", toml_string(&self.basis.name));
        let _ = writeln!(
            text,
            "[method.hf]\nmethod = {}\nmax_iterations = {}\nconvergence_threshold = {:?}\n",
            toml_string(&hf.method),
            hf.max_iterations,
            hf.convergence_threshold,
        );

        let _ = writeln!(
            text,
            "[method.hf.guess]\ntype = {}",
            toml_string(&hf.guess.kind)
        );
        write_distribution(&mut text, &hf.guess.random());
        text.push('\n');
        if let Some(perturbation) = &hf.guess.perturbation {
            text.push_str("[method.hf.guess.perturbation]\n");
            write_distribution(&mut text, perturbation);
            text.push('\n');
        }

        let _ = writeln!(
            text,
            "[method.hf.diis]\nenabled = {}\nmax_history = {}\n",
            hf.diis.enabled, hf.diis.max_history,
        );
        let _ = writeln!(
            text,
            "[method.hf.orthogonalization]\nlinear_dependency_threshold = {:?}\n",
            hf.orthogonalization.linear_dependency_threshold,
        );
        if let Some(mp2) = &self.method.mp2 {
            let _ = writeln!(
                text,
                "[method.mp2]\nfrozen_orbitals = {}\nmemory_limit = {}\n",
                mp2.frozen_orbitals,
                toml_string(&mp2.memory_limit),
            );
        }
        let _ = writeln!(
            text,
            "[integrals]\nschwarz_threshold = {:?}",
            self.integrals.schwarz_threshold
        );
        if self.cache.enabled {
            text.push_str("\n[cache]\nenabled = true\n");
        }

        text
    }

    /// Validated, as RustiQ's own configuration.
    fn settings(&self) -> Result<Settings, String> {
        let section = &self.molecule;
        let mut molecule = MoleculeConfig::default();
        molecule.units = match section.units.as_str() {
            "Angstrom" => Units::Angstrom,
            "Bohr" => Units::Bohr,
            other => return Err(format!("Units are Angstrom or Bohr, not {other}.")),
        };
        molecule.charge = section.charge.into();
        molecule.multiplicity = NonZeroU8::new(section.multiplicity)
            .ok_or("The multiplicity must be 1 to 255.")?
            .into();

        let section = &self.method.hf;
        let mut hf = HfConfig::default();
        hf.method = match section.method.as_str() {
            "Auto" => HfMethod::Auto,
            "Rhf" => HfMethod::Rhf,
            "Uhf" => HfMethod::Uhf,
            other => return Err(format!("The HF method is Auto, Rhf, or Uhf, not {other}.")),
        }
        .into();
        hf.max_iterations = NonZeroUsize::new(section.max_iterations)
            .ok_or("max_iterations must be at least 1.")?;
        hf.convergence_threshold =
            positive(section.convergence_threshold, "convergence_threshold")?;
        hf.guess = section.guess.config()?.into();
        hf.diis.enabled = section.diis.enabled;
        hf.diis.max_history = DiisSize::try_new(section.diis.max_history)
            .map_err(|_| "The DIIS max_history must be at least 2.")?
            .into();
        hf.orthogonalization.linear_dependency_threshold =
            NonNegativeFiniteF64::try_new(section.orthogonalization.linear_dependency_threshold)
                .map_err(|_| "linear_dependency_threshold can't be negative.")?
                .into();

        let threshold = self.integrals.schwarz_threshold;
        let mut integrals = IntegralConfig::default();
        integrals.schwarz_threshold = if threshold == 0. {
            None
        } else {
            Some(positive(threshold, "schwarz_threshold")?)
        }
        .into();

        let mp2 = match &self.method.mp2 {
            Some(section) => {
                let mut mp2 = Mp2Config::default();
                mp2.frozen_orbitals = section.frozen_orbitals.into();
                mp2.memory_limit = memory_limit(&section.memory_limit)?.into();
                Some(mp2)
            }
            None => None,
        };

        let mut warnings = Vec::new();
        if self.cache.enabled {
            warnings.push("The [cache] section is ignored here; integrals aren't cached.".into());
        }

        Ok(Settings {
            molecule,
            hf,
            integrals,
            mp2,
            warnings,
        })
    }
}

impl GuessSection {
    /// A random guess's distribution.
    fn random(&self) -> Distribution {
        Distribution {
            distribution: self.distribution.clone(),
            mean: self.mean,
            std_dev: self.std_dev,
            min: self.min,
            max: self.max,
            seed: self.seed,
        }
    }

    fn config(&self) -> Result<DensityGuessConfig, String> {
        let random = self.random();
        let perturbation = match &self.perturbation {
            Some(perturbation) => {
                let mut config = GuessPerturbationConfig::default();
                config.random = perturbation.config(true)?;
                Some(config)
            }
            None => None,
        };

        let fixed = |config: DensityGuessConfig| {
            if random.is_empty() {
                Ok(config)
            } else {
                Err(format!(
                    "Distribution keys go with a Random guess, or under [method.hf.guess.perturbation]; \
                     not with a {} guess.",
                    self.kind
                ))
            }
        };

        match self.kind.as_str() {
            "CoreHamiltonian" => fixed(DensityGuessConfig::CoreHamiltonian { perturbation }),
            "OneElectron" => fixed(DensityGuessConfig::OneElectron { perturbation }),
            "Zero" if self.perturbation.is_some() => Err("A Zero guess can't be perturbed.".into()),
            "Zero" => fixed(DensityGuessConfig::Zero),
            "Random" if self.perturbation.is_some() => {
                Err("A Random guess can't be perturbed.".into())
            }
            "Random" => {
                let mut config = RandomGuessConfig::default();
                config.random = random.config(false)?;

                Ok(DensityGuessConfig::Random { config })
            }
            other => Err(format!(
                "The guess type is CoreHamiltonian, OneElectron, Zero, or Random, not {other}."
            )),
        }
    }
}

impl Distribution {
    fn is_empty(&self) -> bool {
        self.distribution.is_none()
            && self.mean.is_none()
            && self.std_dev.is_none()
            && self.min.is_none()
            && self.max.is_none()
            && self.seed.is_none()
    }

    /// `perturbation`: an unnamed distribution is then a normal one, of mean 0 and standard
    /// deviation 10⁻⁴.
    fn config(&self, perturbation: bool) -> Result<RandomConfig, String> {
        let named = self.distribution.as_deref();
        let distribution = match named {
            Some("Normal") | None if perturbation || named.is_some() => {
                if self.min.is_some() || self.max.is_some() {
                    return Err("min and max are for Uniform distributions.".into());
                }

                let (mean, std_dev) = match named {
                    Some(_) => (
                        self.mean.ok_or("A Normal distribution needs a mean.")?,
                        self.std_dev
                            .ok_or("A Normal distribution needs a std_dev.")?,
                    ),
                    None => (self.mean.unwrap_or(0.), self.std_dev.unwrap_or(1e-4)),
                };

                DistributionConfig::Normal {
                    config: NormalDistributionConfig {
                        mean,
                        std_dev: positive(std_dev, "std_dev")?,
                    },
                }
            }
            Some("Uniform") => {
                if self.mean.is_some() || self.std_dev.is_some() {
                    return Err("mean and std_dev are for Normal distributions.".into());
                }

                let min = self.min.ok_or("A Uniform distribution needs a min.")?;
                let max = self.max.ok_or("A Uniform distribution needs a max.")?;
                if max <= min {
                    return Err("A Uniform distribution's max must be greater than its min.".into());
                }

                DistributionConfig::Uniform {
                    config: UniformDistributionConfig { min, max },
                }
            }
            None => return Err("A Random guess needs a distribution: Normal or Uniform.".into()),
            Some(other) => {
                return Err(format!(
                    "The distribution is Normal or Uniform, not {other}."
                ));
            }
        };

        let mut random = RandomConfig::new(distribution);
        random.seed = self.seed;

        Ok(random)
    }
}

fn write_distribution(text: &mut String, distribution: &Distribution) {
    if let Some(name) = &distribution.distribution {
        let _ = writeln!(text, "distribution = {}", toml_string(name));
    }
    for (key, value) in [
        ("mean", distribution.mean),
        ("std_dev", distribution.std_dev),
        ("min", distribution.min),
        ("max", distribution.max),
    ] {
        if let Some(value) = value {
            let _ = writeln!(text, "{key} = {value:?}");
        }
    }
    if let Some(seed) = distribution.seed {
        let _ = writeln!(text, "seed = {seed}");
    }
}

fn positive(value: f64, key: &str) -> Result<PositiveFiniteF64, String> {
    PositiveFiniteF64::try_new(value).map_err(|_| format!("{key} must be positive."))
}

/// `auto`, or a size with its unit, e.g. `4 GiB`.
fn memory_limit(text: &str) -> Result<MemoryLimit, String> {
    let text = text.trim();
    if text.eq_ignore_ascii_case("auto") {
        return Ok(MemoryLimit::Auto);
    }
    if !text.chars().any(|c| c.is_ascii_alphabetic()) {
        return Err("The MP2 memory limit needs a unit, e.g. 512 MiB.".into());
    }

    let size: ByteSize = text
        .parse()
        .map_err(|error| format!("Invalid MP2 memory limit: {error}"))?;
    if size.as_u64() == 0 || size.as_u64() > isize::MAX as u64 {
        return Err("The MP2 memory limit must be positive, and addressable.".into());
    }

    Ok(MemoryLimit::Fixed(size))
}

/// A TOML string. Multi-line text is written as a multi-line literal, for readable XYZ.
pub(super) fn toml_string(text: &str) -> String {
    if text.contains('\n') && !text.contains("'''") {
        return format!("'''\n{text}'''");
    }

    let mut quoted = String::from('"');
    for c in text.chars() {
        match c {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            '\n' => quoted.push_str("\\n"),
            '\r' => quoted.push_str("\\r"),
            '\t' => quoted.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(quoted, "\\u{:04X}", c as u32);
            }
            c => quoted.push(c),
        }
    }
    quoted.push('"');

    quoted
}

/// The runfile geometry's XYZ: inline, or read from its file. `base`: the folder relative paths
/// are resolved from.
fn geometry_xyz(value: &str, base: Option<&Path>) -> io::Result<String> {
    if value.contains('\n') {
        return Ok(inline_xyz(value));
    }

    let path = Path::new(value.trim());
    let path = match base {
        _ if path.is_absolute() => path.to_owned(),
        Some(base) => base.join(path),
        None => {
            return Err(io::Error::other(format!(
                "The geometry path {value} is relative, and there's no folder to resolve it from. \
                 Give an absolute path, put the XYZ itself in a multi-line string, or use Choose \
                 input file."
            )));
        }
    };

    fs::read_to_string(&path).map_err(|error| {
        io::Error::other(format!(
            "Couldn't read the geometry {}: {error}",
            path.display()
        ))
    })
}

/// Inline XYZ: complete, or just its rows.
fn inline_xyz(text: &str) -> String {
    let lines: Vec<&str> = text
        .lines()
        .skip_while(|line| line.trim().is_empty())
        .collect();
    let complete = lines
        .first()
        .is_some_and(|line| line.trim().parse::<usize>().is_ok());

    if !complete {
        return input_geometry::xyz(text, "Molecule", usize::MAX);
    }

    let mut xyz = lines.join("\n");
    xyz.push('\n');

    xyz
}

// ---------------------------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------------------------

/// Everything "Set parameters here" sets.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RustiqParams {
    pub method: RustiqMethod,
    pub reference: Reference,
    /// A Basis Set Exchange name.
    pub basis: String,
    pub basis_custom: String,
    pub charge: i32,
    pub multiplicity: u32,
    pub guess: Guess,
    pub max_iterations: u32,
    pub convergence: f64,
    pub diis: bool,
    pub diis_history: u32,
    pub linear_dependency: f64,
    /// 0 turns screening off.
    pub schwarz: f64,
    pub frozen_orbitals: u32,
    /// MP2's work space, in GiB. 0 is RustiQ's choice.
    pub mp2_memory_gib: f32,
    /// Set from the saved prefs, or the cores, when the quantum chemistry window first opens.
    pub threads: u32,
    pub molden: bool,
    /// Rows of element, then x, y, z in Å.
    pub geometry: String,
}

impl Default for RustiqParams {
    fn default() -> Self {
        Self {
            method: RustiqMethod::default(),
            reference: Reference::default(),
            basis: "sto-3g".into(),
            basis_custom: String::new(),
            charge: 0,
            multiplicity: 1,
            guess: Guess::default(),
            max_iterations: 100,
            convergence: 1e-8,
            diis: true,
            diis_history: 6,
            linear_dependency: 1e-8,
            schwarz: 1e-12,
            frozen_orbitals: 0,
            mp2_memory_gib: 0.,
            threads: 1,
            molden: true,
            geometry: String::new(),
        }
    }
}

impl RustiqParams {
    pub fn basis(&self) -> &str {
        overridden(&self.basis, &self.basis_custom).trim()
    }

    pub fn runfile(&self) -> Runfile {
        let mp2 = (self.method == RustiqMethod::Mp2).then(|| Mp2Section {
            frozen_orbitals: self.frozen_orbitals as usize,
            memory_limit: if self.mp2_memory_gib > 0. {
                format!("{} GiB", self.mp2_memory_gib)
            } else {
                "auto".into()
            },
        });

        Runfile {
            molecule: MoleculeSection {
                geometry: GEOMETRY.into(),
                units: "Angstrom".into(),
                charge: self.charge,
                multiplicity: self.multiplicity.clamp(1, 255) as u8,
            },
            basis: BasisSection {
                name: self.basis().to_owned(),
            },
            method: MethodSection {
                hf: HfSection {
                    method: self.reference.keyword().into(),
                    max_iterations: self.max_iterations as usize,
                    convergence_threshold: self.convergence,
                    guess: GuessSection {
                        kind: self.guess.keyword().into(),
                        ..Default::default()
                    },
                    diis: DiisSection {
                        enabled: self.diis,
                        max_history: self.diis_history as usize,
                    },
                    orthogonalization: OrthogonalizationSection {
                        linear_dependency_threshold: self.linear_dependency,
                    },
                },
                mp2,
            },
            integrals: IntegralsSection {
                schwarz_threshold: self.schwarz,
            },
            cache: CacheSection::default(),
        }
    }

    /// The files a run uses, with geometry rows past `max_atoms` left out.
    pub fn preview(&self, title: &str, max_atoms: usize) -> String {
        format!(
            "# {RUNFILE}\n{}\n# {GEOMETRY}\n{}",
            self.runfile().to_toml(GEOMETRY),
            input_geometry::xyz(&self.geometry, title, max_atoms),
        )
    }

    /// A runfile with the geometry inline, for Enter input.
    pub fn text(&self, title: &str) -> String {
        let xyz = input_geometry::xyz(&self.geometry, title, usize::MAX);

        self.runfile().to_toml(&xyz)
    }

    /// These parameters, with what a runfile sets. `base`: the folder its geometry path is
    /// relative to.
    pub fn with_runfile(&self, text: &str, base: Option<&Path>) -> io::Result<Self> {
        let runfile = Runfile::parse(text)?;
        let molecule = &runfile.molecule;
        let hf = &runfile.method.hf;
        let mp2 = runfile.method.mp2.as_ref();

        let xyz = geometry_xyz(&molecule.geometry, base)?;
        let basis = runfile.basis.name.trim();
        let listed = BASIS_SETS
            .iter()
            .find(|choice| choice.value.eq_ignore_ascii_case(basis));
        let memory = mp2
            .and_then(|mp2| {
                mp2.memory_limit
                    .trim()
                    .strip_suffix("GiB")?
                    .trim()
                    .parse()
                    .ok()
            })
            .unwrap_or(0.);

        Ok(Self {
            method: if mp2.is_some() {
                RustiqMethod::Mp2
            } else {
                RustiqMethod::Hf
            },
            reference: Reference::ALL
                .iter()
                .copied()
                .find(|r| r.keyword().eq_ignore_ascii_case(&hf.method))
                .unwrap_or_default(),
            basis: listed.map_or_else(|| self.basis.clone(), |choice| choice.value.to_owned()),
            basis_custom: match listed {
                Some(_) => String::new(),
                None => basis.to_owned(),
            },
            charge: molecule.charge,
            multiplicity: molecule.multiplicity.into(),
            guess: Guess::ALL
                .iter()
                .copied()
                .find(|g| g.keyword().eq_ignore_ascii_case(&hf.guess.kind))
                .unwrap_or_default(),
            max_iterations: hf.max_iterations as u32,
            convergence: hf.convergence_threshold,
            diis: hf.diis.enabled,
            diis_history: hf.diis.max_history as u32,
            linear_dependency: hf.orthogonalization.linear_dependency_threshold,
            schwarz: runfile.integrals.schwarz_threshold,
            frozen_orbitals: mp2.map_or(self.frozen_orbitals, |mp2| mp2.frozen_orbitals as u32),
            mp2_memory_gib: memory,
            geometry: runs::xyz_rows(&xyz).unwrap_or_default(),
            ..self.clone()
        })
    }

    /// Problems RustiQ would reject, or that make for a poor run. `elements`: the geometry's.
    pub fn warnings(&self, elements: &[Option<Element>]) -> Vec<String> {
        let mut warnings = Vec::new();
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
            } else if self.method == RustiqMethod::Mp2
                && self.frozen_orbitals as i64 > (electrons - unpaired) / 2
            {
                warnings.push("More orbitals are frozen than are doubly occupied.".to_owned());
            }
        }

        if self.reference == Reference::Rhf && self.multiplicity != 1 {
            warnings.push("RHF needs a closed-shell singlet. Use Auto or UHF.".to_owned());
        }
        if elements.len() > 40 {
            warnings.push(
                "Large for RustiQ, which is experimental and unoptimized. Expect a long run; \
                 consider xTB."
                    .to_owned(),
            );
        }

        warnings
    }
}

/// Core orbitals to freeze for MP2: those below each atom's valence shell.
pub fn frozen_core(elements: &[Option<Element>]) -> Option<u32> {
    elements
        .iter()
        .map(|element| {
            let z = element.filter(|e| *e != Element::Other)?.atomic_number();

            Some(match z {
                0..=2 => 0,
                3..=10 => 1,
                11..=18 => 5,
                19..=36 => 9,
                37..=54 => 18,
                55..=86 => 34,
                _ => 50,
            })
        })
        .sum()
}

// ---------------------------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------------------------

/// One RustiQ run, ready to start.
pub struct RustiqJob {
    runfile: Runfile,
    xyz: String,
    /// The runfile as given, for Enter input and Choose input file.
    source: Option<String>,
    input_mode: &'static str,
    threads: usize,
    molden: bool,
    target: Option<MolTarget>,
    pub(crate) inputs: crate::project::qc::Inputs,
    /// For the computation status display.
    pub activity: String,
    /// Saved in the run folder, to restore the form.
    pub form: Option<Value>,
}

impl RustiqJob {
    pub(crate) fn set_inputs(&mut self, inputs: crate::project::qc::Inputs) {
        if !inputs.is_empty()
            && runs::xyz_rows(&self.xyz)
                .is_some_and(|rows| crate::project::qc::matches_rows(&inputs, &rows))
        {
            self.inputs = inputs;
        }
    }

    /// `target`: the molecule the geometry came from, if it still matches it.
    pub fn from_params(
        params: &RustiqParams,
        title: &str,
        target: Option<MolTarget>,
    ) -> io::Result<Self> {
        let xyz = input_geometry::checked_xyz(&params.geometry, title)?;

        let runfile = params.runfile();
        runfile.settings().map_err(io::Error::other)?;

        Ok(Self {
            runfile,
            xyz,
            source: None,
            input_mode: "parameters",
            threads: params.threads.max(1) as usize,
            molden: params.molden,
            target,
            inputs: Default::default(),
            activity: format!("{} of {title}", params.method.keyword()),
            form: runs::params_form(params, title),
        })
    }

    /// From a runfile. `base`: the folder its relative paths are resolved from. `params`: for
    /// the threads and outputs, which runfiles don't set.
    pub fn from_text(
        text: String,
        base: Option<&Path>,
        params: &RustiqParams,
        input_mode: &'static str,
    ) -> io::Result<Self> {
        let runfile = Runfile::parse(&text)?;
        runfile.settings().map_err(io::Error::other)?;

        let xyz = geometry_xyz(&runfile.molecule.geometry, base)?;
        let title = xyz
            .lines()
            .nth(1)
            .map(str::trim)
            .filter(|title| !title.is_empty())
            .unwrap_or("molecule")
            .to_owned();
        let method = if runfile.uses_mp2() { "MP2" } else { "HF" };

        Ok(Self {
            runfile,
            xyz,
            source: Some(text),
            input_mode,
            threads: params.threads.max(1) as usize,
            molden: params.molden,
            target: None,
            inputs: Default::default(),
            activity: format!("{method} of {title}"),
            form: Some(json!({ "input_mode": input_mode })),
        })
    }
}

/// Unwind to `compute` when a beta 2 progress callback sees cancellation.
struct Cancelled;

/// RustiQ's output as it goes: in `rustiq.out`, and the status note.
struct Progress<'a> {
    log: File,
    control: &'a RunControl,
    /// Whether the SCF iteration table's heading is written.
    iterating: bool,
}

impl Progress<'_> {
    fn line(&mut self, text: impl AsRef<str>) {
        let _ = writeln!(self.log, "{}", text.as_ref());
        let _ = self.log.flush();
    }

    fn event(&mut self, event: CalculationEvent) {
        if self.control.is_abort_requested() && !matches!(event, CalculationEvent::HfCompleted(_)) {
            panic::resume_unwind(Box::new(Cancelled));
        }

        match event {
            CalculationEvent::BasisStarted => self.control.set_note("Building the basis"),
            CalculationEvent::BasisReady { basis, elapsed } => self.line(format!(
                "Basis functions: {} (built in {:.2} s)",
                basis.nbasis(),
                elapsed.as_secs_f64()
            )),
            CalculationEvent::HfStarted { method, .. } => {
                self.control.set_note(format!("{method} setup"));
                self.line(format!("Reference: {method}"));
            }
            CalculationEvent::ScfSetup(step) => {
                self.control.set_note(setup_label(&step));
                if let ScfSetupStep::OverlapOrthogonalized(info) = step
                    && info.discarded_directions > 0
                {
                    self.line(format!(
                        "Discarded {} near-linearly-dependent basis directions",
                        info.discarded_directions
                    ));
                }
            }
            CalculationEvent::ScfIteration(iteration) => {
                if !self.iterating {
                    self.iterating = true;
                    self.line(format!(
                        "\n{:>5}  {:>23}  {:>12}  {:>12}",
                        "Iter", "Electronic energy (E_h)", "ΔE", "Residual"
                    ));
                }
                self.line(format!(
                    "{:>5}  {:>23.12}  {:>12.3e}  {:>12.3e}",
                    iteration.iteration,
                    iteration.electronic_energy,
                    iteration.delta_energy,
                    iteration.residual_norm
                ));
                self.control.set_note(format!(
                    "SCF iteration {} · ΔE {:.1e} E_h",
                    iteration.iteration, iteration.delta_energy
                ));
            }
            CalculationEvent::HfCompleted(outcome) => {
                let scf = &outcome.summary().scf;
                let state = if outcome.is_converged() {
                    "converged"
                } else {
                    "didn't converge"
                };
                self.line(format!(
                    "\nSCF {state} in {} iterations ({:.2} s)\nHF energy: {:.12} E_h",
                    scf.iterations,
                    scf.timings.total.as_secs_f64(),
                    scf.total_energy
                ));
            }
            _ => {}
        }
    }
}

fn setup_label(step: &ScfSetupStep) -> &'static str {
    match step {
        ScfSetupStep::CoreHamiltonian => "Core Hamiltonian",
        ScfSetupStep::OverlapMatrix => "Overlap integrals",
        ScfSetupStep::OverlapOrthogonalizer | ScfSetupStep::OverlapOrthogonalized(_) => {
            "Orthogonalizing the basis"
        }
        ScfSetupStep::ElectronRepulsionIntegrals => "Electron repulsion integrals",
        ScfSetupStep::InitialDensityGuess => "Initial guess",
        _ => "SCF setup",
    }
}

/// Run RustiQ to completion, keeping its files. Blocking; call it from a worker thread.
pub fn run(job: RustiqJob, control: &RunControl) -> io::Result<AdapterResult> {
    let settings = job.runfile.settings().map_err(io::Error::other)?;
    let directory = create_results_dir("rustiq")?;
    control.set_directory(&directory);
    runs::save_form(&directory, job.form.as_ref());
    crate::project::qc::save(&directory, GEOMETRY, &job.inputs)?;

    fs::write(directory.join(GEOMETRY), &job.xyz)?;
    fs::write(directory.join(RUNFILE), job.runfile.to_toml(GEOMETRY))?;
    if let Some(source) = &job.source {
        fs::write(directory.join(SOURCE), source)?;
    }

    let mut progress = Progress {
        log: File::create(directory.join(OUTPUT))?,
        control,
        iterating: false,
    };
    progress.line(format!(
        "RustiQ (rustiq-chem-core), in Molchanica\nCPU threads: {}",
        job.threads
    ));

    let mut details = match compute(&job, settings, &directory, &mut progress) {
        Ok(details) => details,
        Err(error) => {
            if error.kind() == io::ErrorKind::Interrupted {
                progress.line(format!("\n{error}"));
                return Err(error);
            }

            progress.line(format!("\nError: {error}"));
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

    details["tool_slug"] = json!("rustiq");
    details["input_mode"] = json!(job.input_mode);
    details["run_log_dir"] = json!(directory);
    details["output_files"] = json!(files);
    details["input_geometry"] = json!(directory.join(GEOMETRY));
    details["moves_atoms"] = json!(false);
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

/// The basis set, the calculation, and its analysis, as the run details.
fn compute(
    job: &RustiqJob,
    settings: Settings,
    directory: &Path,
    progress: &mut Progress,
) -> io::Result<Value> {
    if progress.control.is_abort_requested() {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"));
    }

    let geometry = Geometry::from_source(GEOMETRY, &job.xyz)
        .map_err(|error| io::Error::other(format!("Invalid geometry: {error}")))?;
    let basis = load_basis(&job.runfile.basis.name, &geometry, progress)?;

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(job.threads)
        .build()
        .map_err(io::Error::other)?;
    let outcome = pool.install(|| {
        panic::catch_unwind(AssertUnwindSafe(|| {
            calculate(job, settings, &geometry, &basis, directory, progress)
        }))
    });

    match outcome {
        Ok(result) => result,
        Err(payload) if payload.is::<Cancelled>() => {
            Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"))
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_default();

            Err(io::Error::other(format!(
                "RustiQ stopped unexpectedly. {message}"
            )))
        }
    }
}

fn calculate(
    job: &RustiqJob,
    settings: Settings,
    geometry: &Geometry,
    basis: &BasisFile,
    directory: &Path,
    progress: &mut Progress,
) -> io::Result<Value> {
    let Settings {
        molecule,
        hf,
        integrals,
        mp2,
        mut warnings,
    } = settings;
    let error = |error: &dyn std::fmt::Display| io::Error::other(error.to_string());

    let prepared = CalculationBuilder::new(geometry, basis)
        .with_molecule_config(molecule)
        .with_hf(hf)
        .with_integrals(integrals)
        .with_mp2(mp2)
        .with_basis_label(job.runfile.basis.name.clone())
        .prepare_with_events(|event| progress.event(event))
        .map_err(|e| error(&e))?;

    // Keep HF results if MP2 fails or is cancelled.
    let hf = prepared
        .run_hf_with_events(|event| progress.event(event))
        .map_err(|e| error(&e))?;

    if mp2.is_none() && progress.control.is_abort_requested() {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"));
    }

    let mut correlation = None;
    if let (Some(config), Some(solution)) = (mp2, hf.as_converged())
        && !progress.control.is_abort_requested()
    {
        progress.control.set_note("MP2");
        let result = match solution {
            AnyHfSolution::Restricted(hf) => hf.mp2(config),
            AnyHfSolution::Unrestricted(hf) => hf.mp2(config),
            _ => return Err(io::Error::other("Unsupported HF reference for MP2.")),
        };

        match result {
            Ok(result) => correlation = Some(result.correlation_energy),
            Err(error) => warnings.push(error.to_string()),
        }
    }

    let cancelled = mp2.is_some() && progress.control.is_abort_requested();
    if cancelled {
        correlation = None;
        warnings.push("MP2 cancelled. Completed Hartree–Fock results were kept.".into());
    }

    let scf = &hf.summary().scf;
    if !hf.is_converged() {
        warnings.push(format!(
            "The SCF didn't converge in {} iterations; these results aren't reliable. Turn on \
             DIIS, or raise the iteration limit.",
            scf.iterations
        ));
    }

    let reference = hf.method().to_string();
    let method = match correlation {
        Some(_) if reference == "UHF" => "UMP2".to_owned(),
        Some(_) => "MP2".to_owned(),
        None => reference,
    };
    let energy = scf.total_energy + correlation.unwrap_or_default();
    let charge = job.runfile.molecule.charge;
    let multiplicity = job.runfile.molecule.multiplicity;

    let mut details = json!({
        "summary": {
            "task": "Single-point energy",
            "method": method,
            "basis": job.runfile.basis.name,
            "charge": charge,
            "multiplicity": multiplicity,
        },
        "energy_hartree": energy,
        "hf_energy_hartree": scf.total_energy,
        "nuclear_repulsion_hartree": scf.nuclear_repulsion_energy,
        "scf_iterations": scf.iterations,
        "converged": hf.is_converged(),
        "basis_functions": prepared.get_basis().nbasis(),
        "discarded_directions": scf.orthogonalization.discarded_directions,
    });
    if cancelled {
        details["cancelled"] = json!(true);
    }
    if let Some(correlation) = correlation {
        details["mp2_correlation_hartree"] = json!(correlation);
        progress.line(format!("MP2 correlation energy: {correlation:.12} E_h"));
        progress.line(format!("MP2 total energy: {energy:.12} E_h"));
    }
    if let Some(spin) = &scf.spin {
        details["s_squared"] = json!(spin.s_squared);
        details["ideal_s_squared"] = json!(spin.ideal_s_squared);
        progress.line(format!(
            "<S²>: {:.6} (ideal {:.6})",
            spin.s_squared, spin.ideal_s_squared
        ));
    }

    let channels = match &hf {
        HfOutcome::Converged(hf) => channels(hf),
        HfOutcome::Unconverged(hf) => channels(hf),
    };
    if let Some((homo, lumo)) = frontier_orbitals(&channels) {
        details["homo_ev"] = json!(homo);
        details["lumo_ev"] = json!(lumo);
    }
    details["orbital_energies"] = orbital_energies(&channels);

    let mut data = RustiQData::from_calculation(&prepared).map_err(|e| error(&e))?;
    match population_charges(&prepared, &data, &channels, geometry) {
        Ok(charges) => {
            write_charges(progress, &charges);
            details["charges"] = charges;
        }
        Err(problem) => warnings.push(format!("No partial charges: {problem}")),
    }

    if job.molden {
        if let Err(problem) = write_molden(&mut data, &hf, &directory.join(MOLDEN)) {
            details["orbital_warning"] = json!(problem);
        }
    }

    if !warnings.is_empty() {
        for warning in &warnings {
            progress.line(format!("Warning: {warning}"));
        }
        details["warnings"] = json!(warnings);
    }

    Ok(details)
}

/// RustiQ's dense matrices and vectors.
type Matrix = MoCoefficients<Restricted>;
type Vector = OrbitalEnergies<Restricted>;

/// One set of orbitals: all of RHF's, or UHF's α or β.
struct Channel<'a> {
    spin: &'static str,
    coefficients: &'a Matrix,
    energies: &'a Vector,
    occupied: usize,
    /// Electrons per occupied orbital.
    occupancy: f64,
}

fn channels<State>(hf: &AnyHfSolution<State>) -> Vec<Channel<'_>> {
    if let Some(rhf) = hf.as_restricted() {
        return vec![Channel {
            spin: "",
            coefficients: rhf.mo_coefficients(),
            energies: rhf.orbital_energies(),
            occupied: *rhf.occupied_orbitals(),
            occupancy: 2.,
        }];
    }

    let Some(uhf) = hf.as_unrestricted() else {
        return Vec::new();
    };
    let coefficients = uhf.mo_coefficients();
    let energies = uhf.orbital_energies();
    let occupied = uhf.occupied_orbitals();

    vec![
        Channel {
            spin: "α",
            coefficients: coefficients.alpha(),
            energies: energies.alpha(),
            occupied: *occupied.alpha(),
            occupancy: 1.,
        },
        Channel {
            spin: "β",
            coefficients: coefficients.beta(),
            energies: energies.beta(),
            occupied: *occupied.beta(),
            occupancy: 1.,
        },
    ]
}

/// HOMO and LUMO energies in eV, over both spins.
fn frontier_orbitals(channels: &[Channel]) -> Option<(f64, f64)> {
    let homo = channels
        .iter()
        .filter_map(|channel| {
            let index = channel.occupied.checked_sub(1)?;
            channel.energies.as_slice().get(index).copied()
        })
        .reduce(f64::max)?;
    let lumo = channels
        .iter()
        .filter_map(|channel| channel.energies.as_slice().get(channel.occupied).copied())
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
                    let occupation = if i < channel.occupied {
                        channel.occupancy
                    } else {
                        0.
                    };

                    json!({
                        "index": i + 1,
                        "spin": channel.spin,
                        "occupation": occupation,
                        "energy_hartree": energy,
                    })
                })
        })
        .collect();

    Value::Array(orbitals)
}

/// Mulliken and Löwdin charges, from the HF density.
fn population_charges(
    prepared: &PreparedCalculation,
    data: &RustiQData,
    channels: &[Channel],
    geometry: &Geometry,
) -> Result<Value, String> {
    let overlap = prepared.get_basis().overlap_ints();
    let n = overlap.nrows();

    let context = data
        .calculation()
        .ok_or("RustiQ didn't describe the basis.")?;
    let centers: Vec<[f64; 3]> = context.atoms().map(|(_, position)| position).collect();
    let ao_atoms: Vec<usize> = context
        .basis()
        .map(|ao| nearest(&centers, ao.center()))
        .collect();
    if channels.is_empty() || ao_atoms.len() != n || centers.len() != geometry.atoms.len() {
        return Err("the orbitals don't match the basis.".into());
    }

    let mut density = Matrix::zeros(n, n);
    for channel in channels {
        if channel.coefficients.nrows() != n {
            return Err("the orbitals don't match the basis.".into());
        }
        let occupied = channel.coefficients.columns(0, channel.occupied);
        density += occupied * occupied.transpose() * channel.occupancy;
    }

    let eigen = overlap.clone().symmetric_eigen();
    let roots = eigen.eigenvalues.map(|value| value.max(0.).sqrt());
    let root = &eigen.eigenvectors * Matrix::from_diagonal(&roots) * eigen.eigenvectors.transpose();

    let mulliken_populations = &density * &overlap;
    let lowdin_populations = &root * &density * &root;

    let numbers: Vec<f64> = geometry
        .atoms
        .iter()
        .map(|atom| atom.element.atomic_number() as f64)
        .collect();
    let mut mulliken = numbers.clone();
    let mut lowdin = numbers;
    for (ao, &atom) in ao_atoms.iter().enumerate() {
        mulliken[atom] -= mulliken_populations[(ao, ao)];
        lowdin[atom] -= lowdin_populations[(ao, ao)];
    }

    let elements: Vec<&str> = geometry
        .atoms
        .iter()
        .map(|atom| atom.element.symbol())
        .collect();

    Ok(json!({
        "Mulliken": { "elements": elements, "values": mulliken },
        "Löwdin": { "elements": elements, "values": lowdin },
    }))
}

/// The index of the atom nearest `point`.
fn nearest(atoms: &[[f64; 3]], point: [f64; 3]) -> usize {
    let distance =
        |atom: &[f64; 3]| -> f64 { atom.iter().zip(point).map(|(a, b)| (a - b).powi(2)).sum() };

    (0..atoms.len())
        .min_by(|&a, &b| distance(&atoms[a]).total_cmp(&distance(&atoms[b])))
        .unwrap_or_default()
}

fn write_charges(progress: &mut Progress, charges: &Value) {
    let column = |scheme: &str| -> Vec<f64> {
        charges[scheme]["values"]
            .as_array()
            .map(|values| values.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    };
    let (mulliken, lowdin) = (column("Mulliken"), column("Löwdin"));
    let elements = charges["Mulliken"]["elements"]
        .as_array()
        .cloned()
        .unwrap_or_default();

    progress.line(format!(
        "\n{:>6}  {:>10}  {:>10}",
        "Atom", "Mulliken", "Löwdin"
    ));
    for (i, element) in elements.iter().enumerate() {
        progress.line(format!(
            "{:>6}  {:>+10.5}  {:>+10.5}",
            format!("{}{}", element.as_str().unwrap_or("?"), i + 1),
            mulliken.get(i).copied().unwrap_or_default(),
            lowdin.get(i).copied().unwrap_or_default(),
        ));
    }
}

/// The converged orbitals, as Molden.
fn write_molden(data: &mut RustiQData, hf: &HfOutcome, path: &Path) -> Result<(), String> {
    let hf = hf
        .as_converged()
        .ok_or("The SCF didn't converge, so no orbitals were saved.")?;
    let failed = |error: &dyn std::fmt::Display| format!("Couldn't write the orbitals: {error}");

    let artifact = match hf {
        AnyHfSolution::Restricted(hf) => hf.as_scf().to_artifact(),
        AnyHfSolution::Unrestricted(hf) => hf.as_scf().to_artifact(),
        _ => return Err("Couldn't write the orbitals of this kind of HF.".into()),
    }
    .map_err(|e| failed(&e))?;

    data.set::<ConvergedHfArtifact>(&artifact)
        .map_err(|e| failed(&e))?;
    let export = data.export(ExportFormat::Molden).map_err(|e| failed(&e))?;
    let file = File::create(path).map_err(|e| failed(&e))?;

    export.write_to(file).map_err(|e| failed(&e))
}

// ---------------------------------------------------------------------------------------------
// Basis sets
// ---------------------------------------------------------------------------------------------

/// A basis set from the local store, downloaded from the Basis Set Exchange the first time.
fn load_basis(name: &str, geometry: &Geometry, progress: &mut Progress) -> io::Result<BasisFile> {
    let name = name.trim();
    let id = BasisId::new(name).map_err(|error| io::Error::other(error.to_string()))?;
    let directory = require_data_root()?.join("rustiq").join("basis");
    let path = directory.join(format!("{}.json", id.as_str()));

    if path.is_file() {
        progress.line(format!("Basis set: {name}, from {}", path.display()));
        return read_basis(&fs::read(&path)?, name, geometry);
    }

    progress
        .control
        .set_note(format!("Downloading the {name} basis set"));
    let bytes = download_basis(name)?;
    let basis = read_basis(&bytes, name, geometry)?;

    fs::create_dir_all(&directory)?;
    let partial = path.with_extension("json.part");
    fs::write(&partial, &bytes)?;
    fs::rename(&partial, &path)?;
    progress.line(format!(
        "Basis set: {name}, downloaded from the Basis Set Exchange to {}",
        path.display()
    ));

    Ok(basis)
}

fn read_basis(bytes: &[u8], name: &str, geometry: &Geometry) -> io::Result<BasisFile> {
    let invalid =
        |error| io::Error::other(format!("RustiQ can't read the {name} basis set: {error}"));

    let mut basis: Value = serde_json::from_slice(bytes).map_err(invalid)?;
    if let Some(elements) = basis.get_mut("elements").and_then(Value::as_object_mut) {
        let used: HashSet<_> = geometry
            .atoms
            .iter()
            .map(|atom| atom.element.atomic_number().to_string())
            .collect();

        // BSE's nested ECP coefficients cannot be deserialized by RustiQ.
        elements.retain(|number, _| used.contains(number));
        for (number, element) in elements {
            let core_electrons = element["ecp_electrons"].as_u64().unwrap_or_default();
            let has_potentials = element["ecp_potentials"]
                .as_array()
                .is_some_and(|potentials| !potentials.is_empty());
            if core_electrons != 0 || has_potentials {
                return Err(io::Error::other(format!(
                    "The {name} basis set uses an effective core potential for element Z={number}. \
                     RustiQ requires an all-electron basis for that element."
                )));
            }
        }
    }

    serde_json::from_value(basis).map_err(invalid)
}

fn download_basis(name: &str) -> io::Result<Vec<u8>> {
    let encoded: String = name
        .bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() || b"-._~".contains(&byte) {
                char::from(byte).to_string()
            } else {
                format!("%{byte:02X}")
            }
        })
        .collect();
    let url = format!("{BSE}/api/basis/{encoded}/format/json");

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(120)))
        .http_status_as_error(false)
        .build()
        .into();
    let mut response = agent
        .get(&url)
        .header("User-Agent", "Molchanica")
        .call()
        .map_err(|error| {
            io::Error::other(format!(
                "Couldn't download the {name} basis set from the Basis Set Exchange: {error}"
            ))
        })?;

    let status = response.status();
    if status == 404 {
        return Err(io::Error::other(format!(
            "The Basis Set Exchange has no basis set named {name}."
        )));
    }
    if !status.is_success() {
        return Err(io::Error::other(format!(
            "The Basis Set Exchange returned {status} for the {name} basis set."
        )));
    }

    let mut bytes = Vec::new();
    response
        .body_mut()
        .as_reader()
        .take(MAX_BASIS_BYTES)
        .read_to_end(&mut bytes)?;

    Ok(bytes)
}
