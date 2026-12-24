//! ORCA quantum chemistry: inputs built from parameters, runs in a kept results folder, and reading
//! results back from ORCA's output. The UI is in `ui::popup::quantum_chem_native::orca`.
//!
//! [ORCA manual](https://www.faccts.de/docs/orca/7.0/manual/)
//! [Recommendations for methods, basis sets etc](https://www.faccts.de/docs/orca/7.0/manual/contents/quickstartguide/recommendations.html)

use std::{
    collections::HashMap,
    fmt::Write as _,
    fs, io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::LazyLock,
    time::{SystemTime, UNIX_EPOCH},
};

pub use bio_files::orca::run::{is_bare_file_name, referenced_files};
use bio_files::orca::{
    GeomOptThresh,
    basis_sets::{BasisSet, BasisSetCategory},
    dynamics::{Dynamics, Thermostat},
    method::{keyword_is_native_xtb, keyword_is_surff, keyword_is_xtb, keyword_uses_basis},
    output,
    run::{helper_program, requested_procs},
};
pub(crate) use bio_files::qc_keyword_enum as keyword_enum;
pub use bio_files::{
    orca::OrcaTask,
    qc::{Choice, electron_count, overridden},
};
use lin_alg::f64::Vec3;
use mol_defs::molecules::MolType;
use na_seq::Element;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    ScanPeak,
    atom_order::same_atoms,
    input_geometry::{self, OrcaGeometry},
    progress::{self, ProgressWatcher},
    runs,
};
use crate::external_tools::{
    RunControl, Tool, find_executable, paths::find_on_path, process::run_tool_with_io,
    process_executables_dir, run_tool_logged, shared_adapter::AdapterResult,
};
use crate::project::qc;

mod goat;
pub(crate) mod qmmm;
pub(crate) use goat::{
    ENSEMBLE_INPUT as GOAT_ENSEMBLE_INPUT, GoatKind, GoatMetric, GoatParams, GoatUphill,
};

/// The base name of every run's files: ORCA names its outputs after the input.
const BASE: &str = "input";
const MOLDEN_REQUEST: &str = "# Molchanica export Molden orbitals";
const DENSITY_CUBE: &str = "electron-density.cube";
const ESP_CUBE: &str = "input.scfp.esp.cube";
const ESP_REQUEST: &str = "# Molchanica ESP cube grid: ";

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

/// Methods offered in the dropdown. Any other ORCA method can be typed in.
#[rustfmt::skip]
pub const METHODS: &[Choice] = &[
    c("r2SCAN-3c", "r2SCAN-3c", "Composite (built-in basis)", "Meta-GGA composite. A robust, fast default for geometries and energies."),
    c("B97-3c", "B97-3c", "Composite (built-in basis)", "GGA composite. Faster than r2SCAN-3c."),
    c("wB97X-3c", "ωB97X-3c", "Composite (built-in basis)", "Range-separated hybrid composite. Good for energies and excited states."),
    c("PBEh-3c", "PBEh-3c", "Composite (built-in basis)", "Hybrid composite."),
    c("B3LYP-3c", "B3LYP-3c", "Composite (built-in basis)", "Hybrid composite."),
    c("HF-3c", "HF-3c", "Composite (built-in basis)", "Hartree–Fock composite. Very fast; large systems."),
    c("SURFF", "SURFF", "Force field (no basis)", "ORCA 7's universal force field, for any element. Fastest; no wavefunction. Good for conformers, pre-optimization and MD."),
    c("g-xTB", "g-xTB", "Semi-empirical (no basis)", "Tight-binding, near hybrid-DFT quality. Needs xtb with g-xTB support."),
    c("XTB2", "GFN2-xTB", "Semi-empirical (no basis)", "Tight-binding. Very fast; conformer searches and pre-optimization."),
    c("Native-GFN2-xTB", "GFN2-xTB (ORCA native)", "Semi-empirical (no basis)", "ORCA's built-in GFN2-xTB. Supports transition-state searches and IRC."),
    c("XTB1", "GFN1-xTB", "Semi-empirical (no basis)", "Tight-binding."),
    c("XTB0", "GFN0-xTB", "Semi-empirical (no basis)", "Non-self-consistent tight-binding."),
    c("AM1", "AM1", "Semi-empirical (no basis)", "NDDO semi-empirical."),
    c("PM3", "PM3", "Semi-empirical (no basis)", "NDDO semi-empirical."),
    c("HF", "Hartree–Fock", "Hartree–Fock", "No electron correlation."),
    c("BP86", "BP86", "GGA", ""),
    c("BLYP", "BLYP", "GGA", ""),
    c("PBE", "PBE", "GGA", ""),
    c("revPBE", "revPBE", "GGA", ""),
    c("B97-D3", "B97-D3", "GGA", "Includes D3 dispersion."),
    c("r2SCAN", "r2SCAN", "Meta-GGA", ""),
    c("TPSS", "TPSS", "Meta-GGA", ""),
    c("SCANFUNC", "SCAN", "Meta-GGA", ""),
    c("B97M-V", "B97M-V", "Meta-GGA", "Includes VV10 dispersion."),
    c("B97M-D4", "B97M-D4", "Meta-GGA", "Includes D4 dispersion."),
    c("B3LYP", "B3LYP", "Hybrid", ""),
    c("PBE0", "PBE0", "Hybrid", ""),
    c("TPSSh", "TPSSh", "Hybrid", ""),
    c("r2SCAN0", "r2SCAN0", "Hybrid", ""),
    c("r2SCANh", "r2SCANh", "Hybrid", ""),
    c("M06", "M06", "Hybrid", ""),
    c("M062X", "M06-2X", "Hybrid", ""),
    c("PW6B95", "PW6B95", "Hybrid", ""),
    c("BHANDHLYP", "BHandHLYP", "Hybrid", ""),
    c("wB97X-D4", "ωB97X-D4", "Range-separated hybrid", "Includes D4 dispersion."),
    c("wB97X-V", "ωB97X-V", "Range-separated hybrid", "Includes VV10 dispersion."),
    c("wB97M-V", "ωB97M-V", "Range-separated hybrid", "Includes VV10 dispersion."),
    c("wB97M-D4", "ωB97M-D4", "Range-separated hybrid", "Includes D4 dispersion."),
    c("wB97X-D3", "ωB97X-D3", "Range-separated hybrid", "Includes D3 dispersion."),
    c("CAM-B3LYP", "CAM-B3LYP", "Range-separated hybrid", ""),
    c("wr2SCAN", "ωr2SCAN", "Range-separated hybrid", ""),
    c("B2PLYP", "B2PLYP", "Double hybrid", ""),
    c("revDSD-PBEP86-D4/2021", "revDSD-PBEP86-D4", "Double hybrid", "Includes D4 dispersion."),
    c("PWPB95", "PWPB95", "Double hybrid", ""),
    c("wB97X-2", "ωB97X-2", "Double hybrid", ""),
    c("wB2PLYP", "ωB2PLYP", "Double hybrid", ""),
    c("RI-MP2", "RI-MP2", "Wavefunction", "Set the aux basis to AutoAux, or add a /C basis."),
    c("RI-SCS-MP2", "RI-SCS-MP2", "Wavefunction", "Set the aux basis to AutoAux, or add a /C basis."),
    c("OO-RI-MP2", "OO-RI-MP2", "Wavefunction", "Set the aux basis to AutoAux, or add a /C basis."),
    c("DLPNO-MP2", "DLPNO-MP2", "Wavefunction", "Set the aux basis to AutoAux, or add a /C basis."),
    c("CCSD", "CCSD", "Wavefunction", "Small molecules only."),
    c("CCSD(T)", "CCSD(T)", "Wavefunction", "Small molecules only."),
    c("DLPNO-CCSD(T)", "DLPNO-CCSD(T)", "Wavefunction", "Near-CCSD(T) for large molecules. Set the aux basis to AutoAux, or add a /C basis."),
    c("DLPNO-CCSD(T1)", "DLPNO-CCSD(T1)", "Wavefunction", "Iterative triples. Set the aux basis to AutoAux, or add a /C basis."),
];

/// Solvents for the implicit solvation models, spelled as ORCA keywords. Any other ORCA solvent
/// can be typed in. Not every model supports every solvent; ORCA reports it if not.
#[rustfmt::skip]
pub const SOLVENTS: &[Choice] = &[
    c("water", "Water", "", ""),
    c("acetonitrile", "Acetonitrile", "", ""),
    c("acetone", "Acetone", "", ""),
    c("aceticacid", "Acetic acid", "", ""),
    c("aniline", "Aniline", "", ""),
    c("benzene", "Benzene", "", ""),
    c("butanol", "1-Butanol", "", ""),
    c("ccl4", "Carbon tetrachloride", "", ""),
    c("ch2cl2", "Dichloromethane", "", ""),
    c("chloroform", "Chloroform", "", ""),
    c("chlorobenzene", "Chlorobenzene", "", ""),
    c("cs2", "Carbon disulfide", "", ""),
    c("cyclohexane", "Cyclohexane", "", ""),
    c("1,2-dichloroethane", "1,2-Dichloroethane", "", ""),
    c("diethylether", "Diethyl ether", "", ""),
    c("dioxane", "1,4-Dioxane", "", ""),
    c("dmf", "DMF", "", ""),
    c("dmso", "DMSO", "", ""),
    c("ethanol", "Ethanol", "", ""),
    c("ethylacetate", "Ethyl acetate", "", ""),
    c("heptane", "Heptane", "", ""),
    c("hexane", "Hexane", "", ""),
    c("isopropanol", "2-Propanol", "", ""),
    c("methanol", "Methanol", "", ""),
    c("nitromethane", "Nitromethane", "", ""),
    c("octanol", "1-Octanol", "", "Dry 1-octanol."),
    c("woctanol", "1-Octanol (water-saturated)", "", "ALPB and ddCOSMO only."),
    c("propanol", "1-Propanol", "", ""),
    c("pyridine", "Pyridine", "", ""),
    c("thf", "THF", "", ""),
    c("toluene", "Toluene", "", ""),
    c("conductor", "Conductor (ε = ∞)", "", "CPCM only."),
];

/// Named solvents in ORCA's openCOSMO-RS database.
pub static COSMORS_SOLVENTS: LazyLock<Vec<Choice>> = LazyLock::new(|| {
    SOLVENTS
        .iter()
        .filter_map(|choice| match choice.value {
            "woctanol" | "conductor" => None,
            "octanol" => Some(Choice {
                value: "1-octanol",
                ..*choice
            }),
            _ => Some(*choice),
        })
        .collect()
});

/// Whether `method` needs a basis set written beside it.
pub fn method_has_basis(method: &str) -> bool {
    keyword_uses_basis(method)
}

/// Whether `method` is xTB, which takes the xTB solvation models.
fn is_xtb(method: &str) -> bool {
    keyword_is_xtb(method)
}

/// Run in the xtb program, rather than ORCA itself.
fn is_external_xtb(method: &str) -> bool {
    is_xtb(method) && !keyword_is_native_xtb(method)
}

/// A force field: no electrons, so no wavefunction or bond orders.
fn is_surff(method: &str) -> bool {
    keyword_is_surff(method)
}

pub(super) fn water_solvation(method: &str) -> Solvation {
    if is_xtb(method) || is_surff(method) {
        Solvation::Alpb
    } else {
        Solvation::Cpcm
    }
}

/// No wavefunction for orbitals, densities or Mayer bond orders.
fn lacks_wavefunction(method: &str) -> bool {
    is_external_xtb(method) || is_surff(method)
}

keyword_enum! {
    /// The NEB variant.
    NebKind {
        Neb => ("NEB", "NEB", "Minimum energy path only."),
        NebCi => ("Climbing image (NEB-CI)", "NEB-CI", "The highest image climbs to the saddle point."),
        #[default]
        NebTs => ("Transition state (NEB-TS)", "NEB-TS", "CI-NEB, then a TS optimization from the climbing image."),
        FastNebTs => ("Fast NEB-TS", "FAST-NEB-TS", "One NEB iteration, then a TS optimization. Cheap; less robust."),
        LooseNebTs => ("Loose NEB-TS", "LOOSE-NEB-TS", "Looser NEB convergence, then a TS optimization."),
        TightNebTs => ("Tight NEB-TS", "TIGHT-NEB-TS", "Tighter NEB convergence, then a TS optimization."),
        ZoomNeb => ("Zoom NEB", "ZOOM-NEB", "NEB, then a finer NEB around the peak."),
        ZoomNebCi => ("Zoom NEB-CI", "ZOOM-NEB-CI", "CI-NEB, then a finer CI-NEB around the peak."),
        ZoomNebTs => ("Zoom NEB-TS", "ZOOM-NEB-TS", "NEB, a finer NEB around the peak, then a TS optimization."),
    }
}

impl NebKind {
    /// Whether it ends with a TS optimization.
    pub fn finds_ts(self) -> bool {
        matches!(
            self,
            Self::NebTs | Self::FastNebTs | Self::LooseNebTs | Self::TightNebTs | Self::ZoomNebTs
        )
    }
}

/// The NEB product file, as the input names it.
pub const NEB_PRODUCT: &str = "product.xyz";

keyword_enum! {
    IrcDirection {
        #[default]
        Both => ("Both", "both", "Follow both sides of the transition state."),
        Forward => ("Forward", "forward", "Follow the forward side of the mode."),
        Backward => ("Backward", "backward", "Follow the backward side of the mode."),
    }
}

keyword_enum! {
    /// How frequencies are computed.
    FreqKind {
        #[default]
        Analytic => ("Analytic", "Freq", "Analytic Hessian. Fast, where the method supports it."),
        Numeric => ("Numeric", "NumFreq", "Finite differences of gradients. Works for any method with gradients."),
    }
}

keyword_enum! {
    ChargeScheme {
        #[default]
        Mbis => ("MBIS", "MBIS", "Minimal basis iterative stockholder. Accurate; slow."),
        Chelpg => ("CHELPG", "CHELPG", "Fit to the electrostatic potential."),
        Hirshfeld => ("Hirshfeld", "Hirshfeld", "Hirshfeld population analysis."),
    }
}

keyword_enum! {
    Reference {
        #[default]
        Auto => ("Auto", "", "Restricted for closed shells; unrestricted otherwise."),
        Restricted => ("Restricted", "RHF", "RHF / RKS."),
        Unrestricted => ("Unrestricted", "UHF", "UHF / UKS."),
        RestrictedOpen => ("Restricted open-shell", "ROHF", "ROHF / ROKS."),
    }
}

keyword_enum! {
    Dispersion {
        #[default]
        None => ("None", "", "No dispersion correction, beyond any the method includes."),
        D4 => ("D4", "D4", "Recommended for DFT functionals without dispersion."),
        D3Bj => ("D3(BJ)", "D3BJ", "D3 with Becke–Johnson damping."),
        D3Zero => ("D3(0)", "D3ZERO", "D3 with zero damping."),
        Nl => ("VV10 (NL)", "NL", "Non-local VV10 dispersion."),
    }
}

keyword_enum! {
    RiApprox {
        #[default]
        Default => ("Default", "", "ORCA's default; RIJCOSX for hybrid DFT."),
        RijCosx => ("RIJCOSX", "RIJCOSX", "RI for Coulomb, seminumerical exchange."),
        RijOnx => ("RIJONX", "RIJONX", "RI for Coulomb, exact exchange."),
        Rijk => ("RIJK", "RIJK", "RI for Coulomb and exchange."),
        NoRi => ("No RI", "NORI", "Exact integrals. Slow."),
    }
}

keyword_enum! {
    AuxBasis {
        #[default]
        Default => ("Default", "", "ORCA picks one where it can."),
        AutoAux => ("AutoAux", "AutoAux", "Generate auxiliary bases automatically. Works with any orbital basis and method."),
        Def2J => ("def2/J", "def2/J", "Coulomb fitting."),
        Def2Jk => ("def2/JK", "def2/JK", "Coulomb and exchange fitting."),
    }
}

keyword_enum! {
    ScfConv {
        #[default]
        Default => ("Default", "", "ORCA's default for the task."),
        Loose => ("Loose", "LooseSCF", ""),
        Normal => ("Normal", "NormalSCF", ""),
        Strong => ("Strong", "StrongSCF", ""),
        Tight => ("Tight", "TightSCF", "Recommended for frequencies and properties."),
        VeryTight => ("Very tight", "VeryTightSCF", ""),
        Extreme => ("Extreme", "ExtremeSCF", ""),
    }
}

keyword_enum! {
    ScfAid {
        #[default]
        None => ("None", "", ""),
        SlowConv => ("SlowConv", "SlowConv", "Damping for difficult SCFs, e.g. transition metals."),
        VerySlowConv => ("VerySlowConv", "VerySlowConv", "Stronger damping."),
    }
}

keyword_enum! {
    DftGrid {
        #[default]
        Default => ("Default", "", "DefGrid2."),
        DefGrid1 => ("DefGrid1", "DefGrid1", "Coarse; fast."),
        DefGrid2 => ("DefGrid2", "DefGrid2", ""),
        DefGrid3 => ("DefGrid3", "DefGrid3", "Fine; for difficult functionals or tight results."),
    }
}

keyword_enum! {
    Solvation {
        #[default]
        None => ("None (gas phase)", "", ""),
        Cpcm => ("CPCM", "CPCM", "Conductor-like polarizable continuum."),
        Cpcmc => ("CPCMC", "CPCMC", "CPCM with the COSMO epsilon function."),
        Smd => ("SMD", "SMD", "CPCM with SMD non-electrostatic terms. Best for solvation free energies."),
        Alpb => ("ALPB (xTB, SURFF)", "ALPB", "xTB methods and SURFF only."),
        DdCosmo => ("ddCOSMO (xTB)", "DDCOSMO", "xTB methods only."),
        CpcmX => ("CPCM-X (xTB)", "CPCMX", "xTB methods only."),
    }
}

keyword_enum! {
    /// A coordinate a relaxed surface scan steps.
    ScanKind {
        #[default]
        Bond => ("Bond", "B", "Distance between 2 atoms, in Å."),
        Angle => ("Angle", "A", "Angle between 3 atoms, in degrees."),
        Dihedral => ("Dihedral", "D", "Dihedral angle of 4 atoms, in degrees."),
    }
}

impl ScanKind {
    pub fn atom_count(self) -> usize {
        match self {
            Self::Bond => 2,
            Self::Angle => 3,
            Self::Dihedral => 4,
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::Bond => " Å",
            _ => "°",
        }
    }

    /// A starting range, for when no value can be measured.
    fn default_range(self) -> (f64, f64) {
        match self {
            Self::Bond => (1., 2.),
            Self::Angle => (100., 140.),
            Self::Dihedral => (0., 180.),
        }
    }
}

/// ORCA scans at most this many coordinates at once.
pub const MAX_SCAN_COORDS: usize = 3;

/// One coordinate of a relaxed surface scan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScanCoord {
    pub kind: ScanKind,
    /// Geometry row indices, from 0, as ORCA counts. Only the first `kind.atom_count()` are used.
    pub atoms: [u32; 4],
    pub start: f64,
    pub end: f64,
    /// Points, including both ends.
    pub steps: u32,
}

impl Default for ScanCoord {
    fn default() -> Self {
        let (start, end) = ScanKind::default().default_range();

        Self {
            kind: ScanKind::default(),
            atoms: [0, 1, 2, 3],
            start,
            end,
            steps: 11,
        }
    }
}

impl ScanCoord {
    pub fn atoms(&self) -> &[u32] {
        &self.atoms[..self.kind.atom_count()]
    }

    pub fn atoms_mut(&mut self) -> &mut [u32] {
        &mut self.atoms[..self.kind.atom_count()]
    }

    /// E.g. `B 0 6`.
    pub fn name(&self) -> String {
        let atoms: Vec<String> = self.atoms().iter().map(u32::to_string).collect();

        format!("{} {}", self.kind.keyword(), atoms.join(" "))
    }

    /// The scan block row, e.g. `B 0 6 = 1.45, 3.0, 40`.
    fn line(&self) -> String {
        format!(
            "{} = {}, {}, {}",
            self.name(),
            number(self.start),
            number(self.end),
            self.steps
        )
    }

    /// Set the range to suit the kind: from the current value where it can be measured.
    pub fn reset_range(&mut self, positions: Option<&[Vec3]>) {
        let (start, end) = self.kind.default_range();

        match positions.and_then(|positions| self.measure(positions)) {
            Some(value) => {
                self.start = round_to(value, 3);
                self.end = self.start + end - start;
            }
            None => (self.start, self.end) = (start, end),
        }
    }

    /// The coordinate's value at `positions`, in Å or degrees.
    pub fn measure(&self, positions: &[Vec3]) -> Option<f64> {
        let p: Vec<Vec3> = self
            .atoms()
            .iter()
            .map(|&i| positions.get(i as usize).copied())
            .collect::<Option<_>>()?;

        Some(match p.as_slice() {
            &[a, b] => (b - a).magnitude(),
            &[a, b, c] => (a - b)
                .to_normalized()
                .dot((c - b).to_normalized())
                .clamp(-1., 1.)
                .acos()
                .to_degrees(),
            &[a, b, c, d] => {
                let axis = (c - b).to_normalized();
                let v = (a - b) - axis * (a - b).dot(axis);
                let w = (d - c) - axis * (d - c).dot(axis);

                axis.cross(v).dot(w).atan2(v.dot(w)).to_degrees()
            }
            _ => return None,
        })
    }
}

pub fn round_to(value: f64, decimals: i32) -> f64 {
    let scale = 10_f64.powi(decimals);

    (value * scale).round() / scale
}

/// A number for an input, with up to 4 decimals and no trailing zeros, e.g. `1.45` or `3.0`.
fn number(value: f64) -> String {
    let text = format!("{value:.4}");
    let text = text.trim_end_matches('0');

    match text.strip_suffix('.') {
        Some(whole) => format!("{whole}.0"),
        None => text.to_owned(),
    }
}

/// ORCA's default `Mayer_BondOrderThresh`.
pub const MAYER_THRESH_DEFAULT: f32 = 0.1;

keyword_enum! {
    MdThermostat {
        #[default]
        Csvr => ("CSVR", "CSVR", "Canonical sampling through velocity rescaling."),
        Nhc => ("Nosé–Hoover chain", "NHC", ""),
        Berendsen => ("Berendsen", "Berendsen", "For early equilibration only."),
        None => ("None (NVE)", "None", ""),
    }
}

impl MdThermostat {
    pub fn to_orca(self) -> Thermostat {
        match self {
            Self::Csvr => Thermostat::Csvr,
            Self::Nhc => Thermostat::Nhc,
            Self::Berendsen => Thermostat::Berendsen,
            Self::None => Thermostat::None,
        }
    }
}

keyword_enum! {
    /// The molecular-mechanics side of QM/MM.
    QmmmMm {
        #[default]
        OrcaFf => ("Force field file", "QMMM", "A classical force field in ORCA's .ORCAFF.prms format, e.g. converted from Amber or CHARMM."),
        Surff => ("SURFF", "QM/SURFF", "ORCA 7's universal force field: no parameter file, any element. Electrostatic embedding; no implicit solvent."),
    }
}

/// The geometry-optimization thresholds, for the dropdown.
pub const OPT_THRESHOLDS: [GeomOptThresh; 4] = [
    GeomOptThresh::Loose,
    GeomOptThresh::Opt,
    GeomOptThresh::Tight,
    GeomOptThresh::VeryTight,
];

/// The basis set categories, for the dropdown.
pub const BASIS_CATEGORIES: [BasisSetCategory; 5] = [
    BasisSetCategory::KarlseruheDef2,
    BasisSetCategory::Ahlrich,
    BasisSetCategory::KarlseruheDhf,
    BasisSetCategory::Pople,
    BasisSetCategory::CorrelationConsistent,
];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OrcaPlots {
    pub wavefunction: bool,
    pub density: bool,
    pub esp: bool,
    pub grid_points: u32,
    pub alpha: String,
    pub beta: String,
}

impl Default for OrcaPlots {
    fn default() -> Self {
        Self {
            wavefunction: true,
            density: false,
            esp: false,
            grid_points: 40,
            alpha: String::new(),
            beta: String::new(),
        }
    }
}

impl OrcaPlots {
    fn selected(&self) -> bool {
        self.density || self.esp || !self.alpha.trim().is_empty() || !self.beta.trim().is_empty()
    }

    fn orbitals(&self) -> Result<Vec<(u32, u32)>, &'static str> {
        let mut orbitals = Vec::new();
        for (spin, indices) in [(0, &self.alpha), (1, &self.beta)] {
            for index in indices.split(|c: char| c == ',' || c.is_whitespace()) {
                if !index.is_empty() {
                    let index = index.parse().map_err(|_| {
                        "Enter orbital indices as nonnegative integers separated by spaces or commas."
                    })?;
                    orbitals.push((spin, index));
                }
            }
        }
        orbitals.sort_unstable();
        orbitals.dedup();

        Ok(orbitals)
    }

    fn block(&self) -> Option<String> {
        let orbitals = self.orbitals().ok()?;
        if !self.density && !self.esp && orbitals.is_empty() {
            return None;
        }

        let grid = self.grid_points;
        let mut block = format!(
            "%plots\n  dim1 {grid}\n  dim2 {grid}\n  dim3 {grid}\n  Format Gaussian_Cube\n"
        );
        if self.density || self.esp {
            let _ = writeln!(block, "  ElDens(\"{DENSITY_CUBE}\");");
        }
        for (spin, index) in orbitals {
            let channel = if spin == 0 { "alpha" } else { "beta" };
            let _ = writeln!(
                block,
                "  MO(\"orbital-{channel}-{index}.cube\",{index},{spin});"
            );
        }
        block.push_str("end");

        Some(block)
    }
}

/// `bio_files`' ORCA types in saved forms, by keyword or name, as they have no serde.
mod saved {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    use super::{BASIS_CATEGORIES, BasisSet, BasisSetCategory, GeomOptThresh, OPT_THRESHOLDS};

    pub fn ser_basis<S: Serializer>(basis: &BasisSet, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&basis.keyword())
    }

    pub fn de_basis<'de, D: Deserializer<'de>>(d: D) -> Result<BasisSet, D::Error> {
        let keyword = String::deserialize(d)?;

        BASIS_CATEGORIES
            .iter()
            .flat_map(|category| category.get_sets())
            .find(|basis| basis.keyword() == keyword)
            .ok_or_else(|| D::Error::custom(format!("unknown basis set {keyword}")))
    }

    pub fn ser_category<S: Serializer>(
        category: &BasisSetCategory,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        s.serialize_str(&format!("{category:?}"))
    }

    pub fn de_category<'de, D: Deserializer<'de>>(d: D) -> Result<BasisSetCategory, D::Error> {
        let name = String::deserialize(d)?;

        BASIS_CATEGORIES
            .into_iter()
            .find(|category| format!("{category:?}") == name)
            .ok_or_else(|| D::Error::custom(format!("unknown basis set category {name}")))
    }

    pub fn ser_thresh<S: Serializer>(thresh: &GeomOptThresh, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&thresh.keyword())
    }

    pub fn de_thresh<'de, D: Deserializer<'de>>(d: D) -> Result<GeomOptThresh, D::Error> {
        let keyword = String::deserialize(d)?;

        OPT_THRESHOLDS
            .into_iter()
            .find(|thresh| thresh.keyword() == keyword)
            .ok_or_else(|| D::Error::custom(format!("unknown optimization threshold {keyword}")))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrcaGpu {
    #[default]
    Off,
    Small,
    Full,
}

/// Everything "Set parameters here" sets. Each dropdown that may lack an option has a text
/// override; when not empty, it replaces the dropdown's value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OrcaParams {
    pub task: OrcaTask,
    pub qmmm_calculation: OrcaTask,
    /// Use Opt instead of L-Opt for a QM/MM minimum.
    pub qmmm_opt: bool,
    pub qmmm_ff: String,
    /// Not saved: a restored run reads it from its folder.
    #[serde(skip)]
    pub prepared_qmmm_ff: Option<std::sync::Arc<str>>,
    pub qm_atoms: String,
    pub active_atoms: String,
    pub method: String,
    pub method_custom: String,
    #[serde(
        serialize_with = "saved::ser_category",
        deserialize_with = "saved::de_category"
    )]
    pub basis_cat: BasisSetCategory,
    #[serde(
        serialize_with = "saved::ser_basis",
        deserialize_with = "saved::de_basis"
    )]
    pub basis: BasisSet,
    pub basis_custom: String,
    pub charge: i32,
    pub multiplicity: u32,
    pub reference: Reference,
    pub dispersion: Dispersion,
    pub solvation: Solvation,
    pub solvent: String,
    pub solvent_custom: String,
    pub cosmors_solvent: String,
    pub cosmors_solvent_custom: String,
    pub scf_conv: ScfConv,
    pub scf_aid: ScfAid,
    pub grid: DftGrid,
    pub ri: RiApprox,
    pub gpu: OrcaGpu,
    pub aux_basis: AuxBasis,
    #[serde(
        serialize_with = "saved::ser_thresh",
        deserialize_with = "saved::de_thresh"
    )]
    pub opt_thresh: GeomOptThresh,
    /// 0 for ORCA's default.
    pub opt_max_iter: u32,
    pub goat: GoatParams,
    pub freq: FreqKind,
    pub irc_direction: IrcDirection,
    /// 0 for ORCA's default.
    pub irc_max_iter: u32,
    pub irc_hessian: Option<PathBuf>,
    /// Zero-based atom pairs to report along the path.
    pub irc_bonds: Vec<[u32; 2]>,
    pub charge_scheme: ChargeScheme,
    /// For [`OrcaTask::Scan`].
    pub scan: Vec<ScanCoord>,
    /// Step every scan coordinate together, rather than over a grid.
    pub scan_simultaneous: bool,
    /// Mayer bond orders below this aren't reported.
    pub mayer_thresh: f32,
    pub tddft_roots: u32,
    pub tddft_triplets: bool,
    pub md_timestep_fs: f32,
    pub md_steps: u32,
    pub md_temp_k: f32,
    pub md_thermostat: MdThermostat,
    /// fs.
    pub md_timecon_fs: f32,
    /// The MM side of QM/MM.
    pub qmmm_mm: QmmmMm,
    /// The whole system's charge, for QM/SURFF. `charge` is the QM region's.
    pub qmmm_total_charge: i32,
    /// For [`OrcaTask::Neb`].
    pub neb_kind: NebKind,
    pub neb_images: u32,
    pub neb_preopt: bool,
    /// Frequencies at the TS, for variants that find one.
    pub neb_freq: bool,
    /// The product's `* xyz` rows, in the reactant's atom order. Written to [`NEB_PRODUCT`].
    pub neb_product: String,
    /// Set from the saved prefs, or the cores, when the quantum chemistry window first opens.
    pub nprocs: u32,
    /// MB per core. 0 for ORCA's default.
    pub maxcore_mb: u32,
    pub plots: OrcaPlots,
    /// Appended to the keyword lines.
    pub extra_keywords: String,
    /// Input blocks, e.g. `%scf MaxIter 500 end`, written as-is.
    pub extra_blocks: String,
    /// `* xyz` rows (element, then x, y, z in Å), or Gaussian-style Z-matrix rows, written in a
    /// `* gzmt` block. Written as-is.
    pub geometry: String,
}

impl Default for OrcaParams {
    fn default() -> Self {
        Self {
            task: OrcaTask::default(),
            qmmm_calculation: OrcaTask::Optimize,
            qmmm_opt: false,
            qmmm_ff: String::new(),
            prepared_qmmm_ff: None,
            qm_atoms: String::new(),
            active_atoms: String::new(),
            method: "r2SCAN-3c".to_owned(),
            method_custom: String::new(),
            basis_cat: BasisSetCategory::KarlseruheDef2,
            basis: BasisSet::Def2Tzvp,
            basis_custom: String::new(),
            charge: 0,
            multiplicity: 1,
            reference: Reference::default(),
            dispersion: Dispersion::default(),
            solvation: Solvation::default(),
            solvent: "water".to_owned(),
            solvent_custom: String::new(),
            cosmors_solvent: "water".to_owned(),
            cosmors_solvent_custom: String::new(),
            scf_conv: ScfConv::default(),
            scf_aid: ScfAid::default(),
            grid: DftGrid::default(),
            ri: RiApprox::default(),
            gpu: OrcaGpu::Off,
            aux_basis: AuxBasis::default(),
            opt_thresh: GeomOptThresh::Opt,
            opt_max_iter: 0,
            goat: GoatParams::default(),
            freq: FreqKind::default(),
            irc_direction: IrcDirection::default(),
            irc_max_iter: 0,
            irc_hessian: None,
            irc_bonds: Vec::new(),
            charge_scheme: ChargeScheme::default(),
            scan: vec![ScanCoord::default()],
            scan_simultaneous: false,
            mayer_thresh: MAYER_THRESH_DEFAULT,
            tddft_roots: 10,
            tddft_triplets: false,
            md_timestep_fs: 0.5,
            md_steps: 200,
            md_temp_k: 300.,
            md_thermostat: MdThermostat::default(),
            md_timecon_fs: 100.,
            qmmm_mm: QmmmMm::default(),
            qmmm_total_charge: 0,
            neb_kind: NebKind::default(),
            neb_images: 8,
            neb_preopt: false,
            neb_freq: true,
            neb_product: String::new(),
            nprocs: 1,
            maxcore_mb: 0,
            plots: OrcaPlots::default(),
            extra_keywords: String::new(),
            extra_blocks: String::new(),
            geometry: String::new(),
        }
    }
}

/// Atoms as `* xyz` rows.
pub fn xyz_rows(atoms: &[(Element, Vec3)]) -> String {
    atoms
        .iter()
        .map(|(element, p)| {
            format!(
                "{:<2} {:>14.6} {:>14.6} {:>14.6}",
                element.to_letter(),
                p.x,
                p.y,
                p.z
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// An XYZ file of `* xyz` rows. Comment and blank rows are left out.
pub fn xyz_file(rows: &str, comment: &str) -> String {
    let rows: Vec<&str> = rows
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    let comment = comment.replace(['\r', '\n'], " ");

    format!("{}\n{comment}\n{}\n", rows.len(), rows.join("\n"))
}

/// The `%geom Convergence` value matching an optimization threshold.
fn geom_convergence(thresh: GeomOptThresh) -> &'static str {
    match thresh {
        GeomOptThresh::Loose => "Loose",
        GeomOptThresh::Opt => "Normal",
        GeomOptThresh::Tight => "Tight",
        GeomOptThresh::VeryTight => "VeryTight",
    }
}

/// Whether the geometry is a Gaussian-style Z-matrix, i.e. its first atom is an element alone.
fn is_zmatrix(geometry: &str) -> bool {
    geometry
        .lines()
        .map(|line| line.split('#').next().unwrap_or_default().trim())
        .find(|line| !line.is_empty())
        .is_some_and(|line| line.split_whitespace().count() == 1)
}

/// A Z-matrix variable row, e.g. `R = 1.075`, as `(name, value)`.
fn variable_row(row: &str) -> Option<(&str, &str)> {
    let (name, value) = row.split_once('=')?;
    let name = name.trim();

    (name.split_whitespace().count() == 1).then(|| (name, value.trim()))
}

/// The geometry's rows as written to the input: blank and variable rows left out, and variables
/// replaced with their values, as ORCA doesn't read them.
fn geometry_rows(geometry: &str) -> Vec<String> {
    let variables: HashMap<&str, f64> = geometry
        .lines()
        .filter_map(variable_row)
        .filter_map(|(name, value)| Some((name, value.parse().ok()?)))
        .collect();

    geometry
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && variable_row(line).is_none())
        .map(|line| {
            if variables.is_empty() || line.starts_with('#') {
                return line.to_owned();
            }

            line.split_whitespace()
                .enumerate()
                .map(|(i, word)| {
                    let (sign, name) = match word.strip_prefix('-') {
                        Some(name) => (-1., name),
                        None => (1., word),
                    };
                    match variables.get(name) {
                        Some(value) if i > 0 => (sign * value).to_string(),
                        _ => word.to_owned(),
                    }
                })
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

/// Each geometry row's element; `None` where unknown, or for a ghost atom.
pub fn geometry_elements(geometry: &str) -> Vec<Option<Element>> {
    geometry
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#') && variable_row(line).is_none())
        .map(|line| {
            let symbol = line.split_whitespace().next().unwrap_or_default();
            if symbol.contains(':') {
                return None;
            }

            let letters: String = symbol
                .chars()
                .take_while(char::is_ascii_alphabetic)
                .collect();

            Element::from_letter(&letters).ok()
        })
        .collect()
}

/// Each geometry row's element and position. `None` for a Z-matrix, or if a row lacks either.
pub fn geometry_atoms(geometry: &str) -> Option<Vec<(Element, Vec3)>> {
    let positions = geometry_positions(geometry)?;

    geometry_elements(geometry)
        .into_iter()
        .zip(positions)
        .map(|(element, posit)| Some((element?, posit)))
        .collect()
}

/// The geometry's atom rows, with row `order[i]` at `i`. Comment and blank rows are left out.
pub fn reorder_rows(geometry: &str, order: &[usize]) -> String {
    let rows: Vec<&str> = geometry
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#') && variable_row(line).is_none())
        .collect();

    order
        .iter()
        .filter_map(|&i| rows.get(i).copied())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Each geometry row's position, matching [`geometry_elements`]. `None` for a Z-matrix, or if a
/// row has no position.
pub fn geometry_positions(geometry: &str) -> Option<Vec<Vec3>> {
    if is_zmatrix(geometry) {
        return None;
    }

    geometry
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#') && variable_row(line).is_none())
        .map(|line| {
            let mut words = line.split_whitespace().skip(1);
            let mut coord = || words.next()?.parse::<f64>().ok();

            Some(Vec3::new(coord()?, coord()?, coord()?))
        })
        .collect()
}

/// A QM/MM atom index or inclusive range, e.g. `5` or `3:9`.
fn parse_atom_range(token: &str) -> Option<(usize, usize)> {
    let (a, b) = token.split_once(':').unwrap_or((token, token));
    let (a, b) = (a.parse().ok()?, b.parse().ok()?);

    (a <= b).then_some((a, b))
}

impl OrcaParams {
    pub(super) fn with_method(method: &str, basis: &str) -> Self {
        let mut params = Self::default();
        match METHODS
            .iter()
            .find(|m| m.value.eq_ignore_ascii_case(method))
        {
            Some(choice) => params.method = choice.value.to_owned(),
            None if !method.is_empty() => params.method_custom = method.to_owned(),
            None => {}
        }

        if basis.is_empty() {
            if params.uses_basis() {
                params.basis = BasisSet::None;
            }

            return params;
        }

        let listed = BASIS_CATEGORIES.into_iter().find_map(|category| {
            let set = category
                .get_sets()
                .into_iter()
                .find(|set| set.keyword().eq_ignore_ascii_case(basis))?;

            Some((category, set))
        });
        match listed {
            Some((category, set)) => (params.basis_cat, params.basis) = (category, set),
            None => params.basis_custom = basis.to_owned(),
        }

        params
    }

    pub fn method(&self) -> &str {
        if self.task == OrcaTask::CosmoRs {
            return "BP86";
        }

        overridden(&self.method, &self.method_custom)
    }

    pub fn basis(&self) -> String {
        if self.task == OrcaTask::CosmoRs {
            return "def2-TZVPD".to_owned();
        }

        match self.basis_custom.trim() {
            "" => self.basis.keyword(),
            custom => custom.to_owned(),
        }
    }

    pub fn solvent(&self) -> &str {
        if self.task == OrcaTask::CosmoRs {
            return overridden(&self.cosmors_solvent, &self.cosmors_solvent_custom);
        }

        overridden(&self.solvent, &self.solvent_custom)
    }

    pub fn cosmors_error(&self) -> Option<&'static str> {
        if self.task != OrcaTask::CosmoRs {
            return None;
        }

        match self.solvent().to_ascii_lowercase().as_str() {
            "woctanol" | "wetoctanol" | "octanol(wet)" => {
                Some("COSMO-RS has no wet octanol solvent. Choose 1-octanol or use xTB with ALPB.")
            }
            "conductor" | "" => Some("Choose a named solvent for COSMO-RS."),
            _ => None,
        }
    }

    pub fn uses_basis(&self) -> bool {
        method_has_basis(self.method())
    }

    pub fn gpu_unavailable(&self) -> Option<&'static str> {
        if !cfg!(target_os = "linux") || self.task == OrcaTask::CosmoRs {
            return Some("ORCA GPU acceleration requires a Linux SCF calculation.");
        }

        let method = self.method();
        if self.method_group() == Some("Range-separated hybrid")
            || ["wB97X-3c", "wB97X-2", "wB2PLYP"]
                .iter()
                .any(|m| method.eq_ignore_ascii_case(m))
        {
            return Some(
                "ORCA 7.0 reports incorrect GPU energies for range-separated hybrids. Using CPU.",
            );
        }

        let composite = ["PBEh-3c", "HF-3c", "B3LYP-3c", "r2SCAN-3c", "B97-3c"]
            .iter()
            .any(|m| method.eq_ignore_ascii_case(m));
        if !composite
            && !matches!(
                self.method_group(),
                Some("Hartree–Fock" | "GGA" | "Meta-GGA" | "Hybrid")
            )
        {
            return Some("Select a listed HF or non-range-separated DFT method for GPU RI-JK.");
        }

        None
    }

    pub fn gpu_aux(&self) -> Option<&'static str> {
        if self.gpu_unavailable().is_some() {
            return None;
        }

        match self.gpu {
            OrcaGpu::Off => None,
            OrcaGpu::Small => Some("def2/JKsmall"),
            OrcaGpu::Full => Some("def2/JK"),
        }
    }

    pub fn supports_plots(&self) -> bool {
        !matches!(self.task, OrcaTask::ConformerSearch | OrcaTask::CosmoRs)
    }

    pub fn supports_mayer_bond_orders(&self) -> bool {
        self.supports_plots()
            && !lacks_wavefunction(self.method())
            && self.task != OrcaTask::Dynamics
    }

    /// QM/MM with SURFF as the MM side.
    pub fn qm_surff(&self) -> bool {
        self.task == OrcaTask::Qmmm && self.qmmm_mm == QmmmMm::Surff
    }

    pub fn plot_error(&self) -> Option<&'static str> {
        if !self.supports_plots() || !self.plots.selected() {
            return None;
        }

        if lacks_wavefunction(self.method()) || self.task == OrcaTask::Dynamics {
            return Some(
                "Choose an electronic-structure calculation that produces a wavefunction.",
            );
        }

        self.plots.orbitals().err()
    }

    pub fn calculation(&self) -> OrcaTask {
        if self.task == OrcaTask::Qmmm {
            self.qmmm_calculation
        } else {
            self.task
        }
    }

    pub fn numeric_frequencies_required(&self) -> bool {
        self.task == OrcaTask::Qmmm || is_xtb(self.method()) || is_surff(self.method())
    }

    pub fn goat_error(&self, atom_count: usize) -> Option<&'static str> {
        if self.task != OrcaTask::ConformerSearch {
            return None;
        }

        self.goat.error(atom_count)
    }

    pub fn irc_error(&self, atom_count: usize) -> Option<&'static str> {
        if self.task != OrcaTask::Irc {
            return None;
        }

        if self.irc_hessian.as_ref().is_some_and(|path| {
            !path.is_absolute()
                || path
                    .to_str()
                    .is_none_or(|name| name.contains(['"', '\r', '\n']))
        }) {
            return Some("Choose a Hessian file with an absolute path ORCA can read.");
        }
        if self.irc_bonds.len() > 3
            || self
                .irc_bonds
                .iter()
                .any(|&[a, b]| a == b || a as usize >= atom_count || b as usize >= atom_count)
        {
            return Some("IRC can monitor up to three pairs of distinct atoms in the geometry.");
        }

        None
    }

    /// Why the NEB product can't be used, if it can't. `reactant`: the geometry's elements.
    pub fn neb_error(&self, reactant: &[Option<Element>]) -> Option<&'static str> {
        if self.task != OrcaTask::Neb {
            return None;
        }

        if self.neb_product.trim().is_empty() {
            return Some("Set the product geometry.");
        }
        if geometry_positions(&self.neb_product).is_none() {
            return Some("Give the product as rows of element, then x, y, z in Å.");
        }
        let product = geometry_elements(&self.neb_product);
        if !same_atoms(&product, reactant) {
            return Some("The product needs the molecule's atoms.");
        }
        if product != reactant {
            return Some("The product's atoms are in a different order from the molecule's.");
        }

        None
    }

    /// Files the input refers to by name, as `(name, contents)`, written to the run folder.
    pub fn input_files(&self, title: &str) -> Vec<(String, String)> {
        if self.task == OrcaTask::Qmmm {
            let mut files = vec![("reactant.xyz".into(), xyz_file(&self.geometry, title))];
            if !self.qm_surff()
                && self.qmmm_ff == "system.ORCAFF.prms"
                && let Some(force_field) = &self.prepared_qmmm_ff
            {
                files.push((self.qmmm_ff.clone(), force_field.to_string()));
            }
            return files;
        }
        if self.task != OrcaTask::Neb {
            return Vec::new();
        }

        vec![(
            NEB_PRODUCT.to_owned(),
            xyz_file(&self.neb_product, &format!("{title} product")),
        )]
    }

    /// The task, as results describe it.
    fn task_label(&self) -> String {
        match self.task {
            OrcaTask::CosmoRs => format!("COSMO-RS ({})", self.solvent()),
            OrcaTask::Qmmm if self.qm_surff() => {
                format!("QM/SURFF · {}", self.calculation().label())
            }
            OrcaTask::Qmmm => format!("QM/MM · {}", self.calculation().label()),
            OrcaTask::Neb => format!("Reaction path ({})", self.neb_kind.keyword()),
            OrcaTask::ConformerSearch if self.goat.kind != GoatKind::Default => {
                self.goat.kind.keyword().to_owned()
            }
            task => task.label().to_owned(),
        }
    }

    pub(super) fn task_keywords(&self) -> Vec<String> {
        let frequency = if self.numeric_frequencies_required() {
            FreqKind::Numeric
        } else {
            self.freq
        };

        match self.calculation() {
            // Linear-scaling L-BFGS: for large systems, and recommended with SURFF.
            OrcaTask::Optimize
                if (self.task == OrcaTask::Qmmm && !self.qmmm_opt) || is_surff(self.method()) =>
            {
                vec!["L-Opt".to_owned()]
            }
            OrcaTask::Optimize | OrcaTask::Scan => vec![self.opt_thresh.keyword()],
            OrcaTask::OptFreq => vec![self.opt_thresh.keyword(), frequency.keyword().to_owned()],
            OrcaTask::TransitionState => {
                let mut keywords = vec![
                    OrcaTask::TransitionState.keyword().to_owned(),
                    frequency.keyword().to_owned(),
                ];
                if self.opt_thresh != GeomOptThresh::Opt {
                    keywords.push(self.opt_thresh.keyword());
                }

                keywords
            }
            OrcaTask::Frequencies => vec![frequency.keyword().to_owned()],
            OrcaTask::Charges => vec![self.charge_scheme.keyword().to_owned()],
            OrcaTask::ConformerSearch => {
                let mut keywords = vec![self.goat.kind.keyword().to_owned()];
                if self.opt_thresh != GeomOptThresh::Opt {
                    keywords.push(self.opt_thresh.keyword());
                } else if self.goat.normal_opt {
                    keywords.push("NormalOpt".to_owned());
                }

                keywords
            }
            OrcaTask::Neb => {
                let mut keywords = vec![self.neb_kind.keyword().to_owned()];
                if self.neb_kind.finds_ts() && self.neb_freq {
                    keywords.push(frequency.keyword().to_owned());
                }

                keywords
            }
            task => vec![task.keyword().to_owned()],
        }
    }

    /// The `!` keyword lines.
    pub fn keyword_lines(&self) -> Vec<String> {
        if self.task == OrcaTask::CosmoRs {
            return vec![format!("! {}({})", self.task.keyword(), self.solvent())];
        }

        let mut lines = Vec::new();
        let basis = self.uses_basis();
        // A force field has no SCF.
        let scf = !is_surff(self.method());

        let mut model = vec![self.method().to_owned()];
        let gpu = self.gpu_aux().is_some();
        if basis {
            model.push(self.basis());
            if !gpu {
                model.push(self.aux_basis.keyword().to_owned());
            }
            model.push(self.dispersion.keyword().to_owned());
        }
        if scf {
            model.push(if gpu { "RI-JK" } else { self.ri.keyword() }.to_owned());
            model.push(self.reference.keyword().to_owned());
        }
        lines.push(model);

        let mut task = self.task_keywords();
        if self.task == OrcaTask::Qmmm {
            task.insert(0, self.qmmm_mm.keyword().to_owned());
        }
        lines.push(task);

        let solvation = match self.solvation {
            Solvation::None => String::new(),
            model => format!("{}({})", model.keyword(), self.solvent()),
        };
        if scf {
            lines.push(vec![
                self.scf_conv.keyword().to_owned(),
                self.scf_aid.keyword().to_owned(),
                self.grid.keyword().to_owned(),
                solvation,
            ]);
        } else {
            lines.push(vec![solvation]);
        }
        lines.push(vec![self.extra_keywords.trim().to_owned()]);
        if self.plots.esp && self.supports_plots() {
            lines.push(vec!["KeepDens".into()]);
        }

        lines
            .into_iter()
            .map(|words| {
                words
                    .into_iter()
                    .filter(|word| !word.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .filter(|line| !line.is_empty())
            .map(|line| format!("! {line}"))
            .collect()
    }

    /// Input blocks, e.g. `%pal`.
    fn blocks(&self) -> Vec<String> {
        let mut blocks = Vec::new();

        if self.task == OrcaTask::Qmmm {
            let mut block = String::from("%qmmm\n");
            if self.qm_surff() {
                let _ = writeln!(block, "  Charge_Total {}", self.qmmm_total_charge);
            } else {
                let _ = writeln!(
                    block,
                    "  ORCAFFFilename \"{}\"",
                    self.qmmm_ff.trim().replace('\\', "/")
                );
            }
            let _ = writeln!(block, "  QMAtoms {{{}}} end", self.qm_atoms.trim());
            if !self.active_atoms.trim().is_empty() {
                let _ = writeln!(block, "  ActiveAtoms {{{}}} end", self.active_atoms.trim());
            }
            block.push_str("end");
            blocks.push(block);
            if !self.qm_surff()
                && self.qmmm_ff == "system.ORCAFF.prms"
                && self.prepared_qmmm_ff.is_some()
            {
                blocks.push("%mm\n  Coulomb14Scaling 0.833333333333\nend".into());
            }
        }
        if self.nprocs > 1 {
            blocks.push(format!("%pal nprocs {} end", self.nprocs));
        }
        if self.maxcore_mb > 0 {
            blocks.push(format!("%maxcore {}", self.maxcore_mb));
        }

        if self.task == OrcaTask::CosmoRs {
            return blocks;
        }

        let mut method = String::new();
        if let Some(aux) = self.gpu_aux() {
            blocks.push(format!("%basis\n  AUXJK \"{aux}\"\nend"));
            method.push_str("  UseGPU true\n");
        }

        // ORCA reports Mayer bond orders by default.
        if self.supports_mayer_bond_orders()
            && (self.mayer_thresh - MAYER_THRESH_DEFAULT).abs() > 1e-6
        {
            let _ = writeln!(
                method,
                "  Mayer_BondOrderThresh {}",
                number(self.mayer_thresh as f64)
            );
        }
        if !method.is_empty() {
            blocks.push(format!("%method\n{method}end"));
        }
        // ORCA runs xTB in the bundled xtb program, so the GBW holds no basis for orca_2mkl.
        // xtb writes `input.molden.input` itself instead.
        if self.plots.wavefunction && self.supports_plots() && is_external_xtb(self.method()) {
            blocks.push("%xtb\n  XTBINPUTSTRING2 \"--molden\"\nend".into());
        }

        if self.task == OrcaTask::Neb {
            let mut block = format!("%neb\n  NEB_END_XYZFILE \"{NEB_PRODUCT}\"\n");
            if self.neb_preopt {
                block.push_str("  PreOpt true\n");
            }
            let _ = writeln!(block, "  NImages {}", self.neb_images.max(1));
            block.push_str("end");
            blocks.push(block);
        }

        let mut geom = Vec::new();
        // For NEB, these apply to pre-optimizing the ends, and to the TS optimization.
        let neb = self.task == OrcaTask::Neb;
        if (self.calculation().optimizes() || neb) && self.opt_max_iter > 0 {
            geom.push(format!("  MaxIter {}", self.opt_max_iter));
        }
        if self.task == OrcaTask::ConformerSearch {
            if let Some(strict) = self.goat.strict_convergence {
                geom.push(format!("  EnforceStrictConvergence {strict}"));
            }
            blocks.extend(self.goat.block());
        }
        if neb && self.opt_thresh != GeomOptThresh::Opt {
            geom.push(format!(
                "  Convergence {}",
                geom_convergence(self.opt_thresh)
            ));
        }
        if self.task == OrcaTask::Qmmm
            && self.calculation() == OrcaTask::Optimize
            && !self.qmmm_opt
            && self.opt_thresh != GeomOptThresh::Opt
        {
            geom.push(format!(
                "  Convergence {}",
                geom_convergence(self.opt_thresh)
            ));
        }
        if self.calculation() == OrcaTask::TransitionState {
            if self.task == OrcaTask::Qmmm {
                geom.push("  NumHess true".into());
            }
            geom.push("  Calc_Hess true".to_owned());
        }
        if self.calculation() == OrcaTask::Scan && !self.scan.is_empty() {
            geom.push("  Scan".to_owned());
            for coord in &self.scan {
                geom.push(format!("    {}", coord.line()));
            }
            geom.push("  end".to_owned());

            if self.scan_simultaneous && self.scan.len() > 1 {
                geom.push("  Simul_Scan true".to_owned());
            }
        }
        if !geom.is_empty() {
            blocks.push(format!("%geom\n{}\nend", geom.join("\n")));
        }

        if self.task == OrcaTask::Irc {
            let mut block = format!("%irc\n  Direction {}\n", self.irc_direction.keyword());
            if self.irc_max_iter > 0 {
                let _ = writeln!(block, "  MaxIter {}", self.irc_max_iter);
            }
            if let Some(path) = &self.irc_hessian {
                let name = path.to_string_lossy();
                #[cfg(windows)]
                let name = name.replace('\\', "/");
                let _ = writeln!(block, "  InitHess read\n  Hess_Filename \"{name}\"");
            }
            if !self.irc_bonds.is_empty() {
                block.push_str("  Monitor_Internals\n");
                for [a, b] in &self.irc_bonds {
                    let _ = writeln!(block, "    {{ B {a} {b} }}");
                }
                block.push_str("  end\n");
            }
            block.push_str("end");
            blocks.push(block);
        }

        if self.task == OrcaTask::ExcitedStates {
            blocks.push(format!(
                "%tddft\n  NRoots {}\n  Triplets {}\nend",
                self.tddft_roots.max(1),
                self.tddft_triplets
            ));
        }

        if self.task == OrcaTask::Dynamics {
            let md = Dynamics {
                timestep: self.md_timestep_fs,
                init_vel: Some(self.md_temp_k),
                thermostat: self.md_thermostat.to_orca(),
                thermostat_temp: self.md_temp_k,
                thermostat_timecon: self.md_timecon_fs,
                trajectory: PathBuf::from(format!("{BASE}.md.xyz")),
                steps: self.md_steps,
                ..Default::default()
            };
            blocks.push(md.make_inp());
        }

        if self.supports_plots()
            && let Some(plots) = self.plots.block()
        {
            blocks.push(plots);
        }

        let extra = self.extra_blocks.trim();
        if !extra.is_empty() {
            blocks.push(extra.to_owned());
        }

        blocks
    }

    /// The complete input.
    pub fn make_input(&self, title: &str) -> String {
        self.make_input_abridged(title, usize::MAX)
    }

    /// The input, with geometry rows past `max_atoms` left out.
    pub fn make_input_abridged(&self, title: &str, max_atoms: usize) -> String {
        let mut text = format!("# {title}\n# Written by Molchanica\n");
        if self.plots.wavefunction && self.supports_plots() {
            let _ = writeln!(text, "{MOLDEN_REQUEST}");
        }
        if self.plots.esp && self.supports_plots() {
            let _ = writeln!(text, "{ESP_REQUEST}{}", self.plots.grid_points);
        }

        for line in self.keyword_lines() {
            text.push_str(&line);
            text.push('\n');
        }

        let blocks = self.blocks();
        if !blocks.is_empty() {
            text.push('\n');
            for block in blocks {
                text.push_str(&block);
                text.push('\n');
            }
        }

        if self.task == OrcaTask::Qmmm {
            let _ = writeln!(
                text,
                "\n* xyzfile {} {} reactant.xyz",
                self.charge,
                self.multiplicity.max(1)
            );
            return text;
        }
        let coords = if is_zmatrix(&self.geometry) {
            "gzmt"
        } else {
            "xyz"
        };
        let _ = writeln!(
            text,
            "\n* {coords} {} {}",
            self.charge,
            self.multiplicity.max(1)
        );
        let mut rows = geometry_rows(&self.geometry).into_iter();
        for row in rows.by_ref().take(max_atoms) {
            let _ = writeln!(text, "  {row}");
        }

        let rest = rows.count();
        if rest > 0 {
            let _ = writeln!(text, "  # …and {rest} more atoms");
        }
        text.push_str("*\n");

        text
    }

    pub fn qmmm_error(&self, count: usize) -> Option<&'static str> {
        if self.task != OrcaTask::Qmmm {
            return None;
        }
        if self.qm_surff() && self.solvation != Solvation::None {
            return Some("QM/SURFF doesn't support implicit solvation.");
        }
        if !self.qm_surff() && self.qmmm_ff.trim().is_empty() {
            return Some("Choose the force field for this geometry.");
        }
        if self.qm_atoms.trim().is_empty() {
            return Some("Select the QM atoms.");
        }
        for token in self
            .qm_atoms
            .split_whitespace()
            .chain(self.active_atoms.split_whitespace())
        {
            if !matches!(parse_atom_range(token), Some((_, b)) if b < count) {
                return Some(
                    "Use zero-based atom indices or inclusive ranges within this geometry.",
                );
            }
        }

        None
    }

    /// Approximately, the parameters `input` was written from, for runs saved without their
    /// form: from its keywords and blocks, and the run's summary. Anything they don't show is left
    /// at its default. `directory`: the run folder, for files the input refers to.
    pub fn from_input(input: &str, summary: &Value, directory: &Path) -> Self {
        let method = summary["method"].as_str().unwrap_or_default().trim();
        let basis = summary["basis"].as_str().unwrap_or_default().trim();
        let mut params = Self::with_method(method, basis);

        let words: Vec<&str> = input
            .lines()
            .filter_map(|line| line.trim().strip_prefix('!'))
            .flat_map(str::split_whitespace)
            .collect();
        let has = |keyword: &str| {
            !keyword.is_empty() && words.iter().any(|word| word.eq_ignore_ascii_case(keyword))
        };
        // The number after `key` in any line, e.g. `NImages 8`.
        let value_after = |key: &str| {
            input.lines().find_map(|line| {
                let mut words = line.split_whitespace();
                let (first, second) = (words.next()?, words.next()?);

                first.eq_ignore_ascii_case(key).then(|| second.to_owned())
            })
        };
        // A QM/MM region, e.g. `QMAtoms {0:20 25} end`.
        let region = |key: &str| {
            input.lines().find_map(|line| {
                let rest = line.trim().strip_prefix(key)?;
                let (inside, _) = rest.trim().strip_prefix('{')?.split_once('}')?;

                Some(inside.trim().to_owned())
            })
        };

        macro_rules! from_keywords {
            ($($field:ident: $kind:ty),+ $(,)?) => {
                $(
                    if let Some(value) = <$kind>::ALL.iter().copied().find(|v| has(v.keyword())) {
                        params.$field = value;
                    }
                )+
            };
        }
        from_keywords!(
            reference: Reference,
            dispersion: Dispersion,
            scf_conv: ScfConv,
            scf_aid: ScfAid,
            grid: DftGrid,
            ri: RiApprox,
            aux_basis: AuxBasis,
            freq: FreqKind,
            charge_scheme: ChargeScheme,
        );
        if has("RI-JK") || has("RIJK") {
            params.ri = RiApprox::Rijk;
            if value_after("UseGPU").is_some_and(|s| s.eq_ignore_ascii_case("true")) {
                params.gpu = match value_after("AUXJK").as_deref().map(|s| s.trim_matches('"')) {
                    Some(aux) if aux.eq_ignore_ascii_case("def2/JKsmall") => OrcaGpu::Small,
                    Some(aux) if aux.eq_ignore_ascii_case("def2/JK") => OrcaGpu::Full,
                    _ => OrcaGpu::Off,
                };
            }
        }
        if let Some(thresh) = OPT_THRESHOLDS.into_iter().find(|t| has(&t.keyword())) {
            params.opt_thresh = thresh;
        }

        let task = summary["task"].as_str().unwrap_or_default();
        let by_label = |label: &str| OrcaTask::ALL.iter().copied().find(|t| t.label() == label);
        let neb_kind = task
            .strip_prefix("Reaction path (")
            .and_then(|rest| rest.strip_suffix(')'));
        match task.split_once(" · ") {
            Some((mm, calculation)) if mm == "QM/MM" || mm == "QM/SURFF" => {
                params.task = OrcaTask::Qmmm;
                params.qmmm_mm = if mm == "QM/SURFF" {
                    QmmmMm::Surff
                } else {
                    QmmmMm::OrcaFf
                };
                params.qmmm_calculation = by_label(calculation).unwrap_or(OrcaTask::SinglePoint);
                params.qmmm_opt = has("Opt");
            }
            _ => match neb_kind {
                Some(kind) => {
                    params.task = OrcaTask::Neb;
                    params.neb_kind = NebKind::ALL
                        .iter()
                        .copied()
                        .find(|k| k.keyword() == kind)
                        .unwrap_or_default();
                }
                None => params.task = by_label(task).unwrap_or_default(),
            },
        }
        if let Some(kind) = goat::input_kind(input) {
            params.task = OrcaTask::ConformerSearch;
            params.goat.kind = kind;
            params.goat.normal_opt = has("NormalOpt");
        }

        // E.g. `CPCM(water)` or `COSMORS(1-octanol)`.
        for (model, solvent) in words
            .iter()
            .filter_map(|word| word.strip_suffix(')')?.split_once('('))
        {
            if model.eq_ignore_ascii_case(OrcaTask::CosmoRs.keyword()) {
                params.task = OrcaTask::CosmoRs;
                params.cosmors_solvent = solvent.to_owned();
                break;
            }

            if let Some(model) = Solvation::ALL
                .iter()
                .copied()
                .find(|s| !s.keyword().is_empty() && s.keyword().eq_ignore_ascii_case(model))
            {
                params.solvation = model;
                params.solvent = solvent.to_owned();
                break;
            }
        }

        // The coordinates line, e.g. `* xyz 0 1`, and the rows after it.
        let mut lines = input.lines().map(str::trim);
        if let Some(header) = lines.find(|line| line.starts_with('*') && line.len() > 1) {
            let words: Vec<&str> = header[1..].split_whitespace().collect();
            if let [kind, charge, multiplicity, rest @ ..] = words.as_slice() {
                params.charge = charge.parse().unwrap_or_default();
                params.multiplicity = multiplicity.parse().unwrap_or(1);

                params.geometry = match (kind.to_ascii_lowercase().as_str(), rest) {
                    ("xyzfile", [file, ..]) => {
                        let file = file.trim_matches('"');
                        fs::read_to_string(directory.join(file))
                            .ok()
                            .and_then(|xyz| super::runs::xyz_rows(&xyz))
                            .unwrap_or_default()
                    }
                    _ => lines
                        .by_ref()
                        .take_while(|line| *line != "*")
                        .filter(|line| !line.starts_with('#'))
                        .collect::<Vec<_>>()
                        .join("\n"),
                };
            }
        }
        if let Some(charge) = summary["charge"].as_i64() {
            params.charge = charge as i32;
        }
        if let Some(multiplicity) = summary["multiplicity"].as_u64() {
            params.multiplicity = multiplicity as u32;
        }

        fn parse<T: std::str::FromStr>(value: Option<String>) -> Option<T> {
            value?.parse().ok()
        }
        let flag = |key: &str| value_after(key).is_some_and(|v| v.eq_ignore_ascii_case("true"));

        params.maxcore_mb = parse(value_after("%maxcore")).unwrap_or_default();
        params.qmmm_total_charge = parse(value_after("Charge_Total")).unwrap_or_default();
        params.neb_images = parse(value_after("NImages")).unwrap_or(params.neb_images);
        params.neb_preopt = flag("PreOpt");
        params.tddft_roots = parse(value_after("NRoots")).unwrap_or(params.tddft_roots);
        params.tddft_triplets = flag("Triplets");
        params.mayer_thresh =
            parse(value_after("Mayer_BondOrderThresh")).unwrap_or(params.mayer_thresh);
        params.qm_atoms = region("QMAtoms").unwrap_or_default();
        params.active_atoms = region("ActiveAtoms").unwrap_or_default();
        if let Some(name) = value_after("ORCAFFFilename") {
            params.qmmm_ff = name.trim_matches('"').to_owned();
        }
        let (scan, simultaneous) = scan_coordinates(input);
        if !scan.is_empty() {
            params.scan = scan;
        }
        params.scan_simultaneous = simultaneous;

        params.plots.wavefunction = input.lines().any(|line| line.trim() == MOLDEN_REQUEST);
        if let Some(points) = input
            .lines()
            .find_map(|line| line.trim().strip_prefix(ESP_REQUEST)?.trim().parse().ok())
        {
            params.plots.esp = true;
            params.plots.grid_points = points;
        }

        if params.task == OrcaTask::Neb {
            params.neb_product = fs::read_to_string(directory.join(NEB_PRODUCT))
                .ok()
                .and_then(|xyz| super::runs::xyz_rows(&xyz))
                .unwrap_or_default();
        }

        params
    }

    /// Atoms treated quantum mechanically: the QM region for QM/MM, otherwise all.
    pub fn qm_atom_count(&self, atom_count: usize) -> usize {
        if self.task != OrcaTask::Qmmm {
            return atom_count;
        }

        let mut atoms: Vec<usize> = self
            .qm_atoms
            .split_whitespace()
            .filter_map(parse_atom_range)
            .flat_map(|(a, b)| a..=b.min(atom_count.saturating_sub(1)))
            .collect();
        atoms.sort_unstable();
        atoms.dedup();

        atoms.len()
    }

    /// The method's dropdown group. `None` for a typed-in method.
    fn method_group(&self) -> Option<&'static str> {
        METHODS
            .iter()
            .find(|m| m.value.eq_ignore_ascii_case(self.method()))
            .map(|m| m.group)
    }

    /// QM atoms past which this method gets slow. `None`: no practical limit.
    fn qm_size_limit(&self) -> Option<usize> {
        let method = self.method();
        if is_xtb(method) || is_surff(method) {
            return None;
        }

        match self.method_group() {
            Some("Force field (no basis)" | "Semi-empirical (no basis)") => None,
            Some("Composite (built-in basis)") => Some(400),
            Some("Double hybrid") => Some(100),
            Some("Wavefunction") if method.to_ascii_uppercase().starts_with("CCSD") => Some(25),
            Some("Wavefunction") => Some(100),
            _ => Some(150),
        }
    }

    /// A warning when the QM part is large for the method.
    pub fn size_warning(&self, atom_count: usize) -> Option<String> {
        let limit = self.qm_size_limit()?;
        if self.qm_atom_count(atom_count) <= limit {
            return None;
        }

        let composite = self.method_group() == Some("Composite (built-in basis)");
        let cheaper = if composite {
            "xTB"
        } else {
            "xTB or a composite method"
        };

        Some(if self.task == OrcaTask::Qmmm {
            format!("Large QM region for this method; consider a smaller selection, or {cheaper}.")
        } else {
            format!("Large for QM; consider {cheaper}, or a smaller model.")
        })
    }

    /// Problems with these parameters that ORCA would reject or misread.
    /// `electrons`: of the neutral molecule, where known.
    pub fn warnings(&self, atom_count: usize, electrons: Option<i64>) -> Vec<String> {
        let mut warnings = Vec::new();

        if self.calculation() == OrcaTask::Scan {
            warnings.extend(self.scan_warnings(atom_count));
        }

        if self.method().is_empty() {
            warnings.push("No method is set.".to_owned());
        }
        if self.uses_basis() && self.basis().is_empty() {
            warnings.push("No basis set is set.".to_owned());
        }

        let surff = is_surff(self.method());
        if self.task == OrcaTask::CosmoRs {
            if let Some(error) = self.cosmors_error() {
                warnings.push(error.to_owned());
            }
        } else {
            if matches!(self.solvation, Solvation::DdCosmo | Solvation::CpcmX)
                && !is_xtb(self.method())
            {
                warnings.push(format!(
                    "{} solvation needs an xTB method.",
                    self.solvation.label()
                ));
            }
            if self.solvation == Solvation::Alpb && !is_xtb(self.method()) && !surff {
                warnings.push("ALPB solvation needs an xTB method, or SURFF.".to_owned());
            }
            if surff && !matches!(self.solvation, Solvation::None | Solvation::Alpb) {
                warnings.push("SURFF supports ALPB solvation only.".to_owned());
            }
        }

        if self.task != OrcaTask::Qmmm
            && !surff
            && let Some(electrons) = electrons
        {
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

    fn scan_warnings(&self, atom_count: usize) -> Vec<String> {
        let mut warnings = Vec::new();

        if self.scan.is_empty() {
            warnings.push("Add a coordinate to scan.".to_owned());
        }
        if self.scan.len() > MAX_SCAN_COORDS {
            warnings.push(format!("ORCA scans at most {MAX_SCAN_COORDS} coordinates."));
        }

        for coord in &self.scan {
            let atoms = coord.atoms();
            if atoms.iter().any(|&i| i as usize >= atom_count) {
                warnings.push(format!(
                    "{}: atom indices start at 0, and the geometry has {atom_count} atoms.",
                    coord.name()
                ));
            }
            if atoms
                .iter()
                .enumerate()
                .any(|(i, a)| atoms[..i].contains(a))
            {
                warnings.push(format!("{}: an atom is repeated.", coord.name()));
            }
        }

        let steps_differ = self.scan.windows(2).any(|w| w[0].steps != w[1].steps);
        if self.scan_simultaneous && self.scan.len() > 1 && steps_differ {
            warnings.push(
                "A simultaneous scan needs the same number of points for each coordinate."
                    .to_owned(),
            );
        }

        warnings
    }

    /// The file the run's final geometry is written to, if this task makes one.
    fn geometry_file(&self) -> Option<String> {
        match self.calculation() {
            OrcaTask::Optimize | OrcaTask::OptFreq | OrcaTask::TransitionState => {
                Some(format!("{BASE}.xyz"))
            }
            // The TS optimization's result.
            OrcaTask::Neb if self.neb_kind.finds_ts() => Some(format!("{BASE}.xyz")),
            OrcaTask::Neb if matches!(self.neb_kind, NebKind::NebCi | NebKind::ZoomNebCi) => {
                Some(format!("{BASE}_NEB-CI_converged.xyz"))
            }
            _ => None,
        }
    }
}

/// The molecule a run was made from, to apply its results to.
#[derive(Clone, Debug, PartialEq)]
pub struct MolTarget {
    pub mol_type: MolType,
    pub index: usize,
    /// Confirms the molecule at `index` is still the one the run was for.
    pub ident: String,
    pub atom_count: usize,
    pub atom_ids: Vec<(u32, u8)>,
}

impl MolTarget {
    pub fn to_json(&self) -> Value {
        let mol_type = match self.mol_type {
            MolType::Peptide => "peptide",
            MolType::Ligand => "ligand",
            MolType::NucleicAcid => "nucleic_acid",
            MolType::Lipid => "lipid",
            MolType::Pocket => "pocket",
            MolType::Water => "water",
        };

        json!({
            "mol_type": mol_type,
            "index": self.index,
            "ident": self.ident,
            "atom_count": self.atom_count,
            "atom_ids": self.atom_ids,
        })
    }

    pub fn from_json(value: &Value) -> Option<Self> {
        let mol_type = match value["mol_type"].as_str()? {
            "peptide" => MolType::Peptide,
            "ligand" => MolType::Ligand,
            "nucleic_acid" => MolType::NucleicAcid,
            "lipid" => MolType::Lipid,
            "pocket" => MolType::Pocket,
            _ => return None,
        };

        Some(Self {
            mol_type,
            index: value["index"].as_u64()? as usize,
            ident: value["ident"].as_str()?.to_owned(),
            atom_count: value["atom_count"].as_u64()? as usize,
            atom_ids: serde_json::from_value(value["atom_ids"].clone()).unwrap_or_default(),
        })
    }
}

/// What to put in the run folder under a [`JobFile`]'s name.
pub enum JobFileSource {
    Text(String),
    /// Copied from disk.
    Copy(PathBuf),
}

/// A file the input refers to by name, put in the run folder before ORCA starts.
pub struct JobFile {
    pub name: String,
    pub source: JobFileSource,
}

/// One ORCA run, ready to start.
pub struct OrcaJob {
    pub input: String,
    /// "parameters", "text", or "upload".
    pub mode: &'static str,
    pub target: Option<MolTarget>,
    inputs: Vec<(String, qc::Inputs)>,
    /// Shown in the results; e.g. the task and method.
    pub summary: Value,
    /// For the computation status display.
    pub activity: String,
    /// The form that made this job; saved in the run folder, to restore it.
    pub form: Option<Value>,
    files: Vec<JobFile>,
    geometry_file: Option<String>,
    esp_grid_points: Option<u32>,
}

impl OrcaJob {
    pub(crate) fn add_inputs(&mut self, name: &str, inputs: qc::Inputs) {
        if !inputs.is_empty() {
            self.inputs.push((name.to_owned(), inputs));
        }
    }

    /// `target`: the molecule the geometry came from, if it still matches it.
    pub fn from_params(params: &OrcaParams, title: &str, target: Option<MolTarget>) -> Self {
        let mut files: Vec<_> = params
            .input_files(title)
            .into_iter()
            .map(|(name, text)| JobFile {
                name,
                source: JobFileSource::Text(text),
            })
            .collect();
        if params.task == OrcaTask::ConformerSearch
            && let Some(path) = &params.goat.read_ensemble
        {
            files.push(JobFile {
                name: GOAT_ENSEMBLE_INPUT.to_owned(),
                source: JobFileSource::Copy(path.clone()),
            });
        }

        Self {
            input: params.make_input(title),
            mode: "parameters",
            inputs: Vec::new(),
            files,
            summary: json!({
                "task": params.task_label(),
                "method": params.method(),
                "gpu_auxjk": params.gpu_aux(),
                "basis": if params.uses_basis() { params.basis() } else { String::new() },
                "charge": params.charge,
                "multiplicity": params.multiplicity,
                "goat_free_topology": (params.task == OrcaTask::ConformerSearch).then(|| {
                    params.goat.free_hetero_atoms == Some(true)
                        || params.goat.free_non_h_atoms == Some(true)
                        || params.goat.free_fragments == Some(true)
                        || !params.goat.topo_break.trim().is_empty()
                        || params.goat.freeze_bonds == Some(false)
                        || params.goat.read_ensemble.is_some()
                }),
                "scan": (params.calculation() == OrcaTask::Scan)
                    .then(|| params.scan.iter().map(ScanCoord::name).collect::<Vec<_>>()),
            }),
            geometry_file: params.geometry_file(),
            esp_grid_points: (params.plots.esp && params.supports_plots())
                .then_some(params.plots.grid_points),
            activity: format!("{} of {title}", params.task.label().to_lowercase()),
            target,
            form: serde_json::to_value(params).ok().map(|params| {
                json!({
                    "input_mode": "parameters",
                    "title": title,
                    "params": params,
                })
            }),
        }
    }

    /// From an input written or chosen by the user. `files`: those it refers to by name.
    pub fn from_text(input: String, mode: &'static str, files: Vec<JobFile>) -> Self {
        let esp_grid_points = input
            .lines()
            .find_map(|line| line.strip_prefix(ESP_REQUEST)?.trim().parse().ok())
            .filter(|points| (8..=160).contains(points));

        Self {
            input,
            mode,
            files,
            target: None,
            inputs: Vec::new(),
            summary: json!({}),
            activity: "running an input".to_owned(),
            form: Some(json!({ "input_mode": mode })),
            geometry_file: None,
            esp_grid_points,
        }
    }
}

/// `<process_executables>/results/<slug>/<timestamp>-<pid>`, created fresh.
pub(crate) fn create_results_dir(slug: &str) -> io::Result<PathBuf> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let directory = process_executables_dir()?
        .join("results")
        .join(slug)
        .join(format!("{stamp}-{}", std::process::id()));

    fs::create_dir_all(&directory)?;
    Ok(directory)
}

/// Why ORCA can't run in parallel, if it can't. Parallel ORCA launches `*_mpi` programs through
/// MPI.
fn mpi_problem(orca: &Path) -> Option<String> {
    let startup = helper_program(orca, "orca_startup_mpi");
    if !startup.is_file() {
        return Some(format!(
            "This ORCA build can't run in parallel: {} is missing. Install ORCA's MPI build, or \
             set CPU cores to 1.",
            startup.display()
        ));
    }

    let (program, install) = if cfg!(windows) {
        (
            "mpiexec",
            "Install Microsoft MPI (`winget install Microsoft.msmpi`)",
        )
    } else {
        ("mpirun", "Install Open MPI")
    };
    if find_on_path(program).is_some() {
        return None;
    }

    Some(format!(
        "ORCA needs MPI to use more than one core, but `{program}` isn't on PATH. \
         {install} and restart Molchanica, or set CPU cores to 1."
    ))
}

/// Without MPI, parallel ORCA fails at startup with an obscure error.
pub(crate) fn check_mpi(orca: &Path, input: &str) -> io::Result<()> {
    if requested_procs(input) <= 1 {
        return Ok(());
    }

    match mpi_problem(orca) {
        Some(problem) => Err(io::Error::other(problem)),
        None => Ok(()),
    }
}

/// Select xTB for this ORCA process, including pasted and uploaded inputs.
fn set_xtb_executable(command: &mut Command, input: &str) -> io::Result<()> {
    let method = input
        .lines()
        .filter_map(|line| line.split('#').next()?.trim_start().strip_prefix('!'))
        .flat_map(str::split_whitespace)
        .find(|word| is_external_xtb(word));

    let Some(method) = method else {
        return Ok(());
    };

    // Standard xtb can ignore --gxtb and return a successful GFN2 result.
    if method.eq_ignore_ascii_case("g-xTB") {
        command.env("XTBEXE", find_executable(Tool::Gxtb)?);
    } else if let Ok(xtb) = find_executable(Tool::Xtb) {
        command.env("XTBEXE", xtb);
        if method.eq_ignore_ascii_case("XTB0") || method.eq_ignore_ascii_case("GFN0-xTB") {
            super::xtb_qc::gfn0_data_path(command);
        }
    } else if std::env::var_os("XTBEXE").is_some_and(|path| !Path::new(&path).is_file()) {
        // Let ORCA look for otool_xtb or xtb beside its own executable.
        command.env_remove("XTBEXE");
    }

    Ok(())
}

/// Whether ORCA is installed, and can run in parallel.
pub fn parallel_ready() -> bool {
    crate::external_tools::paths::find_executable_if_ready(Tool::Orca)
        .is_ok_and(|orca| mpi_problem(&orca).is_none())
}

/// Other backends also use .out.
pub fn is_output_file(path: &Path) -> bool {
    use std::io::Read;

    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("out"))
    {
        return false;
    }

    let mut header = Vec::new();
    if let Ok(file) = fs::File::open(path)
        && file.take(8192).read_to_end(&mut header).is_ok()
    {
        return String::from_utf8_lossy(&header).contains("O   R   C   A");
    }

    false
}

/// Whether `path` looks like an ORCA input: an `.inp` file with a keyword line.
pub fn is_input_file(path: &Path) -> bool {
    let inp = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("inp"));

    inp && fs::read_to_string(path)
        .is_ok_and(|text| text.lines().any(|line| line.trim_start().starts_with('!')))
}

/// Run ORCA to completion, keeping its files. Blocking; call it from a worker thread.
pub fn run(job: OrcaJob, control: &RunControl) -> io::Result<AdapterResult> {
    run_in(job, control, create_results_dir("orca")?)
}

pub(super) fn run_in(
    job: OrcaJob,
    control: &RunControl,
    directory: std::path::PathBuf,
) -> io::Result<AdapterResult> {
    let executable = find_executable(Tool::Orca)?;
    check_mpi(&executable, &job.input)?;

    control.set_directory(&directory);

    let input = directory.join(format!("{BASE}.inp"));
    let out_path = directory.join(format!("{BASE}.out"));
    fs::write(&input, &job.input)?;
    runs::save_form(&directory, job.form.as_ref());

    for (i, (name, inputs)) in job.inputs.iter().enumerate() {
        if i == 0 {
            qc::save(&directory, name, inputs)?;
        } else {
            let folder = directory.join(format!("{}_{:02}", qc::files::DIR, i + 1));
            qc::files::write(&folder, name, inputs)?;
        }
    }

    for file in &job.files {
        if !is_bare_file_name(&file.name) || file.name.eq_ignore_ascii_case(&format!("{BASE}.inp"))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Can't put {} in the run folder.", file.name),
            ));
        }

        let path = directory.join(&file.name);
        let written = match &file.source {
            JobFileSource::Text(text) => fs::write(&path, text),
            JobFileSource::Copy(source) => fs::copy(source, &path).map(|_| ()),
        };
        written.map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("Couldn't write {}: {error}", file.name),
            )
        })?;
    }

    let mut command = Command::new(&executable);
    set_xtb_executable(&mut command, &job.input)?;

    command
        .arg(input.file_name().unwrap())
        .current_dir(&directory);

    let goat_kind = goat::input_kind(&job.input);
    let progress = progress::Orca::new(goat_kind.map(|kind| (directory.as_path(), kind.keyword())));
    let log = out_path.clone();
    let watcher = ProgressWatcher::start(control, progress, move || Some(log.clone()));
    let execution = run_tool_logged(
        &mut command,
        Tool::Orca,
        "a quantum chemistry calculation",
        Some(control),
        Some(&out_path),
    );
    drop(watcher);
    if control.is_abort_requested() {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"));
    }

    let with_run_files = |message: String| {
        io::Error::other(format!("{message}\nRun files: {}", directory.display()))
    };

    let text = fs::read_to_string(&out_path).unwrap_or_default();
    if text.contains("Unknown option '--gxtb'") {
        return Err(with_run_files(
            "The selected xtb executable ignored --gxtb. Check the g-xTB installation or GXTB_EXECUTABLE.".to_owned(),
        ));
    }

    let normal = output::terminated_normally(&text);
    if let Err(error) = execution {
        let reason = output::error_message(&text).unwrap_or_else(|| error.to_string());
        return Err(with_run_files(reason));
    }
    if !normal {
        let reason = output::error_message(&text)
            .unwrap_or_else(|| "ORCA did not terminate normally; see input.out.".to_owned());
        return Err(with_run_files(reason));
    }

    let mut details = if goat_kind.is_some() {
        json!({})
    } else {
        let mut details = parse_output(&text);
        read_scan_results(&directory, &text, &mut details);

        details
    };

    let molden = directory.join(format!("{BASE}.molden.input"));
    let nonempty = |path: &Path| fs::metadata(path).is_ok_and(|m| m.len() > 0);
    // Skipped when xtb already wrote it.
    if job.input.lines().any(|line| line.trim() == MOLDEN_REQUEST)
        && !nonempty(&molden)
        && directory.join(format!("{BASE}.gbw")).is_file()
    {
        control.set_note("Exporting orbital coefficients");
        let mut command = Command::new(helper_program(&executable, "orca_2mkl"));
        command.args([BASE, "-molden"]).current_dir(&directory);
        let export = run_tool_logged(
            &mut command,
            Tool::Orca,
            "Molden export",
            Some(control),
            Some(&directory.join("orbital-export.log")),
        );
        if control.is_abort_requested() {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"));
        }
        // A failed export can leave an empty file, which would look loadable.
        if !nonempty(&molden) {
            let _ = fs::remove_file(&molden);
        }
        if let Err(error) = export {
            details["orbital_warning"] = json!(format!("Orbital export: {error}"));
        } else if !molden.is_file() {
            details["orbital_warning"] =
                json!("ORCA produced no Molden file. See orbital-export.log.");
        }
    }
    if let Some(points) = job.esp_grid_points {
        control.set_note("Exporting the electrostatic potential cube");
        if let Err(error) = export_esp_cube(&executable, &directory, &text, points, control) {
            if control.is_abort_requested() {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"));
            }

            details["plot_warning"] = json!(format!("Electrostatic potential cube: {error}"));
        }
    }

    let optimized = job.geometry_file.is_some() || text.contains("GEOMETRY OPTIMIZATION CYCLE");
    let geometry = if let Some(kind) = goat_kind {
        let mut minimum = goat::minimum_file(&directory, &text);
        let base = minimum
            .as_ref()
            .and_then(|path| {
                path.file_name()?
                    .to_str()?
                    .strip_suffix(".globalminimum.xyz")
            })
            .or_else(|| goat::ensemble_base(&text))
            .unwrap_or(BASE);
        goat::read_results(&directory, base, kind, &text, &mut details);
        if minimum.is_none()
            && kind != GoatKind::React
            && let Some(ensemble) = details["goat"]["ensemble"].as_str()
        {
            let path = directory.join("goat-lowest-energy.xyz");
            match goat::best_ensemble_frame(Path::new(ensemble), &path) {
                Ok(()) => minimum = Some(path),
                Err(error) => {
                    details["goat"]["warning"] = json!(format!(
                        "Couldn't read the lowest-energy conformer: {error}"
                    ))
                }
            }
        }
        if let Some(energy) = minimum.as_deref().and_then(xyz_energy) {
            details["energy_hartree"] = json!(energy);
        }
        minimum
    } else {
        let name = job.geometry_file.unwrap_or_else(|| format!("{BASE}.xyz"));
        let path = directory.join(name);

        path.is_file().then_some(path)
    };
    let has_optimized_geometry = geometry.is_some() && (goat_kind.is_some() || optimized);
    if has_optimized_geometry {
        let initial = if details["qmmm_energy_hartree"].is_number() {
            initial_qmmm_energy(&text)
        } else {
            xyz_energy(&directory.join(format!("{BASE}_trj.xyz"))).or_else(|| {
                let optimizations = text.split_once("GEOMETRY OPTIMIZATION CYCLE")?.1;

                optimizations.lines().find_map(|line| {
                    let (_, value) = line.split_once("FINAL SINGLE POINT ENERGY")?;

                    value.split_whitespace().next()?.parse::<f64>().ok()
                })
            })
        };
        if let Some(energy) = initial {
            details["initial_energy_hartree"] = json!(energy);
        }
        if goat_kind.is_none()
            && !details["qmmm_energy_hartree"].is_number()
            && let Some(energy) = geometry.as_deref().and_then(xyz_energy)
        {
            details["energy_hartree"] = json!(energy);
        }
        details["optimized_geometry"] = json!(true);
    }
    let moves_atoms = match goat_kind {
        // The connectivity can change in these searches.
        Some(GoatKind::Explore | GoatKind::React) => false,
        Some(_) => has_optimized_geometry && job.summary["goat_free_topology"] != true,
        None => optimized,
    };
    let geometry = match (geometry, details.get("mayer_bond_orders")) {
        (None, Some(_)) => write_output_geometry(&text, &directory)?,
        (geometry, _) => geometry,
    };

    let mut files = Vec::new();
    collect_files(&directory, &mut files)?;
    files.retain(|path| runs::is_output(path));
    files.sort();

    details["tool_slug"] = json!("orca");
    details["input_mode"] = json!(job.mode);
    details["summary"] = job.summary;
    details["run_log_dir"] = json!(directory);
    details["output_files"] = json!(files);
    details["final_geometry"] = json!(geometry);
    details["moves_atoms"] = json!(moves_atoms);

    if let Some((name, inputs)) = job.inputs.first()
        && let Ok(OrcaGeometry::File(file)) = input_geometry::orca(&job.input)
        && *name == file
        && job
            .input
            .split_whitespace()
            .any(|word| word.eq_ignore_ascii_case("%qmmm") || word.eq_ignore_ascii_case("qmmm"))
        && !(inputs.len() == 1 && crate::file_io::is_xyz_geometry(inputs[0].molecule.common()))
    {
        details["input_molecules"] = json!(inputs.len());
    }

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

fn export_esp_cube(
    orca: &Path,
    directory: &Path,
    text: &str,
    points: u32,
    control: &RunControl,
) -> io::Result<()> {
    let version = output::version(text);
    if version.is_none_or(|version| version < (6, 1, 0)) {
        return Err(io::Error::other("Requires ORCA 6.1 or newer."));
    }

    let plot = helper_program(&orca, "orca_plot");
    if !plot.is_file() {
        return Err(io::Error::other(
            "Could not find orca_plot next to the ORCA executable.",
        ));
    }
    if !directory.join(format!("{BASE}.densities")).is_file() {
        return Err(io::Error::other("ORCA did not save a density file."));
    }

    let plot_input = directory.join("esp-plot.txt");
    fs::write(&plot_input, output::esp_cube_plot_script(BASE, points))?;
    let plot_log = directory.join("esp-plot.log");
    let mut command = Command::new(plot);
    command.args(["input.gbw", "-i"]).current_dir(directory);
    run_tool_with_io(
        &mut command,
        Tool::Orca,
        "electrostatic potential plotting",
        Some(control),
        Stdio::from(fs::File::open(plot_input)?),
        Some(&plot_log),
    )
    .map_err(|error| io::Error::other(format!("{error}\nSee esp-plot.log.")))?;
    if !directory.join(ESP_CUBE).is_file() {
        return Err(io::Error::other(
            "orca_plot produced no ESP cube. See esp-plot.log.",
        ));
    }

    Ok(())
}

pub(crate) fn collect_files(path: &Path, files: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            collect_files(&entry.path(), files)?;
        } else if kind.is_file() {
            files.push(entry.path());
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Output parsing
// ---------------------------------------------------------------------------------------------

pub(super) fn read_cosmors(text: &str, details: &mut Value) {
    let Some(solvation) = output::cosmors_solvation(text) else {
        return;
    };

    details["solvation_hartree"] = json!(solvation.hartree);
    details["solvation_kcal_mol"] = json!(solvation.kcal_mol);
    details["cosmors_solvent"] = json!(solvation.solvent);

    // Older summaries stored the solvent's CPCM energy here.
    if details["energy_hartree"].is_number()
        && output::final_energy(text).is_none()
        && let Some(fields) = details.as_object_mut()
    {
        fields.remove("energy_hartree");
    }
}

/// QM/MM XYZ comments may contain zero even after convergence.
pub(super) fn qmmm_energy(text: &str) -> Option<f64> {
    output::last_number_after(text, "FINAL SINGLE POINT ENERGY (QM/MM)").filter(|e| e.is_finite())
}

pub(super) fn initial_qmmm_energy(text: &str) -> Option<f64> {
    let (_, cycles) = text.split_once("GEOMETRY OPTIMIZATION CYCLE")?;
    let (_, first) = cycles.split_once("FINAL SINGLE POINT ENERGY (QM/MM)")?;

    first
        .split_whitespace()
        .next()?
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

/// Results read from ORCA's output, as the run details.
pub fn parse_output(text: &str) -> Value {
    let mut details = json!({});

    read_cosmors(text, &mut details);
    if let Some(energy) = qmmm_energy(text) {
        details["qmmm_energy_hartree"] = json!(energy);
        details["energy_hartree"] = json!(energy);
    } else if let Some(energy) = output::final_energy(text) {
        details["energy_hartree"] = json!(energy);
    }
    if let Some(dipole) = output::dipole_debye(text) {
        details["dipole_debye"] = json!(dipole);
    }
    if let Some(g) = output::gibbs_free_energy(text) {
        details["gibbs_hartree"] = json!(g);
    }
    if let Some((homo, lumo)) = output::frontier_orbitals(text) {
        details["homo_ev"] = json!(homo);
        details["lumo_ev"] = json!(lumo);
    }

    let charges: serde_json::Map<_, _> = output::all_charges(text)
        .into_iter()
        .map(|(scheme, c)| {
            let value = json!({ "elements": c.elements, "values": c.values });
            (scheme.to_owned(), value)
        })
        .collect();
    if !charges.is_empty() {
        details["charges"] = Value::Object(charges);
    }
    if let Some(orders) = output::mayer_bond_orders(text) {
        details["mayer_bond_orders"] = json!(orders);
    }

    if let Some(modes) = output::vibrational_modes(text) {
        let modes: Vec<_> = modes
            .into_iter()
            .map(|m| {
                let mut mode = json!({
                    "mode": m.mode,
                    "frequency_cm1": m.frequency_cm1,
                    "imaginary": m.imaginary,
                });
                if let Some(intensity) = m.ir_intensity_km_mol {
                    mode["ir_intensity_km_mol"] = json!(intensity);
                }

                mode
            })
            .collect();
        details["vibrational_modes"] = json!(modes);
    }
    if let Some(images) = output::neb_path(text) {
        let images: Vec<_> = images
            .into_iter()
            .map(|i| {
                json!({
                    "image": i.image,
                    "distance_angstrom": i.distance_angstrom,
                    "energy_hartree": i.energy_hartree,
                    "relative_kcal_mol": i.relative_kcal_mol,
                    "marker": i.marker,
                })
            })
            .collect();
        details["neb_path"] = json!(images);
    }

    details
}

/// Energy in the comment of ORCA's first XYZ frame.
fn xyz_energy(path: &Path) -> Option<f64> {
    use std::io::{BufRead, BufReader};

    let comment = BufReader::new(fs::File::open(path).ok()?)
        .lines()
        .nth(1)?
        .ok()?;

    frame_energy(&comment)
}

pub(super) fn scan_coordinates(input: &str) -> (Vec<ScanCoord>, bool) {
    // E.g. `B 0 6 = 1.45, 3.0, 40`.
    let scan: Vec<ScanCoord> = input
        .lines()
        .filter_map(|line| {
            let (name, range) = line.split_once('=')?;
            let mut names = name.split_whitespace();
            let kind = names.next()?;
            let kind = ScanKind::ALL
                .iter()
                .copied()
                .find(|k| k.keyword() == kind)?;
            let atoms: Vec<u32> = names.map(str::parse).collect::<Result<_, _>>().ok()?;
            let range: Vec<&str> = range.split(',').map(str::trim).collect();
            let [start, end, steps] = range.as_slice() else {
                return None;
            };

            let mut coord = ScanCoord {
                kind,
                start: start.parse().ok()?,
                end: end.parse().ok()?,
                steps: steps.parse().ok()?,
                ..Default::default()
            };
            if atoms.len() != kind.atom_count() {
                return None;
            }
            coord.atoms_mut().copy_from_slice(&atoms);

            Some(coord)
        })
        .collect();

    let simultaneous = input.lines().any(|line| {
        let mut words = line.split_whitespace();

        words
            .next()
            .is_some_and(|k| k.eq_ignore_ascii_case("simul_scan"))
            && words.next().is_some_and(|v| v.eq_ignore_ascii_case("true"))
    });

    (scan, simultaneous)
}

pub(super) fn frame_energy(comment: &str) -> Option<f64> {
    let mut words = comment.split_whitespace();
    if let Some(energy) = words.clone().next().and_then(|word| word.parse().ok()) {
        return Some(energy);
    }

    words.find(|word| matches!(*word, "E" | "Energy" | "Energy:"))?;

    words.find(|word| *word != "=")?.parse().ok()
}

/// Read the corrected scan energies and the geometry at their maximum.
pub(crate) fn read_scan_results(directory: &Path, text: &str, details: &mut Value) {
    let Some(rows) = output::relaxed_scan(directory, BASE, text) else {
        return;
    };

    let energy_column = rows[0].len() - 1;
    let peak = ScanPeak::from_energies(rows.iter().map(|row| row[energy_column])).unwrap();
    let filename = format!("{BASE}.{:03}.xyz", peak.step);
    let xyz = fs::read_to_string(directory.join(&filename))
        .ok()
        .filter(|text| !text.trim().is_empty());

    details["scan_peak"] = peak.details(&filename, xyz);
    details["scan"] = json!(rows);
}

fn write_output_geometry(text: &str, directory: &Path) -> io::Result<Option<PathBuf>> {
    let Some(atoms) = output::final_coordinates(text) else {
        return Ok(None);
    };
    let rows: Vec<_> = atoms
        .iter()
        .map(|(el, p)| format!("{el:<2} {:>14.8} {:>14.8} {:>14.8}", p.x, p.y, p.z))
        .collect();

    let path = directory.join("geometry.xyz");
    fs::write(
        &path,
        format!("{}\nORCA geometry\n{}\n", rows.len(), rows.join("\n")),
    )?;

    Ok(Some(path))
}

/// Atom positions from an XYZ file's first frame.
pub fn read_xyz_positions(path: &Path) -> io::Result<Vec<Vec3>> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    let count: usize = lines
        .next()
        .and_then(|line| line.trim().parse().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Not an XYZ file"))?;
    lines.next();

    let posits: Vec<Vec3> = lines
        .take(count)
        .filter_map(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            let [_, x, y, z, ..] = words.as_slice() else {
                return None;
            };

            Some(Vec3::new(x.parse().ok()?, y.parse().ok()?, z.parse().ok()?))
        })
        .collect();

    if posits.len() != count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "The XYZ file is truncated",
        ));
    }

    Ok(posits)
}
