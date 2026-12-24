//! Maps DFT methods to cuEST functionals and any required basis sets and energy corrections.
//! Note: A *functional* is a function which accepts a function as its input parameter; it may
//! return scaler. A central idea to DFT is that energy is a function, i.e. E = E[ρ].
//!
//! We want to find the physically admissible density that minimizes this energy.
//!
//! Reference  [this table in the cuEST documentation](https://docs.nvidia.com/cuda/cuest/#available-matrix-quantities) for the set of methods it supports.

use serde::{Deserialize, Serialize};

/// Restricted Hartree–Fock or a Kohn–Sham DFT method. The 3c methods prescribe their own basis sets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Method {
    Pbe0,
    Rhf,
    R2scan,
    Wb97x,
    Svwn5,
    Blyp,
    Pbe,
    M06l,
    B97mv,
    B3lyp1,
    B3lyp5,
    B97,
    M06,
    M062x,
    Hse06,
    CamB3lyp,
    LcWpbe,
    LcWpbeh,
    Wb97xv,
    Wb97mv,
    Wb97xd,
    Wb97xd3,
    Wb97xd3bj,
    Wb97xd4,
    #[default]
    R2scan3c,
    B3lyp3c,
    Wb97x3c,
}

impl Method {
    pub const ALL: &[Self] = &[
        Self::Pbe0,
        Self::Rhf,
        Self::R2scan,
        Self::Wb97x,
        Self::Svwn5,
        Self::Blyp,
        Self::Pbe,
        Self::M06l,
        Self::B97mv,
        Self::B3lyp1,
        Self::B3lyp5,
        Self::B97,
        Self::M06,
        Self::M062x,
        Self::Hse06,
        Self::CamB3lyp,
        Self::LcWpbe,
        Self::LcWpbeh,
        Self::Wb97xv,
        Self::Wb97mv,
        Self::Wb97xd,
        Self::Wb97xd3,
        Self::Wb97xd3bj,
        Self::Wb97xd4,
        Self::R2scan3c,
        Self::B3lyp3c,
        Self::Wb97x3c,
    ];

    // cuEST 0.3 CUEST_XCINTPLAN_PARAMETERS_FUNCTIONAL values.
    fn spec(self) -> (&'static str, i32) {
        match self {
            Self::Pbe0 => ("PBE0", 7),
            Self::Rhf => ("RHF", 0),
            Self::R2scan => ("r²SCAN", 8),
            Self::Wb97x => ("ωB97X", 12),
            Self::Svwn5 => ("SVWN5", 9),
            Self::Blyp => ("BLYP", 4),
            Self::Pbe => ("PBE", 6),
            Self::M06l => ("M06-L", 5),
            Self::B97mv => ("B97M-V", 10),
            Self::B3lyp1 => ("B3LYP (VWN1)", 1),
            Self::B3lyp5 => ("B3LYP (VWN5)", 2),
            Self::B97 => ("B97", 3),
            Self::M06 => ("M06", 18),
            Self::M062x => ("M06-2X", 19),
            Self::Hse06 => ("HSE06", 17),
            Self::CamB3lyp => ("CAM-B3LYP", 16),
            Self::LcWpbe => ("LC-ωPBE (WHS)", 11),
            Self::LcWpbeh => ("LC-ωPBEh (WHS)", 15),
            Self::Wb97xv => ("ωB97X-V", 13),
            Self::Wb97mv => ("ωB97M-V", 14),
            Self::Wb97xd => ("ωB97X-D", 20),
            Self::Wb97xd3 => ("ωB97X-D3(0)", 21),
            Self::Wb97xd3bj => ("ωB97X-D3(BJ)", 13),
            Self::Wb97xd4 => ("ωB97X-D4", 13),
            Self::R2scan3c => ("r²SCAN-3c", 8),
            Self::B3lyp3c => ("B3LYP-3c", 2),
            Self::Wb97x3c => ("ωB97X-3c", 13),
        }
    }

    pub fn name(self) -> &'static str {
        self.spec().0
    }

    pub(super) fn functional(self) -> i32 {
        self.spec().1
    }

    pub fn fixed_basis(self) -> Option<&'static str> {
        match self {
            Self::R2scan3c => Some("def2-mTZVPP"),
            Self::B3lyp3c => Some("def2-mSVP"),
            Self::Wb97x3c => Some("Grimme vDZP"),
            _ => None,
        }
    }

    pub fn vv10(self) -> bool {
        matches!(self, Self::B97mv | Self::Wb97xv | Self::Wb97mv)
    }

    pub fn range_separated(self) -> bool {
        matches!(
            self,
            Self::LcWpbe
                | Self::LcWpbeh
                | Self::CamB3lyp
                | Self::Hse06
                | Self::Wb97x
                | Self::Wb97xv
                | Self::Wb97mv
                | Self::Wb97xd
                | Self::Wb97xd3
                | Self::Wb97xd3bj
                | Self::Wb97xd4
                | Self::Wb97x3c
        )
    }

    pub fn gcp(self) -> bool {
        matches!(self, Self::R2scan3c | Self::B3lyp3c)
    }

    pub fn correction(self) -> Option<&'static str> {
        match self {
            Self::R2scan3c => Some("D4 + gCP"),
            Self::B3lyp3c => Some("D3(BJ)-ATM + gCP"),
            Self::Wb97xd => Some("Chai–Head-Gordon"),
            Self::Wb97x3c => Some("D4 (ωB97X-3c)"),
            Self::Wb97xd3 => Some("D3(0)"),
            Self::Wb97xd3bj => Some("D3(BJ)"),
            Self::Wb97xd4 => Some("D4"),
            _ => None,
        }
    }
}
