//! Loads the orbital basis for every method.
//! Only ωB97X-3c uses Grimme vDZP and its effective core potentials (ECPs) here.

use std::{collections::HashMap, io, ptr};

use serde::Deserialize;

use super::{
    BasisSet, Buffers, Handle, Method, ParameterKind, Parameters, Session, Settings, Size, System,
    check,
};

const VDZP: &str = include_str!("../../../resources/basis/grimme-vdzp.json");

/// Potential representing an element's core electrons and the number of electrons it replaces.
#[derive(Deserialize)]
struct Ecp {
    core: u32,
    // Channels ordered by L, local channel last. Each term is (radial power, coefficient, exponent).
    channels: Vec<Vec<(u64, f64, f64)>>,
}

/// Effective core potentials indexed by atomic number.
#[derive(Deserialize, Default)]
struct Potentials {
    ecps: HashMap<u32, Ecp>,
}

/// Orbital basis, effective nuclear charges and occupied orbital count after applying any ECPs.
pub(in super::super) struct OrbitalBasis {
    pub(in super::super) orbitals: BasisSet,
    potentials: Potentials,
    pub(in super::super) charges: Vec<u32>,
    pub(in super::super) occupied: usize,
}

impl OrbitalBasis {
    pub(in super::super) fn new(system: &System, settings: &Settings) -> io::Result<Self> {
        let (orbitals, potentials) = if settings.method == Method::Wb97x3c {
            (
                BasisSet::from_bse_json(VDZP).map_err(io::Error::other)?,
                serde_json::from_str::<Potentials>(VDZP)?,
            )
        } else {
            (
                BasisSet::load(settings.basis_name()).map_err(io::Error::other)?,
                Potentials::default(),
            )
        };

        let mut occupied = system.occupied;
        let mut charges = system.numbers.clone();
        for z in &mut charges {
            if let Some(ecp) = potentials.ecps.get(z) {
                *z -= ecp.core;
                occupied = occupied.checked_sub(ecp.core as usize / 2).ok_or_else(|| {
                    io::Error::other("Too few electrons for the selected core potentials.")
                })?;
            }
        }

        if occupied == 0 {
            return Err(io::Error::other(
                "No valence electrons remain after applying core potentials.",
            ));
        }

        Ok(Self {
            orbitals,
            potentials,
            charges,
            occupied,
        })
    }

    pub(super) fn ecp_plan(
        &self,
        s: &mut Session,
        system: &System,
        ao: Handle,
    ) -> io::Result<Option<Handle>> {
        let mut indices = Vec::new();
        let mut atoms = Vec::new();
        for (i, z) in system.numbers.iter().enumerate() {
            if let Some(ecp) = self.potentials.ecps.get(z) {
                indices.push(i as u64);
                atoms.push(ecp.atom(s)?);
            }
        }

        if atoms.is_empty() {
            return Ok(None);
        }

        let params = Parameters::new(s.api, ParameterKind::EcpPlan)?;
        let plan = plan!(
            s,
            cuestECPIntPlanCreateWorkspaceQuery,
            cuestECPIntPlanCreate,
            cuestECPIntPlanDestroy,
            ao,
            system.xyz.as_ptr(),
            atoms.len() as u64,
            indices.as_ptr(),
            atoms.as_ptr(),
            params.raw
        );

        Ok(Some(plan))
    }
}

impl Ecp {
    fn atom(&self, s: &mut Session) -> io::Result<Handle> {
        let api = s.api;
        let params = Parameters::new(api, ParameterKind::EcpShell)?;
        let mut shells = Vec::new();
        for (l, terms) in self.channels.iter().enumerate() {
            let powers: Vec<_> = terms.iter().map(|t| t.0).collect();
            let coefficients: Vec<_> = terms.iter().map(|t| t.1).collect();
            let exponents: Vec<_> = terms.iter().map(|t| t.2).collect();
            let mut raw = ptr::null_mut();
            check(
                unsafe {
                    (api.cuestECPShellCreate)(
                        s.ctx,
                        l as u64,
                        terms.len() as u64,
                        powers.as_ptr(),
                        coefficients.as_ptr(),
                        exponents.as_ptr(),
                        params.raw,
                        &mut raw,
                    )
                },
                "cuestECPShellCreate",
            )?;
            shells.push(s.keep(raw, api.cuestECPShellDestroy, Buffers::default()));
        }

        let local = shells
            .pop()
            .ok_or_else(|| io::Error::other("Missing local ECP channel."))?;
        let params = Parameters::new(api, ParameterKind::EcpAtom)?;
        let mut raw = ptr::null_mut();
        check(
            unsafe {
                (api.cuestECPAtomCreate)(
                    s.ctx,
                    self.core.into(),
                    shells.len() as u64,
                    shells.as_ptr(),
                    local,
                    params.raw,
                    &mut raw,
                )
            },
            "cuestECPAtomCreate",
        )?;

        Ok(s.keep(raw, api.cuestECPAtomDestroy, Buffers::default()))
    }
}
