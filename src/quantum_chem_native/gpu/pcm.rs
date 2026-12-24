//! Models the solvent's electrostatic response with charges on the molecular cavity surface (iSWIG).

use std::{io, ptr};

use super::{
    super::{BOHR_ANGSTROM, Solvation},
    Api, Buffers, CudaSlice, DevicePtr, DevicePtrMut, Handle, ParameterKind, Parameters, Session,
    Settings, Size, System, check, ffi,
};

// York–Karplus zeta for the 302-point Lebedev surface.
const POINTS: usize = 302;
const ZETA: f64 = 4.904_980_881_69;

pub(in super::super) fn cavity_radius(z: u32) -> io::Result<f64> {
    // Modified Bondi radii in Å as in PySCF PCM. Exclude elements without tabulated radii.
    let radius = match z {
        1..=20 => [
            1.10, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54, 2.27, 1.73, 1.84, 2.10,
            1.80, 1.80, 1.75, 1.88, 2.75, 2.31,
        ][z as usize - 1],
        28..=38 => [
            1.63, 1.40, 1.39, 1.87, 2.11, 1.85, 1.90, 1.85, 2.02, 3.03, 2.49,
        ][z as usize - 28],
        46..=54 => [1.63, 1.72, 1.58, 1.93, 2.17, 2.06, 2.06, 1.98, 2.16][z as usize - 46],
        _ => return Err(io::Error::other(format!("No PCM cavity radius for Z={z}."))),
    };

    Ok(1.2 * radius / BOHR_ANGSTROM)
}

/// Reads the solvent energy and surface charge convergence status from cuEST.
struct Results {
    api: &'static Api,
    raw: Handle,
}

impl Results {
    fn get<T: Default>(&self, attribute: i32) -> io::Result<T> {
        let mut value = T::default();
        check(
            unsafe {
                (self.api.cuestResultsQuery)(
                    ffi::PCM_RESULTS,
                    self.raw,
                    attribute,
                    ptr::from_mut(&mut value).cast(),
                    size_of::<T>(),
                )
            },
            "cuestResultsQuery(PCM)",
        )?;

        Ok(value)
    }
}

impl Drop for Results {
    fn drop(&mut self) {
        unsafe { (self.api.cuestResultsDestroy)(ffi::PCM_RESULTS, self.raw) };
    }
}

/// C-PCM or COSMO calculation that reuses the last surface charges to start the next SCF iteration.
pub(super) struct Pcm {
    plan: Handle,
    parameters: Parameters,
    results: Results,
    guess: CudaSlice<f64>,
    charges: CudaSlice<f64>,
}

impl Pcm {
    pub(super) fn new(
        s: &mut Session,
        one: Handle,
        system: &System,
        effective: &[u32],
        settings: &Settings,
    ) -> io::Result<Option<Self>> {
        let x = match settings.solvation {
            Solvation::Vacuum => return Ok(None),
            Solvation::Cpcm => 0.0_f64,
            Solvation::Cosmo => 0.5,
        };

        let api = s.api;
        let params = Parameters::new(api, ParameterKind::PcmPlan)?;
        params.set(ffi::PCM_X_PREFACTOR, x)?;
        let n = effective.len();
        let counts = vec![POINTS as u64; n];
        let zetas = vec![ZETA; n];
        let radii = system
            .numbers
            .iter()
            .copied()
            .map(cavity_radius)
            .collect::<io::Result<Vec<_>>>()?;
        let nuclei: Vec<_> = effective.iter().map(|&z| f64::from(z)).collect();

        // PCM passes the cavity arrays after the workspaces.
        let mut persistent = Size::default();
        let mut temporary = Size::default();
        let mut plan = ptr::null_mut();
        check(
            unsafe {
                (api.cuestPCMIntPlanCreateWorkspaceQuery)(
                    s.ctx,
                    one,
                    params.raw,
                    &mut persistent,
                    &mut temporary,
                    counts.as_ptr(),
                    settings.dielectric,
                    zetas.as_ptr(),
                    radii.as_ptr(),
                    nuclei.as_ptr(),
                    &mut plan,
                )
            },
            "cuestPCMIntPlanCreateWorkspaceQuery",
        )?;

        let mut owned = Buffers::default();
        let mut work = owned.reserve(persistent, &s.stream)?;
        let mut scratch = s.scratch.reserve(temporary, &s.stream)?;
        check(
            unsafe {
                (api.cuestPCMIntPlanCreate)(
                    s.ctx,
                    one,
                    params.raw,
                    &mut work,
                    &mut scratch,
                    counts.as_ptr(),
                    settings.dielectric,
                    zetas.as_ptr(),
                    radii.as_ptr(),
                    nuclei.as_ptr(),
                    &mut plan,
                )
            },
            "cuestPCMIntPlanCreate",
        )?;
        s.keep(plan, api.cuestPCMIntPlanDestroy, owned);
        s.sync()?;

        let mut raw = ptr::null_mut();
        check(
            unsafe { (api.cuestResultsCreate)(ffi::PCM_RESULTS, &mut raw) },
            "cuestResultsCreate",
        )?;
        let results = Results { api, raw };

        Ok(Some(Self {
            plan,
            parameters: Parameters::new(api, ParameterKind::PcmPotential)?,
            results,
            guess: s.stream.alloc_zeros(n * POINTS).map_err(io::Error::other)?,
            charges: s.stream.alloc_zeros(n * POINTS).map_err(io::Error::other)?,
        }))
    }

    pub(super) fn gradient(
        &mut self,
        s: &mut Session,
        density: &CudaSlice<f64>,
        out: *mut f64,
    ) -> io::Result<()> {
        let params = Parameters::new(s.api, ParameterKind::PcmGradient)?;
        let d = density.device_ptr(&s.stream).0 as *const f64;
        let guess = self.guess.device_ptr(&s.stream).0 as *const f64;
        let charges = self.charges.device_ptr_mut(&s.stream).0 as *mut f64;
        compute!(
            s,
            cuestPCMDerivativeComputeWorkspaceQuery,
            cuestPCMDerivativeCompute,
            (self.plan, params.raw),
            d,
            guess,
            charges,
            self.results.raw,
            out
        );
        if self.results.get::<i32>(ffi::PCM_CONVERGED)? == 0 {
            return Err(io::Error::other(
                "PCM gradient surface charges did not converge.",
            ));
        }

        Ok(())
    }

    pub(super) fn evaluate(
        &mut self,
        s: &mut Session,
        density: &CudaSlice<f64>,
        out: *mut f64,
    ) -> io::Result<f64> {
        let d = density.device_ptr(&s.stream).0 as *const f64;
        let guess = self.guess.device_ptr(&s.stream).0 as *const f64;
        let charges = self.charges.device_ptr_mut(&s.stream).0 as *mut f64;

        compute!(
            s,
            cuestPCMPotentialComputeWorkspaceQuery,
            cuestPCMPotentialCompute,
            (self.plan, self.parameters.raw),
            d,
            guess,
            charges,
            self.results.raw,
            out
        );
        if self.results.get::<i32>(ffi::PCM_CONVERGED)? == 0 {
            return Err(io::Error::other("PCM surface charges did not converge."));
        }

        std::mem::swap(&mut self.guess, &mut self.charges);

        self.results.get(ffi::PCM_ENERGY)
    }
}
