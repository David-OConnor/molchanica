//! Analytic nuclear gradients at SCF convergence, including the effect of moving the basis functions.

use std::{io, sync::Arc};

use super::{
    CudaSlice, DevicePtr, DevicePtrMut, Engine, IntegralPlan, ParameterKind, Parameters, Size,
    System, VARIABLE_BUFFER, check, ffi,
};

impl Engine {
    pub(in super::super) fn gradient(
        &mut self,
        system: &System,
        charges: &[u32],
        per_spin: &[f64],
        weighted: &[f64],
        gradient: &mut [f64],
    ) -> io::Result<()> {
        assert_eq!(gradient.len(), system.xyz.len());
        assert_eq!(charges.len(), system.numbers.len());

        let s = &mut self.session;
        let stream = Arc::clone(&s.stream);
        let api = s.api;
        let mut buffer = stream
            .alloc_zeros::<f64>(gradient.len())
            .map_err(io::Error::other)?;
        let out = buffer.device_ptr_mut(&stream).0 as *mut f64;
        let mut accumulate = |data: &CudaSlice<f64>, scale: f64| -> io::Result<()> {
            let values = stream.clone_dtoh(data).map_err(io::Error::other)?;
            for (g, value) in gradient.iter_mut().zip(values) {
                *g += scale * value;
            }

            Ok(())
        };

        // Pulay term from the per-spin energy-weighted density.
        stream
            .memcpy_htod(weighted, &mut self.density)
            .map_err(io::Error::other)?;
        let w = self.density.device_ptr(&stream).0 as *const f64;
        let params = Parameters::new(api, ParameterKind::OverlapGradient)?;
        compute!(
            s,
            cuestOverlapDerivativeComputeWorkspaceQuery,
            cuestOverlapDerivativeCompute,
            (self.one, params.raw),
            w,
            out
        );
        accumulate(&buffer, -2.0)?;

        stream
            .memcpy_htod(per_spin, &mut self.density)
            .map_err(io::Error::other)?;
        let d = self.density.device_ptr(&stream).0 as *const f64;
        let c = self.orbitals.device_ptr(&stream).0 as *const f64;
        let occ = self.occupied as u64;
        let params = Parameters::new(api, ParameterKind::KineticGradient)?;
        compute!(
            s,
            cuestKineticDerivativeComputeWorkspaceQuery,
            cuestKineticDerivativeCompute,
            (self.one, params.raw),
            d,
            out
        );
        accumulate(&buffer, 2.0)?;

        // Both the basis centers and the Coulomb sources move with the nuclei.
        let negative: Vec<_> = charges.iter().map(|&z| -f64::from(z)).collect();
        let xyz = stream.clone_htod(&system.xyz).map_err(io::Error::other)?;
        let q = stream.clone_htod(&negative).map_err(io::Error::other)?;
        let mut centers = stream
            .alloc_zeros::<f64>(system.xyz.len())
            .map_err(io::Error::other)?;
        let params = Parameters::new(api, ParameterKind::PotentialGradient)?;
        compute!(
            s,
            cuestPotentialDerivativeComputeWorkspaceQuery,
            cuestPotentialDerivativeCompute,
            (self.one, params.raw),
            charges.len() as u64,
            xyz.device_ptr(&stream).0 as *const f64,
            q.device_ptr(&stream).0 as *const f64,
            d,
            out,
            centers.device_ptr_mut(&stream).0 as *mut f64
        );
        accumulate(&buffer, 2.0)?;
        accumulate(&centers, 2.0)?;

        if let Some(plan) = self.ecp {
            let params = Parameters::new(api, ParameterKind::EcpGradient)?;
            compute!(
                s,
                cuestECPDerivativeComputeWorkspaceQuery,
                cuestECPDerivativeCompute,
                (plan, params.raw, &VARIABLE_BUFFER),
                d,
                out
            );
            accumulate(&buffer, 2.0)?;
        }

        let exchange = self.jk.exchange.is_some();
        match self.jk.plan {
            IntegralPlan::Direct(plan) => {
                let params = Parameters::new(api, ParameterKind::CoulombGradient)?;
                params.set(ffi::DENSITY_SCHWARZ_THRESHOLD, 1e-12_f64)?;
                compute!(
                    s,
                    cuestDirectCoulombDerivativeComputeWorkspaceQuery,
                    cuestDirectCoulombDerivativeCompute,
                    (plan, params.raw),
                    1,
                    d,
                    out
                );
                accumulate(&buffer, 2.0)?;

                if exchange {
                    let params = Parameters::new(api, ParameterKind::ExchangeGradient)?;
                    params.set(ffi::DENSITY_SCHWARZ_THRESHOLD, 1e-12_f64)?;
                    compute!(
                        s,
                        cuestDirectSymmetricExchangeDerivativeComputeWorkspaceQuery,
                        cuestDirectSymmetricExchangeDerivativeCompute,
                        (plan, params.raw),
                        1,
                        d,
                        out
                    );
                    accumulate(&buffer, -1.0)?;
                }
            }
            IntegralPlan::Fitted(plan) => {
                let params = Parameters::new(api, ParameterKind::DfGradient)?;
                if exchange {
                    // Last use of the cached three-index tensor.
                    params.set(ffi::DF_GRADIENT_MEMORY_POLICY, ffi::DF_GRADIENT_OVERWRITE)?;
                }

                let scale = if exchange { -1.0 } else { 0.0 };
                compute!(
                    s,
                    cuestDFSymmetricDerivativeComputeWorkspaceQuery,
                    cuestDFSymmetricDerivativeCompute,
                    (plan, params.raw, &VARIABLE_BUFFER),
                    2.0,
                    d,
                    scale,
                    u64::from(exchange),
                    &occ,
                    c,
                    out
                );
                accumulate(&buffer, 1.0)?;
            }
        }

        if let Some(xc) = &self.xc {
            let params = Parameters::new(api, ParameterKind::XcGradient)?;
            compute!(
                s,
                cuestXCDerivativeRKSComputeWorkspaceQuery,
                cuestXCDerivativeRKSCompute,
                (xc.handle, params.raw, &VARIABLE_BUFFER),
                occ,
                c,
                out
            );
            accumulate(&buffer, 1.0)?;

            if xc.nonlocal.is_some() {
                let params = Parameters::new(api, ParameterKind::NonlocalGradient)?;
                params.set(0, s.xc_value(xc.handle, ffi::VV10_SCALE)?)?;
                params.set(1, s.xc_value(xc.handle, ffi::VV10_C)?)?;
                params.set(2, s.xc_value(xc.handle, ffi::VV10_B)?)?;
                compute!(
                    s,
                    cuestNonlocalXCDerivativeRKSComputeWorkspaceQuery,
                    cuestNonlocalXCDerivativeRKSCompute,
                    (xc.handle, params.raw, &VARIABLE_BUFFER),
                    occ,
                    c,
                    out
                );
                accumulate(&buffer, 1.0)?;
            }
        }

        if let Some(pcm) = &mut self.pcm {
            let total: Vec<_> = per_spin.iter().map(|p| 2.0 * p).collect();
            stream
                .memcpy_htod(&total, &mut self.density)
                .map_err(io::Error::other)?;
            pcm.gradient(s, &self.density, out)?;
            accumulate(&buffer, 1.0)?;
        }

        if !gradient.iter().all(|g| g.is_finite()) {
            return Err(io::Error::other("Nonfinite nuclear gradient."));
        }

        Ok(())
    }
}
