//! cuEST plans and reusable GPU storage for one geometry.
//! Computes the core Hamiltonian once and updates the density-dependent terms at each SCF iteration.
//! We load basis set data from `hartree`. We provide normalization and shell information, then
//! provide this to `cuEST`.
//!
//! [cuEST docs on available matrices](https://docs.nvidia.com/cuda/cuest/#available-matrix-quantities)

use std::{
    f64::consts::PI,
    io, ptr,
    sync::Arc,
    time::{Duration, Instant},
};

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use hartree::{BasisSet, basis::ContractedShell};

use super::{
    Method, Settings, System,
    ffi::{self, Api, Destroy, Handle, ParameterKind, Size, Workspace},
};

// Variable device workspace for XC and fitted exchange, reused between calls.
const VARIABLE_BUFFER: Size = Size {
    host: 0,
    device: 2 << 30,
};

fn check(status: i32, operation: &str) -> io::Result<()> {
    if status == 0 {
        return Ok(());
    }

    let reason = match status {
        1 => "internal error",
        3 => "invalid argument",
        4 => "invalid size",
        10 => "unsupported argument",
        11 => "unsupported GPU architecture",
        12 => "invalid plan",
        13 => "HOME unavailable for JIT cache",
        16 => "unsupported angular momentum",
        _ => "library error",
    };

    Err(io::Error::other(format!(
        "{operation} failed ({reason}, cuEST status {status})"
    )))
}

/// Reusable CPU and GPU memory for a cuEST workspace.
#[derive(Default)]
struct Buffers {
    host: Vec<u64>,
    device: Option<CudaSlice<u8>>,
}

impl Buffers {
    fn reserve(&mut self, size: Size, stream: &Arc<CudaStream>) -> io::Result<Workspace> {
        let words = size.host.div_ceil(8);
        if self.host.len() < words {
            self.host
                .try_reserve_exact(words - self.host.len())
                .map_err(io::Error::other)?;
            self.host.resize(words, 0);
        }

        if size.device > self.device.as_ref().map_or(0, |d| d.len()) {
            self.device = None;
            // Uninitialized scratch, read and written by cuEST on this stream only.
            self.device = Some(unsafe { stream.alloc(size.device) }.map_err(|e| {
                io::Error::other(format!(
                    "cuEST needs {} MiB of GPU workspace. {e}",
                    size.device.div_ceil(1 << 20)
                ))
            })?);
        }

        Ok(Workspace {
            host: if size.host == 0 {
                0
            } else {
                self.host.as_mut_ptr() as usize
            },
            host_bytes: size.host,
            device: if size.device == 0 {
                0
            } else {
                self.device.as_mut().unwrap().device_ptr_mut(stream).0 as usize
            },
            device_bytes: size.device,
        })
    }
}

/// Keeps a cuEST object's workspace alive until the object is destroyed.
struct Resource {
    raw: Handle,
    destroy: Destroy,
    _buffers: Buffers,
}

impl Drop for Resource {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.raw) };
    }
}

/// Owns the settings for one cuEST object or operation.
struct Parameters {
    api: &'static Api,
    kind: ParameterKind,
    raw: Handle,
}

impl Parameters {
    fn new(api: &'static Api, kind: ParameterKind) -> io::Result<Self> {
        let mut raw = ptr::null_mut();
        check(
            unsafe { (api.cuestParametersCreate)(kind, &mut raw) },
            "cuestParametersCreate",
        )?;

        Ok(Self { api, kind, raw })
    }

    fn set<T>(&self, attribute: i32, value: T) -> io::Result<()> {
        let code = unsafe {
            (self.api.cuestParametersConfigure)(
                self.kind,
                self.raw,
                attribute,
                ptr::from_ref(&value).cast(),
                size_of::<T>(),
            )
        };

        check(code, "cuestParametersConfigure")
    }
}

impl Drop for Parameters {
    fn drop(&mut self) {
        unsafe { (self.api.cuestParametersDestroy)(self.kind, self.raw) };
    }
}

/// Manages the CUDA stream, cuEST context, shared scratch space and cleanup order.
struct Session {
    api: &'static Api,
    stream: Arc<CudaStream>,
    ctx: Handle,
    resources: Vec<Resource>,
    scratch: Buffers,
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();

        // Plans depend on grids, shells and pair lists. Release the context last.
        while self.resources.pop().is_some() {}
    }
}

impl Session {
    fn new() -> io::Result<Self> {
        let api = ffi::library()?;
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err(io::Error::other("cuEST requires an NVIDIA driver."));
        }

        let device = CudaContext::new(0).map_err(io::Error::other)?;
        let stream = device.new_stream().map_err(io::Error::other)?;
        let params = Parameters::new(api, ParameterKind::Context)?;
        params.set(ffi::CUDA_STREAM, stream.cu_stream())?;

        let mut ctx = ptr::null_mut();
        check(
            unsafe { (api.cuestCreate)(params.raw, &mut ctx) },
            "cuestCreate",
        )?;
        let mut session = Self {
            api,
            stream,
            ctx,
            resources: Vec::new(),
            scratch: Buffers::default(),
        };
        session.keep(ctx, api.cuestDestroy, Buffers::default());

        let (mut major, mut minor) = (0, 0);
        unsafe {
            check(
                (api.cuestGetMajorVersion)(ctx, &mut major),
                "cuestGetMajorVersion",
            )?;
            check(
                (api.cuestGetMinorVersion)(ctx, &mut minor),
                "cuestGetMinorVersion",
            )?;
        }

        if (major, minor) != (0, 3) {
            return Err(io::Error::other(format!(
                "Expected cuEST 0.3, found {major}.{minor}."
            )));
        }

        check(
            unsafe { (api.cuestSetMathMode)(ctx, ffi::NATIVE_FP64) },
            "cuestSetMathMode",
        )?;

        Ok(session)
    }

    fn keep(&mut self, raw: Handle, destroy: Destroy, buffers: Buffers) -> Handle {
        self.resources.push(Resource {
            raw,
            destroy,
            _buffers: buffers,
        });

        raw
    }

    fn sync(&self) -> io::Result<()> {
        self.stream.synchronize().map_err(io::Error::other)
    }

    fn xc_value(&self, xc: Handle, attribute: i32) -> io::Result<f64> {
        let mut value = 0_f64;
        check(
            unsafe {
                (self.api.cuestQuery)(
                    self.ctx,
                    ffi::XC_PLAN,
                    xc,
                    attribute,
                    ptr::from_mut(&mut value).cast(),
                    size_of::<f64>(),
                )
            },
            "cuestQuery(XC plan)",
        )?;

        Ok(value)
    }
}

// Query and create must receive identical arguments. The plan owns its persistent workspace.
macro_rules! plan {
    ($s:ident, $query:ident, $create:ident, $destroy:ident, $($arg:expr),+) => {{
        let mut persistent = Size::default();
        let mut temporary = Size::default();
        let mut out = ptr::null_mut();
        let api = $s.api;
        check(unsafe {
            (api.$query)($s.ctx, $($arg,)+ &mut persistent, &mut temporary, &mut out)
        }, stringify!($query))?;

        let mut owned = Buffers::default();
        let mut work = owned.reserve(persistent, &$s.stream)?;
        let mut scratch = $s.scratch.reserve(temporary, &$s.stream)?;
        check(unsafe {
            (api.$create)($s.ctx, $($arg,)+ &mut work, &mut scratch, &mut out)
        }, stringify!($create))?;
        $s.keep(out, api.$destroy, owned);
        $s.sync()?;

        out
    }};
}

// Host outputs and temporary buffers are ready for reuse after the stream completes.
macro_rules! compute {
    ($s:ident, $query:ident, $compute:ident, ($($arg:expr),+), $($data:expr),+) => {{
        let mut size = Size::default();
        check(unsafe {
            ($s.api.$query)($s.ctx, $($arg,)+ &mut size, $($data),+)
        }, stringify!($query))?;

        let mut scratch = $s.scratch.reserve(size, &$s.stream)?;
        check(unsafe {
            ($s.api.$compute)($s.ctx, $($arg,)+ &mut scratch, $($data),+)
        }, stringify!($compute))?;
        $s.sync()?;
    }};
}

mod ecp;
mod gradient;
mod pcm;
pub(super) use ecp::OrbitalBasis;
use pcm::Pcm;
pub(super) use pcm::cavity_radius;

// Hartree normalizes the contraction. cuEST also needs the primitive normalization.
fn coefficients(shell: &ContractedShell) -> Vec<f64> {
    let l = shell.l;
    let factorial = (1..=l).map(|i| (2 * i - 1) as f64).product::<f64>();

    shell
        .exponents
        .iter()
        .zip(&shell.coefficients)
        .map(|(&a, &c)| {
            c * (2.0 * a / PI).powf(0.75) * ((4.0 * a).powi(l as i32) / factorial).sqrt()
        })
        .collect()
}

fn build_basis(s: &mut Session, system: &System, basis: &BasisSet) -> io::Result<(Handle, usize)> {
    let api = s.api;
    let shell_params = Parameters::new(api, ParameterKind::Shell)?;
    let mut counts = Vec::new();
    let mut shells = Vec::new();
    let mut n = 0;

    for &z in &system.numbers {
        if basis.ecp_for(z).is_some() {
            return Err(io::Error::other(format!(
                "{} requires an ECP for Z={z}. Only all-electron calculations are supported.",
                basis.name
            )));
        }

        let atom = basis
            .shells_for(z)
            .ok_or_else(|| io::Error::other(format!("{} has no shells for Z={z}.", basis.name)))?;
        counts.push(atom.len() as u64);
        for shell in atom {
            let coeff = coefficients(shell);
            let mut raw = ptr::null_mut();
            check(
                unsafe {
                    (api.cuestAOShellCreate)(
                        s.ctx,
                        ffi::SPHERICAL,
                        shell.l.into(),
                        coeff.len() as u64,
                        shell.exponents.as_ptr(),
                        coeff.as_ptr(),
                        shell_params.raw,
                        &mut raw,
                    )
                },
                "cuestAOShellCreate",
            )?;
            shells.push(s.keep(raw, api.cuestAOShellDestroy, Buffers::default()));
            n += 2 * shell.l as usize + 1;
        }
    }

    let params = Parameters::new(api, ParameterKind::Basis)?;
    let ao = plan!(
        s,
        cuestAOBasisCreateWorkspaceQuery,
        cuestAOBasisCreate,
        cuestAOBasisDestroy,
        counts.len() as u64,
        counts.as_ptr(),
        shells.as_ptr(),
        params.raw
    );
    let mut actual = 0_u64;
    check(
        unsafe {
            (api.cuestQuery)(
                s.ctx,
                ffi::BASIS,
                ao,
                ffi::BASIS_NUM_AO,
                ptr::from_mut(&mut actual).cast(),
                size_of::<u64>(),
            )
        },
        "cuestQuery(nao)",
    )?;

    if n == 0 || actual != n as u64 {
        return Err(io::Error::other(format!(
            "Invalid AO count for {}. Expected {n}, got {actual}.",
            basis.name
        )));
    }

    Ok((ao, n))
}

fn build_grid(s: &mut Session, system: &System, settings: &Settings) -> io::Result<(Handle, u64)> {
    let params = Parameters::new(s.api, ParameterKind::AtomGrid)?;
    let (radial, _) = settings.grid.points();
    let mut grids = Vec::with_capacity(system.numbers.len());
    let mut total = 0;

    for &z in &system.numbers {
        let mut nodes = Vec::with_capacity(radial);
        let mut weights = Vec::with_capacity(radial);
        let mut angular = Vec::with_capacity(radial);
        for (r, weight, count) in settings.grid.shells(z, settings.prune_grid) {
            nodes.push(r);
            weights.push(weight);
            angular.push(count);
            total += count;
        }

        let mut grid = ptr::null_mut();
        check(
            unsafe {
                (s.api.cuestAtomGridCreate)(
                    s.ctx,
                    radial as u64,
                    nodes.as_ptr(),
                    weights.as_ptr(),
                    angular.as_ptr(),
                    params.raw,
                    &mut grid,
                )
            },
            "cuestAtomGridCreate",
        )?;
        grids.push(s.keep(grid, s.api.cuestAtomGridDestroy, Buffers::default()));
    }

    let params = Parameters::new(s.api, ParameterKind::MolecularGrid)?;
    let grid = plan!(
        s,
        cuestMolecularGridCreateWorkspaceQuery,
        cuestMolecularGridCreate,
        cuestMolecularGridDestroy,
        grids.len() as u64,
        grids.as_ptr(),
        system.xyz.as_ptr(),
        params.raw
    );

    Ok((grid, total))
}

/// Selects direct electron repulsion integrals or density fitting with an auxiliary basis.
enum IntegralPlan {
    Direct(Handle),
    Fitted(Handle),
}

/// Builds the Coulomb matrix J and, when needed, the exact exchange matrix K weighted by the method.
struct JkPlan {
    plan: IntegralPlan,
    coulomb: Parameters,
    exchange: Option<Parameters>,
}

impl JkPlan {
    /// For density fitting: Approximates products of basis functions using an auxiliary basis.
    /// This allows much of the expensive four-index integral machinery to be reformulated
    /// using smaller three-index quantities.
    fn new(
        s: &mut Session,
        system: &System,
        auxiliary: Option<&str>,
        ao: Handle,
        pairs: Handle,
        xc: Option<Handle>,
    ) -> io::Result<Self> {
        let api = s.api;
        let (full, long, omega) = if let Some(xc) = xc {
            (
                s.xc_value(xc, ffi::EXCHANGE_FRACTION)?,
                s.xc_value(xc, ffi::LRC_EXCHANGE_FRACTION)?,
                s.xc_value(xc, ffi::LRC_OMEGA)?,
            )
        } else {
            (1.0, 0.0, 0.0)
        };
        let hybrid = full != 0.0 || long != 0.0;

        if let Some(name) = auxiliary {
            let basis = BasisSet::load_aux(name).map_err(io::Error::other)?;
            let (aux, _) = build_basis(s, system, &basis)?;
            let params = Parameters::new(api, ParameterKind::DfPlan)?;
            params.set(ffi::DF_EXCHANGE_FRACTION, full)?;
            params.set(ffi::DF_LRC_EXCHANGE_FRACTION, long)?;
            params.set(ffi::DF_LRC_OMEGA, omega)?;

            // Only fitted exchange needs the three-index tensor in GPU memory.
            if !hybrid {
                params.set(ffi::DF_THREE_INDEX_INTEGRAL_DIRECT, 1_i32)?;
            }

            let plan = plan!(
                s,
                cuestDFIntPlanCreateWorkspaceQuery,
                cuestDFIntPlanCreate,
                cuestDFIntPlanDestroy,
                ao,
                aux,
                pairs,
                params.raw
            );

            return Ok(Self {
                plan: IntegralPlan::Fitted(plan),
                coulomb: Parameters::new(api, ParameterKind::DfCoulomb)?,
                exchange: hybrid
                    .then(|| Parameters::new(api, ParameterKind::DfExchange))
                    .transpose()?,
            });
        }

        let params = Parameters::new(api, ParameterKind::DirectPlan)?;
        params.set(ffi::EXCHANGE_FRACTION, full)?;
        params.set(ffi::LRC_EXCHANGE_FRACTION, long)?;
        params.set(ffi::LRC_OMEGA, omega)?;

        let plan = plan!(
            s,
            cuestDirectIntPlanCreateWorkspaceQuery,
            cuestDirectIntPlanCreate,
            cuestDirectIntPlanDestroy,
            ao,
            pairs,
            params.raw
        );
        let coulomb = Parameters::new(api, ParameterKind::Coulomb)?;
        let exchange = hybrid
            .then(|| Parameters::new(api, ParameterKind::Exchange))
            .transpose()?;
        for params in std::iter::once(&coulomb).chain(&exchange) {
            params.set(ffi::DENSITY_SCHWARZ_THRESHOLD, 1e-12_f64)?;
        }

        Ok(Self {
            plan: IntegralPlan::Direct(plan),
            coulomb,
            exchange,
        })
    }
}

/// Configures the exchange-correlation grid calculation, including optional VV10 correlation.
struct XcPlan {
    handle: Handle,
    potential: Parameters,
    nonlocal: Option<Parameters>,
}

impl XcPlan {
    fn new(
        s: &mut Session,
        system: &System,
        settings: &Settings,
        ao: Handle,
    ) -> io::Result<(Option<Self>, u64)> {
        if settings.method == Method::Rhf {
            return Ok((None, 0));
        }

        let api = s.api;
        let (grid, grid_points) = build_grid(s, system, settings)?;
        let params = Parameters::new(api, ParameterKind::XcPlan)?;
        let functional = settings.method.functional();
        let xc = plan!(
            s,
            cuestXCIntPlanCreateWorkspaceQuery,
            cuestXCIntPlanCreate,
            cuestXCIntPlanDestroy,
            ao,
            grid,
            functional,
            params.raw
        );

        // The D3(BJ), D4 and 3c variants of ωB97X use the -V kernel without VV10.
        let nonlocal = if settings.method.vv10() {
            let params = Parameters::new(api, ParameterKind::NonlocalXc)?;
            params.set(0, s.xc_value(xc, ffi::VV10_SCALE)?)?;
            params.set(1, s.xc_value(xc, ffi::VV10_C)?)?;
            params.set(2, s.xc_value(xc, ffi::VV10_B)?)?;

            Some(params)
        } else {
            None
        };

        let plan = Self {
            handle: xc,
            potential: Parameters::new(api, ParameterKind::RestrictedXc)?,
            nonlocal,
        };

        Ok((Some(plan), grid_points))
    }
}

/// Reuses cuEST plans and GPU buffers across SCF iterations at one nuclear geometry.
pub(super) struct Engine {
    session: Session,
    one: Handle,
    ecp: Option<Handle>,
    xc: Option<XcPlan>,
    jk: JkPlan,
    pcm: Option<Pcm>,
    pub n: usize,
    pub grid_points: u64,
    pub jk_time: Duration,
    pub xc_time: Duration,
    occupied: usize,
    density: CudaSlice<f64>,
    orbitals: CudaSlice<f64>,
    output: CudaSlice<f64>,
}

/// Density-dependent matrices and energy terms used to assemble the Fock matrix and total energy.
pub(super) struct Contributions {
    /// Classical Coulomb repulsion
    pub j: Vec<f64>,
    /// Exact exchange
    pub k: Option<Vec<f64>>,
    pub potential: Option<Vec<f64>>,
    pub pcm: f64,
    /// Exchange correlation potential (Vxc)
    pub exc: f64,
    pub vv10: f64,
}

impl Engine {
    pub fn new(system: &System, settings: &Settings, basis: &OrbitalBasis) -> io::Result<Self> {
        let mut session = Session::new()?;
        let s = &mut session;
        let api = s.api;
        let (ao, n) = build_basis(s, system, &basis.orbitals)?;
        let occupied = basis.occupied;
        if occupied > n {
            return Err(io::Error::other(format!(
                "Only {n} basis functions for {} occupied orbitals.",
                occupied
            )));
        }

        let params = Parameters::new(api, ParameterKind::PairList)?;
        let pairs = plan!(
            s,
            cuestAOPairListCreateWorkspaceQuery,
            cuestAOPairListCreate,
            cuestAOPairListDestroy,
            ao,
            system.numbers.len() as u64,
            system.xyz.as_ptr(),
            1e-14,
            params.raw
        );

        let params = Parameters::new(api, ParameterKind::OneElectronPlan)?;
        let one = plan!(
            s,
            cuestOEIntPlanCreateWorkspaceQuery,
            cuestOEIntPlanCreate,
            cuestOEIntPlanDestroy,
            ao,
            pairs,
            params.raw
        );

        let ecp = basis.ecp_plan(s, system, ao)?;
        let pcm = Pcm::new(s, one, system, &basis.charges, settings)?;
        let (xc, grid_points) = XcPlan::new(s, system, settings, ao)?;

        let jk = JkPlan::new(
            s,
            system,
            settings.auxiliary_basis(),
            ao,
            pairs,
            xc.as_ref().map(|x| x.handle),
        )?;

        let density = s.stream.alloc_zeros(n * n).map_err(io::Error::other)?;
        let orbitals = s
            .stream
            .alloc_zeros(n * occupied)
            .map_err(io::Error::other)?;
        let output = s.stream.alloc_zeros(n * n).map_err(io::Error::other)?;

        Ok(Self {
            session,
            one,
            ecp,
            xc,
            jk,
            pcm,
            n,
            grid_points,
            jk_time: Duration::ZERO,
            xc_time: Duration::ZERO,
            occupied,
            density,
            orbitals,
            output,
        })
    }

    /// Computes various matrices, via calls to cuEST.
    pub fn one_electron(
        &mut self,
        system: &System,
        charges: &[u32],
    ) -> io::Result<(Vec<f64>, Vec<f64>)> {
        let s = &mut self.session;
        let stream = Arc::clone(&s.stream);
        let charges: Vec<_> = charges.iter().map(|&z| -(z as f64)).collect();
        let xyz = stream.clone_htod(&system.xyz).map_err(io::Error::other)?;
        let q = stream.clone_htod(&charges).map_err(io::Error::other)?;
        let (coords, _x) = xyz.device_ptr(&stream);
        let (negative_z, _q) = q.device_ptr(&stream);

        // The buffer stays on this stream. Each compute synchronizes before readback.
        let out = self.output.device_ptr_mut(&stream).0 as *mut f64;

        // cuEST estimates the overlap matrix, S; the overlap between basis functions.
        let params = Parameters::new(s.api, ParameterKind::Overlap)?;
        compute!(
            s,
            cuestOverlapComputeWorkspaceQuery,
            cuestOverlapCompute,
            (self.one, params.raw),
            out
        );
        let overlap = stream.clone_dtoh(&self.output).map_err(io::Error::other)?;

        // cuEst estimates the core Hamiltonian, h: kinetic energy.
        let params = Parameters::new(s.api, ParameterKind::Kinetic)?;
        compute!(
            s,
            cuestKineticComputeWorkspaceQuery,
            cuestKineticCompute,
            (self.one, params.raw),
            out
        );
        let mut h = stream.clone_dtoh(&self.output).map_err(io::Error::other)?;

        // cuEst estimates the core Hamiltonian, h: potential energy.
        let params = Parameters::new(s.api, ParameterKind::Potential)?;
        compute!(
            s,
            cuestPotentialComputeWorkspaceQuery,
            cuestPotentialCompute,
            (self.one, params.raw),
            charges.len() as u64,
            coords as *const f64,
            negative_z as *const f64,
            out
        );
        let v = stream.clone_dtoh(&self.output).map_err(io::Error::other)?;
        for (t, attraction) in h.iter_mut().zip(v) {
            *t += attraction;
        }

        if let Some(plan) = self.ecp {
            let params = Parameters::new(s.api, ParameterKind::Ecp)?;
            compute!(
                s,
                cuestECPComputeWorkspaceQuery,
                cuestECPCompute,
                (plan, params.raw, &VARIABLE_BUFFER),
                out
            );
            let core = stream.clone_dtoh(&self.output).map_err(io::Error::other)?;
            for (t, v) in h.iter_mut().zip(core) {
                *t += v;
            }
        }

        Ok((overlap, h))
    }

    pub fn dipole(
        &mut self,
        system: &System,
        charges: &[u32],
        density: &[f64],
    ) -> io::Result<[f64; 3]> {
        const AU_TO_DEBYE: f64 = 2.541_746_473;
        let s = &mut self.session;
        let params = Parameters::new(s.api, ParameterKind::Multipole)?;
        let origin = [0.0; 3];
        let out = self.output.device_ptr_mut(&s.stream).0 as *mut f64;
        let mut moment = [0.0; 3];

        for axis in 0..3 {
            let mut powers = [0_u32; 3];
            powers[axis] = 1;
            compute!(
                s,
                cuestMultipoleComputeWorkspaceQuery,
                cuestMultipoleCompute,
                (self.one, params.raw),
                powers.as_ptr(),
                origin.as_ptr(),
                out
            );

            let r = s
                .stream
                .clone_dtoh(&self.output)
                .map_err(io::Error::other)?;
            let electronic = density.iter().zip(r).map(|(p, x)| p * x).sum::<f64>();
            let nuclear = charges
                .iter()
                .zip(system.xyz.chunks_exact(3))
                .map(|(&z, xyz)| f64::from(z) * xyz[axis])
                .sum::<f64>();
            moment[axis] = (nuclear - electronic) * AU_TO_DEBYE;
        }

        Ok(moment)
    }

    /// The main interface between our SCF solver, and the expensive GPU calculations performed
    /// by cuEST. Receives current electron state, and returns contributions from classical
    /// Coulomb repulsion (J), exact exchange (K), and the exchange-correlation potential (Vxc)
    pub fn evaluate(
        &mut self,
        per_spin: &[f64],
        coefficients: &[f64],
    ) -> io::Result<Contributions> {
        let s = &mut self.session;
        let stream = Arc::clone(&s.stream);
        assert_eq!(per_spin.len(), self.density.len());
        assert_eq!(coefficients.len(), self.orbitals.len());

        stream
            .memcpy_htod(per_spin, &mut self.density)
            .map_err(io::Error::other)?;
        stream
            .memcpy_htod(coefficients, &mut self.orbitals)
            .map_err(io::Error::other)?;
        let (density, _d) = self.density.device_ptr(&stream);
        let (c, _c) = self.orbitals.device_ptr(&stream);
        let out = self.output.device_ptr_mut(&stream).0 as *mut f64;

        let start = Instant::now();
        match self.jk.plan {
            IntegralPlan::Direct(plan) => compute!(
                s,
                cuestDirectCoulombComputeWorkspaceQuery,
                cuestDirectCoulombCompute,
                (plan, self.jk.coulomb.raw),
                1,
                density as *const f64,
                out
            ),
            IntegralPlan::Fitted(plan) => compute!(
                s,
                cuestDFCoulombComputeWorkspaceQuery,
                cuestDFCoulombCompute,
                (plan, self.jk.coulomb.raw),
                density as *const f64,
                out
            ),
        }

        let j = stream.clone_dtoh(&self.output).map_err(io::Error::other)?;

        let k = if let Some(params) = &self.jk.exchange {
            // Fitted exchange takes occupied orbitals, direct exchange takes the density.
            match self.jk.plan {
                IntegralPlan::Direct(plan) => compute!(
                    s,
                    cuestDirectSymmetricExchangeComputeWorkspaceQuery,
                    cuestDirectSymmetricExchangeCompute,
                    (plan, params.raw),
                    1,
                    density as *const f64,
                    out
                ),
                IntegralPlan::Fitted(plan) => compute!(
                    s,
                    cuestDFSymmetricExchangeComputeWorkspaceQuery,
                    cuestDFSymmetricExchangeCompute,
                    (plan, params.raw, &VARIABLE_BUFFER),
                    self.occupied as u64,
                    c as *const f64,
                    out
                ),
            }

            Some(stream.clone_dtoh(&self.output).map_err(io::Error::other)?)
        } else {
            None
        };

        self.jk_time += start.elapsed();

        drop(_d);
        let mut exc = 0.0;
        let mut vv10 = 0.0;
        let mut potential = None;

        if let Some(xc) = &self.xc {
            let start = Instant::now();

            // We send cuEST occupied molecular orbital coefficients. It returns two things:
            // - `exc`: The exchange-correlation energy
            // - `out`: The exchange-correlation potential matrix
            // https://docs.nvidia.com/cuda/cuest/0.3.0/c-api/methods/exchange-correlation/index.html
            compute!(
                s,
                cuestXCPotentialRKSComputeWorkspaceQuery,
                cuestXCPotentialRKSCompute,
                (xc.handle, xc.potential.raw, &VARIABLE_BUFFER),
                self.occupied as u64,
                c as *const f64,
                &mut exc,
                out
            );

            let mut vxc = stream.clone_dtoh(&self.output).map_err(io::Error::other)?;
            if let Some(params) = &xc.nonlocal {
                compute!(
                    s,
                    cuestNonlocalXCPotentialRKSComputeWorkspaceQuery,
                    cuestNonlocalXCPotentialRKSCompute,
                    (xc.handle, params.raw, &VARIABLE_BUFFER),
                    self.occupied as u64,
                    c as *const f64,
                    &mut vv10,
                    out
                );
                let vnl = stream.clone_dtoh(&self.output).map_err(io::Error::other)?;
                for (v, nl) in vxc.iter_mut().zip(vnl) {
                    *v += nl;
                }
            }

            potential = Some(vxc);
            self.xc_time += start.elapsed();
        }

        let mut pcm = 0.0;
        if let Some(plan) = &mut self.pcm {
            // Reuse the J/K buffer for the spin-summed PCM density.
            let total: Vec<_> = per_spin.iter().map(|p| 2.0 * p).collect();
            stream
                .memcpy_htod(&total, &mut self.density)
                .map_err(io::Error::other)?;
            pcm = plan.evaluate(s, &self.density, out)?;
            let reaction = stream.clone_dtoh(&self.output).map_err(io::Error::other)?;

            if let Some(vxc) = &mut potential {
                for (v, r) in vxc.iter_mut().zip(reaction) {
                    *v += r;
                }
            } else {
                potential = Some(reaction);
            }
        }

        Ok(Contributions {
            j,
            k,
            potential,
            pcm,
            exc,
            vv10,
        })
    }
}
