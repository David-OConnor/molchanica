//! FFI bindings to the cuEST 0.3 C ABI.

use std::{ffi::c_void, io, sync::OnceLock};

use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};

pub(super) type Handle = *mut c_void;
pub(super) type Destroy = unsafe extern "C" fn(Handle) -> i32;
type Out = *mut Handle;
type Input = *const f64;
type Output = *mut f64;
type Work = *mut Workspace;
type Query = *mut Size;

/// Identifies which cuEST object or calculation a set of parameters configures.
#[repr(i32)]
#[derive(Clone, Copy)]
pub(super) enum ParameterKind {
    Context = 0,
    Shell = 1,
    Basis = 2,
    PairList = 3,
    OneElectronPlan = 4,
    DfPlan = 5,
    AtomGrid = 6,
    MolecularGrid = 7,
    XcPlan = 8,
    Overlap = 9,
    OverlapGradient = 10,
    Kinetic = 11,
    KineticGradient = 12,
    Potential = 13,
    PotentialGradient = 14,
    DfCoulomb = 15,
    DfExchange = 16,
    DfGradient = 17,
    RestrictedXc = 18,
    XcGradient = 20,
    NonlocalXc = 22,
    NonlocalGradient = 24,
    PcmPlan = 32,
    PcmPotential = 33,
    PcmGradient = 34,
    EcpShell = 35,
    EcpAtom = 36,
    EcpPlan = 37,
    Ecp = 38,
    EcpGradient = 39,
    Multipole = 41,
    Coulomb = 62,
    DirectPlan = 63,
    Exchange = 64,
    CoulombGradient = 65,
    ExchangeGradient = 66,
}

pub(super) const BASIS: i32 = 2;
pub(super) const BASIS_NUM_AO: i32 = 5;
pub(super) const XC_PLAN: i32 = 8;
pub(super) const CUDA_STREAM: i32 = 0;
pub(super) const DENSITY_SCHWARZ_THRESHOLD: i32 = 1;
pub(super) const NATIVE_FP64: i32 = 1;
pub(super) const SPHERICAL: i32 = 1;
pub(super) const PCM_X_PREFACTOR: i32 = 1;
pub(super) const PCM_RESULTS: i32 = 0;
pub(super) const PCM_ENERGY: i32 = 0;
pub(super) const PCM_CONVERGED: i32 = 3;

// The XC query and direct plan configuration use the same indices.
pub(super) const EXCHANGE_FRACTION: i32 = 0;
pub(super) const LRC_EXCHANGE_FRACTION: i32 = 1;
pub(super) const LRC_OMEGA: i32 = 2;
pub(super) const VV10_SCALE: i32 = 3;
pub(super) const VV10_C: i32 = 4;
pub(super) const VV10_B: i32 = 5;

pub(super) const DF_EXCHANGE_FRACTION: i32 = 2;
pub(super) const DF_GRADIENT_MEMORY_POLICY: i32 = 0;
pub(super) const DF_GRADIENT_OVERWRITE: i32 = 2;
pub(super) const DF_LRC_EXCHANGE_FRACTION: i32 = 4;
pub(super) const DF_LRC_OMEGA: i32 = 5;
pub(super) const DF_THREE_INDEX_INTEGRAL_DIRECT: i32 = 6;

/// CPU and GPU memory requirements in bytes for a cuEST operation.
#[derive(Default, Clone, Copy)]
#[repr(C)]
pub(super) struct Size {
    pub host: usize,
    pub device: usize,
}

/// Addresses and sizes of the CPU and GPU buffers supplied to cuEST.
#[repr(C)]
pub(super) struct Workspace {
    pub host: usize,
    pub host_bytes: usize,
    pub device: usize,
    pub device_bytes: usize,
}

macro_rules! api {
    ($($name:ident($($arg:ty),*);)*) => {
        /// Holds the cuEST function pointers and keeps their shared library loaded.
        #[allow(non_snake_case)]
        pub(super) struct Api {
            _lib: Library,
            $(pub $name: unsafe extern "C" fn($($arg),*) -> i32,)*
        }

        impl Api {
            unsafe fn load(lib: Library) -> Result<Self, libloading::Error> {
                // Each symbol has its cuEST 0.3 prototype. Keep the library loaded with the pointers.
                Ok(Self {
                    $($name: unsafe { *lib.get(concat!(stringify!($name), "\0").as_bytes())? },)*
                    _lib: lib,
                })
            }
        }
    };
}

api! {
    cuestParametersCreate(ParameterKind, Out);
    cuestParametersConfigure(ParameterKind, Handle, i32, *const c_void, usize);
    cuestParametersDestroy(ParameterKind, Handle);
    cuestResultsCreate(i32, Out);
    cuestResultsDestroy(i32, Handle);
    cuestResultsQuery(i32, Handle, i32, Handle, usize);
    cuestCreate(Handle, Out);
    cuestDestroy(Handle);
    cuestGetMajorVersion(Handle, *mut u32);
    cuestGetMinorVersion(Handle, *mut u32);
    cuestSetMathMode(Handle, i32);
    cuestQuery(Handle, i32, Handle, i32, Handle, usize);

    cuestOverlapDerivativeComputeWorkspaceQuery(Handle, Handle, Handle, Query, Input, Output);
    cuestOverlapDerivativeCompute(Handle, Handle, Handle, Work, Input, Output);
    cuestKineticDerivativeComputeWorkspaceQuery(Handle, Handle, Handle, Query, Input, Output);
    cuestKineticDerivativeCompute(Handle, Handle, Handle, Work, Input, Output);
    cuestPotentialDerivativeComputeWorkspaceQuery(Handle, Handle, Handle, Query, u64, Input, Input, Input, Output, Output);
    cuestPotentialDerivativeCompute(Handle, Handle, Handle, Work, u64, Input, Input, Input, Output, Output);
    cuestDirectCoulombDerivativeComputeWorkspaceQuery(Handle, Handle, Handle, Query, u64, Input, Output);
    cuestDirectCoulombDerivativeCompute(Handle, Handle, Handle, Work, u64, Input, Output);
    cuestDirectSymmetricExchangeDerivativeComputeWorkspaceQuery(Handle, Handle, Handle, Query, u64, Input, Output);
    cuestDirectSymmetricExchangeDerivativeCompute(Handle, Handle, Handle, Work, u64, Input, Output);
    cuestDFSymmetricDerivativeComputeWorkspaceQuery(Handle, Handle, Handle, *const Size, Query, f64, Input, f64, u64, *const u64, Input, Output);
    cuestDFSymmetricDerivativeCompute(Handle, Handle, Handle, *const Size, Work, f64, Input, f64, u64, *const u64, Input, Output);
    cuestXCDerivativeRKSComputeWorkspaceQuery(Handle, Handle, Handle, *const Size, Query, u64, Input, Output);
    cuestXCDerivativeRKSCompute(Handle, Handle, Handle, *const Size, Work, u64, Input, Output);
    cuestNonlocalXCDerivativeRKSComputeWorkspaceQuery(Handle, Handle, Handle, *const Size, Query, u64, Input, Output);
    cuestNonlocalXCDerivativeRKSCompute(Handle, Handle, Handle, *const Size, Work, u64, Input, Output);
    cuestECPDerivativeComputeWorkspaceQuery(Handle, Handle, Handle, *const Size, Query, Input, Output);
    cuestECPDerivativeCompute(Handle, Handle, Handle, *const Size, Work, Input, Output);
    cuestPCMDerivativeComputeWorkspaceQuery(Handle, Handle, Handle, Query, Input, Input, Output, Handle, Output);
    cuestPCMDerivativeCompute(Handle, Handle, Handle, Work, Input, Input, Output, Handle, Output);

    cuestAOShellCreate(Handle, i32, u64, u64, Input, Input, Handle, Out);
    cuestAOShellDestroy(Handle);
    cuestAOBasisCreateWorkspaceQuery(Handle, u64, *const u64, *const Handle, Handle, Query, Query, Out);
    cuestAOBasisCreate(Handle, u64, *const u64, *const Handle, Handle, Work, Work, Out);
    cuestAOBasisDestroy(Handle);
    cuestAOPairListCreateWorkspaceQuery(Handle, Handle, u64, Input, f64, Handle, Query, Query, Out);
    cuestAOPairListCreate(Handle, Handle, u64, Input, f64, Handle, Work, Work, Out);
    cuestAOPairListDestroy(Handle);

    cuestAtomGridCreate(Handle, u64, Input, Input, *const u64, Handle, Out);
    cuestAtomGridDestroy(Handle);
    cuestMolecularGridCreateWorkspaceQuery(Handle, u64, *const Handle, Input, Handle, Query, Query, Out);
    cuestMolecularGridCreate(Handle, u64, *const Handle, Input, Handle, Work, Work, Out);
    cuestMolecularGridDestroy(Handle);
    cuestOEIntPlanCreateWorkspaceQuery(Handle, Handle, Handle, Handle, Query, Query, Out);
    cuestOEIntPlanCreate(Handle, Handle, Handle, Handle, Work, Work, Out);
    cuestOEIntPlanDestroy(Handle);
    cuestPCMIntPlanCreateWorkspaceQuery(Handle, Handle, Handle, Query, Query, *const u64, f64, Input, Input, Input, Out);
    cuestPCMIntPlanCreate(Handle, Handle, Handle, Work, Work, *const u64, f64, Input, Input, Input, Out);
    cuestPCMIntPlanDestroy(Handle);
    cuestPCMPotentialComputeWorkspaceQuery(Handle, Handle, Handle, Query, Input, Input, Output, Handle, Output);
    cuestPCMPotentialCompute(Handle, Handle, Handle, Work, Input, Input, Output, Handle, Output);
    cuestMultipoleComputeWorkspaceQuery(Handle, Handle, Handle, Query, *const u32, Input, Output);
    cuestMultipoleCompute(Handle, Handle, Handle, Work, *const u32, Input, Output);
    cuestECPShellCreate(Handle, u64, u64, *const u64, Input, Input, Handle, Out);
    cuestECPShellDestroy(Handle);
    cuestECPAtomCreate(Handle, u64, u64, *const Handle, Handle, Handle, Out);
    cuestECPAtomDestroy(Handle);
    cuestECPIntPlanCreateWorkspaceQuery(Handle, Handle, Input, u64, *const u64, *const Handle, Handle, Query, Query, Out);
    cuestECPIntPlanCreate(Handle, Handle, Input, u64, *const u64, *const Handle, Handle, Work, Work, Out);
    cuestECPIntPlanDestroy(Handle);
    cuestECPComputeWorkspaceQuery(Handle, Handle, Handle, *const Size, Query, Output);
    cuestECPCompute(Handle, Handle, Handle, *const Size, Work, Output);
    cuestDirectIntPlanCreateWorkspaceQuery(Handle, Handle, Handle, Handle, Query, Query, Out);
    cuestDirectIntPlanCreate(Handle, Handle, Handle, Handle, Work, Work, Out);
    cuestDirectIntPlanDestroy(Handle);
    cuestDFIntPlanCreateWorkspaceQuery(Handle, Handle, Handle, Handle, Handle, Query, Query, Out);
    cuestDFIntPlanCreate(Handle, Handle, Handle, Handle, Handle, Work, Work, Out);
    cuestDFIntPlanDestroy(Handle);
    cuestXCIntPlanCreateWorkspaceQuery(Handle, Handle, Handle, i32, Handle, Query, Query, Out);
    cuestXCIntPlanCreate(Handle, Handle, Handle, i32, Handle, Work, Work, Out);
    cuestXCIntPlanDestroy(Handle);

    cuestOverlapComputeWorkspaceQuery(Handle, Handle, Handle, Query, Output);
    cuestOverlapCompute(Handle, Handle, Handle, Work, Output);
    cuestKineticComputeWorkspaceQuery(Handle, Handle, Handle, Query, Output);
    cuestKineticCompute(Handle, Handle, Handle, Work, Output);
    cuestPotentialComputeWorkspaceQuery(Handle, Handle, Handle, Query, u64, Input, Input, Output);
    cuestPotentialCompute(Handle, Handle, Handle, Work, u64, Input, Input, Output);
    cuestDirectCoulombComputeWorkspaceQuery(Handle, Handle, Handle, Query, u64, Input, Output);
    cuestDirectCoulombCompute(Handle, Handle, Handle, Work, u64, Input, Output);
    cuestDirectSymmetricExchangeComputeWorkspaceQuery(Handle, Handle, Handle, Query, u64, Input, Output);
    cuestDirectSymmetricExchangeCompute(Handle, Handle, Handle, Work, u64, Input, Output);
    cuestDFCoulombComputeWorkspaceQuery(Handle, Handle, Handle, Query, Input, Output);
    cuestDFCoulombCompute(Handle, Handle, Handle, Work, Input, Output);
    cuestDFSymmetricExchangeComputeWorkspaceQuery(Handle, Handle, Handle, *const Size, Query, u64, Input, Output);
    cuestDFSymmetricExchangeCompute(Handle, Handle, Handle, *const Size, Work, u64, Input, Output);
    cuestXCPotentialRKSComputeWorkspaceQuery(Handle, Handle, Handle, *const Size, Query, u64, Input, Output, Output);
    cuestXCPotentialRKSCompute(Handle, Handle, Handle, *const Size, Work, u64, Input, Output, Output);
    cuestNonlocalXCPotentialRKSComputeWorkspaceQuery(Handle, Handle, Handle, *const Size, Query, u64, Input, Output, Output);
    cuestNonlocalXCPotentialRKSCompute(Handle, Handle, Handle, *const Size, Work, u64, Input, Output, Output);
}

pub(super) fn library() -> io::Result<&'static Api> {
    static API: OnceLock<Api> = OnceLock::new();

    // Missing cuBLAS symbols must fail here, before a lazy binding can abort the process.
    fn open(name: &str) -> Result<Library, libloading::Error> {
        unsafe { Library::open(Some(name), RTLD_NOW | RTLD_LOCAL) }
    }

    if let Some(api) = API.get() {
        return Ok(api);
    }

    let lib = open("libcuest.so.0")
        .or_else(|err| open("libcuest.so").map_err(|_| err))
        .map_err(|e| {
            let cause = std::error::Error::source(&e).unwrap_or(&e);

            io::Error::other(format!(
                "Cannot load NVIDIA cuEST 0.3. Install cuEST and the CUDA Toolkit, then check LD_LIBRARY_PATH. {cause}"
            ))
        })?;

    let api = unsafe { Api::load(lib) }
        .map_err(|e| io::Error::other(format!("Expected NVIDIA cuEST 0.3. {e}")))?;

    Ok(API.get_or_init(|| api))
}
