//! CUDA sampling of Molden wavefunctions, in f32. See `src/cuda/wavefunction.cu`.

use std::sync::Arc;

use bio_files::molden::{Grid, OrbitalField, Wavefunction};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};

/// Orbitals per density-kernel pass. Must match `WF_DENSITY_CHUNK` in `wavefunction.cu`.
const CHUNK: usize = 16;
/// Points per launch. Keeps each launch far below the Windows display-driver timeout.
const LAUNCH_POINTS: usize = 1 << 17;

#[derive(Clone)]
pub(crate) struct Kernels {
    density: CudaFunction,
    orbital: CudaFunction,
}

impl Kernels {
    pub fn load(module: &Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            density: module.load_function("wavefunction_density")?,
            orbital: module.load_function("wavefunction_orbital")?,
        })
    }
}

pub(super) fn sample(
    stream: &Arc<CudaStream>,
    kernels: &Kernels,
    w: &Wavefunction,
    field: &OrbitalField,
    grid: Grid,
) -> Result<Vec<f32>, DriverError> {
    let count: usize = grid.dims.iter().product();
    let orbitals = field.orbitals();
    if orbitals.is_empty() {
        return Ok(vec![0.; count]);
    }

    let shells = w.shells();
    let mut centers = Vec::with_capacity(shells.len() * 3);
    let mut ls = Vec::with_capacity(shells.len());
    let mut pures = Vec::with_capacity(shells.len());
    let mut cutoffs = Vec::with_capacity(shells.len());
    let mut prim_starts = Vec::with_capacity(shells.len() + 1);
    let mut fn_starts = Vec::with_capacity(shells.len());
    let (mut exps, mut coefs, mut factors, mut powers) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for shell in shells {
        centers.extend(w.atoms[shell.atom].xyz.map(|x| x as f32));
        ls.push(shell.l as i32);
        pures.push(shell.pure as i32);
        cutoffs.push(shell.cutoff_r2 as f32);
        prim_starts.push(exps.len() as i32);
        fn_starts.push(factors.len() as i32);
        for &(a, c) in &shell.primitives {
            exps.push(a as f32);
            coefs.push(c as f32);
        }
        for component in &shell.components {
            factors.push(component.factor as f32);
            powers.extend(component.powers);
        }
    }
    prim_starts.push(exps.len() as i32);

    // Pad density orbitals to whole chunks with zero weights and coefficients.
    let (kernel, width) = if field.amplitude() {
        (&kernels.orbital, orbitals.len())
    } else {
        (&kernels.density, orbitals.len().div_ceil(CHUNK) * CHUNK)
    };
    let mut orbital_coefs = vec![0f32; factors.len() * width];
    let mut weights = vec![0f32; width];
    for (o, (weight, orbital)) in orbitals.iter().enumerate() {
        weights[o] = *weight as f32;
        for (mu, c) in orbital.coefficients.iter().enumerate() {
            orbital_coefs[mu * width + o] = *c as f32;
        }
    }

    let mut out = stream.alloc_zeros::<f32>(count)?;
    let centers = stream.clone_htod(&centers)?;
    let ls = stream.clone_htod(&ls)?;
    let pures = stream.clone_htod(&pures)?;
    let cutoffs = stream.clone_htod(&cutoffs)?;
    let prim_starts = stream.clone_htod(&prim_starts)?;
    let fn_starts = stream.clone_htod(&fn_starts)?;
    let exps = stream.clone_htod(&exps)?;
    let coefs = stream.clone_htod(&coefs)?;
    let factors = stream.clone_htod(&factors)?;
    let powers = stream.clone_htod(&powers)?;
    let orbital_coefs = stream.clone_htod(&orbital_coefs)?;
    let weights = stream.clone_htod(&weights)?;

    let [ox, oy, oz] = grid.origin.map(|x| x as f32);
    let [sx, sy, sz] = grid.step.map(|x| x as f32);
    let (nx, ny) = (grid.dims[0] as i32, grid.dims[1] as i32);
    let (n_shells, width) = (shells.len() as i32, width as i32);

    for start in (0..count).step_by(LAUNCH_POINTS) {
        let len = (count - start).min(LAUNCH_POINTS);
        let (start, len) = (start as i32, len as i32);
        let mut args = stream.launch_builder(kernel);
        args.arg(&mut out);
        args.arg(&centers);
        args.arg(&ls);
        args.arg(&pures);
        args.arg(&cutoffs);
        args.arg(&prim_starts);
        args.arg(&fn_starts);
        args.arg(&exps);
        args.arg(&coefs);
        args.arg(&factors);
        args.arg(&powers);
        args.arg(&orbital_coefs);
        args.arg(&weights);
        args.arg(&ox);
        args.arg(&oy);
        args.arg(&oz);
        args.arg(&sx);
        args.arg(&sy);
        args.arg(&sz);
        args.arg(&nx);
        args.arg(&ny);
        args.arg(&start);
        args.arg(&len);
        args.arg(&n_shells);
        args.arg(&width);

        // SAFETY: Arguments match `WF_PARAMS`, and every index the kernel reads lies in these buffers.
        unsafe { args.launch(LaunchConfig::for_num_elems(len as u32)) }?;
    }

    stream.clone_dtoh(&out)
}
