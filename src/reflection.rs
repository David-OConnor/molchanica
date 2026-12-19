//! Filter and display crystallographic and cryo-EM density maps.

mod maps;

#[cfg(feature = "cuda")]
use std::sync::Arc;
use std::time::Instant;

use bio_files::UnitCell;
#[cfg(feature = "cuda")]
use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use dynamics::ComputationDevice;
#[cfg(feature = "cuda")]
use lin_alg::f32::Vec3 as Vec3F32;
use lin_alg::f64::{Vec3, Vec3x4, pack_vec3x4};
pub(crate) use maps::{
    DensityDisplay, DensityGrid, DensityMapView, DensityMaps, frame_map, map_name, sync_scene,
};
use mol_defs::reflection::{DensityPt, DensityRect};
use rayon::prelude::*;

/// The parts of density-map construction that need a compute device (and, on the GPU path, our CUDA
/// kernel). `DensityRect` itself is defined in `mol_defs`, which has no reason to know about either,
/// so these hang off an extension trait here.
pub trait DensityRectExt {
    fn make_densities(
        &self,
        dev: &ComputationDevice,
        #[cfg(feature = "cuda")] kernel: &Option<CudaFunction>,
        atom_posits: &[Vec3],
        cell: &UnitCell,
        dist_thresh: f64,
    ) -> Vec<DensityPt>;
}

impl DensityRectExt for DensityRect {
    /// Convert a DensityRect into (coords, density) structs, which represent density over 3D space,
    /// and can be visualized. It is computationally intensive currently, due to our filter for only
    /// items near the atom coordinates. This may speed up rendering downstream, and declutter the view.
    ///
    /// We assume `atom_posits` has been filtered to not include Hydrogens, for performance reasons.
    fn make_densities(
        &self,
        dev: &ComputationDevice,
        #[cfg(feature = "cuda")] kernel: &Option<CudaFunction>,
        atom_posits: &[Vec3],
        cell: &UnitCell,
        dist_thresh: f64,
    ) -> Vec<DensityPt> {
        #[cfg(not(feature = "cuda"))]
        let _ = dev;

        println!("Making electron densities...");
        let start = Instant::now();

        // Step vectors along a, b, c.
        let cols = cell.ortho.to_cols();

        // length of one voxel along the a-axis in Å = a / mx
        let step_vec_a = cols.0 * (self.step[0] / cell.a); //  = a_vec / mx
        let step_vec_b = cols.1 * (self.step[1] / cell.b); //  = b_vec / my
        let step_vec_c = cols.2 * (self.step[2] / cell.c); //  = c_vec / mz

        let step_vecs = (step_vec_a, step_vec_b, step_vec_c);

        let (nx, ny, nz) = (self.dims[0], self.dims[1], self.dims[2]);

        let mut triplets = Vec::with_capacity(nx * ny * nz);
        for kz in 0..nz {
            for ky in 0..ny {
                for kx in 0..nx {
                    triplets.push((kx, ky, kz));
                }
            }
        }

        // Note: We get a big speedup from both Rayon, and then GPU on top of that. e.g.:
        // CPU without rayon: 20,000ms
        // CPU, with rayon (No SIMD): 780ms
        // GPU: 54ms
        #[cfg(feature = "cuda")]
        if let ComputationDevice::Gpu(stream) = dev
            && let Some(kernel) = kernel
            && !triplets.is_empty()
            && !atom_posits.is_empty()
        {
            match make_densities_inner_gpu(
                self,
                stream,
                kernel,
                &triplets,
                atom_posits,
                step_vecs,
                dist_thresh.powi(2),
                nx,
                ny,
            ) {
                Ok(out) => return out,
                Err(e) => eprintln!("Density GPU computation failed; using CPU: {e}"),
            }
        }

        let out = make_densities_inner(self, triplets, atom_posits, step_vecs, dist_thresh, nx, ny);

        let elapsed = start.elapsed().as_millis();
        println!("Complete, in {elapsed} ms");

        out
    }
}

#[cfg(feature = "cuda")]
/// Separate helper, to isolate from the CPU version.
fn make_densities_inner_gpu(
    rect: &DensityRect,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    triplets: &[(usize, usize, usize)],
    atom_posits: &[Vec3],
    step_vecs: (Vec3, Vec3, Vec3),
    dist_thresh: f64,
    nx: usize,
    ny: usize,
) -> Result<Vec<DensityPt>, cudarc::driver::DriverError> {
    let n = triplets.len();
    let n_atom_posits = atom_posits.len();

    let mut coords_gpu = stream.alloc_zeros::<f32>(n * 3)?;
    let mut densities_gpu = stream.alloc_zeros::<f32>(n)?;

    let triplets_gpu = {
        let mut trip_flat = Vec::with_capacity(n * 3);
        for &(x, y, z) in triplets {
            trip_flat.push(x as u32);
            trip_flat.push(y as u32);
            trip_flat.push(z as u32);
        }
        stream.clone_htod(&trip_flat)?
    };

    let atom_posits_gpu = {
        let p_f32: Vec<f32> = atom_posits
            .iter()
            .flat_map(|a| [a.x as f32, a.y as f32, a.z as f32])
            .collect();
        stream.clone_htod(&p_f32)?
    };

    // Convert vec3s to f32.
    let step_vecs_0: Vec3F32 = step_vecs.0.into();
    let step_vecs_1: Vec3F32 = step_vecs.1.into();
    let step_vecs_2: Vec3F32 = step_vecs.2.into();
    let origin_f32: Vec3F32 = rect.origin_cart.into();

    let data_gpu = stream.clone_htod(&rect.data)?;

    let dist_thresh = dist_thresh as f32;

    let cfg = LaunchConfig::for_num_elems(n as u32);

    let mut launch_args = stream.launch_builder(&kernel);

    launch_args.arg(&mut coords_gpu);
    launch_args.arg(&mut densities_gpu);
    //
    launch_args.arg(&triplets_gpu);
    launch_args.arg(&atom_posits_gpu);
    launch_args.arg(&data_gpu);
    //
    launch_args.arg(&step_vecs_0);
    launch_args.arg(&step_vecs_1);
    launch_args.arg(&step_vecs_2);
    launch_args.arg(&origin_f32);
    //
    launch_args.arg(&dist_thresh);
    launch_args.arg(&nx);
    launch_args.arg(&ny);
    launch_args.arg(&n);
    launch_args.arg(&n_atom_posits);

    unsafe { launch_args.launch(cfg) }?;

    // todo: Consider dtoh; passing to an existing vec instead of re-allocating?
    let coords = stream.clone_dtoh(&coords_gpu)?;
    let densities = stream.clone_dtoh(&densities_gpu)?;

    let mut result = Vec::with_capacity(n);
    for i in 0..n {
        result.push(DensityPt {
            coords: Vec3::new(
                coords[3 * i] as f64,
                coords[3 * i + 1] as f64,
                coords[3 * i + 2] as f64,
            ),
            density: densities[i] as f64,
        })
    }

    Ok(result)
}

/// Separate helper, to isolate from the GPU version.
fn make_densities_inner(
    rect: &DensityRect,
    triplets: Vec<(usize, usize, usize)>,
    atom_posits: &[Vec3],
    step_vecs: (Vec3, Vec3, Vec3),
    dist_thresh: f64,
    nx: usize,
    ny: usize,
) -> Vec<DensityPt> {
    let dist_thresh_sq = dist_thresh * dist_thresh;
    let (packed_atoms, last_lanes) = pack_vec3x4(atom_posits);

    // Note: We get a big speedup from using rayon here. For example, 200ms vs 5s, or 2.5s vs 70s
    // for a larger file. (9950x CPU)
    triplets
        .par_iter()
        .map(|&(kx, ky, kz)| {
            // Linear index in rect.data  (z → y → x fastest)
            let i_data = (kz * ny + ky) * nx + kx;
            let mut density = rect.data[i_data] as f64;

            // Cartesian center of this voxel
            let coords = rect.origin_cart
                + step_vecs.0 * kx as f64
                + step_vecs.1 * ky as f64
                + step_vecs.2 * kz as f64;

            let near_atom = packed_atoms.iter().enumerate().any(|(i, p)| {
                let lanes = if i + 1 == packed_atoms.len() {
                    last_lanes
                } else {
                    4
                };
                let dist_sq = (*p - Vec3x4::splat(coords)).magnitude_squared().to_array();

                dist_sq[..lanes].iter().any(|&d| d <= dist_thresh_sq)
            });

            if !near_atom {
                // We set density to 0, vice removing the coordinates; our marching cubes
                // algorithm requires a regular grid, with no absent values.
                density = 0.;
            }

            DensityPt { coords, density }
        })
        .collect()
}
