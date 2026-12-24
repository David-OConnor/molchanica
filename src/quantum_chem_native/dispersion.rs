//! Dispersion and geometrical counterpoise (gCP) corrections, evaluated once per geometry before SCF.
//! gCP estimates the error from atoms borrowing basis functions from their neighbors.

use std::{
    ffi::{c_char, c_void},
    io, ptr,
    sync::OnceLock,
};

use libloading::Library;

use super::{Method, System};

impl System {
    pub fn validate_method(&self, method: Method) -> io::Result<()> {
        if (method.fixed_basis().is_some() || method == Method::Wb97xd)
            && self.numbers.iter().any(|&z| z > 36)
        {
            return Err(io::Error::other(
                "This method currently covers H through Kr.",
            ));
        }

        Ok(())
    }

    pub(super) fn corrections(
        &self,
        method: Method,
        mut gradient: Option<&mut [f64]>,
    ) -> io::Result<(f64, f64)> {
        let mut correction = |term| {
            let mut contribution = gradient.as_ref().map(|g| vec![0.0; g.len()]);
            let e = correction_energy(self, method, term, contribution.as_deref_mut())?;
            if let (Some(g), Some(values)) = (gradient.as_deref_mut(), contribution) {
                for (v, delta) in g.iter_mut().zip(values) {
                    *v += delta;
                }
            }

            Ok::<_, io::Error>(e)
        };

        let dispersion = match method {
            Method::Wb97xd3 | Method::Wb97xd3bj | Method::B3lyp3c => correction(Term::D3)?,
            Method::R2scan3c | Method::Wb97xd4 | Method::Wb97x3c => correction(Term::D4)?,
            Method::Wb97xd => return Ok((self.chg_energy(gradient), 0.0)),
            _ => return Ok((0.0, 0.0)),
        };

        let gcp = if method.gcp() {
            correction(Term::Gcp)?
        } else {
            0.0
        };

        Ok((dispersion, gcp))
    }

    // Chai–Head-Gordon damping with Grimme D2 radii (Å) and C6 (J nm⁶/mol).
    fn chg_energy(&self, mut gradient: Option<&mut [f64]>) -> f64 {
        const R: [f64; 36] = [
            1.001, 1.012, 0.825, 1.408, 1.485, 1.452, 1.397, 1.342, 1.287, 1.243, 1.144, 1.364,
            1.639, 1.716, 1.705, 1.683, 1.639, 1.595, 1.485, 1.474, 1.562, 1.562, 1.562, 1.562,
            1.562, 1.562, 1.562, 1.562, 1.562, 1.562, 1.650, 1.727, 1.760, 1.771, 1.749, 1.727,
        ];
        const C6: [f64; 36] = [
            0.14, 0.08, 1.61, 1.61, 3.13, 1.75, 1.23, 0.70, 0.75, 0.63, 5.71, 5.71, 10.79, 9.23,
            7.84, 5.57, 5.07, 4.61, 10.8, 10.8, 10.8, 10.8, 10.8, 10.8, 10.8, 10.8, 10.8, 10.8,
            10.8, 10.8, 16.99, 17.1, 16.37, 12.64, 12.47, 12.01,
        ];

        let mut energy = 0.0;
        for (i, a) in self.xyz.chunks_exact(3).enumerate() {
            let zi = self.numbers[i] as usize - 1;
            for (j, b) in self.xyz.chunks_exact(3).take(i).enumerate() {
                let zj = self.numbers[j] as usize - 1;
                let r = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    * super::BOHR_ANGSTROM;
                let damp = 1.0 + 6.0 * ((R[zi] + R[zj]) / r).powi(12);
                let pair = -(C6[zi] * C6[zj]).sqrt() * (1e6 / 2_625_499.639) / (damp * r.powi(6));
                energy += pair;
                if let Some(g) = gradient.as_deref_mut() {
                    let scale = pair * (6.0 - 12.0 / damp) * (super::BOHR_ANGSTROM / r).powi(2);
                    for axis in 0..3 {
                        let value = scale * (a[axis] - b[axis]);
                        g[3 * i + axis] += value;
                        g[3 * j + axis] -= value;
                    }
                }
            }
        }

        energy
    }
}

/// Selects the correction to evaluate with the D3 or D4 library.
enum Term {
    D3,
    D4,
    Gcp,
}

type Handle = *mut c_void;
type Delete = unsafe extern "C" fn(*mut Handle);
type Structure3 =
    unsafe extern "C" fn(Handle, i32, *const u32, *const f64, *const f64, *const bool) -> Handle;
type Structure4 = unsafe extern "C" fn(
    Handle,
    i32,
    *const u32,
    *const f64,
    *const f64,
    *const f64,
    *const bool,
) -> Handle;
type Dispersion =
    unsafe extern "C" fn(Handle, Handle, Handle, Handle, *mut f64, *mut f64, *mut f64);
type Damping = unsafe extern "C" fn(Handle, *const c_char, bool) -> Handle;
type GcpParams = unsafe extern "C" fn(Handle, Handle, *const c_char, *const c_char) -> Handle;
type Counterpoise = unsafe extern "C" fn(Handle, Handle, Handle, *mut f64, *mut f64, *mut f64);

/// Owns a library handle and calls its matching cleanup function on drop.
struct Resource(Handle, Delete);

impl Drop for Resource {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { (self.1)(&mut self.0) };
        }
    }
}

fn library(d4: bool) -> io::Result<&'static Library> {
    static D3: OnceLock<Library> = OnceLock::new();
    static D4: OnceLock<Library> = OnceLock::new();

    let (slot, name) = if d4 {
        (&D4, "libdftd4.so")
    } else {
        (&D3, "libs-dftd3.so")
    };
    if let Some(lib) = slot.get() {
        return Ok(lib);
    }

    let lib = unsafe { Library::new(name) }.map_err(|e| {
        io::Error::other(format!(
            "This method requires {name} on LD_LIBRARY_PATH. {e}"
        ))
    })?;

    Ok(slot.get_or_init(|| lib))
}

// simple-dftd3 and dftd4 share the energy, error and destruction ABIs.
fn correction_energy(
    system: &System,
    method: Method,
    term: Term,
    gradient: Option<&mut [f64]>,
) -> io::Result<f64> {
    let d4 = matches!(term, Term::D4);
    let lib = library(d4)?;
    let prefix = if d4 { "dftd4" } else { "dftd3" };

    macro_rules! symbol {
        ($name:literal, $ty:ty) => {
            *lib.get::<$ty>(format!("{prefix}_{}", $name).as_bytes())
                .map_err(io::Error::other)?
        };
    }

    let n = i32::try_from(system.numbers.len()).map_err(io::Error::other)?;
    let z = system.numbers.as_ptr();
    let xyz = system.xyz.as_ptr();
    let mut energy = 0.0;

    // Coordinates in bohr. The gradient has three entries per atom.
    let grad = gradient.map_or(ptr::null_mut(), |g| g.as_mut_ptr());
    unsafe {
        let free_error = symbol!("delete_error", Delete);
        let free_structure = symbol!("delete_structure", Delete);
        let check_error = symbol!("check_error", unsafe extern "C" fn(Handle) -> i32);
        let get_error = symbol!(
            "get_error",
            unsafe extern "C" fn(Handle, *mut c_char, *const i32)
        );
        let error = Resource(
            symbol!("new_error", unsafe extern "C" fn() -> Handle)(),
            free_error,
        );
        let err = error.0;
        let check = || {
            if check_error(err) == 0 {
                return Ok(());
            }

            let mut message = [0u8; 512];
            get_error(err, message.as_mut_ptr().cast(), &511);

            Err(io::Error::other(format!(
                "{prefix}: {}",
                String::from_utf8_lossy(&message).trim_end_matches('\0')
            )))
        };

        let structure = Resource(
            if d4 {
                symbol!("new_structure", Structure4)(
                    err,
                    n,
                    z,
                    xyz,
                    &f64::from(system.charge),
                    ptr::null(),
                    ptr::null(),
                )
            } else {
                symbol!("new_structure", Structure3)(err, n, z, xyz, ptr::null(), ptr::null())
            },
            free_structure,
        );
        check()?;

        let mol = structure.0;
        if matches!(term, Term::Gcp) {
            let free = symbol!("delete_gcp", Delete);
            let load = symbol!("load_gcp_param", GcpParams);
            let compute = symbol!("get_counterpoise", Counterpoise);
            let raw = match method {
                Method::R2scan3c => load(err, mol, c"r2scan3c".as_ptr(), ptr::null()),
                Method::B3lyp3c => load(err, mol, c"dft".as_ptr(), c"sv(p)".as_ptr()),
                _ => unreachable!(),
            };
            let gcp = Resource(raw, free);
            check()?;
            // simple-dftd3 only computes gCP derivatives when both buffers are supplied.
            let mut stress = [0.0; 9];
            let sigma = if grad.is_null() {
                ptr::null_mut()
            } else {
                stress.as_mut_ptr()
            };
            compute(err, mol, gcp.0, &mut energy, grad, sigma);
            check()?;

            return Ok(energy);
        }

        let free_model = symbol!("delete_model", Delete);
        let free_param = symbol!("delete_param", Delete);
        let compute = symbol!("get_dispersion", Dispersion);
        let model = Resource(
            if d4 {
                let make = symbol!(
                    "custom_d4_model",
                    unsafe extern "C" fn(Handle, Handle, f64, f64, f64) -> Handle
                );
                let (ga, gc) = if method == Method::R2scan3c {
                    (2.0, 1.0)
                } else {
                    (3.0, 2.0)
                };

                make(err, mol, ga, gc, 6.0)
            } else {
                symbol!(
                    "new_d3_model",
                    unsafe extern "C" fn(Handle, Handle) -> Handle
                )(err, mol)
            },
            free_model,
        );
        check()?;

        let params = Resource(
            match method {
                Method::R2scan3c => {
                    let make = symbol!(
                        "new_rational_damping",
                        unsafe extern "C" fn(Handle, f64, f64, f64, f64, f64, f64) -> Handle
                    );

                    make(err, 1.0, 0.0, 2.0, 0.42, 5.65, 16.0)
                }
                Method::B3lyp3c => {
                    symbol!("load_rational_damping", Damping)(err, c"b3lyp".as_ptr(), true)
                }
                Method::Wb97x3c => {
                    symbol!("load_rational_damping", Damping)(err, c"wb97x-3c".as_ptr(), true)
                }
                Method::Wb97xd3 => {
                    symbol!("load_zero_damping", Damping)(err, c"wb97x".as_ptr(), false)
                }
                Method::Wb97xd3bj | Method::Wb97xd4 => {
                    symbol!("load_rational_damping", Damping)(err, c"wb97x".as_ptr(), d4)
                }
                _ => unreachable!(),
            },
            free_param,
        );
        check()?;

        compute(
            err,
            mol,
            model.0,
            params.0,
            &mut energy,
            grad,
            ptr::null_mut(),
        );
        check()?;
    }

    Ok(energy)
}
