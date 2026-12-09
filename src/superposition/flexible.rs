//! Flexible fitting of a small molecule onto a reference, after the rigid fit. MD with springs on
//! the paired atoms bends the mobile molecule toward its partners; unpaired heavy atoms feel a
//! weaker pull toward chemically similar reference atoms. A restrained minimization then relieves
//! strain, and a final rigid fit re-superposes the result.
//!
//! [Wang, 2023: Z-Align](https://www.biorxiv.org/content/10.1101/2023.12.17.572051v2.full.pdf)
//! [Brown, 2020: BCL::MolAlign](https://pmc.ncbi.nlm.nih.gov/articles/PMC6598199/)

use std::collections::HashSet;

use dynamics::{FfMolType, Integrator, MdConfig, MdOverrides, MdState, Solvent};
use lin_alg::{f32::Vec3 as Vec3F32, f64::Vec3};
use mol_defs::molecules::Atom;
use na_seq::Element::Hydrogen;

use super::{Comparison, Flexible, Kind, fit};
use crate::{md::build_dynamics, state::State};

const MD_STEPS: usize = 300;
const DT: f32 = 0.002; // ps
/// K. Low, to limit jiggling.
const TEMP: f32 = 60.;
/// Thermostat coupling; lower damps harder.
const TEMP_COEFF: f64 = 0.01;
const MIN_ITERS: usize = 200;

/// Springs pulling paired atoms to their partners; kcal/mol/Å².
const K_MD: f32 = 10.;
const K_MIN: f32 = 5.;
/// Caps one atom's spring force; kcal/mol/Å.
const F_SPRING_MAX: f32 = 30.;
/// Scales the chemistry-based pull on unpaired heavy atoms.
const COEFF_PULL: f32 = 20.;

/// Relax the mobile conformation toward the reference. Updates `c.transformed`, its pair
/// distances, and `c.flexible`. Doesn't move any molecule.
pub fn relax(state: &State, c: &mut Comparison) -> Result<(), String> {
    if c.kind != Kind::Small {
        return Err("Flexible fitting is for small molecules".into());
    }
    let (r, m) = c.validate(state)?;

    let mut mobile = state.force_fields.amber_copy(&state.ligands[m].common);
    mobile.atom_posits = c.transformed.clone();
    mobile.selected_for_md = Some(1);
    let n = mobile.atoms.len();

    // For the chemistry-based pull: force-field types and charges.
    let reference = state.force_fields.amber_copy(&state.ligands[r].common);

    let mut targets = vec![None; n];
    for p in c.pairs.iter().filter(|p| p.retained) {
        targets[c.mobile.sites[p.mobile].atom] = Some(c.reference.sites[p.reference].position);
    }

    let cfg = MdConfig {
        integrator: Integrator::VerletVelocity {
            thermostat: Some(TEMP_COEFF),
        },
        hydrogen_constraint: Default::default(),
        max_init_relaxation_iters: None,
        temp_target: TEMP,
        solvent: Solvent::None,
        overrides: MdOverrides::default(),
        ..Default::default()
    };

    let dev = state.computation_device();
    let (mut md, _) = build_dynamics(
        &dev,
        &[(FfMolType::SmallOrganic, &mobile, 1)],
        &state.ff_param_set,
        &state.mol_specific_params,
        &cfg,
        false,
        None,
        &mut HashSet::new(),
    )
    .map_err(|e| format!("Flexible fit: no force-field parameters: {}", e.descrip))?;

    if md.atoms.len() != n {
        return Err("Flexible fit: the MD system doesn't match the molecule's atoms".into());
    }

    let energy_before = md.minimization_energy(&dev);
    let mut posits = c.transformed.clone();

    let read = |md: &MdState, posits: &mut Vec<Vec3>| {
        for (p, a) in posits.iter_mut().zip(&md.atoms) {
            *p = a.posit.into();
        }
    };

    for _ in 0..MD_STEPS {
        let mut forces = springs(&posits, &targets, K_MD);
        for (i, f) in forces.iter_mut().enumerate() {
            if targets[i].is_some() || mobile.atoms[i].element == Hydrogen {
                continue;
            }
            for (j, atom_t) in reference.atoms.iter().enumerate() {
                *f += pull(
                    atom_t,
                    c.reference.positions[j],
                    &mobile.atoms[i],
                    posits[i],
                ) * COEFF_PULL;
            }
        }

        md.step(&dev, DT, Some(forces));
        read(&md, &mut posits);
    }

    let (mut last_step, mut alpha, mut e_prev, velocities, recip) =
        md.minimize_energy_setup(&dev, &Some(springs(&posits, &targets, K_MIN)));
    for _ in 0..MIN_ITERS {
        let forces = Some(springs(&posits, &targets, K_MIN));
        let converged = md.step_energy_min(&dev, &mut last_step, &mut alpha, &mut e_prev, &forces);
        read(&md, &mut posits);

        if converged {
            break;
        }
    }
    md.minimize_energy_cleanup(&dev, recip, &velocities);

    md.check_force_error()
        .map_err(|e| format!("Flexible fit: MD failed: {}", e.descrip))?;
    if posits
        .iter()
        .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
    {
        return Err("Flexible fit: MD produced nonfinite coordinates".into());
    }

    let energy_after = md.minimization_energy(&dev);

    // Re-superpose on the retained pairs; relaxation may have drifted.
    let (ref_pts, mob_pts): (Vec<_>, Vec<_>) = c
        .pairs
        .iter()
        .filter(|p| p.retained)
        .map(|p| {
            (
                c.reference.sites[p.reference].position,
                posits[c.mobile.sites[p.mobile].atom],
            )
        })
        .unzip();
    let refit = fit(&ref_pts, &mob_pts)?;

    let rigid_rmsd = c.fit_rmsd;
    c.transformed = posits.iter().map(|&p| refit.apply(p)).collect();
    c.transform = c.transform.then(&refit);
    c.measure();

    let energy = (energy_before.is_finite() && energy_after.is_finite() && energy_before != 0.)
        .then_some((energy_before, energy_after));
    c.flexible = Some(Flexible { rigid_rmsd, energy });

    Ok(())
}

/// Spring forces toward each paired atom's partner, capped.
fn springs(posits: &[Vec3], targets: &[Option<Vec3>], k: f32) -> Vec<Vec3F32> {
    posits
        .iter()
        .zip(targets)
        .map(|(&p, t)| {
            let Some(t) = t else {
                return Vec3F32::new_zero();
            };

            let f: Vec3F32 = ((*t - p) * k as f64).into();
            let mag = f.magnitude();
            if mag > F_SPRING_MAX {
                f * (F_SPRING_MAX / mag)
            } else {
                f
            }
        })
        .collect()
}

fn smoothstep01(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// 0 at distance 0, peaking at 1 at `r_peak`, and 0 again from `r_max`; smooth throughout.
fn dist_scale(dist: f32, r_peak: f32, r_max: f32) -> f32 {
    let r_max = r_max.max(r_peak * 1.5);
    if dist >= r_max {
        return 0.;
    }

    if dist < r_peak {
        smoothstep01(dist / r_peak)
    } else {
        1. - smoothstep01((dist - r_peak) / (r_max - r_peak))
    }
}

/// The pull of reference atom `t` on mobile atom `q`, by chemical similarity: element,
/// force-field type and partial charge. Only nearby atoms pull.
fn pull(atom_t: &Atom, pos_t: Vec3, atom_q: &Atom, pos_q: Vec3) -> Vec3F32 {
    const COEFF_EL: f32 = 0.3;
    const COEFF_Q: f32 = 1.2;
    /// Charges closer than this attract.
    const THRESH_Q: f32 = 0.06;
    const COEFF_FF_TYPE: f32 = 0.3;

    const R_PEAK: f32 = 0.7; // Å
    const R_MAX: f32 = 2.; // Å

    let diff: Vec3F32 = (pos_t - pos_q).into();
    let dist = diff.magnitude();
    if dist >= R_MAX * 1.5 || dist < 1e-6 {
        return Vec3F32::new_zero();
    }

    let q_diff = (atom_t.partial_charge.unwrap_or(0.) - atom_q.partial_charge.unwrap_or(0.)).abs();
    let f_q = (COEFF_Q * (1. - q_diff / THRESH_Q)).max(0.);

    let f_el = if atom_t.element == atom_q.element {
        COEFF_EL
    } else {
        0.
    };

    let ff_t = atom_t.force_field_type.as_deref().unwrap_or_default();
    let ff_q = atom_q.force_field_type.as_deref().unwrap_or_default();
    let f_ff = if ff_t == ff_q {
        COEFF_FF_TYPE
    } else if matches!((ff_t, ff_q), ("cc", "cd") | ("cd", "cc")) {
        COEFF_FF_TYPE * 0.9
    } else {
        0.
    };

    diff / dist * (f_el + f_q + f_ff) * dist_scale(dist, R_PEAK, R_MAX)
}
