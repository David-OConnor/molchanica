//! Approximate modes from ORCA's optimizer Hessian.

use std::{io, path::Path};

use bio_files::orca::output::carthess::{CartGeometry, CartHess};
use hartree::{
    Molecule,
    core::units::{ANGSTROM_TO_BOHR, FREQ_CONV_CM1},
    linalg::{Mat, symmetric_eigh_checked},
    props::frequencies::harmonic_frequencies,
};
use lin_alg::f64::Vec3;

use super::{Analysis, Atom, Mode, mode};

pub(super) fn load(path: &Path) -> io::Result<Analysis> {
    let cart = CartHess::load(path)?;
    let result = cart.geometry(path).and_then(|geom| {
        let modes = reconstruct(&cart, &geom)?;

        Ok((geom, modes))
    });

    let (geom, modes) = match result {
        Ok(data) => data,
        Err(e) => {
            return Ok(Analysis {
                source: path.to_owned(),
                atoms: Vec::new(),
                bonds: Vec::new(),
                modes: Vec::new(),
                hessian: Some(cart.matrix),
                full: None,
                warning: Some(format!("Optimizer Hessian · matrix only. {e}")),
            });
        }
    };

    let atoms = geom.atoms.iter().map(Atom::from).collect();
    let mut analysis = Analysis::new(path, atoms, modes, Some(cart.matrix))?;
    analysis.full = geom.full;
    analysis.warning = Some(format!(
        "Approximate optimizer modes · {} mobile atoms · geometry from {} · verify with Freq or NumFreq.",
        geom.active.len(),
        geom.source
    ));

    Ok(analysis)
}

fn reconstruct(cart: &CartHess, geom: &CartGeometry) -> io::Result<Vec<Mode>> {
    let active = &geom.active;
    let atoms = active
        .iter()
        .map(|&i| {
            let a = &geom.atoms[i];
            let el = hartree::Element::from_symbol(&a.label)
                .map_err(|_| io::Error::other(format!("Unknown element {}.", a.label)))?;
            if !(el.mass() > 0. && el.mass().is_finite()) {
                return Err(io::Error::other("Missing atomic mass."));
            }

            Ok(hartree::Atom::new(el, (a.pos * ANGSTROM_TO_BOHR).to_arr()))
        })
        .collect::<io::Result<Vec<_>>>()?;
    let scale: Vec<_> = atoms
        .iter()
        .map(|a| a.element.mass().sqrt().recip())
        .collect();
    let n = 3 * active.len();

    // Only an isolated molecule has free overall translations and rotations.
    let (frequencies, vectors) = if active.len() == geom.atoms.len() {
        let h: Vec<_> = cart.matrix.iter().flatten().copied().collect();
        let f = harmonic_frequencies(&Molecule::new(atoms, 0, 1), &h);

        (
            f.frequencies_cm1,
            Mat::from_fn(n, n, |i, j| f.normal_modes[i * n + j]),
        )
    } else {
        let axis = |i: usize| 3 * active[i / 3] + i % 3;
        let weighted = Mat::from_fn(n, n, |i, j| {
            cart.matrix[axis(i)][axis(j)] * scale[i / 3] * scale[j / 3]
        });
        let eig = symmetric_eigh_checked(&weighted).map_err(io::Error::other)?;
        let frequencies = eig
            .values
            .into_iter()
            .map(|v| v.signum() * v.abs().sqrt() * FREQ_CONV_CM1)
            .collect();

        (frequencies, eig.vectors)
    };

    let mut modes = Vec::new();
    for (j, frequency) in frequencies.into_iter().enumerate() {
        if frequency.abs() < 0.01 {
            continue;
        }

        let mut direction = vec![Vec3::default(); geom.atoms.len()];
        for (i, &atom) in active.iter().enumerate() {
            let k = 3 * i;
            direction[atom] =
                Vec3::new(vectors[(k, j)], vectors[(k + 1, j)], vectors[(k + 2, j)]) * scale[i];
        }

        modes.push(mode(j, frequency, None, direction));
    }
    if modes.is_empty() {
        return Err(io::Error::other("No nonzero vibrational modes."));
    }

    Ok(modes)
}
