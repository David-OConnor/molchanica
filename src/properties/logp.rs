//! Estimate neutral LogP with GFN2-xTB and ALPB.

use std::{
    f64::consts::LN_10,
    io,
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
};

use bio_files::xtb::axtb::gfn2_alpb_energies;
use lin_alg::f64::Vec3;
use mol_defs::molecules::small::MoleculeSmall;
use na_seq::Element;

use crate::quantum_chem::{KCAL_PER_HARTREE, input_geometry::xyz_rows};

fn calculate(geometry: &str) -> io::Result<f32> {
    const R: f64 = 0.001_987_204_1; // kcal/(mol K)
    const T: f64 = 298.15;

    // The gas-phase reference cancels at the shared geometry.
    let [water, octanol] = gfn2_alpb_energies(geometry, ["water", "woctanol"])?;
    let log_p = (water - octanol) * KCAL_PER_HARTREE / (R * T * LN_10);

    Ok(log_p as f32)
}

fn atoms(mol: &MoleculeSmall) -> impl Iterator<Item = (Element, Vec3)> {
    mol.common
        .atoms
        .iter()
        .map(|a| a.element)
        .zip(mol.common.atom_posits.iter().copied())
}

pub struct LogPJob {
    index: usize,
    pub ident: String,
    atoms: Vec<(Element, Vec3)>,
    receiver: Receiver<io::Result<f32>>,
}

impl LogPJob {
    pub fn start(index: usize, mol: &MoleculeSmall) -> io::Result<Self> {
        if mol.common.atoms.is_empty() || mol.common.atoms.len() != mol.common.atom_posits.len() {
            return Err(io::Error::other("LogP needs coordinates for every atom."));
        }

        let charge: Option<f32> = mol.common.atoms.iter().map(|a| a.partial_charge).sum();
        if charge.is_some_and(|q| q.round() != 0.) {
            return Err(io::Error::other(
                "Use the neutral form of the molecule for LogP.",
            ));
        }

        let atoms: Vec<_> = atoms(mol).collect();
        let geometry = xyz_rows(&atoms);
        let (tx, receiver) = mpsc::channel();
        thread::Builder::new()
            .name("axtb-logp".into())
            .spawn(move || {
                let _ = tx.send(calculate(&geometry));
            })?;

        Ok(Self {
            index,
            ident: mol.common.ident.clone(),
            atoms,
            receiver,
        })
    }

    pub fn matches(&self, mol: &MoleculeSmall) -> bool {
        self.ident == mol.common.ident
            && self.atoms.len() == mol.common.atoms.len()
            && atoms(mol).eq(self.atoms.iter().copied())
    }

    /// Apply only to the original molecule and geometry, even if the selection changed.
    pub fn poll(&self, ligands: &mut [MoleculeSmall]) -> Option<io::Result<f32>> {
        let value = match self.receiver.try_recv() {
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => {
                return Some(Err(io::Error::other("axtb stopped unexpectedly.")));
            }
            Ok(Err(e)) => return Some(Err(e)),
            Ok(Ok(value)) => value,
        };

        let index = if ligands.get(self.index).is_some_and(|mol| self.matches(mol)) {
            Some(self.index)
        } else {
            ligands.iter().position(|mol| self.matches(mol))
        };
        let Some(properties) = index.and_then(|i| ligands[i].characterization.as_mut()) else {
            return Some(Err(io::Error::other("The molecule changed or was closed.")));
        };

        properties.log_p_qchem = Some(value);

        Some(Ok(value))
    }
}
