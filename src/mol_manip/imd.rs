//! Overdamped Amber dynamics for whole-molecule manipulation.

use std::{collections::{HashMap, HashSet}, time::{Duration, Instant}};

use dynamics::{AtomDynamics, ComputationDevice, FfMolType, HydrogenConstraint, LjCombiningRule,
    MdConfig, MdOverrides, MdState, MolDynamics, Solvent, params::ParameterizationOptions};
use lin_alg::f32::Vec3;
use mol_defs::molecules::{MolType, common::MoleculeCommon, nucleic_acid::NucleicAcidType};

use super::{Pose, TransformValues, Vec3F64};
use crate::{mol_editor::pull_force, state::State};

const CUTOFF: f32 = 10.;
const MAX_STEP: f32 = 0.06;

struct Site {
    position: Vec3,
    sigma: f32,
    epsilon: f32,
    charge: f32,
}

#[derive(Default)]
struct Environment(HashMap<(i32, i32, i32), Vec<Site>>);

fn cell(p: Vec3) -> (i32, i32, i32) {
    let p = p / CUTOFF;

    (p.x.floor() as i32, p.y.floor() as i32, p.z.floor() as i32)
}

impl Environment {
    fn add(&mut self, state: &State, input: &MolDynamics) -> Result<(), String> {
        use bio_files::md_params::ForceFieldParamsIndexed;

        let typed = state.ff_param_set.assign_atom_types(input, &ParameterizationOptions::local_only())
            .map_err(|e| e.to_string())?;
        let charges = typed.assign_partial_charges().map_err(|e| e.to_string())?;
        let general = state.ff_param_set.parameters(input.ff_mol_type).ok_or("Missing Amber tables")?;
        let merged = input.mol_specific_params.as_ref().map(|p| dynamics::merge_params(general, p));
        let params = merged.as_ref().unwrap_or(general);
        let mut by_type = HashMap::new();

        for ((atom, name), charge) in input.atoms.iter().zip(typed.atom_types()).zip(charges.values) {
            let (sigma, epsilon) = match by_type.entry(name) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    // Resolve Amber aliases once per type. Fixed atoms need no bonded parameters.
                    let mut sample = atom.clone();
                    sample.force_field_type = Some(name.clone());
                    let indexed = ForceFieldParamsIndexed::new(params, &[sample], &[Vec::new()], false)
                        .map_err(|e| e.to_string())?;
                    let lj = &indexed.lennard_jones[&0];
                    *entry.insert((lj.sigma, lj.eps))
                }
            };
            if !sigma.is_finite() || !epsilon.is_finite() || epsilon < 0. || sigma < 0. || !charge.is_finite() {
                return Err(format!("Invalid Amber contact parameters for atom {}", atom.serial_number));
            }
            let position = atom.posit.into();
            self.0.entry(cell(position)).or_default().push(Site {
                position, sigma, epsilon, charge: charge * 18.2223,
            });
        }

        Ok(())
    }

    fn nearby(&self, position: Vec3) -> impl Iterator<Item = &Site> {
        let (x, y, z) = cell(position);
        (-1..=1).flat_map(move |dx| (-1..=1).flat_map(move |dy| {
            (-1..=1).filter_map(move |dz| self.0.get(&(x + dx, y + dy, z + dz))).flatten()
        }))
    }
}

// First contact of a relative linear displacement with the LJ zero-energy surface.
// An existing overlap may move outwards.
fn allowed_fraction(separation: Vec3, step: Vec3, sigma: f32) -> f32 {
    let towards = -separation.dot(step);
    if towards <= 0. {
        return 1.;
    }
    let gap = separation.magnitude_squared() - sigma * sigma;
    if gap <= 0. {
        return 0.;
    }
    let discriminant = towards * towards - step.magnitude_squared() * gap;
    if discriminant <= 0. {
        return 1.;
    }

    (gap / (towards + discriminant.sqrt())).min(1.)
}

pub(super) struct Drag {
    md: MdState,
    environment: Environment,
    excluded: HashSet<(usize, usize)>,

    last_input: Option<Instant>,
}

pub(super) fn orientation(before: &Pose, positions: &[Vec3F64]) -> super::QuaternionF64 {
    if let Ok(q) = crate::protein_alignment::fit_rotation(positions, &before.positions) {
        return q;
    }

    let start = before.positions[0];
    for (i, &p) in before.positions.iter().enumerate().skip(1) {
        let old = p - start;
        let new = positions[i] - positions[0];
        if old.magnitude_squared().min(new.magnitude_squared()) > 1e-10 {
            return super::QuaternionF64::from_unit_vecs(old.to_normalized(), new.to_normalized());
        }
    }

    super::QuaternionF64::new_identity()
}

impl Drag {
    pub(super) fn new(state: &State, before: &Pose) -> Result<Self, String> {
        let selected = before.mode.mol().unwrap();
        let mut environment = Environment::default();
        let mut mobile = None;
        let mut add = |kind, i, family, mol: &MoleculeCommon| -> Result<(), String> {
            let moving = (kind, i) == selected;
            if !moving && !mol.visible() {
                return Ok(());
            }
            if mol.atoms.len() != mol.atom_posits.len() || mol.atom_posits.iter().any(|p| !p.magnitude_squared().is_finite()) {
                return Err(format!("Invalid coordinates in {}", mol.ident));
            }

            let mut atoms = state.force_fields.amber_atoms(mol, kind, i);
            for (a, &position) in atoms.iter_mut().zip(&mol.atom_posits) {
                a.posit = position;
            }
            let mut bonds: Vec<_> = mol.bonds.iter().map(|b| b.to_generic()).collect();
            let mut residues = None;
            if kind == MolType::Peptide {
                let protein = &state.peptides[i];
                let res: Vec<_> = protein.residues.iter().map(|r| r.to_generic()).collect();
                let excluded = crate::md::non_amino_acid_sns(&res);
                atoms.retain(|a| !a.hetero && !excluded.contains(&a.serial_number));
                let serials: HashSet<_> = atoms.iter().map(|a| a.serial_number).collect();
                bonds.retain(|b| serials.contains(&b.atom_0_sn) && serials.contains(&b.atom_1_sn));
                residues = Some(res);
            }
            if atoms.is_empty() {
                return Ok(());
            }

            let specific = state.mol_specific_params.get(&mol.ident).or_else(|| state.mol_specific_params.iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(&mol.ident)).map(|(_, v)| v));
            let input = MolDynamics {
                ff_mol_type: family, atoms, bonds, residues,
                mol_specific_params: specific.cloned(),
                ..Default::default()
            };
            let options = ParameterizationOptions::local_only();
            if moving {
                mobile = Some(state.ff_param_set.parameterize_with_options(&input, &options)
                    .map_err(|e| format!("{}: {e}", mol.ident))?);
            } else {
                environment.add(state, &input).map_err(|e| format!("{}: {e}", mol.ident))?;
            }

            Ok(())
        };

        for (i, p) in state.peptides.iter().enumerate() {
            add(MolType::Peptide, i, FfMolType::Peptide, &p.common)?;
        }
        for (i, m) in state.ligands.iter().enumerate() {
            add(MolType::Ligand, i, FfMolType::SmallOrganic, &m.common)?;
        }
        for (i, m) in state.lipids.iter().enumerate() {
            add(MolType::Lipid, i, FfMolType::Lipid, &m.common)?;
        }
        for (i, m) in state.nucleic_acids.iter().enumerate() {
            let family = match m.na_type {
                NucleicAcidType::Dna => FfMolType::Dna,
                NucleicAcidType::Rna => FfMolType::Rna,
            };
            add(MolType::NucleicAcid, i, family, &m.common)?;
        }

        let cfg = MdConfig {
            solvent: Solvent::None,
            hydrogen_constraint: HydrogenConstraint::Flexible,
            barostat_cfg: None,
            max_init_relaxation_iters: None,
            overrides: MdOverrides { long_range_recip_disabled: true, skip_counterion_insertion: true, skip_water_relaxation: true, ..Default::default() },
            ..Default::default()
        };
        let molecule = mobile.ok_or("Missing IMD target")?;
        let params = molecule.explicit_params.as_ref().ok_or("Missing Amber topology")?;
        // Bonded neighbors, including scaled 1Ã¢â‚¬â€œ4 pairs, follow their Amber terms.
        let excluded = params.exclusions.iter().copied().chain(params.pairs_14.iter().map(|p| p.0))
            .map(|(i,j)| (i.min(j), i.max(j))).collect();

        let (md, _) = MdState::new(&ComputationDevice::Cpu, &cfg, &[molecule], &state.ff_param_set)
            .map_err(|e| e.to_string())?;

        Ok(Self { md, environment, excluded,  last_input: None })
    }

    pub(super) fn received_input(&mut self) {
        self.last_input = Some(Instant::now());
    }

    pub(super) fn active(&self, held: bool) -> bool {
        self.last_input.is_some_and(|t| held || t.elapsed() < Duration::from_millis(300))
    }

    fn displacement(&self, atom: &AtomDynamics, target: Vec3) -> Result<Vec3, String> {
        let mut force = atom.force + pull_force(target - atom.posit, 12.);
        let mut contacts = Vec::new();
        for site in self.environment.nearby(atom.posit) {
            let r = atom.posit - site.position;
            let dist = r.magnitude();
            if dist >= CUTOFF {
                continue;
            }
            if dist < 1e-5 {
                return Err("Coincident atoms. Separate the molecules before using IMD.".into());
            }

            let inv = dist.recip();
            let dir = r * inv;
            let (sigma, epsilon) = LjCombiningRule::LorentzBerthelot.combine(atom.lj_sigma, atom.lj_eps, site.sigma, site.epsilon);
            let sr6 = (sigma * inv).powi(6);
            force += dir * (24. * epsilon * sr6 * (2. * sr6 - 1.) * inv);
            force += ewald::force_coulomb_short_range(dir, dist, inv, atom.partial_charge, site.charge, CUTOFF, self.md.cfg.spme_alpha).0;
            if epsilon > 0. && dist < sigma + MAX_STEP {
                contacts.push((r, sigma));
            }
        }
        if !force.magnitude_squared().is_finite() {
            return Err("Unstable Amber forces. Relax the starting geometry.".into());
        }

        // Small overdamped steps dissipate the work of dragging immediately.
        let mut step = force * 0.001;
        step *= MAX_STEP / step.magnitude().max(MAX_STEP);
        for (r, sigma) in contacts {
            step *= allowed_fraction(r, step, sigma);
        }

        Ok(step)
    }

    pub(super) fn advance(&mut self, positions: &mut [Vec3F64], before: &Pose, values: &TransformValues) -> Result<(), String> {
        let pivot = before.pivot();
        let rotation = if matches!(before.mode, super::ManipMode::Rotate(_)) {
            let actual = orientation(before, positions);
            let angle = 2. * actual.dot(values.rotation).abs().min(1.).acos();
            // A large ring or wheel input should pull along the arc, including a half-turn.
            actual.slerp(values.rotation, (0.7 / angle.max(0.7)).min(1.))
        } else {
            values.rotation
        };
        let targets: Vec<Vec3> = before.positions.iter().map(|&p|
            (pivot + rotation.rotate_vec(p - pivot) + values.translation).into()).collect();
        // Keep periodic images outside the cutoff as a long molecule turns.
        let current: Vec<_> = self.md.atoms.iter().map(|a| a.posit).collect();
        self.md.cell = dynamics::SimBox::from_solute_atoms(&current, &dynamics::SimBoxInit::Pad(CUTOFF + 2.));
        let start = Instant::now();
        for _ in 0..12 {
            let energy = self.md.minimization_energy(&ComputationDevice::Cpu);
            self.md.check_force_error().map_err(|e| e.to_string())?;
            if !energy.is_finite() {
                return Err("Unstable Amber energy. Relax the starting geometry.".into());
            }
            let steps = self.md.atoms.iter().zip(&targets)
                .map(|(a, &p)| self.displacement(a, p)).collect::<Result<Vec<_>, _>>()?;

            // Protect intramolecular contacts too, excluding bonded and angle partners.
            let mut fraction: f32 = 1.;
            for (i, neighbors) in self.md.neighbors_nb.std_std.iter().enumerate() {
                for &j in neighbors {
                    if j <= i || self.excluded.contains(&(i,j)) {
                        continue;
                    }
                    let a = &self.md.atoms[i];
                    let b = &self.md.atoms[j];
                    if a.lj_eps * b.lj_eps > 0. {
                        fraction = fraction.min(allowed_fraction(a.posit - b.posit, steps[i] - steps[j], (a.lj_sigma + b.lj_sigma) * 0.5));
                    }
                }
            }
            for (atom, step) in self.md.atoms.iter_mut().zip(steps) {
                atom.posit += step * fraction;
            }
            if fraction == 0. || start.elapsed() >= Duration::from_millis(8) {
                break;
            }
        }

        for (p, atom) in positions.iter_mut().zip(&self.md.atoms) {
            *p = atom.posit.into();
        }

        Ok(())
    }
}

#[cfg(test)]
mod temporary_drag_checks {
    use super::*;
    use crate::mol_manip::{ManipMode,ManipTarget};
    use mol_defs::molecules::{Atom,Bond,small::MoleculeSmall};
    use bio_files::BondType;
    use na_seq::Element;

    #[test]
    fn drag_against_fixed_atom_and_rotate() {
        let mut state = State::default();
        state.ff_param_set = dynamics::params::FfParamSet::new_amber().unwrap();
        let atom = |sn,x,y,ff: &str| Atom { serial_number: sn, element: Element::Carbon,
            force_field_type: Some(ff.into()), partial_charge: Some(0.), posit: Vec3F64::new(x,y,0.), ..Default::default() };
        let mut bond = Bond::new_basic(1,2,BondType::Single);
        bond.atom_1=1;
        let moving = MoleculeSmall::new("pair".into(),vec![atom(1,0.,0.,"c3"),atom(2,0.,1.53,"c3")],vec![bond], Default::default(),None);
        state.ligands.push(moving);
        let mut protein = mol_defs::molecules::peptide::MoleculePeptide::default();
        protein.common.atoms = vec![atom(1,5.,0.,"CT")];
        protein.common.atom_posits = vec![protein.common.atoms[0].posit];
        state.peptides.push(protein);
        let target=ManipTarget::Mol(MolType::Ligand,0);
        let before=Pose::capture(&state,ManipMode::Move(target)).unwrap();
        let mut drag=Drag::new(&state,&before).unwrap();
        let mut pos=before.positions.clone();
        let values = TransformValues{translation:Vec3F64::new(20.,0.,0.),..Default::default()};
        for _ in 0..60 {
            drag.advance(&mut pos,&before,&values).unwrap();
            for p in &pos {
                assert!((*p-state.peptides[0].common.atom_posits[0]).magnitude() >= drag.md.atoms[0].lj_sigma as f64 - 0.01);
            }
        }
        assert!(pos[0].x>0.5,"{pos:?}");
        assert!((pos[0]-pos[1]).magnitude() < 1.8, "{pos:?}");
        assert!(pos[1].x > pos[0].x+0.01,"{pos:?}");
        let before=Pose::capture(&state,ManipMode::Rotate(target)).unwrap();
        let mut drag=Drag::new(&state,&before).unwrap();
        let rotation=lin_alg::f64::Quaternion::from_axis_angle(Vec3F64::new(0.,0.,1.),1.);
        let values = TransformValues{rotation,..Default::default()};
        pos.clone_from(&before.positions);
        for _ in 0..40 { drag.advance(&mut pos,&before,&values).unwrap(); }
        assert!(pos[0].x-pos[1].x > 0.5,"{pos:?}");

        let mut scene=graphics::Scene::default();
        let mut redraw=crate::util::RedrawFlags::default();
        let mut updates=graphics::EngineUpdates::default();
        for (kind, ff, na_type) in [(MolType::NucleicAcid,"CT",NucleicAcidType::Dna),(MolType::NucleicAcid,"CT",NucleicAcidType::Rna),(MolType::Lipid,"cA",NucleicAcidType::Dna)] {
            let mut common = state.ligands[0].common.clone();
            for a in &mut common.atoms { a.force_field_type=Some(ff.into()); }
            common.atom_posits.iter_mut().for_each(|p| p.z+=10.);
            state.lipids.clear();
            state.nucleic_acids.clear();
            if kind==MolType::Lipid {
                state.lipids.push(mol_defs::molecules::lipid::MoleculeLipid { common,..Default::default() });
            } else {
                state.nucleic_acids.push(mol_defs::molecules::nucleic_acid::MoleculeNucleicAcid { common,na_type,..Default::default() });
            }
            let mode=ManipMode::Move(ManipTarget::Mol(kind,0));
            state.volatile.mol_manip.mode=mode;
            state.volatile.mol_manip.imd_enabled=true;
            assert!(super::super::ensure_session(&mut state));
            let before=Pose::capture(&state,mode).unwrap();
            state.volatile.mol_manip.session.as_mut().unwrap().raw_translation=Vec3F64::new(1.,0.,0.);
            super::super::preview(&mut state,&mut scene,&mut redraw,&mut updates);
            let after=Pose::capture(&state,mode).unwrap();
            assert!(after.positions[0].x>0., "{kind:?} {}", super::super::status(&state));
            super::super::finish_drag(&mut state,&mut redraw);
            crate::edit_history::undo_redo(&mut state,&mut scene,false,&mut redraw,&mut updates);
            assert!(before.matches(&state));
            crate::edit_history::undo_redo(&mut state,&mut scene,true,&mut redraw,&mut updates);
            assert!(after.matches(&state));
        }
        state.lipids[0].common.atoms[0].force_field_type=None;
        state.volatile.mol_manip.mode=ManipMode::Move(ManipTarget::Mol(MolType::Lipid,0));
        super::super::ensure_session(&mut state);
        assert!(matches!(&state.volatile.mol_manip.session.as_ref().unwrap().imd,Some(Err(_))));
    }
}
