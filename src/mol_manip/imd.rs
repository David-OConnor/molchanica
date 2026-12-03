//! Overdamped Amber dynamics for whole-molecule manipulation.

use std::{
    collections::{HashMap, HashSet},
    time::{Duration, Instant},
};

use dynamics::{
    AtomDynamics, ComputationDevice, FfMolType, HydrogenConstraint, LjCombiningRule, MdConfig,
    MdOverrides, MdState, MolDynamics, Solvent, params::ParameterizationOptions,
};
use lin_alg::f32::Vec3;
use mol_defs::molecules::{MolType, common::MoleculeCommon, nucleic_acid::NucleicAcidType};

use super::{Pose, TransformValues, Vec3F64};
use crate::{mol_editor::pull_force, state::State};

const CUTOFF: f32 = 10.;
const MAX_STEP: f32 = 0.06;
const PULL_STIFFNESS: f32 = 12.;
const ATOM_PULL_CAP: f32 = 24.;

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

        let typed = state
            .ff_param_set
            .assign_atom_types(input, &ParameterizationOptions::local_only())
            .map_err(|e| e.to_string())?;
        let charges = typed.assign_partial_charges().map_err(|e| e.to_string())?;
        let general = state
            .ff_param_set
            .parameters(input.ff_mol_type)
            .ok_or("Missing Amber tables")?;
        let merged = input
            .mol_specific_params
            .as_ref()
            .map(|p| dynamics::merge_params(general, p));
        let params = merged.as_ref().unwrap_or(general);
        let mut by_type = HashMap::new();

        for ((atom, name), charge) in input
            .atoms
            .iter()
            .zip(typed.atom_types())
            .zip(charges.values)
        {
            let (sigma, epsilon) = match by_type.entry(name) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    // Resolve Amber aliases once per type. Fixed atoms need no bonded parameters.
                    let mut sample = atom.clone();
                    sample.force_field_type = Some(name.clone());
                    let indexed =
                        ForceFieldParamsIndexed::new(params, &[sample], &[Vec::new()], false)
                            .map_err(|e| e.to_string())?;
                    let lj = &indexed.lennard_jones[&0];
                    *entry.insert((lj.sigma, lj.eps))
                }
            };
            if !sigma.is_finite()
                || !epsilon.is_finite()
                || epsilon < 0.
                || sigma < 0.
                || !charge.is_finite()
            {
                return Err(format!(
                    "Invalid Amber contact parameters for atom {}",
                    atom.serial_number
                ));
            }
            let position = atom.posit.into();
            self.0.entry(cell(position)).or_default().push(Site {
                position,
                sigma,
                epsilon,
                charge: charge * 18.2223,
            });
        }

        Ok(())
    }

    // Sweep every moving atom against the Amber contact radii.
    fn translation_limit(
        &self,
        atoms: &[AtomDynamics],
        direction: Vec3F64,
        mut distance: f64,
    ) -> f64 {
        if self.0.is_empty() {
            return distance;
        }

        for atom in atoms {
            let start = Vec3F64::from(atom.posit);
            let end = start + direction * distance;
            let padding = Vec3::splat(CUTOFF);
            let low = cell(Vec3::from(start.min(end)) - padding);
            let high = cell(Vec3::from(start.max(end)) + padding);
            let count = (i64::from(high.0) - i64::from(low.0) + 1)
                .saturating_mul(i64::from(high.1) - i64::from(low.1) + 1)
                .saturating_mul(i64::from(high.2) - i64::from(low.2) + 1);

            let mut check = |sites: &[Site]| {
                for site in sites {
                    if atom.lj_eps * site.epsilon <= 0. {
                        continue;
                    }

                    let radius = f64::from(0.5 * (atom.lj_sigma + site.sigma));
                    let offset = Vec3F64::from(site.position) - start;

                    let along = offset.dot(direction);
                    if along <= 0. || along > distance + radius {
                        continue;
                    }

                    let perpendicular_sq = (offset - direction * along).magnitude_squared();
                    if perpendicular_sq < radius * radius {
                        let entry = along - (radius * radius - perpendicular_sq).sqrt();
                        distance = distance.min(entry.max(0.));
                    }
                }
            };

            // Large scroll or numeric jumps may span mostly empty cells.
            if count > self.0.len() as i64 {
                for sites in self.0.values() {
                    check(sites);
                }
            } else {
                for x in low.0..=high.0 {
                    for y in low.1..=high.1 {
                        for z in low.2..=high.2 {
                            if let Some(sites) = self.0.get(&(x, y, z)) {
                                check(sites);
                            }
                        }
                    }
                }
            }
            if distance == 0. {
                break;
            }
        }

        distance
    }

    fn nearby(&self, position: Vec3) -> impl Iterator<Item = &Site> {
        let (x, y, z) = cell(position);

        (-1..=1).flat_map(move |dx| {
            (-1..=1).flat_map(move |dy| {
                (-1..=1)
                    .filter_map(move |dz| self.0.get(&(x + dx, y + dy, z + dz)))
                    .flatten()
            })
        })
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

// Limit the strain energy of each Amber stretching or bending term during a drag.
const MAX_BONDED_STRAIN: f32 = 1.; // kcal/mol

struct BondedTerm {
    indices: [usize; 3],
    angle: bool,
    equilibrium: f32,
    tolerance: f32,
}

impl BondedTerm {
    fn geometry(&self, atoms: &[AtomDynamics]) -> (f32, [Vec3; 3]) {
        let [i, j, k] = self.indices;
        let r = atoms[i].posit - atoms[j].posit;
        let length = r.magnitude().max(1e-8);
        let u = r / length;
        if !self.angle {
            return (length, [u, -u, Vec3::new_zero()]);
        }

        let s = atoms[k].posit - atoms[j].posit;
        let other_length = s.magnitude().max(1e-8);
        let v = s / other_length;
        let normal = u.cross(v);
        let sin = normal.magnitude();
        let cos = u.dot(v);
        let normal = normal / sin.max(1e-8);
        let first = u.cross(normal) / length;
        let last = normal.cross(v) / other_length;

        (sin.atan2(cos), [first, -first - last, last])
    }
}

pub(super) struct Drag {
    md: MdState,
    pull_atom: Option<usize>,
    bonded: Vec<BondedTerm>,
    environment: Environment,
    excluded: HashSet<(usize, usize)>,
    reverse_sweep: bool,
    last_input: Option<Instant>,
    last_update: Option<Instant>,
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
    pub(super) fn new(
        state: &State,
        before: &Pose,
        pull_atom: Option<usize>,
    ) -> Result<Self, String> {
        let selected = before.mode.mol().unwrap();
        let mut environment = Environment::default();
        let mut mobile = None;
        let mut add = |kind, i, family, mol: &MoleculeCommon| -> Result<(), String> {
            let moving = (kind, i) == selected;
            if !moving && !mol.visible() {
                return Ok(());
            }

            if mol.atoms.len() != mol.atom_posits.len()
                || mol
                    .atom_posits
                    .iter()
                    .any(|p| !p.magnitude_squared().is_finite())
            {
                return Err(format!("Invalid coordinates in {}", mol.ident));
            }

            let mut atoms = state.force_fields.amber_atoms(mol, kind, i);
            for (a, &position) in atoms.iter_mut().zip(&mol.atom_posits) {
                a.posit = position;
            }
            let mut bonds = Vec::with_capacity(mol.bonds.len());
            for b in &mol.bonds {
                let ends = atoms.get(b.atom_0).zip(atoms.get(b.atom_1));
                let Some((first, second)) = ends else {
                    return Err(format!("Invalid bond endpoints in {}", mol.ident));
                };
                // Use the same atom indices as the displayed bonds.
                bonds.push(bio_files::BondGeneric {
                    atom_0_sn: first.serial_number,
                    atom_1_sn: second.serial_number,
                    bond_type: b.discrete_type(),
                });
            }
            let mut residues = None;
            if kind == MolType::Peptide {
                let pep_res = crate::md::PeptideMdResidues::new(&state.peptides[i]);
                let excluded = crate::md::non_amino_acid_sns(&pep_res.residues);
                atoms.retain(|a| {
                    !a.hetero
                        && !excluded.contains(&a.serial_number)
                        && !pep_res.hidden_sns.contains(&a.serial_number)
                });
                let serials: HashSet<_> = atoms.iter().map(|a| a.serial_number).collect();
                bonds.retain(|b| serials.contains(&b.atom_0_sn) && serials.contains(&b.atom_1_sn));
                residues = Some(pep_res.residues);
            }
            if atoms.is_empty() {
                return Ok(());
            }

            let specific = state.mol_specific_params.get(&mol.ident).or_else(|| {
                state
                    .mol_specific_params
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&mol.ident))
                    .map(|(_, v)| v)
            });
            let input = MolDynamics {
                ff_mol_type: family,
                atoms,
                bonds,
                residues,
                mol_specific_params: specific.cloned(),
                ..Default::default()
            };
            let options = ParameterizationOptions::local_only();
            if moving {
                mobile = Some(
                    state
                        .ff_param_set
                        .parameterize_with_options(&input, &options)
                        .map_err(|e| format!("{}: {e}", mol.ident))?,
                );
            } else {
                environment
                    .add(state, &input)
                    .map_err(|e| format!("{}: {e}", mol.ident))?;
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
            overrides: MdOverrides {
                long_range_recip_disabled: true,
                skip_counterion_insertion: true,
                skip_water_relaxation: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let molecule = mobile.ok_or("Missing IMD target")?;
        let params = molecule
            .explicit_params
            .as_ref()
            .ok_or("Missing Amber topology")?;

        // Amber treats scaled 1-4 pairs separately from ordinary nonbonded contacts.
        let excluded = params
            .exclusions
            .iter()
            .copied()
            .chain(params.pairs_14.iter().map(|p| p.0))
            .map(|(i, j)| (i.min(j), i.max(j)))
            .collect();

        let mut bonded = Vec::new();
        for &((i, j), ref p) in &params.bonds {
            if !(p.k_b > 0. && p.r_0 > 0.) {
                return Err(format!(
                    "Missing Amber stretching parameters for bond {i}-{j}"
                ));
            }

            bonded.push(BondedTerm {
                indices: [i, j, j],
                angle: false,
                equilibrium: p.r_0,
                tolerance: (MAX_BONDED_STRAIN / p.k_b).sqrt(),
            });
        }
        for &((i, j, k), ref p) in &params.angles {
            if !(p.k > 0. && p.theta_0 > 0.) {
                return Err(format!(
                    "Missing Amber bending parameters for angle {i}-{j}-{k}"
                ));
            }

            bonded.push(BondedTerm {
                indices: [i, j, k],
                angle: true,
                equilibrium: p.theta_0,
                tolerance: (MAX_BONDED_STRAIN / p.k).sqrt(),
            });
        }

        let (mut md, _) = MdState::new(
            &ComputationDevice::Cpu,
            &cfg,
            &[molecule],
            &state.ff_param_set,
        )
        .map_err(|e| e.to_string())?;

        if pull_atom.is_some() {
            for &i in super::pinned_atoms(state, selected) {
                crate::mol_editor::set_atom_pinned(&mut md.atoms[i], true);
            }
        }

        Ok(Self {
            md,
            pull_atom,
            bonded,
            environment,
            excluded,
            reverse_sweep: false,
            last_input: None,
            last_update: None,
        })
    }

    pub(super) fn received_input(&mut self) -> bool {
        let now = Instant::now();
        self.last_input = Some(now);

        self.last_update
            .is_none_or(|t| now.duration_since(t) >= Duration::from_millis(8))
    }

    pub(super) fn active(&self, held: bool) -> bool {
        self.last_input
            .is_some_and(|t| held || t.elapsed() < Duration::from_millis(300))
            && self
                .last_update
                .is_none_or(|t| t.elapsed() >= Duration::from_millis(8))
    }

    pub(super) fn has_pending_input(&self) -> bool {
        self.last_input > self.last_update
    }

    fn environment_interaction(
        &self,
        atom: &AtomDynamics,
        position: Vec3,
    ) -> Result<(Vec3, f32), String> {
        let mut force = Vec3::new_zero();
        let mut energy = 0.;
        for site in self.environment.nearby(position) {
            let r = position - site.position;
            let dist = r.magnitude();
            if dist >= CUTOFF {
                continue;
            }
            if dist < 1e-5 {
                return Err("Coincident atoms. Separate the molecules before using IMD.".into());
            }

            let inv = dist.recip();
            let dir = r * inv;
            let (sigma, epsilon) = LjCombiningRule::LorentzBerthelot.combine(
                atom.lj_sigma,
                atom.lj_eps,
                site.sigma,
                site.epsilon,
            );
            let sr6 = (sigma * inv).powi(6);
            force += dir * (24. * epsilon * sr6 * (2. * sr6 - 1.) * inv);
            energy += 4. * epsilon * sr6 * (sr6 - 1.);
            let (electrostatic_force, electrostatic_energy) = ewald::force_coulomb_short_range(
                dir,
                dist,
                inv,
                atom.partial_charge,
                site.charge,
                CUTOFF,
                self.md.cfg.spme_alpha,
            );
            force += electrostatic_force;
            energy += electrostatic_energy;
        }
        Ok((force, energy))
    }

    fn displacement(&self, i: usize, pull: Vec3) -> Result<Vec3, String> {
        let atom = &self.md.atoms[i];
        let force = atom.force + pull + self.environment_interaction(atom, atom.posit)?.0;
        if !force.magnitude_squared().is_finite() {
            return Err("Unstable Amber forces. Relax the starting geometry.".into());
        }

        self.safe_step(i, force * 0.0005)
    }

    fn safe_step(&self, i: usize, mut step: Vec3) -> Result<Vec3, String> {
        let atom = &self.md.atoms[i];
        let mut contacts = Vec::new();
        for site in self.environment.nearby(atom.posit) {
            let r = atom.posit - site.position;
            let sigma = 0.5 * (atom.lj_sigma + site.sigma);
            if atom.lj_eps * site.epsilon > 0. && r.magnitude_squared() < (sigma + MAX_STEP).powi(2)
            {
                contacts.push((r, sigma));
            }
        }

        for &j in &self.md.neighbors_nb.std_std[i] {
            let other = &self.md.atoms[j];
            if self.excluded.contains(&(i.min(j), i.max(j))) || atom.lj_eps * other.lj_eps <= 0. {
                continue;
            }

            let separation = atom.posit - other.posit;
            let sigma = 0.5 * (atom.lj_sigma + other.lj_sigma);
            if separation.magnitude_squared() < (sigma + MAX_STEP).powi(2) {
                contacts.push((separation, sigma));
            }
        }

        step *= MAX_STEP / step.magnitude().max(MAX_STEP);

        // At contact, allow the atom to slide along the surface.
        for &(r, sigma) in &contacts {
            if r.magnitude_squared() < 1e-10 {
                return Err("Coincident atoms. Relax the starting geometry.".into());
            }

            if r.magnitude_squared() <= (sigma + 1e-4).powi(2) {
                step -= r * (r.dot(step).min(0.) / r.magnitude_squared());
            }
        }
        for (r, sigma) in contacts {
            step *= allowed_fraction(r, step, sigma);
        }

        Ok(step)
    }

    fn relax_bonded(&mut self, limits: &[f32]) -> Result<bool, String> {
        // Project strained terms with inverse-mass weighting. Check contacts for every correction.
        for pass in 0..12 {
            let mut within_limits = true;
            for n in 0..self.bonded.len() {
                let index = if pass % 2 == 0 {
                    n
                } else {
                    self.bonded.len() - 1 - n
                };
                let term = &self.bonded[index];
                let (value, gradients) = term.geometry(&self.md.atoms);
                let error = value - term.equilibrium;
                if !error.is_finite() {
                    return Err("Non-finite Amber bonded geometry".into());
                }
                if error.abs() <= term.tolerance {
                    continue;
                }

                within_limits = false;
                let ids = term.indices;
                let count = if term.angle { 3 } else { 2 };
                let weight: f32 = (0..count)
                    .filter(|&n| !self.md.atoms[ids[n]].static_)
                    .map(|n| gradients[n].magnitude_squared() / self.md.atoms[ids[n]].mass)
                    .sum();
                if weight < 1e-10 {
                    continue;
                }

                let correction = -(error - error.signum() * term.tolerance * 0.5) / weight;
                for n in 0..count {
                    let i = ids[n];
                    if self.md.atoms[i].static_ {
                        continue;
                    }

                    let step =
                        self.safe_step(i, gradients[n] * (correction / self.md.atoms[i].mass))?;
                    self.md.atoms[i].posit += step;
                }
            }
            if within_limits {
                return Ok(true);
            }
        }

        Ok(self.bonded.iter().zip(limits).all(|(term, &limit)| {
            (term.geometry(&self.md.atoms).0 - term.equilibrium).abs() <= limit
        }))
    }

    // Relax the collective translation coordinate. Internal Amber energies are translation invariant.
    fn translate_towards(&mut self, delta: Vec3F64) -> Result<(), String> {
        let distance = delta.magnitude();
        if distance == 0. {
            return Ok(());
        }

        let direction = delta / distance;
        let mut step = self
            .environment
            .translation_limit(&self.md.atoms, direction, distance);

        if step == 0. {
            return Ok(());
        }

        // Work stored in the capped spring on the selected atom.
        let spring_energy = |r: f64| {
            let extension = r.min(f64::from(ATOM_PULL_CAP / PULL_STIFFNESS));

            0.5 * f64::from(PULL_STIFFNESS) * extension * extension
                + f64::from(ATOM_PULL_CAP) * (r - extension)
        };
        let energy_at = |shift: Vec3| -> Result<f64, String> {
            self.md
                .atoms
                .iter()
                .map(|atom| {
                    self.environment_interaction(atom, atom.posit + shift)
                        .map(|(_, e)| f64::from(e))
                })
                .sum()
        };

        let start = energy_at(Vec3::new_zero())?;
        loop {
            let shift = Vec3::from(direction * step);
            let work = spring_energy(distance) - spring_energy(distance - step);
            if energy_at(shift)? - start <= work {
                for atom in &mut self.md.atoms {
                    atom.posit += shift;
                }
                break;
            }
            if step < 1e-5 {
                break;
            }
            step *= 0.5;
        }

        Ok(())
    }

    pub(super) fn advance(
        &mut self,
        positions: &mut [Vec3F64],
        before: &Pose,
        values: &TransformValues,
        release: bool,
    ) -> Result<(), String> {
        if !release
            && let Some(i) = self.pull_atom
            && self.md.atoms.iter().all(|a| !a.static_)
        {
            self.translate_towards(before.positions[i] + values.translation - positions[i])?;
        }

        let pivot = before.pivot();
        let target: Vec3 =
            (self.pull_atom.map_or(pivot, |i| before.positions[i]) + values.translation).into();
        let angular_pull = if matches!(before.mode, super::ManipMode::Rotate(_)) {
            let error =
                (values.rotation * orientation(before, positions).inverse()).to_normalized();
            let axis = Vec3::new(error.x as f32, error.y as f32, error.z as f32);
            let sin_half = axis.magnitude();
            if sin_half > 1e-6 {
                let angle = 2. * sin_half.atan2(error.w.abs() as f32);
                axis * (angle.min(0.7) * error.w.signum() as f32 / sin_half)
            } else {
                Vec3::new_zero()
            }
        } else {
            Vec3::new_zero()
        };

        // Keep periodic images outside the cutoff as a long molecule turns.
        let current: Vec<_> = self.md.atoms.iter().map(|a| a.posit).collect();
        self.md.cell =
            dynamics::SimBox::from_solute_atoms(&current, &dynamics::SimBoxInit::Pad(CUTOFF + 2.));
        let start = Instant::now();
        self.last_update = Some(start);

        for _ in 0..12 {
            let energy = self.md.minimization_energy(&ComputationDevice::Cpu);
            self.md.check_force_error().map_err(|e| e.to_string())?;
            if !energy.is_finite() {
                return Err("Unstable Amber energy. Relax the starting geometry.".into());
            }

            // Steer the centroid and apply torque to the current conformation.
            let atoms = &self.md.atoms;
            let center =
                atoms.iter().fold(Vec3::new_zero(), |sum, a| sum + a.posit) / atoms.len() as f32;
            let translation = target - center;

            let previous: Vec<_> = atoms.iter().map(|a| a.posit).collect();

            // Permit an initially strained input to relax without increasing its distortion.
            let limits: Vec<_> = self
                .bonded
                .iter()
                .map(|term| {
                    (term.geometry(atoms).0 - term.equilibrium)
                        .abs()
                        .max(term.tolerance)
                })
                .collect();

            // Sweep against the latest neighbor positions. A contact limits only this atom.
            let count = atoms.len();
            for k in 0..count {
                let i = if self.reverse_sweep { count - 1 - k } else { k };
                let atom = &self.md.atoms[i];
                if atom.static_ {
                    continue;
                }

                let delta = match self.pull_atom {
                    Some(selected) if selected == i && !release => target - atom.posit,
                    Some(_) => Vec3::new_zero(),
                    None => translation + angular_pull.cross(atom.posit - center),
                };
                let pull = pull_force(delta, PULL_STIFFNESS);
                // Limit mouse pressure independently of cursor distance.
                let cap = if self.pull_atom.is_some() {
                    ATOM_PULL_CAP
                } else {
                    6.
                };
                let pull = pull * (cap / pull.magnitude().max(1e-12)).min(1.);
                let step = self.displacement(i, pull)?;
                self.md.atoms[i].posit += step;
            }
            self.reverse_sweep = !self.reverse_sweep;
            if !self.relax_bonded(&limits)? {
                for (atom, p) in self.md.atoms.iter_mut().zip(previous) {
                    atom.posit = p;
                }

                break;
            }

            if start.elapsed() >= Duration::from_millis(8) {
                break;
            }
        }

        for (p, atom) in positions.iter_mut().zip(&self.md.atoms) {
            if !atom.static_ {
                *p = atom.posit.into();
            }
        }

        Ok(())
    }
}
