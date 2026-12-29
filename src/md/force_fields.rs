//! The selected force field for loaded molecules and MD. Structural preparation
//! still uses Amber templates; this layer assigns the selected family's atom
//! types and charges without changing coordinates, residue names or hydrogens.

use std::{
    collections::{HashMap, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread,
};

use bio_files::{
    ResidueGeneric,
    xtb::{XtbSolvent, XtbSolventModel},
};
use dynamics::{
    ExplicitParams, FfMolType, ForceFieldFamily, HydrogenConstraint, MdConfig, MolDynamics,
    Solvent,
    params::{
        FfParamSet,
        amber::populate_peptide_with_bonds,
        gfnff::{GfnffEngine, GfnffSet, XtbMethod},
        potential::SystemPotentialBackend,
        surff::SurffSet,
    },
};
use egui::{Color32, ComboBox, RichText, Ui};
use mol_defs::molecules::{
    Atom, MolType,
    common::{MoleculeCommon, PartialChargeType},
    nucleic_acid::NucleicAcidType,
};

use crate::{
    external_tools::{
        Tool,
        paths::{executable_for_library, find_executable_if_ready},
    },
    md::{MdBackend, non_amino_acid_sns},
    state::State,
    util::handle_err,
};

type Annotation = (Option<String>, Option<f32>);

struct Assignment {
    topology: u64,
    annotations: u64,
    family: ForceFieldFamily,
    explicit: Option<ExplicitParams>,
    atom_serials: Vec<u32>,
    error: Option<String>,
    pending: bool,
}

/// A background xTB or ORCA parameterization. Dropping this stops its process.
struct GfnffJob {
    receiver: Receiver<Result<MolDynamics, String>>,
    cancel: Arc<AtomicBool>,
}

impl Drop for GfnffJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub struct ForceFields {
    pub family: ForceFieldFamily,
    /// Non-Amber data. Amber preparation data lives in State::ff_param_set.
    pub params: Option<FfParamSet>,
    assignments: HashMap<(u8, usize), Assignment>,
    amber: HashMap<(u8, u64), Vec<Annotation>>,
    dirty: bool,
    recalculate_charges: bool,
    opls_jobs: HashMap<u64, Receiver<Result<MolDynamics, String>>>,
    opls_results: HashMap<u64, Result<MolDynamics, String>>,
    gfnff_jobs: HashMap<u64, GfnffJob>,
    gfnff_results: HashMap<u64, Result<MolDynamics, String>>,
}

pub fn family_name(family: ForceFieldFamily) -> &'static str {
    family.name()
}

fn charge_type(family: ForceFieldFamily) -> PartialChargeType {
    match family {
        ForceFieldFamily::Amber => PartialChargeType::Amber,
        ForceFieldFamily::Charmm36 => PartialChargeType::Charmm,
        ForceFieldFamily::Opls | ForceFieldFamily::OplsNucleic => PartialChargeType::Opls,
        ForceFieldFamily::Gfnn | ForceFieldFamily::GfnffNative => PartialChargeType::GfnFF,
        ForceFieldFamily::Gfn2 | ForceFieldFamily::Gfn2Native => PartialChargeType::Gfn2,
        ForceFieldFamily::Gxtb | ForceFieldFamily::GxtbNative => PartialChargeType::Mulliken,
        ForceFieldFamily::OrcaSurff => PartialChargeType::Surff,
        ForceFieldFamily::Custom => PartialChargeType::Other,
    }
}

/// `charge_type` if any atom has a charge.
fn charge_type_if_any(
    mol: &MoleculeCommon,
    charge_type: PartialChargeType,
) -> Option<PartialChargeType> {
    mol.atoms
        .iter()
        .any(|a| a.partial_charge.is_some())
        .then_some(charge_type)
}

/// Whether `set` has ALPB on `backend`. xTB's MD has it for GFN-FF and GFN2; g-xTB's has none.
pub fn alpb_available(set: &GfnffSet, backend: MdBackend) -> bool {
    match backend {
        MdBackend::xTb => set.method != XtbMethod::Gxtb,
        MdBackend::Gxtb => false,
        _ => set.has_alpb(),
    }
}

/// Translate legacy solvent choices to ALPB and apply xTB-family constraints. Where there's no
/// ALPB (`alpb` false), drop them.
pub fn configure_gfnff_md(
    cfg: &mut MdConfig,
    set: &mut GfnffSet,
    alpb: bool,
) -> Result<(), String> {
    match &cfg.solvent {
        _ if !alpb => set.alpb_solvent = None,
        Solvent::None => (),
        Solvent::WaterOpc
        | Solvent::WaterOpcSpecifyMolCount(_)
        | Solvent::WaterOpcCustomRegions(_) => set.alpb_solvent = Some("water".into()),
        Solvent::OctanolWithWater => set.alpb_solvent = Some("woctanol".into()),
        Solvent::Custom(_) => {
            return Err(format!(
                "{} requires a named ALPB solvent. Select it in MD setup.",
                set.method.name()
            ));
        }
    }

    cfg.ff_family = set.family();
    cfg.solvent = Solvent::None;
    cfg.barostat_cfg = None;
    cfg.hydrogen_constraint = HydrogenConstraint::Flexible;
    cfg.overrides.skip_counterion_insertion = true;

    Ok(())
}

/// As [`configure_gfnff_md`], for SURFF in ORCA.
pub fn configure_surff_md(cfg: &mut MdConfig, set: &mut SurffSet) -> Result<(), String> {
    match &cfg.solvent {
        Solvent::None => (),
        Solvent::WaterOpc
        | Solvent::WaterOpcSpecifyMolCount(_)
        | Solvent::WaterOpcCustomRegions(_) => set.alpb_solvent = Some("water".into()),
        Solvent::OctanolWithWater => set.alpb_solvent = Some("woctanol".into()),
        Solvent::Custom(_) => {
            return Err("SURFF requires a named ALPB solvent. Select it in MD setup.".into());
        }
    }

    cfg.ff_family = ForceFieldFamily::OrcaSurff;
    cfg.solvent = Solvent::None;
    cfg.barostat_cfg = None;
    cfg.hydrogen_constraint = HydrogenConstraint::Flexible;
    cfg.overrides.skip_counterion_insertion = true;

    Ok(())
}

/// Solvents xTB has ALPB, GBE and COSMO parameters for: name, label.
const XTB_SOLVENTS: &[(&str, &str)] = &[
    ("water", "Water"),
    ("methanol", "Methanol"),
    ("ethanol", "Ethanol"),
    ("acetone", "Acetone"),
    ("acetonitrile", "Acetonitrile"),
    ("dmso", "DMSO"),
    ("dmf", "DMF"),
    ("benzene", "Benzene"),
    ("toluene", "Toluene"),
    ("ether", "Ether"),
    ("thf", "THF"),
    ("hexane", "Hexane"),
    ("octanol", "Octanol"),
    ("woctanol", "Octanol saturated with water"),
];

fn solvent_label(name: &str) -> &str {
    XTB_SOLVENTS
        .iter()
        .find(|(n, _)| *n == name)
        .map_or(name, |(_, label)| label)
}

/// The implicit solvent of the xTB families and SURFF: ALPB, or GBE or COSMO in g-xTB's MD.
pub fn gfnff_solvent_selector(state: &mut State, ui: &mut Ui, id: &str) {
    let surff = state.force_fields.family == ForceFieldFamily::OrcaSurff;
    let backend = state.to_save.md.backend;
    if backend == MdBackend::Gxtb && !surff {
        gxtb_solvent_selector(&mut state.volatile.md_local.gxtb_solvent, ui, id);
        return;
    }

    let Some(params) = state.force_fields.params.as_mut() else {
        return;
    };
    let solvent = if surff {
        let Some(set) = params.surff_mut() else {
            return;
        };

        &mut set.alpb_solvent
    } else {
        let Some(set) = params.gfnff_mut() else {
            return;
        };
        if !alpb_available(set, backend) {
            let alternative = match set.method {
                XtbMethod::Gxtb => ForceFieldFamily::GxtbNative,
                _ => ForceFieldFamily::Gfnn,
            };
            ui.label("Solvent: vacuum").on_hover_text(format!(
                "{} has no implicit solvent. Use {} for ALPB solvation.",
                set.family().name(),
                alternative.name()
            ));
            return;
        }

        &mut set.alpb_solvent
    };

    let previous = solvent.clone();
    ui.label("Implicit solvent (ALPB):");
    ComboBox::from_id_salt(id)
        .selected_text(solvent.as_deref().map_or("None (vacuum)", solvent_label))
        .show_ui(ui, |ui| {
            ui.selectable_value(solvent, None, "None (vacuum)");

            for &(name, label) in XTB_SOLVENTS {
                ui.selectable_value(solvent, Some(name.into()), label);
            }
        })
        .response
        .on_hover_text(
            "Solvent effects on energies and forces without generating solvent molecules.",
        );

    if *solvent != previous {
        state.to_save.md.config.solvent = Solvent::None;
        state.force_fields.invalidate();
        state.ui.ff_params.gfnff_report = None;
        state.ui.ff_params.gfnff_error = None;
        state.ui.ff_params.gfnff_job = None;
    }
}

/// GBE or COSMO, in g-xTB's MD, which has no ALPB.
fn gxtb_solvent_selector(solvent: &mut Option<XtbSolvent>, ui: &mut Ui, id: &str) {
    const GBE: &str = "g-xTB's generalized Born. Electrostatics only. Preliminary.";
    const COSMO: &str = "g-xTB's ddCOSMO. Preliminary: its gradients lack the solute's \
        response, so forces are inconsistent with its energy.";

    let mut model = solvent.as_ref().map(|s| s.model);
    ui.label("Implicit solvent:");
    ComboBox::from_id_salt((id, "model"))
        .selected_text(model.map_or("None (vacuum)", XtbSolventModel::name))
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut model, None, "None (vacuum)");
            ui.selectable_value(&mut model, Some(XtbSolventModel::Gbe), "GBE")
                .on_hover_text(GBE);
            ui.selectable_value(&mut model, Some(XtbSolventModel::Cosmo), "COSMO")
                .on_hover_text(COSMO);
        })
        .response
        .on_hover_text(
            "g-xTB's own solvent models; its program has no ALPB. For ALPB, run g-xTB (native) \
            on Dynamics.",
        );

    match (model, solvent.as_mut()) {
        (None, _) => *solvent = None,
        (Some(model), Some(s)) => s.model = model,
        (Some(model), None) => {
            *solvent = Some(XtbSolvent {
                model,
                name: "water".into(),
            })
        }
    }

    let Some(solvent) = solvent else {
        return;
    };
    ComboBox::from_id_salt(id)
        .selected_text(solvent_label(&solvent.name))
        .show_ui(ui, |ui| {
            for &(name, label) in XTB_SOLVENTS {
                ui.selectable_value(&mut solvent.name, name.to_owned(), label);
            }
        });
}

fn topology_hash(mol: &MoleculeCommon, residues: &[ResidueGeneric]) -> u64 {
    let mut h = DefaultHasher::new();
    mol.ident.hash(&mut h);
    mol.path.hash(&mut h);
    mol.atoms.len().hash(&mut h);
    mol.bonds.len().hash(&mut h);
    for atom in &mol.atoms {
        atom.serial_number.hash(&mut h);
        atom.element.atomic_number().hash(&mut h);
        atom.formal_charge.hash(&mut h);
        atom.explicit_valence.hash(&mut h);
        atom.type_in_res
            .as_ref()
            .map(ToString::to_string)
            .hash(&mut h);
        atom.type_in_res_general.hash(&mut h);
        atom.hetero.hash(&mut h);
    }
    for bond in &mol.bonds {
        bond.atom_0_sn.hash(&mut h);
        bond.atom_1_sn.hash(&mut h);
        (bond.bond_type as u8).hash(&mut h);
    }
    for res in residues {
        res.atom_sns.hash(&mut h);
        format!("{:?}{:?}", res.res_type, res.end).hash(&mut h);
    }
    h.finish()
}

fn annotation_hash(mol: &MoleculeCommon) -> u64 {
    let mut h = DefaultHasher::new();
    for atom in &mol.atoms {
        atom.force_field_type.hash(&mut h);
        atom.partial_charge.map(f32::to_bits).hash(&mut h);
    }
    h.finish()
}

fn annotations(mol: &MoleculeCommon) -> Vec<Annotation> {
    mol.atoms
        .iter()
        .map(|a| (a.force_field_type.clone(), a.partial_charge))
        .collect()
}

fn amber_annotations(
    mol: &MoleculeCommon,
    kind: FfMolType,
    residues: &[ResidueGeneric],
    set: &FfParamSet,
    specific: &mut HashMap<String, bio_files::md_params::ForceFieldParams>,
    recompute: bool,
) -> Result<Vec<Annotation>, String> {
    let mut atoms: Vec<_> = mol.atoms.iter().map(Atom::to_generic).collect();
    if kind == FfMolType::Peptide {
        let templates = set
            .amber()
            .and_then(|a| a.peptide_ff_q_map.as_ref())
            .ok_or("Missing Amber residue templates")?;
        let bonds: Vec<_> = mol.bonds.iter().map(|b| b.to_generic()).collect();
        populate_peptide_with_bonds(&mut atoms, &bonds, residues, templates)
            .map_err(|e| e.to_string())?;

        return Ok(atoms
            .into_iter()
            .map(|a| (a.force_field_type, a.partial_charge))
            .collect());
    }

    let input = MolDynamics {
        ff_mol_type: kind,
        atoms,
        bonds: mol.bonds.iter().map(|b| b.to_generic()).collect(),
        residues: (!residues.is_empty()).then(|| residues.to_vec()),
        mol_specific_params: specific.get(&mol.ident).cloned(),
        ..Default::default()
    };
    let prepared = set
        .parameterize_with_options(
            &input,
            &dynamics::params::ParameterizationOptions {
                reassign_atom_types: recompute,
                charge_policy: if recompute {
                    dynamics::params::ChargePolicy::Recompute
                } else if mol.metadata.contains_key("atom.dprop.PartialCharge")
                    && input
                        .atoms
                        .iter()
                        .all(|a| a.partial_charge.is_some_and(f32::is_finite))
                {
                    dynamics::params::ChargePolicy::Supplied
                } else {
                    dynamics::params::ChargePolicy::BackendDefault
                },
                ..dynamics::params::ParameterizationOptions::local_only()
            },
        )
        .map_err(|e| e.to_string())?;
    if let Some(parameters) = prepared.mol_specific_params {
        specific.insert(mol.ident.clone(), parameters);
    }
    Ok(prepared
        .atoms
        .into_iter()
        .map(|a| (a.force_field_type, a.partial_charge))
        .collect())
}

impl ForceFields {
    pub fn has_pending(&self) -> bool {
        !self.opls_jobs.is_empty() || !self.gfnff_jobs.is_empty()
    }

    /// Re-assign atom types and charges to all molecules on the next refresh. E.g. after editing
    /// the selected family's parameters.
    pub fn invalidate(&mut self) {
        self.assignments.clear();
        self.gfnff_jobs.clear();
        self.gfnff_results.clear();
        self.dirty = true;

        if let Some(set) = self.params.as_mut().and_then(|p| p.surff_mut()) {
            set.executable = find_executable_if_ready(Tool::Orca).ok();
        }

        if let Some(set) = self.params.as_mut().and_then(|p| p.gfnff_mut())
            && set.engine != GfnffEngine::Native
        {
            set.executable = executable_for_library(xtb_tool(set.method));
        }
    }

    pub(crate) fn external_tool(&self) -> Option<Tool> {
        match self.family {
            ForceFieldFamily::Gfnn | ForceFieldFamily::Gfn2 => Some(Tool::Xtb),
            ForceFieldFamily::Gxtb => Some(Tool::Gxtb),
            ForceFieldFamily::OrcaSurff => Some(Tool::Orca),
            _ => None,
        }
    }

    fn poll_gfnff(&mut self) {
        let mut completed = Vec::new();
        for (&topology, job) in &self.gfnff_jobs {
            match job.receiver.try_recv() {
                Ok(result) => completed.push((topology, result)),
                Err(TryRecvError::Disconnected) => {
                    completed.push((topology, Err("Parameterization worker stopped".into())))
                }
                Err(TryRecvError::Empty) => (),
            }
        }
        for (topology, result) in completed {
            self.gfnff_jobs.remove(&topology);
            self.gfnff_results.insert(topology, result);
            self.assignments.retain(|_, a| {
                !a.family.is_system_potential() || (a.topology != topology && !a.pending)
            });
            self.dirty = true;
        }
    }

    fn poll_opls(&mut self) {
        let mut completed = Vec::new();
        for (&topology, rx) in &self.opls_jobs {
            match rx.try_recv() {
                Ok(result) => completed.push((topology, result)),
                Err(TryRecvError::Disconnected) => completed.push((
                    topology,
                    Err("OPLS parameter generation worker stopped unexpectedly".into()),
                )),
                Err(TryRecvError::Empty) => (),
            }
        }
        for (topology, result) in completed {
            self.opls_jobs.remove(&topology);
            self.opls_results.insert(topology, result);
            self.assignments
                .retain(|_, a| a.topology != topology || a.family != ForceFieldFamily::Opls);
            self.dirty = true;
        }
    }

    /// Stop running and queued parameterizations. Their molecules show as failed, for Retry.
    /// Dropping a job stops its xTB or ORCA process. LigParGen and in-process (native) work
    /// finishes in the background, and is discarded.
    fn abort(&mut self) {
        let aborted = || Err("Parameterization aborted".to_owned());

        for (topology, _) in self.gfnff_jobs.drain() {
            self.gfnff_results.insert(topology, aborted());
        }
        for (topology, _) in self.opls_jobs.drain() {
            self.opls_results.insert(topology, aborted());
        }

        // Queued behind the running xTB or ORCA jobs.
        for a in self.assignments.values() {
            if a.pending && a.family.is_system_potential() {
                self.gfnff_results.insert(a.topology, aborted());
            }
        }

        self.assignments.retain(|_, a| !a.pending);
        self.dirty = true;
    }

    fn retry_opls(&mut self) {
        self.opls_results.retain(|_, result| result.is_ok());
        self.assignments
            .retain(|_, a| a.family != ForceFieldFamily::Opls || a.error.is_none());
        self.dirty = true;
    }

    /// Amber-specific analysis and editing tools work on this copy. Keep their
    /// trained models and preparation parameters consistent while the loaded
    /// molecule continues to display the user's selected family.
    pub fn amber_copy(&self, mol: &MoleculeCommon) -> MoleculeCommon {
        let mut copy = mol.clone();
        let key = (MolType::Ligand as u8, topology_hash(mol, &[]));
        if let Some(source) = self.amber.get(&key) {
            for (a, (name, q)) in copy.atoms.iter_mut().zip(source) {
                a.force_field_type = name.clone();
                a.partial_charge = *q;
            }
            copy.partial_charge_type = charge_type_if_any(&copy, PartialChargeType::Amber);
        } else if self.family != ForceFieldFamily::Amber {
            // Allow the Amber preparer to type a new, uncached copy.
            for a in &mut copy.atoms {
                a.force_field_type = None;
                a.partial_charge = None;
            }
            copy.partial_charge_type = None;
        }

        copy
    }

    pub(crate) fn amber_atoms(
        &self,
        mol: &MoleculeCommon,
        kind: MolType,
        i: usize,
    ) -> Vec<bio_files::AtomGeneric> {
        let mut atoms: Vec<_> = mol.atoms.iter().map(Atom::to_generic).collect();
        if self.family != ForceFieldFamily::Amber {
            let source = self
                .assignments
                .get(&(kind as u8, i))
                .and_then(|a| self.amber.get(&(kind as u8, a.topology)));
            for (j, atom) in atoms.iter_mut().enumerate() {
                (atom.force_field_type, atom.partial_charge) =
                    source.and_then(|s| s.get(j)).cloned().unwrap_or_default();
            }
        }

        atoms
    }

    /// A single entry point for retyping existing molecules and new arrivals.
    /// Cache keys include topology and annotations, so coordinate-only updates
    /// and MD playback do not cause repeated parameterization.
    fn assign(
        &mut self,
        key: (u8, usize),
        mol: &mut MoleculeCommon,
        kind: FfMolType,
        residues: Vec<ResidueGeneric>,
        amber_data: &FfParamSet,
        specific: &mut HashMap<String, bio_files::md_params::ForceFieldParams>,
        recalculate_charges: bool,
    ) -> bool {
        let topology = topology_hash(mol, &residues);
        let current = annotation_hash(mol);
        let previous = self
            .assignments
            .get(&key)
            .filter(|a| a.topology == topology);
        if !recalculate_charges
            && previous.is_some_and(|a| a.family == self.family && a.annotations == current)
        {
            return false;
        }

        let restoring_amber = self.family == ForceFieldFamily::Amber
            && previous.is_some_and(|a| a.family != self.family && a.annotations == current);
        let specific_params = specific.get(&mol.ident).or_else(|| {
            specific
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(&mol.ident))
                .map(|(_, p)| p)
        });
        let imported_foreign_types = self.family == ForceFieldFamily::Amber
            && !restoring_amber
            && kind == FfMolType::SmallOrganic
            && mol.atoms.iter().any(|a| {
                a.force_field_type.as_ref().is_none_or(|t| {
                    !amber_data
                        .amber()
                        .unwrap()
                        .small_mol
                        .as_ref()
                        .is_some_and(|p| p.mass.contains_key(t))
                        && !specific_params.is_some_and(|p| p.mass.contains_key(t))
                })
            });

        // Matches the peptide atoms MD includes.
        let excluded = if kind == FfMolType::Peptide {
            non_amino_acid_sns(&residues)
        } else {
            Default::default()
        };
        let in_md = |a: &Atom| {
            kind != FfMolType::Peptide || (!a.hetero && !excluded.contains(&a.serial_number))
        };

        let peptide_requires_amber = self.family == ForceFieldFamily::Amber
            && kind == FfMolType::Peptide
            && mol.atoms.iter().filter(|a| in_md(a)).any(|a| {
                a.partial_charge.is_none_or(|q| !q.is_finite())
                    || a.force_field_type.as_ref().is_none_or(|t| {
                        amber_data
                            .parameters(kind)
                            .is_none_or(|p| !p.mass.contains_key(t))
                    })
            });

        // Keep Amber annotations for Amber-only analysis copies.
        let mut amber_error = None;
        let cached = self.amber.get(&(key.0, topology));
        let restore =
            self.family == ForceFieldFamily::Amber && (recalculate_charges || restoring_amber);
        let amber = if let Some(source) = cached.filter(|v| {
            restore
                && v.len() == mol.atoms.len()
                && mol
                    .atoms
                    .iter()
                    .zip(*v)
                    .filter(|(a, _)| in_md(a))
                    .all(|(_, (t, q))| t.is_some() && q.is_some_and(f32::is_finite))
        }) {
            source.clone()
        } else if self.family == ForceFieldFamily::Amber
            && (imported_foreign_types
                || peptide_requires_amber
                || (recalculate_charges
                    && matches!(kind, FfMolType::SmallOrganic | FfMolType::Peptide)))
        {
            amber_annotations(
                mol,
                kind,
                &residues,
                amber_data,
                specific,
                recalculate_charges,
            )
            .unwrap_or_else(|e| {
                amber_error = Some(e);
                vec![(None, None); mol.atoms.len()]
            })
        } else if let Some(source) = cached {
            source.clone()
        } else if self.family == ForceFieldFamily::Amber
            || (mol
                .partial_charge_type
                .is_none_or(|t| t == PartialChargeType::Amber)
                && mol.atoms.iter().filter(|a| in_md(a)).all(|a| {
                    a.force_field_type.as_deref().is_some_and(|name| {
                        amber_data
                            .parameters(kind)
                            .is_some_and(|p| p.mass.contains_key(name))
                    }) && a.partial_charge.is_some_and(f32::is_finite)
                }))
        {
            annotations(mol)
        } else if !recalculate_charges
            && kind == FfMolType::SmallOrganic
            && mol.metadata.contains_key("atom.dprop.PartialCharge")
            && mol
                .atoms
                .iter()
                .all(|a| a.partial_charge.is_some_and(f32::is_finite))
        {
            // Preserve imported ligand charges before the selected family replaces them.
            amber_annotations(mol, kind, &residues, amber_data, specific, false)
                .unwrap_or_else(|_| vec![(None, None); mol.atoms.len()])
        } else {
            vec![(None, None); mol.atoms.len()]
        };

        let mut explicit = None;
        let mut atom_serials = Vec::new();
        let mut error = amber_error;
        let mut pending = false;

        if self.family == ForceFieldFamily::Amber {
            // Apply only Amber assignments.
            let applied = recalculate_charges
                || restoring_amber
                || imported_foreign_types
                || peptide_requires_amber;
            if applied {
                for (a, (name, q)) in mol.atoms.iter_mut().zip(&amber) {
                    a.force_field_type = name.clone();
                    a.partial_charge = *q;
                }
            }

            // Charges with no recorded type, e.g. from loading, are Amber's. Others, e.g. from
            // quantum chemistry, stay until re-assigned.
            if applied || mol.partial_charge_type.is_none() {
                mol.partial_charge_type = charge_type_if_any(mol, PartialChargeType::Amber);
            }

            if mol
                .atoms
                .iter()
                .filter(|a| in_md(a))
                .any(|a| a.force_field_type.is_none() || a.partial_charge.is_none())
            {
                error.get_or_insert_with(|| {
                    "Amber atom types or charges are unavailable; reload or prepare this molecule"
                        .to_owned()
                });
            }
        } else {
            let input = MolDynamics {
                ff_mol_type: kind,
                atoms: mol
                    .atoms
                    .iter()
                    .filter(|a| in_md(a))
                    .map(|a| {
                        let mut atom = a.to_generic();
                        atom.force_field_type = None;
                        atom.partial_charge = None;

                        atom
                    })
                    .collect(),
                bonds: mol.bonds.iter().map(|b| b.to_generic()).collect(),
                residues: (!residues.is_empty()).then_some(residues),
                ..Default::default()
            };
            let allowed: std::collections::HashSet<_> =
                input.atoms.iter().map(|a| a.serial_number).collect();
            let input = MolDynamics {
                bonds: input
                    .bonds
                    .iter()
                    .filter(|b| allowed.contains(&b.atom_0_sn) && allowed.contains(&b.atom_1_sn))
                    .cloned()
                    .collect(),
                ..input
            };
            let result = if self.family.is_system_potential() {
                if let Some(result) = self.gfnff_results.get(&topology) {
                    Some(result.clone())
                } else if self.gfnff_jobs.contains_key(&topology) || self.gfnff_jobs.len() >= 2 {
                    None
                } else if self.family == ForceFieldFamily::OrcaSurff
                    && self
                        .params
                        .as_ref()
                        .and_then(|p| p.surff())
                        .is_some_and(|set| set.executable.is_none())
                {
                    Some(Err("Select the ORCA executable to use SURFF.".into()))
                } else {
                    let params = self.params.as_ref().unwrap();
                    let cancel = Arc::new(AtomicBool::new(false));

                    // Total-charge overrides are for the combined simulation, not each displayed
                    // molecule.
                    let backend: Box<dyn SystemPotentialBackend + Send> =
                        if let Some(set) = params.surff() {
                            let mut set = set.clone();
                            set.total_charge = None;
                            set.cancel = Some(cancel.clone());
                            Box::new(set)
                        } else {
                            let mut set = params.gfnff().unwrap().clone();
                            set.total_charge = None;
                            set.cancel = Some(cancel.clone());
                            Box::new(set)
                        };

                    let (tx, receiver) = mpsc::channel();
                    self.gfnff_jobs
                        .insert(topology, GfnffJob { receiver, cancel });
                    thread::spawn(move || {
                        let _ = tx.send(backend.prepare(&input).map_err(|e| e.descrip));
                    });
                    None
                }
            } else if self.family == ForceFieldFamily::Opls && kind == FfMolType::SmallOrganic {
                if let Some(result) = self.opls_results.get(&topology) {
                    if let Ok(prepared) = result {
                        self.params
                            .as_ref()
                            .unwrap()
                            .opls()
                            .unwrap()
                            .remember_small_molecule(prepared);
                    }
                    Some(result.clone())
                } else if self.opls_jobs.contains_key(&topology) {
                    None
                } else {
                    let local = self.params.as_ref().unwrap().parameterize_with_options(
                        &input,
                        &dynamics::params::ParameterizationOptions::local_only(),
                    );
                    match local {
                        Ok(prepared) => Some(Ok(prepared)),
                        Err(_) => {
                            let (tx, rx) = mpsc::channel();
                            self.opls_jobs.insert(topology, rx);
                            thread::spawn(move || {
                                let result =
                                    FfParamSet::new_opls().map_err(|e| e.to_string()).and_then(
                                        |set| set.parameterize(&input).map_err(|e| e.descrip),
                                    );
                                let _ = tx.send(result);
                            });
                            None
                        }
                    }
                }
            } else {
                Some(
                    self.params
                        .as_ref()
                        .unwrap()
                        .parameterize(&input)
                        .map_err(|e| e.descrip),
                )
            };
            // Pending and failed assignments must not display another model's charges.
            for a in &mut mol.atoms {
                a.force_field_type = None;
                a.partial_charge = None;
            }
            mol.partial_charge_type = None;

            match result {
                Some(Ok(prepared)) => {
                    atom_serials = prepared.atoms.iter().map(|a| a.serial_number).collect();
                    let by_serial: HashMap<_, _> = prepared
                        .atoms
                        .iter()
                        .map(|a| (a.serial_number, a))
                        .collect();
                    for a in &mut mol.atoms {
                        if let Some(source) = by_serial.get(&a.serial_number) {
                            a.force_field_type = source.force_field_type.clone();
                            a.partial_charge = source.partial_charge;
                        }
                    }
                    mol.partial_charge_type = charge_type_if_any(mol, charge_type(self.family));
                    explicit = prepared.explicit_params;
                }
                Some(Err(e)) => error = Some(e),
                None => pending = true,
            }
        }
        let amber = if self.family == ForceFieldFamily::Amber {
            annotations(mol)
        } else {
            amber
        };
        self.amber.insert((key.0, topology), amber);
        self.assignments.insert(
            key,
            Assignment {
                topology,
                annotations: annotation_hash(mol),
                family: self.family,
                explicit,
                atom_serials,
                error,
                pending,
            },
        );

        true
    }

    pub fn bond_params(
        &self,
        kind: MolType,
        index: usize,
        a: u32,
        b: u32,
    ) -> Option<(&bio_files::md_params::BondStretchingParams, f32, f32)> {
        let entry = self.assignments.get(&(kind as u8, index))?;
        let i = entry.atom_serials.iter().position(|&sn| sn == a)?;
        let j = entry.atom_serials.iter().position(|&sn| sn == b)?;
        let explicit = entry.explicit.as_ref()?;
        explicit
            .bonds
            .iter()
            .find(|((x, y), _)| (*x == i && *y == j) || (*x == j && *y == i))
            .map(|(_, p)| (p, explicit.masses[i], explicit.masses[j]))
    }

    #[cfg(feature = "sonification")]
    pub fn sonification_input(
        &self,
        kind: MolType,
        index: usize,
        mol: &MoleculeCommon,
    ) -> Result<(MoleculeCommon, bio_files::md_params::ForceFieldParams), String> {
        use bio_files::md_params::{ForceFieldParams, MassParams};

        let entry = self
            .assignments
            .get(&(kind as u8, index))
            .ok_or("The molecule has not been parameterized yet")?;
        let explicit = entry.explicit.as_ref().ok_or_else(|| {
            entry
                .error
                .clone()
                .unwrap_or("Missing molecule parameters".into())
        })?;
        let mut copy = mol.clone();
        let mut params = ForceFieldParams::default();
        let mut names = Vec::new();
        for (i, &sn) in entry.atom_serials.iter().enumerate() {
            let atom = copy
                .atoms
                .iter_mut()
                .find(|a| a.serial_number == sn)
                .ok_or("Parameter atom is absent from molecule")?;
            // Sonification's type-keyed API needs unique local keys to retain
            // residue-specific bond parameters. Only this audio copy uses them.
            let name = format!(
                "{}@{sn}",
                atom.force_field_type.as_deref().unwrap_or("atom")
            );
            atom.force_field_type = Some(name.clone());
            params.mass.insert(
                name.clone(),
                MassParams {
                    atom_type: name.clone(),
                    mass: explicit.masses[i],
                    comment: None,
                },
            );
            names.push(name);
        }
        for (&(i, j), source) in explicit.bonds.iter().map(|(ids, p)| (ids, p)) {
            let mut p = source.clone();
            p.atom_types = (names[i].clone(), names[j].clone());
            params.bond.insert(p.atom_types.clone(), p);
        }
        Ok((copy, params))
    }
}

impl State {
    pub fn sync_gfnff_md_config(&mut self) -> Result<(), String> {
        if self.force_fields.family == ForceFieldFamily::OrcaSurff {
            return self.sync_surff_md_config();
        }
        if !self.force_fields.family.is_xtb() {
            return Ok(());
        }

        let set = self
            .force_fields
            .params
            .as_mut()
            .and_then(|p| p.gfnff_mut())
            .ok_or("xTB parameters are not loaded")?;
        // Dynamics, or the program whose MD runs this method.
        if self.to_save.md.backend != MdBackend::for_xtb_method(set.method) {
            self.to_save.md.backend = MdBackend::Dynamics;
        }

        let previous = set.alpb_solvent.clone();
        let alpb = alpb_available(set, self.to_save.md.backend);
        configure_gfnff_md(&mut self.to_save.md.config, set, alpb)?;

        if set.alpb_solvent != previous {
            self.force_fields.invalidate();
            self.ui.ff_params.gfnff_report = None;
            self.ui.ff_params.gfnff_error = None;
            self.ui.ff_params.gfnff_job = None;
        }

        Ok(())
    }

    /// SURFF runs only in ORCA.
    fn sync_surff_md_config(&mut self) -> Result<(), String> {
        let set = self
            .force_fields
            .params
            .as_mut()
            .and_then(|p| p.surff_mut())
            .ok_or("SURFF parameters are not loaded")?;
        let previous = set.alpb_solvent.clone();
        configure_surff_md(&mut self.to_save.md.config, set)?;

        if set.alpb_solvent != previous {
            self.force_fields.invalidate();
        }
        self.to_save.md.backend = MdBackend::Orca;

        Ok(())
    }

    /// Avoid starting synchronous network work from MD/energy/export UI paths.
    /// Only molecules actually selected for this simulation can block it.
    pub fn check_md_force_fields(&self) -> Result<(), String> {
        let family = self.force_fields.family;
        if family == ForceFieldFamily::Amber || family.is_system_potential() {
            return Ok(());
        }

        for (kind, i, mol) in self.ff_mols() {
            if mol.selected_for_md.is_none() {
                continue;
            }
            let assignment = self
                .force_fields
                .assignments
                .get(&(kind as u8, i))
                .filter(|a| a.family == self.force_fields.family)
                .ok_or_else(|| format!("{}: force field assignment is not ready yet", mol.ident))?;
            if assignment.pending {
                return Err(format!(
                    "{}: force field assignment is still running",
                    mol.ident
                ));
            }
            if let Some(error) = &assignment.error {
                return Err(format!("{}: {error}", mol.ident));
            }
        }
        Ok(())
    }

    /// Keep a molecule's current charges, e.g. from quantum chemistry, instead of replacing them
    /// with the force field's on the next refresh.
    pub fn keep_charges(&mut self, kind: MolType, i: usize) {
        let Some((hash, amber)) =
            self.ff_mols()
                .find(|&(k, j, _)| k == kind && j == i)
                .map(|(_, _, mol)| {
                    let amber = (self.force_fields.family == ForceFieldFamily::Amber)
                        .then(|| annotations(mol));

                    (annotation_hash(mol), amber)
                })
        else {
            return;
        };

        if let Some(assignment) = self.force_fields.assignments.get_mut(&(kind as u8, i)) {
            assignment.annotations = hash;
            if let Some(source) = amber {
                self.force_fields
                    .amber
                    .insert((kind as u8, assignment.topology), source);
            }
        }
    }

    /// Molecules that force fields are assigned to. Indices are per type, as in assignment keys.
    fn ff_mols(&self) -> impl Iterator<Item = (MolType, usize, &MoleculeCommon)> {
        let peptides = self.peptides.iter().map(|m| &m.common).enumerate();
        let ligands = self.ligands.iter().map(|m| &m.common).enumerate();
        let lipids = self.lipids.iter().map(|m| &m.common).enumerate();
        let nas = self.nucleic_acids.iter().map(|m| &m.common).enumerate();

        peptides
            .map(|(i, m)| (MolType::Peptide, i, m))
            .chain(ligands.map(|(i, m)| (MolType::Ligand, i, m)))
            .chain(lipids.map(|(i, m)| (MolType::Lipid, i, m)))
            .chain(nas.map(|(i, m)| (MolType::NucleicAcid, i, m)))
    }

    /// Failed force field assignments, as (molecule type, molecule, error).
    pub fn ff_errors(&self, md_only: bool) -> Vec<(MolType, &MoleculeCommon, &str)> {
        self.ff_mols()
            .filter(|(_, _, mol)| !md_only || mol.selected_for_md.is_some())
            .filter_map(|(kind, i, mol)| {
                let error = self
                    .force_fields
                    .assignments
                    .get(&(kind as u8, i))?
                    .error
                    .as_deref()?;

                Some((kind, mol, error))
            })
            .collect()
    }

    pub fn selected_force_field(&self) -> &FfParamSet {
        self.force_fields
            .params
            .as_ref()
            .unwrap_or(&self.ff_param_set)
    }

    pub fn select_force_field(&mut self, family: ForceFieldFamily) -> Result<(), String> {
        let family = match family {
            ForceFieldFamily::OplsNucleic => ForceFieldFamily::Opls,
            family => family,
        };
        if family == self.force_fields.family {
            return Ok(());
        }

        // Capture newly loaded Amber annotations before changing the family.
        self.refresh_force_fields();
        let mut params = if family == ForceFieldFamily::Amber {
            None
        } else {
            Some(FfParamSet::from_family(family).map_err(|e| e.to_string())?)
        };
        // Executable xTB families default to their program's MD.
        let backend = match family.xtb_method() {
            _ if family == ForceFieldFamily::OrcaSurff => MdBackend::Orca,
            Some(method) if !family.is_native() => MdBackend::for_xtb_method(method),
            _ => MdBackend::Dynamics,
        };
        if let Some(set) = params.as_mut().and_then(|p| p.gfnff_mut()) {
            let alpb = alpb_available(set, backend);
            configure_gfnff_md(&mut self.to_save.md.config, set, alpb)?;
        }
        if let Some(set) = params.as_mut().and_then(|p| p.surff_mut()) {
            configure_surff_md(&mut self.to_save.md.config, set)?;
        }

        self.force_fields.params = params;
        self.ui.ff_params.gfnff_library = None;
        let previous_family = self.force_fields.family;
        self.force_fields.family = family;
        self.force_fields.recalculate_charges = true;
        self.force_fields.opls_jobs.clear();
        self.force_fields.opls_results.clear();
        self.force_fields.invalidate();

        let preset = MdConfig::for_family(family);
        let cfg = &mut self.to_save.md.config;
        cfg.ff_family = family;
        cfg.coulomb_cutoff = preset.coulomb_cutoff;
        cfg.lj_cutoff = preset.lj_cutoff;
        cfg.lj_modifier = preset.lj_modifier;
        cfg.water_model = None;
        if family.is_system_potential() {
            cfg.solvent = preset.solvent;
            cfg.barostat_cfg = None;
            cfg.hydrogen_constraint = preset.hydrogen_constraint;
            cfg.overrides.skip_counterion_insertion = true;
            self.to_save.md.backend = backend;
            // Flexible hydrogens without mass repartitioning; ORCA's default is 0.5 fs.
            if family == ForceFieldFamily::OrcaSurff && self.to_save.md.dt > 0.001 {
                self.to_save.md.dt = 0.0005;
            }
        } else if previous_family.is_system_potential() {
            cfg.overrides.skip_counterion_insertion = false;
            if self.to_save.md.backend.is_xtb() || self.to_save.md.backend == MdBackend::Orca {
                self.to_save.md.backend = MdBackend::Dynamics;
            }
        }
        self.ui.md.sync(cfg, self.to_save.md.dt);

        self.volatile.md_local.run = None;
        self.volatile.thread_receivers.xtb_md = None;
        self.volatile.thread_receivers.orca_md = None;
        self.volatile.md_local.launching = false;
        self.volatile.md_local.mol_dynamics = None;
        self.volatile.md_local.draw_md_mols = false;
        #[cfg(feature = "sonification")]
        {
            self.volatile.playing_audio = None;
        }
        self.refresh_force_fields();
        self.force_fields.dirty = true;

        Ok(())
    }

    /// Called before drawing and after background loads. The same path handles
    /// every molecule source, copies, and topology edits.
    pub fn refresh_force_fields(&mut self) -> bool {
        self.force_fields.poll_opls();
        self.force_fields.poll_gfnff();
        let recalculate_charges = std::mem::take(&mut self.force_fields.recalculate_charges);
        let mut changed = std::mem::take(&mut self.force_fields.dirty);
        for (i, mol) in self.peptides.iter_mut().enumerate() {
            changed |= self.force_fields.assign(
                (MolType::Peptide as u8, i),
                &mut mol.common,
                FfMolType::Peptide,
                mol.residues.iter().map(|r| r.to_generic()).collect(),
                &self.ff_param_set,
                &mut self.mol_specific_params,
                recalculate_charges,
            );
        }
        for (i, mol) in self.ligands.iter_mut().enumerate() {
            if self.force_fields.assign(
                (MolType::Ligand as u8, i),
                &mut mol.common,
                FfMolType::SmallOrganic,
                Vec::new(),
                &self.ff_param_set,
                &mut self.mol_specific_params,
                recalculate_charges,
            ) {
                mol.conformer = None;
                mol.ff_params_loaded = mol
                    .common
                    .atoms
                    .iter()
                    .all(|a| a.force_field_type.is_some() && a.partial_charge.is_some());
                mol.frcmod_loaded = self
                    .mol_specific_params
                    .keys()
                    .any(|key| key.eq_ignore_ascii_case(&mol.common.ident));
                changed = true;
            }
        }
        for (i, mol) in self.lipids.iter_mut().enumerate() {
            changed |= self.force_fields.assign(
                (MolType::Lipid as u8, i),
                &mut mol.common,
                FfMolType::Lipid,
                mol.residues.iter().map(|r| r.to_generic()).collect(),
                &self.ff_param_set,
                &mut self.mol_specific_params,
                recalculate_charges,
            );
        }
        for (i, mol) in self.nucleic_acids.iter_mut().enumerate() {
            let kind = match mol.na_type {
                NucleicAcidType::Dna => FfMolType::Dna,
                NucleicAcidType::Rna => FfMolType::Rna,
            };
            changed |= self.force_fields.assign(
                (MolType::NucleicAcid as u8, i),
                &mut mol.common,
                kind,
                mol.residues.iter().map(|r| r.to_generic()).collect(),
                &self.ff_param_set,
                &mut self.mol_specific_params,
                recalculate_charges,
            );
        }
        self.force_fields.assignments.retain(|&(kind, i), _| {
            let count = if kind == MolType::Peptide as u8 {
                self.peptides.len()
            } else if kind == MolType::Ligand as u8 {
                self.ligands.len()
            } else if kind == MolType::Lipid as u8 {
                self.lipids.len()
            } else {
                self.nucleic_acids.len()
            };
            i < count
        });
        let assignments = &self.force_fields.assignments;
        self.force_fields.amber.retain(|&(category, topology), _| {
            assignments
                .iter()
                .any(|(&(kind, _), a)| kind == category && a.topology == topology)
        });

        changed
    }
}

/// xTB's build runs GFN-FF and GFN2-xTB; g-xTB's runs g-xTB.
pub(crate) fn xtb_tool(method: XtbMethod) -> Tool {
    match method {
        XtbMethod::Gxtb => Tool::Gxtb,
        _ => Tool::Xtb,
    }
}

/// Shared by the sidebar and the MD panel, so the two cannot diverge. `compact` shows only the
/// combobox, as the rest is too wide for the sidebar. `md_only` limits failures shown to molecules
/// selected for MD.
pub fn selector(state: &mut State, ui: &mut Ui, id: &str, compact: bool, md_only: bool) {
    let mut family = state.force_fields.family;
    ComboBox::from_id_salt(id)
        .selected_text(family_name(family))
        .show_ui(ui, |ui| {
            for value in [
                ForceFieldFamily::Amber,
                // Commented out: Charmm currently requires manually-loaded force fields, and I haven't tested it. The
                // others work in a simple manner.
                // ForceFieldFamily::Charmm36,
                ForceFieldFamily::Opls,
                ForceFieldFamily::Gfnn,
                ForceFieldFamily::GfnffNative,
                ForceFieldFamily::Gfn2,
                ForceFieldFamily::Gfn2Native,
                ForceFieldFamily::Gxtb,
                ForceFieldFamily::GxtbNative,
                ForceFieldFamily::OrcaSurff,
            ] {
                ui.selectable_value(&mut family, value, family_name(value));
            }
        })
        .response
        .on_hover_text(
            "Assign this force field's atom types and charges to open and newly loaded molecules. \
             Also updates MD defaults. Unsupported molecules are left unparameterized. \
             GFN2-xTB and g-xTB are tight-binding methods, run as MD potentials: far costlier than GFN-FF. \
             SURFF is ORCA 7's universal force field; it runs MD in ORCA only.",
        );
    if family != state.force_fields.family {
        if let Err(e) = state.select_force_field(family) {
            handle_err(&mut state.ui, format!("Unable to select force field: {e}"));
        }
        ui.request_repaint();
    }

    if compact {
        // Keep polling background jobs, as the progress indicators below do.
        if !state.force_fields.gfnff_jobs.is_empty() || !state.force_fields.opls_jobs.is_empty() {
            ui.request_repaint_after(std::time::Duration::from_millis(50));
        }

        return;
    }

    let errors: Vec<_> = state
        .ff_errors(md_only)
        .into_iter()
        .map(|(kind, mol, error)| (format!("{kind}: {}", mol.ident), error.to_owned()))
        .collect();
    let has_errors = !errors.is_empty();
    if has_errors {
        let scope = if md_only {
            "molecules selected for MD"
        } else {
            "open molecules"
        };
        let names: Vec<_> = errors.iter().map(|(name, _)| name.as_str()).collect();

        ui.menu_button(
            RichText::new(format!("{} unparameterized", errors.len())).color(Color32::YELLOW),
            |ui| {
                ui.set_max_width(440.);
                ui.strong(format!("Force field assignment failed for {scope}:"));
                for (name, error) in &errors {
                    ui.separator();
                    ui.label(RichText::new(name).strong().color(Color32::YELLOW));
                    ui.add(egui::Label::new(error).wrap().selectable(true));
                }
            },
        )
        .response
        .on_hover_text(format!(
            "Unparameterized {scope}: {}. Click for errors.",
            names.join(", ")
        ));
        if state.force_fields.family == ForceFieldFamily::Opls
            && ui.small_button("Retry").on_hover_text(
                "Retry failed LigParGen requests. An internet connection is needed for uncached ligands."
            ).clicked()
        {
            state.force_fields.retry_opls();
        }
    }
    let family = state.force_fields.family;
    if family.is_system_potential() && !state.force_fields.gfnff_jobs.is_empty() {
        let name = match family.xtb_method() {
            Some(method) => method.name(),
            None => "SURFF",
        };
        ui.spinner();
        ui.label(format!("Preparing {name}…"));
        abort_btn(state, ui);
        ui.request_repaint_after(std::time::Duration::from_millis(50));
    }
    if family.is_system_potential() && has_errors && ui.small_button("Retry").clicked() {
        state.force_fields.invalidate();
    }
    if !state.force_fields.opls_jobs.is_empty() {
        ui.spinner();
        ui.label(format!(
            "{} queued / parameterizing",
            state.force_fields.opls_jobs.len()
        ))
        .on_hover_text(
            "Generating OPLS ligand parameters with LigParGen and caching results locally. \
             The public service allows five submissions per ten minutes; further requests \
             wait automatically in the background. Cached molecules are available immediately.",
        );
        abort_btn(state, ui);
        ui.request_repaint_after(std::time::Duration::from_millis(50));
    }
}

/// Shown only while parameterization runs.
fn abort_btn(state: &mut State, ui: &mut Ui) {
    if ui
        .button(RichText::new("Abort").color(Color32::LIGHT_RED))
        .on_hover_text("Stop parameterizing. Affected molecules are left unparameterized; Retry restarts them.")
        .clicked()
    {
        state.force_fields.abort();
    }
}
