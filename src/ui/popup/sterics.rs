//! Steric reports and undoable placement.

use std::hash::{DefaultHasher, Hash, Hasher};

use egui::{Button, Id, RichText, Ui};
use graphics::{EngineUpdates, Scene};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{
    AtomRole, MolGenericRef, MolType, common::MoleculeCommon, peptide::MoleculePeptide,
};
use na_seq::AaIdent;

use super::move_to::{Object, Target};
use crate::{
    cam,
    edit_history::Operation,
    mol_manip::{self, ManipMode, ManipTarget, Pose},
    mol_placement::pocket::{self, Environment, Report},
    quantum_chem::orca::qmmm,
    selection::expression::{atom_name, object_key, objects},
    state::{OperatingMode, State},
    ui::{COLOR_ACTION, COLOR_ACTIVE, COLOR_AMBER},
    util::RedrawFlags,
};

const TITLE: &str = "Steric clashes";
pub(super) const THRESHOLDS: &str =
    "Flags van der Waals overlaps over 0.8 Å, or 1.2 Å for H with N, O or S.";

#[derive(Debug, Default)]
pub(super) struct Panel {
    pub key: Option<u64>,
    pub total: usize,
    pub pairs: Vec<(String, String, f64, f64)>,
    pub distant: Vec<usize>,
    pub note: String,
    pub error: String,
    pub expanded: bool,
}

impl Panel {
    pub fn add_report(
        &mut self,
        source: Object,
        report: &Report,
        label: impl Fn(Object, usize) -> String,
    ) {
        self.total += report.total;
        for pair in &report.worst {
            self.pairs.push((
                label(source, pair.mobile),
                label(pair.object, pair.partner),
                pair.distance,
                pair.overlap,
            ));
        }

        self.pairs.sort_by(|a, b| b.3.total_cmp(&a.3));
        self.pairs.truncate(12);
    }

    pub fn summary(&self, ui: &mut Ui) {
        if !self.note.is_empty() {
            ui.label(&self.note);
        }
        if !self.error.is_empty() {
            ui.colored_label(COLOR_AMBER, &self.error);
        }

        if self.key.is_none() || (!self.error.is_empty() && self.total == 0) {
            return;
        }

        for &slot in &self.distant {
            ui.colored_label(
                COLOR_AMBER,
                format!("Ligand {slot} has no protein heavy atom within 8 Å. Check placement."),
            );
        }

        if self.total > 0 {
            ui.colored_label(
                COLOR_AMBER,
                format!("{} detected.", clash_count(self.total)),
            );
        } else if self.distant.is_empty() {
            ui.colored_label(COLOR_ACTIVE, "No intermolecular steric clashes detected.");
        }
    }

    pub fn show(&mut self, ui: &mut Ui) {
        self.summary(ui);
        if self.pairs.is_empty() {
            return;
        }

        let label = if self.expanded {
            "Hide atom pairs"
        } else {
            "Show worst atom pairs"
        };
        if ui.small_button(label).clicked() {
            self.expanded = !self.expanded;
        }

        if self.expanded {
            self.table(ui);
        }
    }

    fn table(&self, ui: &mut Ui) {
        egui::Grid::new("steric_clashes")
            .striped(true)
            .show(ui, |ui| {
                for title in ["Atom", "Clashes with", "Distance", "Overlap"] {
                    ui.strong(title);
                }
                ui.end_row();

                for (a, b, d, overlap) in &self.pairs {
                    ui.label(a);
                    ui.label(b);
                    ui.label(format!("{d:.2} Å"));
                    ui.label(format!("{overlap:.2} Å"));
                    ui.end_row();
                }
            });
        if self.total > self.pairs.len() {
            ui.weak(format!(
                "Showing the {} largest overlaps.",
                self.pairs.len()
            ));
        }
    }
}

fn clash_count(n: usize) -> String {
    let noun = if n == 1 { "clash" } else { "clashes" };

    format!("{n} steric {noun}")
}

pub(super) fn protein_label(p: &MoleculePeptide, index: usize) -> String {
    let a = &p.common.atoms[index];
    let Some(r) = a.residue.and_then(|i| p.residues.get(i)) else {
        return format!("{}{}", a.element.to_letter(), a.serial_number);
    };

    let mut name = atom_name(a);
    if name.is_empty() {
        name = a.element.to_letter().to_string();
    }

    let chain = a
        .chain
        .and_then(|i| p.chains.get(i))
        .map_or("?", |c| c.id.as_str());
    let code = match &r.res_type {
        bio_files::ResidueType::AminoAcid(aa) => aa.to_str(AaIdent::ThreeLetters),
        other => other.to_string(),
    };

    format!(
        "{chain}:{code}{} {name} #{}",
        r.serial_number, a.serial_number
    )
}

pub(super) fn hash_molecule(m: &MoleculeCommon, hash: &mut DefaultHasher) {
    m.ident.hash(hash);
    m.name.hash(hash);
    m.is_2d.hash(hash);
    m.atoms.len().hash(hash);
    m.atom_posits.len().hash(hash);
    for (a, v) in m.atoms.iter().zip(&m.atom_posits) {
        a.element.hash(hash);
        a.serial_number.hash(hash);
        a.chain.hash(hash);
        a.hetero.hash(hash);
        (a.role == Some(AtomRole::Water)).hash(hash);
        a.residue.hash(hash);
        [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()].hash(hash);
    }
}

pub(super) fn can_edit(state: &State) -> bool {
    state.volatile.operating_mode == OperatingMode::Primary
        && !state.volatile.md_local.running()
        && !state.volatile.md_local.draw_md_mols
}

pub(super) fn apply_pose(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    source: Object,
    positions: Vec<Vec3>,
    label: &'static str,
) -> Result<(), String> {
    let mode = ManipMode::Move(ManipTarget::Mol(source.0, source.1));
    let before = Pose::capture(state, mode).ok_or("Cannot record the starting pose.")?;
    let mut mol = state
        .get_mol_mut(source.0, source.1)
        .ok_or("The molecule was closed.")?;
    let previous = std::mem::replace(&mut mol.common_mut().atom_posits, positions);
    let Some(after) = Pose::capture(state, mode) else {
        if let Some(mut mol) = state.get_mol_mut(source.0, source.1) {
            mol.common_mut().atom_posits = previous;
        }

        return Err("Unable to record the proposed pose.".into());
    };

    state.volatile.history.push(Operation::Pose {
        before,
        after,
        label,
    });
    redraw.set(source.0);
    state.to_save.save_flag = true;
    cam::frame_mol(state, scene, source, updates);
    cam::set_fog(state, &mut scene.camera);

    Ok(())
}

pub(super) fn change_summary(old: usize, new: usize) -> String {
    if old == 0 {
        return "No clashes before or after placement.".into();
    }

    format!("{} reduced to {new}.", clash_count(old))
}

#[derive(Debug)]
pub(crate) struct Dialog {
    source: Object,
    source_key: String,
    reference: Option<Target>,
    restraints: pocket::Restraints,
    panel: Panel,
    before: Option<Panel>,
}

impl Dialog {
    fn new(source: Object, source_key: String, reference: Option<Target>) -> Self {
        Self {
            source,
            source_key,
            reference,
            restraints: Default::default(),
            panel: Panel {
                expanded: true,
                ..Default::default()
            },
            before: None,
        }
    }

    fn check(
        &mut self,
        state: &mut State,
        scene: &mut Scene,
        redraw: &mut RedrawFlags,
        updates: &mut EngineUpdates,
        resolve: bool,
    ) -> Result<(), String> {
        if resolve {
            mol_manip::end_transform(state, scene, false, redraw, updates);
        }

        let key = pose_key(state, self.source);
        if !resolve && self.panel.key == Some(key) {
            return Ok(());
        }

        // Object and residue indices can be reused after deletion.
        if self.panel.key.is_some()
            && self
                .reference
                .as_ref()
                .is_some_and(|t| !t.is_current(state))
        {
            self.reference = None;
        }

        self.before = None;
        self.panel = Panel {
            key: Some(key),
            expanded: resolve || self.panel.expanded,
            ..Default::default()
        };

        let mobile = state
            .get_mol(self.source.0, self.source.1)
            .ok_or("Choose a molecule.")?;
        let m = mobile.common();
        if m.is_2d
            || m.atoms.is_empty()
            || m.atom_posits.len() != m.atoms.len()
            || !m.atom_posits.iter().copied().all(pocket::usable)
        {
            return Err("Choose a molecule with complete 3D coordinates.".into());
        }

        let field = environment(state, self.source, self.reference.as_ref())?;
        let label = |object, index| atom_label(state, self.source, object, index);
        let old = field.check(m, &m.atom_posits);
        self.panel.add_report(self.source, &old, label);
        if !resolve || old.total == 0 {
            return Ok(());
        }

        pocket::validate_mobile(m)?;
        let (positions, new) = field.arrange(m, &old, pocket::Guide::Current, &self.restraints)?;
        let mut panel = Panel {
            note: format!(
                "{} Undo restores the previous pose.",
                change_summary(old.total, new.total)
            ),
            expanded: true,
            ..Default::default()
        };
        panel.add_report(self.source, &new, label);

        apply_pose(
            state,
            scene,
            redraw,
            updates,
            self.source,
            positions,
            "Resolve steric clashes",
        )?;
        panel.key = Some(pose_key(state, self.source));
        self.before = Some(std::mem::replace(&mut self.panel, panel));

        Ok(())
    }
}

fn atom_label(state: &State, source: Object, object: Object, index: usize) -> String {
    let mol = state.get_mol(object.0, object.1).unwrap();
    let atom = &mol.common().atoms[index];
    let name = match mol {
        MolGenericRef::Peptide(p) => protein_label(p, index),
        _ => format!("{}{}", atom.element.to_letter(), atom.serial_number),
    };

    if object == source {
        return name;
    }

    format!("{} · {name}", mol.name())
}

fn surroundings(
    state: &State,
    source: Object,
) -> impl Iterator<Item = (Object, MolGenericRef<'_>)> {
    let vis = &state.ui.visibility;

    objects(state)
        .into_iter()
        .filter_map(move |(kind, i, mol)| {
            let hidden = match kind {
                MolType::Ligand => vis.hide_ligand,
                MolType::NucleicAcid => vis.hide_nucleic_acids,
                MolType::Lipid => vis.hide_lipids,
                MolType::Pocket => vis.hide_pockets,
                _ => false,
            };
            let m = mol.common();

            ((kind, i) != source && !hidden && m.visible() && !m.is_2d).then_some(((kind, i), mol))
        })
}

fn pose_key(state: &State, source: Object) -> u64 {
    let mut hash = DefaultHasher::new();
    let vis = &state.ui.visibility;
    (vis.hide_protein, vis.hide_hetero, vis.hide_water).hash(&mut hash);
    if let Some(mobile) = state.get_mol(source.0, source.1) {
        hash_molecule(mobile.common(), &mut hash);
    }

    for ((kind, i), mol) in surroundings(state, source) {
        (kind as u8, i).hash(&mut hash);
        hash_molecule(mol.common(), &mut hash);
        if let MolGenericRef::Peptide(p) = mol {
            for c in &p.chains {
                c.visible.hash(&mut hash);
            }
            for r in &p.hidden_residues {
                r.hash(&mut hash);
            }
        }
    }

    hash.finish()
}

fn environment(
    state: &State,
    source: Object,
    reference: Option<&Target>,
) -> Result<Environment, String> {
    let mut field = Environment::default();
    let vis = &state.ui.visibility;
    for (object, mol) in surroundings(state, source) {
        let omitted = match reference.filter(|t| t.object == object) {
            Some(t) => match t.resolve(state)?.1 {
                Some(indices) => indices,
                None => continue,
            },
            None => &[],
        };

        let peptide = match &mol {
            MolGenericRef::Peptide(p) => Some(*p),
            _ => None,
        };
        let m = mol.common();
        let visible = qmmm::visible_indices(m, peptide).filter(|&i| {
            if omitted.contains(&i) {
                return false;
            }

            let Some(p) = peptide else {
                return true;
            };

            let atom = &m.atoms[i];
            let hidden = if atom.role == Some(AtomRole::Water) {
                vis.hide_water
            } else if atom.hetero {
                vis.hide_hetero
            } else {
                vis.hide_protein
            };

            !hidden && !p.atom_hidden(i)
        });
        field.add(object, m, visible)?;
    }

    Ok(field)
}

pub(super) fn button(state: &mut State, source: Object, ui: &mut Ui) {
    if ui
        .button(TITLE)
        .on_hover_text("Check this molecule against visible 3D surroundings, including hydrogens.")
        .clicked()
        && let Some(mol) = state.active_mol()
    {
        state.ui.popup.sterics = Some(Dialog::new(source, object_key(&mol), None));
        state.ui.popup.focus_window = Some(Id::unique(TITLE));
    }
}

pub(super) fn after_move(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    source: Object,
    target: &Target,
    restraints: pocket::Restraints,
) {
    let Some(mol) = state.active_mol() else {
        return;
    };

    let mut dialog = Dialog::new(source, object_key(&mol), Some(target.clone()));
    dialog.restraints = restraints;
    if let Err(error) = dialog.check(state, scene, redraw, updates, true) {
        dialog.panel.error = error;
    }

    state.ui.popup.sterics = Some(dialog);
    state.ui.popup.focus_window = Some(Id::unique(TITLE));
}

pub(super) fn show(
    state: &mut State,
    scene: &mut Scene,
    ui: &Ui,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
) {
    let Some(mut dialog) = state.ui.popup.sterics.take() else {
        return;
    };

    let Some(mobile) = state.active_mol() else {
        return;
    };

    if state.volatile.active_mol != Some(dialog.source)
        || object_key(&mobile) != dialog.source_key
        || state.volatile.operating_mode != OperatingMode::Primary
    {
        return;
    }

    let name = mobile.name().into_owned();
    let open = super::show_popup(
        super::popup(TITLE).default_width(480.).vscroll(true),
        ui.ctx(),
        |ui| {
            ui.strong(name);
            ui.weak("Checks visible 3D molecules and chains, including hydrogens.")
                .on_hover_text(THRESHOLDS);

            if let Err(error) = dialog.check(state, scene, redraw, updates, false) {
                dialog.panel.error = error;
            }

            if let Some(t) = &dialog.reference {
                ui.label(format!("Excluded fitting reference · {}", t.label));
            }

            if !dialog.restraints.fixed.is_empty() {
                ui.label(format!(
                    "Keeping {} fitted atoms fixed.",
                    dialog.restraints.fixed.len()
                ));
            }

            let ready = can_edit(state) && dialog.panel.total > 0;
            if ui
                .add_enabled(
                    ready,
                    Button::new(RichText::new("Resolve").color(COLOR_ACTION)),
                )
                .on_hover_text(
                    "Adjust this molecule's pose and flexible bonds. Keep the surroundings fixed.",
                )
                .on_disabled_hover_text("Requires clashes in the main molecule view and paused MD.")
                .clicked()
                && let Err(error) = dialog.check(state, scene, redraw, updates, true)
            {
                dialog.panel.error = error;
            }

            dialog.panel.show(ui);
            if let Some(before) = &dialog.before {
                ui.separator();
                ui.strong("Before resolution");
                ui.push_id("before", |ui| before.table(ui));
            }
        },
    );

    if open {
        state.ui.popup.sterics = Some(dialog);
    }
}
