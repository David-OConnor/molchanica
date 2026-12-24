//! Pocket-only steric checks and undoable placement.

use std::hash::{DefaultHasher, Hash, Hasher};

use egui::{Button, RichText, Ui};
use graphics::{EngineUpdates, Scene};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{MolType, common::MoleculeCommon, peptide::MoleculePeptide};
use na_seq::{AaIdent, Element};

use super::{Window, complex::protein_atom};
use crate::{
    cam,
    edit_history::Operation,
    mol_manip::{self, ManipMode, ManipTarget, Pose},
    mol_placement::{
        self,
        pocket::{self, Environment, Fixed, Partner},
    },
    quantum_chem::orca::qmmm,
    selection::expression::atom_name,
    state::{OperatingMode, State},
    ui::{COLOR_ACTION, COLOR_ACTIVE, COLOR_AMBER},
    util::RedrawFlags,
};

/// Caches steric clashes and placement feedback for the current pocket geometry.
#[derive(Default)]
pub(super) struct Panel {
    key: Option<u64>,
    total: usize,
    pairs: Vec<(String, String, f64, f64)>,
    distant: Vec<usize>,
    note: String,
    error: String,
    expanded: bool,
}

impl Panel {
    pub(super) fn summary(&self, ui: &mut Ui) {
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
            let noun = if self.total == 1 { "clash" } else { "clashes" };
            ui.colored_label(
                COLOR_AMBER,
                format!(
                    "{} steric {noun}. Review placement before running.",
                    self.total
                ),
            );
        } else if self.distant.is_empty() {
            ui.colored_label(COLOR_ACTIVE, "No intermolecular steric clashes detected.");
        }
    }

    fn show(&mut self, ui: &mut Ui) {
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
        if !self.expanded {
            return;
        }

        egui::Grid::new("pocket_clashes")
            .striped(true)
            .show(ui, |ui| {
                for title in ["Reactant atom", "Clashes with", "Distance", "Overlap"] {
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

fn label(p: &MoleculePeptide, index: usize) -> String {
    let a = &p.common.atoms[index];
    let name = atom_name(a);
    let Some(r) = a.residue.and_then(|i| p.residues.get(i)) else {
        return format!("{}{}", a.element.to_letter(), a.serial_number);
    };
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

fn add_ligand(field: &mut Environment, mol: &MoleculeCommon, slot: usize) {
    for (i, a) in mol.atoms.iter().enumerate() {
        field.add(Fixed {
            position: mol.atom_posits[i],
            element: a.element,
            partner: Partner::Ligand(slot, i),
        });
    }
}

fn usable(point: Vec3) -> bool {
    point.magnitude_squared() < 1e16
}

impl Window {
    fn environment(&self, state: &State) -> Result<Environment, String> {
        self.mols(state)?;
        let p = &state.peptides[self.protein];
        if p.common.atoms.len() != p.common.atom_posits.len() {
            return Err("Check the protein coordinates.".into());
        }

        let mut field = Environment::default();
        let mut protein = false;
        for i in qmmm::visible_indices(&p.common, Some(p)) {
            let atom = &p.common.atoms[i];
            if atom.residue.is_some_and(|r| self.placement.omits(r)) {
                continue;
            }

            let Some(&position) = p.common.atom_posits.get(i).filter(|&&v| usable(v)) else {
                return Err("Check the protein coordinates.".into());
            };
            protein |= protein_atom(p, atom) && atom.element != Element::Hydrogen;
            field.add(Fixed {
                position,
                element: atom.element,
                partner: if atom.hetero {
                    Partner::Hetero(i)
                } else {
                    Partner::Protein(i)
                },
            });
        }
        if !protein {
            return Err("Show a protein chain with 3D coordinates.".into());
        }
        for &i in &self.ligands {
            let m = &state.ligands[i].common;
            if m.atoms.iter().all(|a| a.element == Element::Hydrogen)
                || !m.atom_posits.iter().copied().all(usable)
            {
                return Err("Each reactant needs a 3D pose with heavy atoms.".into());
            }
        }

        Ok(field)
    }

    fn pose_key(&self, state: &State) -> u64 {
        let mut hash = DefaultHasher::new();
        self.protein.hash(&mut hash);
        self.ligands.hash(&mut hash);
        if let Some(p) = state.peptides.get(self.protein) {
            for c in &p.chains {
                c.visible.hash(&mut hash);
            }
            for t in &self.placement.omitted {
                t.residue.hash(&mut hash);
            }
            for m in std::iter::once(&p.common).chain(
                self.ligands
                    .iter()
                    .filter_map(|&i| state.ligands.get(i).map(|l| &l.common)),
            ) {
                m.ident.hash(&mut hash);
                m.is_2d.hash(&mut hash);
                m.atoms.len().hash(&mut hash);
                m.atom_posits.len().hash(&mut hash);
                for (a, v) in m.atoms.iter().zip(&m.atom_posits) {
                    a.element.hash(&mut hash);
                    a.serial_number.hash(&mut hash);
                    a.chain.hash(&mut hash);
                    a.residue.hash(&mut hash);
                    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()].hash(&mut hash);
                }
            }
        }

        hash.finish()
    }

    fn screen(&self, state: &State) -> Result<Panel, String> {
        let mut field = self.environment(state)?;
        let p = &state.peptides[self.protein];
        let mut panel = Panel::default();
        let atom = |slot: usize, index: usize| {
            let a = &state.ligands[self.ligands[slot]].common.atoms[index];
            format!(
                "{} · {}{}",
                slot + 1,
                a.element.to_letter(),
                a.serial_number
            )
        };

        // Add each reactant after screening it, counting each pair just once.
        for (slot, &i) in self.ligands.iter().enumerate() {
            let m = &state.ligands[i].common;
            let report = field.check(m, &m.atom_posits);
            panel.total += report.total;
            if !report.near_protein {
                panel.distant.push(slot + 1);
            }
            for pair in report.worst {
                let partner = match pair.partner {
                    Partner::Protein(index) | Partner::Hetero(index) => label(p, index),
                    Partner::Ligand(j, index) => atom(j, index),
                };
                panel.pairs.push((
                    atom(slot, pair.mobile),
                    partner,
                    pair.distance,
                    pair.overlap,
                ));
            }
            add_ligand(&mut field, m, slot);
        }
        panel.pairs.sort_by(|a, b| b.3.total_cmp(&a.3));
        panel.pairs.truncate(12);
        panel.key = Some(self.pose_key(state));

        Ok(panel)
    }

    pub(super) fn check_clashes(&mut self, state: &State, expand: bool) {
        self.sterics = match self.screen(state) {
            Ok(mut panel) => {
                panel.expanded = expand;
                panel
            }
            Err(error) => Panel {
                key: Some(self.pose_key(state)),
                error,
                ..Default::default()
            },
        };
    }

    pub(super) fn steric_controls(
        &mut self,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        redraw: &mut RedrawFlags,
        ui: &mut Ui,
    ) {
        if self.sterics.key != Some(self.pose_key(state)) {
            self.check_clashes(state, self.sterics.expanded);
        }

        ui.horizontal_wrapped(|ui| {
            if ui.button("Check for steric clashes")
                .on_hover_text("Check all reactants against each other and visible QM/MM surroundings. Flags van der Waals overlaps over 0.8 Å, or 1.2 Å for H with N, O or S.")
                .clicked()
            {
                self.check_clashes(state, true);
            }

            let ready = state.volatile.operating_mode == OperatingMode::Primary
                && !state.volatile.md_local.running() && !state.volatile.md_local.draw_md_mols;
            if ui.add_enabled(ready, Button::new(RichText::new("Arrange in pocket").color(COLOR_ACTION)))
                .on_hover_text("Fit the selected ligand using the chosen reference, nearby excluded templates, or the current pocket. Adjust its pose and flexible bonds. The protein and other reactants stay fixed. Undo restores the pose.")
                .on_disabled_hover_text("Pause MD and return to the main molecular view.")
                .clicked()
            {
                mol_manip::end_transform(state, scene, false, redraw, updates);
                self.check_clashes(state, true);
                if self.sterics.error.is_empty() {
                    match self.arrange_ligand(state, scene, updates, redraw) {
                        Ok(note) => self.sterics.note = note,
                        Err(error) => self.sterics.error = error,
                    }
                }
            }
        });
        self.sterics.show(ui);
    }

    fn arrangement_guide(
        &self,
        state: &State,
        ligand: &MoleculeCommon,
        nearby: bool,
    ) -> Result<(Vec<Vec3>, String, bool), String> {
        let p = &state.peptides[self.protein];
        let target = self.placement.target.as_ref();
        if let Some(t) = target
            && t.residue.is_none()
        {
            let (reference, _) = t.resolve(state)?;
            let m = reference.common();
            if m.is_2d || !m.atom_posits.iter().copied().all(usable) {
                return Err("Choose a 3D reference in the pocket.".into());
            }
            let fit = mol_placement::place(ligand, m, None)?;

            return Ok((fit.positions, t.label.clone(), false));
        }

        let selected = target.and_then(|t| t.residue);
        let mut marked = Vec::new();
        let mut templates = Vec::new();
        let mut visible = vec![false; p.common.atoms.len()];
        for i in qmmm::visible_indices(&p.common, Some(p)) {
            let atom = &p.common.atoms[i];
            let Some(r) = atom.residue else { continue };
            visible[i] = !self.placement.omits(r);
            if visible[i]
                && protein_atom(p, atom)
                && p.residues[r].active_site
                && atom.element != Element::Hydrogen
            {
                marked.push(p.common.atom_posits[i]);
            }
        }

        let focus = if nearby {
            ligand.atom_posits.as_slice()
        } else {
            &marked
        };
        for r in p.ligand_residues() {
            let res = &p.residues[r];
            if res.atoms.iter().any(|&i| visible[i]) {
                if selected == Some(r) {
                    return Err("The bound reference is still in QM/MM. Omit it first if the ligand replaces it.".into());
                }
                continue;
            }

            let atoms: Vec<_> = res
                .atoms
                .iter()
                .filter_map(|&i| {
                    let el = p.common.atoms[i].element;

                    (el != Element::Hydrogen).then(|| (el, p.common.atom_posits[i]))
                })
                .collect();
            if atoms.len() < 3 || atoms.len() > 64 || atoms.iter().any(|a| !usable(a.1)) {
                continue;
            }

            let distance = atoms
                .iter()
                .flat_map(|a| focus.iter().map(move |&v| (v - a.1).magnitude_squared()))
                .fold(f64::INFINITY, f64::min);
            if selected.is_some() || distance <= 25. {
                let chain = p.common.atoms[res.atoms[0]]
                    .chain
                    .and_then(|c| p.chains.get(c))
                    .map_or("?", |c| c.id.as_str());
                let label = format!("{chain}:{} {}", res.res_type, res.serial_number);
                templates.push((r, distance, atoms, label));
            }
        }
        templates.sort_by(|a, b| a.1.total_cmp(&b.1));

        // A substrate can span two adjacent product sites. Require an element and graph match.
        for (r, _, atoms, name) in templates
            .iter()
            .filter(|t| selected.is_none_or(|s| s == t.0))
            .take(6)
        {
            if let Some(fit) = pocket::reference_fit(ligand, atoms) {
                return Ok((fit, name.clone(), false));
            }

            for (other, _, part, other_name) in &templates {
                if r == other
                    || !atoms
                        .iter()
                        .any(|a| part.iter().any(|b| (a.1 - b.1).magnitude_squared() < 20.25))
                {
                    continue;
                }
                let combined: Vec<_> = atoms.iter().chain(part).copied().collect();
                if let Some(fit) = pocket::reference_fit(ligand, &combined) {
                    return Ok((fit, format!("{name} + {other_name}"), false));
                }
            }
        }

        if let Some(r) = selected {
            let res = p.residues.get(r).ok_or("Choose the reference again.")?;
            let fit = mol_placement::place(ligand, &p.common, Some(&res.atoms))?;

            return Ok((
                fit.positions,
                format!("{} {}", res.res_type, res.serial_number),
                false,
            ));
        }

        if nearby {
            return Ok((ligand.atom_posits.clone(), "current pose".into(), true));
        }
        if marked.is_empty() {
            return Err(
                "Choose a bound reference or mark active-site residues to locate the pocket."
                    .into(),
            );
        }

        let center = marked.iter().fold(Vec3::new_zero(), |sum, &p| sum + p) / marked.len() as f64;

        Ok((
            pocket::recenter(ligand, center),
            "marked residues".into(),
            true,
        ))
    }

    fn arrange_ligand(
        &mut self,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        redraw: &mut RedrawFlags,
    ) -> Result<String, String> {
        let slot = self.placement.slot;
        let index = *self.ligands.get(slot).ok_or("Choose a ligand.")?;
        let mut field = self.environment(state)?;
        for (j, &i) in self.ligands.iter().enumerate() {
            if j != slot {
                add_ligand(&mut field, &state.ligands[i].common, j);
            }
        }

        let m = &state.ligands[index].common;
        if m.atoms.len() > 256
            || m.adjacency_list.len() != m.atoms.len()
            || m.adjacency_list
                .iter()
                .flatten()
                .any(|&i| i >= m.atoms.len())
            || m.bonds
                .iter()
                .any(|b| b.atom_0 >= m.atoms.len() || b.atom_1 >= m.atoms.len())
        {
            return Err("Choose a bonded 3D ligand with at most 256 atoms.".into());
        }
        let old = field.check(m, &m.atom_posits);
        if old.total == 0 && old.in_contact && self.placement.target.is_none() {
            return Ok(format!(
                "Ligand {} is already near the protein and clear of clashes. Pose unchanged.",
                slot + 1
            ));
        }

        let (guide, source, explore) = self.arrangement_guide(state, m, old.in_contact)?;
        let positions = pocket::arrange(
            m,
            &field,
            &guide,
            explore && (!old.in_contact || old.total >= 4),
        )?;
        let new = field.check(m, &positions);
        if !new.in_contact {
            return Err("The proposed pose is outside the pocket. Choose a closer reference. Pose unchanged.".into());
        }
        if new.total > 0 && (!old.in_contact || new.total >= old.total || new.cost >= old.cost) {
            return Err(
                "No improvement found. Try a different reference or orientation. Pose unchanged."
                    .into(),
            );
        }

        let mode = ManipMode::Move(ManipTarget::Mol(MolType::Ligand, index));
        let before = Pose::capture(state, mode).ok_or("Cannot record the starting pose.")?;
        let previous = std::mem::replace(&mut state.ligands[index].common.atom_posits, positions);
        let Some(after) = Pose::capture(state, mode) else {
            state.ligands[index].common.atom_posits = previous;
            return Err("Unable to record the proposed pose.".into());
        };

        state.volatile.history.push(Operation::Pose {
            before,
            after,
            label: "Arrange in pocket",
        });
        redraw.set(MolType::Ligand);
        state.to_save.save_flag = true;
        cam::frame_mol(state, scene, (MolType::Ligand, index), updates);
        cam::set_fog(state, &mut scene.camera);
        self.placement.placed = true;
        self.seed = None;
        self.use_reference = false;
        self.comparison = None;
        self.message.clear();
        self.check_clashes(state, true);

        Ok(format!(
            "Ligand {} · {source} · {} → {} clashes. Undo restores the previous pose.",
            slot + 1,
            old.total,
            new.total
        ))
    }
}
