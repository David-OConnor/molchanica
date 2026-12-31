//! Reaction-specific surroundings and placement guides.

use std::hash::{DefaultHasher, Hash, Hasher};

use egui::{Button, RichText, Ui};
use graphics::{EngineUpdates, Scene};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{MolType, common::MoleculeCommon};
use na_seq::Element;

use super::{Window, complex::protein_atom, hetero};
use crate::{
    mol_manip,
    mol_placement::{
        self,
        pocket::{self, Environment, usable},
    },
    state::State,
    ui::{
        COLOR_ACTION,
        popup::sterics::{self, Panel},
    },
    util::RedrawFlags,
};

impl Window {
    fn environment(&self, state: &State) -> Result<Environment, String> {
        self.mols(state)?;
        let p = &state.peptides[self.protein];
        if p.common.atoms.len() != p.common.atom_posits.len() {
            return Err("Check the protein coordinates.".into());
        }

        let mut field = Environment::default();
        let visible = hetero::indices(p, &self.settings);
        let mut protein = false;
        field.add(
            (MolType::Peptide, self.protein),
            &p.common,
            visible.inspect(|&i| {
                let atom = &p.common.atoms[i];
                protein |= protein_atom(p, atom) && atom.element != Element::Hydrogen;
            }),
        )?;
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

            self.settings.included_hetero.hash(&mut hash);

            for m in std::iter::once(&p.common).chain(
                self.ligands
                    .iter()
                    .filter_map(|&i| state.ligands.get(i).map(|l| &l.common)),
            ) {
                sterics::hash_molecule(m, &mut hash);
            }
        }

        hash.finish()
    }

    fn screen(&self, state: &State) -> Result<Panel, String> {
        let mut field = self.environment(state)?;
        let mut panel = Panel::default();
        let label = |(kind, i): (MolType, usize), index: usize| {
            if kind == MolType::Peptide {
                return sterics::protein_label(&state.peptides[i], index);
            }

            let slot = self.ligands.iter().position(|&j| j == i).unwrap();
            let a = &state.ligands[i].common.atoms[index];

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
            if !report.near_protein {
                panel.distant.push(slot + 1);
            }

            let source = (MolType::Ligand, i);
            panel.add_report(source, &report, label);
            field.add(source, m, 0..m.atoms.len())?;
        }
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
                .on_hover_text(format!(
                    "Check all reactants against each other and visible QM/MM surroundings. {}",
                    sterics::THRESHOLDS
                ))
                .clicked()
            {
                self.check_clashes(state, true);
            }

            let ready = sterics::can_edit(state) && self.placement.pairs.ready();
            if ui.add_enabled(ready, Button::new(RichText::new("Arrange in pocket").color(COLOR_ACTION)))
                .on_hover_text("Fit the selected ligand using the chosen reference, nearby excluded templates, or the current pocket. Adjust its pose and flexible bonds. The protein and other reactants stay fixed. Undo restores the pose.")
                .on_disabled_hover_text("Complete any atom pairs, pause MD and return to the main molecular view.")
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
            let fit = self.placement.pairs.place(ligand, m, None)?;

            return Ok((fit.positions, t.label.clone(), false));
        }

        let selected = target.and_then(|t| t.residue);
        let mut marked = Vec::new();
        let mut templates = Vec::new();
        let mut visible = vec![false; p.common.atoms.len()];
        for i in hetero::indices(p, &self.settings) {
            let atom = &p.common.atoms[i];
            let Some(r) = atom.residue else { continue };

            visible[i] = true;
            if protein_atom(p, atom)
                && p.residues[r].active_site
                && atom.element != Element::Hydrogen
            {
                marked.push(p.common.atom_posits[i]);
            }
        }

        if let Some(r) = selected
            && p.residues
                .get(r)
                .is_some_and(|res| res.atoms.iter().any(|&i| visible[i]))
        {
            return Err(
                "The bound reference is still in QM/MM. Omit it first if the ligand replaces it."
                    .into(),
            );
        }

        if self.placement.pairs.enabled {
            let t = target.ok_or("Choose a reference for the atom pairs.")?;
            let (m, subset) = t.resolve(state)?;
            let fit = self.placement.pairs.place(ligand, m.common(), subset)?;

            return Ok((fit.positions, t.label.clone(), false));
        }

        let focus = if nearby {
            ligand.atom_posits.as_slice()
        } else {
            &marked
        };
        for r in p.ligand_residues() {
            let res = &p.residues[r];
            if res.atoms.iter().any(|&i| visible[i]) {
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
                let m = &state.ligands[i].common;
                field.add((MolType::Ligand, i), m, 0..m.atoms.len())?;
            }
        }

        let m = &state.ligands[index].common;
        pocket::validate_mobile(m)?;

        let old = field.check(m, &m.atom_posits);
        if old.total == 0 && old.in_contact && self.placement.target.is_none() {
            return Ok(format!(
                "Ligand {} is already near the protein and clear of clashes. Pose unchanged.",
                slot + 1
            ));
        }

        let (guide, source, explore) = self.arrangement_guide(state, m, old.in_contact)?;
        let guide = pocket::Guide::Pocket {
            positions: &guide,
            explore,
        };
        let (positions, new) = field.arrange(m, &old, guide, &self.placement.pairs.restraints())?;
        sterics::apply_pose(
            state,
            scene,
            redraw,
            updates,
            (MolType::Ligand, index),
            positions,
            "Arrange in pocket",
        )?;

        self.placement.placed = true;
        self.placement.pairs.dismiss_preview();
        self.seed = None;
        self.use_reference = false;
        self.comparison = None;
        self.message.clear();
        self.check_clashes(state, true);

        Ok(format!(
            "Ligand {} · {source} · {} Undo restores the previous pose.",
            slot + 1,
            sterics::change_summary(old.total, new.total)
        ))
    }
}
