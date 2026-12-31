//! Live project properties and scene selection.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
    io,
};

use egui::{ComboBox, Context, Label, ScrollArea, Sense, TextEdit, Ui};
use egui_extras::{Column, TableBuilder};
use graphics::{EngineUpdates, EntityUpdate, Scene};
use mol_defs::molecules::{MolGenericRef, MolType, common::MolVisibility};

use crate::{
    cam::move_cam_to_mol_front,
    md::{runs, trajectory::view_traj},
    project::experiment::{self, Kind, Run},
    quantum_chem::runs::MolTarget,
    selection::{Selection, expression},
    state::{OperatingMode, State},
    util::{RedrawFlags, handle_err},
};

#[derive(Default)]
pub(crate) struct Table {
    pub open: bool,
    query: String,
    filter: String,
    sort: String,
    descending: bool,
    hidden: BTreeSet<String>,
    result: Option<usize>,
}

type Molecule = (MolType, usize);

#[derive(Clone, Copy)]
enum Entry {
    Molecule(Molecule),
    Pose(usize, usize),
    Run(usize),
    Geometry(usize),
    Visibility(Molecule),
    Trajectory(usize),
    Wavefunction(usize),
    Volume(usize),
    Density(usize),
}

struct Row {
    entry: Entry,
    selected: bool,
    cells: BTreeMap<String, String>,
}

impl Row {
    fn new(entry: Entry, selected: bool, name: String, kind: &str) -> Self {
        let cells = BTreeMap::from([("Name".into(), name), ("Type".into(), kind.into())]);

        Self {
            entry,
            selected,
            cells,
        }
    }

    fn add(&mut self, key: &str, value: impl ToString) {
        self.cells.insert(key.into(), value.to_string());
    }

    fn cell(&self, key: &str) -> &str {
        self.cells.get(key).map_or("", String::as_str)
    }
}

fn rows(state: &State, result: Option<usize>) -> Vec<Row> {
    let mut rows = Vec::new();
    let poses = &state.ui.mol_picker.topologies.ligands;
    for (kind, i, mol) in expression::objects(state) {
        let id = (kind, i);
        let m = mol.common();
        let mut row = Row::new(
            Entry::Molecule(id),
            state.volatile.active_mol == Some(id),
            mol.name().into_owned(),
            &kind.to_string(),
        );
        row.add("ID", &m.ident);
        row.add("Atoms", m.atoms.len());
        row.add("Bonds", m.bonds.len());
        row.add("Mass (Da)", format!("{:.3}", m.atomic_weight()));
        row.add(
            "View",
            match m.visibility {
                MolVisibility::Visible => "Visible",
                MolVisibility::Dimmed => "Dimmed",
                MolVisibility::Hidden => "Hidden",
            },
        );
        if let Some(copies) = m.selected_for_md {
            row.add("MD copies", copies);
        }
        if let MolGenericRef::Small(ligand) = mol
            && let Some(c) = &ligand.characterization
        {
            row.add("TPSA (Å²)", format!("{:.2}", c.tpsa_ertl));
            row.add("Heavy atoms", c.num_heavy_atoms);
            if let Some(log_p) = c.log_p_qchem {
                row.add("LogP (QC)", log_p);
            }
            row.add("Rings", c.rings.len());
            row.add("Rotatable bonds", c.rotatable_bonds.len());
            row.add("HBD", c.h_bond_donor.len());
            row.add("HBA", c.h_bond_acceptor.len());
        }
        if !m.notes.is_empty() {
            row.add("Notes", &m.notes);
        }
        for (key, value) in &m.metadata {
            row.add(&format!("Metadata · {key}"), value);
        }

        rows.push(row);
    }

    for (i, set) in state.small_mol_topologies.iter().enumerate() {
        for (j, pose) in set.conformers().iter().enumerate() {
            if poses.contains_key(&(i, j)) {
                continue;
            }

            let mut row = Row::new(Entry::Pose(i, j), false, pose.name.clone(), "Conformer");
            row.add("Set", set.name.as_deref().unwrap_or("Conformers"));
            row.add("Heavy atoms", set.heavy_atoms().len());
            rows.push(row);
        }
    }

    for (i, run) in state.experiment.runs.iter().enumerate() {
        let mut row = Row::new(
            Entry::Run(i),
            result == Some(i),
            run.name.clone(),
            run.kind.label(),
        );
        row.add("Backend", run.backend_name());
        row.add("Version", run.version.as_deref().unwrap_or("Unknown"));
        row.add("Folder", run.directory.display());
        for (key, value) in &run.properties {
            let column = match key.as_str() {
                "energy_hartree" => "Energy (Eh)",
                "method" => "Method",
                "task" => "Task",
                _ => key,
            };
            row.cells
                .entry(column.into())
                .or_insert_with(|| value.clone());
        }

        rows.push(row);
    }
    for (i, t) in state.trajectories.iter().enumerate() {
        let mut row = Row::new(
            Entry::Trajectory(i),
            t.ui_active,
            t.display_name.clone(),
            "Trajectory",
        );
        row.add("Atoms", t.num_atoms);
        row.add("Frames", t.num_frames);
        row.add("Δt (ps)", t.dt);
        rows.push(row);
    }
    for (i, w) in state.wavefunctions.iter().enumerate() {
        rows.push(Row::new(
            Entry::Wavefunction(i),
            w.inspect,
            w.title(),
            "Wavefunction",
        ));
    }
    for (i, name) in state.volumes.titles().enumerate() {
        rows.push(Row::new(
            Entry::Volume(i),
            state.volumes.active == Some(i),
            name,
            "Volume",
        ));
    }
    for (i, map) in state.density_maps.items.iter().enumerate() {
        rows.push(Row::new(
            Entry::Density(i),
            state.density_maps.active == Some(i),
            map.name.clone(),
            "Density map",
        ));
    }

    rows
}

fn number(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|n| n.is_finite())
}

fn compare(a: &str, b: &str, descending: bool) -> Ordering {
    if a.is_empty() || b.is_empty() {
        return a.is_empty().cmp(&b.is_empty());
    }

    let order = match (number(a), number(b)) {
        (Some(x), Some(y)) => x.total_cmp(&y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        _ => a.to_lowercase().cmp(&b.to_lowercase()),
    };

    if descending { order.reverse() } else { order }
}

fn matches(value: &str, query: &str) -> bool {
    for op in [">=", "<=", ">", "<", "="] {
        if let Some(limit) = query.strip_prefix(op).and_then(number) {
            return number(value).is_some_and(|n| match op {
                ">=" => n >= limit,
                "<=" => n <= limit,
                ">" => n > limit,
                "<" => n < limit,
                _ => n == limit,
            });
        }
    }

    value.to_lowercase().contains(query)
}

impl Table {
    fn draw(&mut self, mut rows: Vec<Row>, ui: &mut Ui) -> Option<Entry> {
        let mut keys: BTreeSet<_> = rows
            .iter()
            .flat_map(|row| row.cells.keys().cloned())
            .collect();
        let mut columns = Vec::new();
        for key in [
            "Name",
            "Type",
            "View",
            "Backend",
            "Method",
            "Energy (Eh)",
            "Potential (kcal/mol)",
            "LogP (QC)",
            "Atoms",
            "Mass (Da)",
            "ID",
            "Task",
            "Frames",
            "Bonds",
        ] {
            if keys.remove(key) {
                columns.push(key.to_owned());
            }
        }
        columns.extend(keys);
        if !columns.contains(&self.filter) {
            self.filter.clear();
        }

        ui.horizontal_wrapped(|ui| {
            ComboBox::from_id_salt("filter")
                .selected_text(if self.filter.is_empty() {
                    "All columns"
                } else {
                    &self.filter
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.filter, String::new(), "All columns");
                    for key in &columns {
                        ui.selectable_value(&mut self.filter, key.clone(), key);
                    }
                });
            ui.add(
                TextEdit::singleline(&mut self.query).hint_text("Text or comparison, e.g. <500"),
            );
            if ui.button("Clear").clicked() {
                self.query.clear();
                self.filter.clear();
                self.sort.clear();
            }
            ui.menu_button("Columns", |ui| {
                if ui.button("Show all").clicked() {
                    self.hidden.clear();
                }
                ScrollArea::vertical().max_height(300.).show(ui, |ui| {
                    for key in columns.iter().skip(1) {
                        let mut visible = !self.hidden.contains(key);
                        if ui.checkbox(&mut visible, key).changed() {
                            if visible {
                                self.hidden.remove(key);
                            } else {
                                self.hidden.insert(key.clone());
                            }
                        }
                    }
                });
            });
        });

        let total = rows.len();
        let query = self.query.trim().to_lowercase();
        if !query.is_empty() {
            rows.retain(|row| {
                if self.filter.is_empty() {
                    row.cells.values().any(|s| matches(s, &query))
                } else {
                    matches(row.cell(&self.filter), &query)
                }
            });
        }
        if !self.sort.is_empty() {
            rows.sort_by(|a, b| compare(a.cell(&self.sort), b.cell(&self.sort), self.descending));
        }

        ui.small(format!(
            "{} of {total} entries   ·   Select a row to view it. Click a header to sort or a visibility value to change it.",
            rows.len()
        ));
        if rows.is_empty() {
            ui.label(if total == 0 {
                "Open a structure or a calculation to start."
            } else {
                "No matching entries."
            });

            return None;
        }

        columns.retain(|key| !self.hidden.contains(key));
        let mut clicked = None;
        ScrollArea::horizontal()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let mut table = TableBuilder::new(ui)
                    .id_salt(&columns)
                    .striped(true)
                    .resizable(true)
                    .sense(Sense::click())
                    .auto_shrink([false, false]);
                for key in &columns {
                    let width = match key.as_str() {
                        "Name" => 200.,
                        "Type" | "Energy (Eh)" | "Potential (kcal/mol)" => 140.,
                        "Atoms" | "Bonds" | "View" => 72.,
                        _ => 118.,
                    };
                    table = table.column(Column::initial(width).at_least(52.).clip(true));
                }

                table
                    .header(24., |mut row| {
                        for key in &columns {
                            row.col(|ui| {
                                let arrow = if self.sort != *key {
                                    ""
                                } else if self.descending {
                                    " ▼"
                                } else {
                                    " ▲"
                                };
                                if ui
                                    .add(egui::Button::new(format!("{key}{arrow}")).truncate())
                                    .on_hover_text(key)
                                    .clicked()
                                {
                                    self.descending = self.sort == *key && !self.descending;
                                    self.sort.clone_from(key);
                                }
                            });
                        }
                    })
                    .body(|body| {
                        body.rows(23., rows.len(), |mut row| {
                            let item = &rows[row.index()];
                            row.set_selected(item.selected);
                            for key in &columns {
                                row.col(|ui| {
                                    let value = item.cell(key);
                                    if key == "View"
                                        && let Entry::Molecule(id) = item.entry
                                    {
                                        if ui.small_button(value).clicked() {
                                            clicked = Some(Entry::Visibility(id));
                                        }
                                    } else {
                                        ui.add(Label::new(value).truncate().selectable(false))
                                            .on_hover_text(value);
                                    }
                                });
                            }
                            if row.response().clicked() && clicked.is_none() {
                                clicked = Some(item.entry);
                            }
                        });
                    });
            });

        clicked
    }
}

fn rerun_energy(
    state: &mut State,
    dir: &std::path::Path,
    redraw: &mut RedrawFlags,
) -> io::Result<()> {
    if runs::running(state) {
        return Err(io::Error::other(
            "Wait for the active simulation to finish.",
        ));
    }

    let path = crate::project::MdInputs::path(dir)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "Missing saved MD inputs"))?;
    let saved = crate::project::MdInputs::load(&path)?;
    let geometry = bio_files::Xyz::load(&dir.join("geometry.xyz"))?;
    state
        .select_force_field(saved.config.ff_family)
        .map_err(io::Error::other)?;
    saved.apply(state, dir);
    state.ui.ui_vis.dynamics = true;
    redraw.set_all();
    crate::md::compute_md_energy(state, crate::md::MdPlacement::SavedEnergy(geometry.atoms));

    Ok(())
}

fn linked_molecule(state: &State, run: &Run) -> Option<Molecule> {
    let target = MolTarget::from_json(&serde_json::from_str(run.target.as_ref()?).ok()?)?;
    let mut candidates = expression::objects(state)
        .into_iter()
        .filter_map(|(kind, i, mol)| {
            let common = mol.common();
            let matches = kind == target.mol_type
                && common.ident == target.ident
                && common.atoms.len() == target.atom_count
                && (target.atom_ids.is_empty()
                    || common
                        .atoms
                        .iter()
                        .map(|a| (a.serial_number, a.element.atomic_number()))
                        .eq(target.atom_ids.iter().copied()));

            matches.then_some((kind, i))
        });
    let first = candidates.next()?;
    if first.1 == target.index {
        return Some(first);
    }

    let Some(second) = candidates.next() else {
        return Some(first);
    };

    std::iter::once(second)
        .chain(candidates)
        .find(|(_, i)| *i == target.index)
}

fn select_run(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    i: usize,
    geometry: bool,
) -> io::Result<Option<Molecule>> {
    let run = &state.experiment.runs[i];
    if run.kind == Kind::Dynamics {
        if let Some(index) = state.trajectories.iter().position(|t| {
            t.run_mol_set_path.as_deref().and_then(|p| p.parent()) == Some(&run.directory)
        }) {
            view_traj(state, index, scene, updates, redraw)?;
        } else {
            let dir = run.directory.clone();
            runs::open(state, scene, updates, &dir, None);
        }

        return Ok(None);
    }

    if !geometry && let Some(id) = linked_molecule(state, run) {
        return Ok(Some(id));
    }

    if let Some(file) = &run.geometry {
        let path = experiment::resolve(&run.directory, file)?;
        if !path.is_file() {
            return Err(io::Error::other(format!(
                "Missing structure {}",
                path.display()
            )));
        }

        if let Some((kind, i, _)) = expression::objects(state)
            .into_iter()
            .find(|(_, _, m)| m.common().path.as_ref() == Some(&path))
        {
            return Ok(Some((kind, i)));
        }

        state.open_mol_from_file(&path, scene, updates)?;

        return Ok(state.volatile.active_mol);
    }

    let dir = run.directory.clone();
    if !dir.is_dir() {
        return Err(io::Error::other(format!(
            "Missing run folder {}",
            dir.display()
        )));
    }
    if run.kind == Kind::Quantum {
        state.open_file(&dir, scene, updates)?;
    } else {
        super::util::open_dir(&dir)?;
    }

    Ok(None)
}

fn select(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    entry: Entry,
) -> io::Result<()> {
    let molecule = match entry {
        Entry::Molecule(id) => Some(id),
        Entry::Pose(i, j) => Some((
            MolType::Ligand,
            state.conformer_ligand(i, j, MolVisibility::Visible, scene, updates)?,
        )),
        Entry::Run(i) | Entry::Geometry(i) => select_run(
            state,
            scene,
            updates,
            redraw,
            i,
            matches!(entry, Entry::Geometry(_)),
        )?,
        Entry::Visibility((kind, i)) => {
            if let Some(mut mol) = state.get_mol_mut(kind, i) {
                let m = mol.common_mut();
                m.visibility = m.visibility.next();
                redraw.set(kind);
            }

            None
        }
        Entry::Trajectory(i) => {
            view_traj(state, i, scene, updates, redraw)?;
            None
        }
        Entry::Wavefunction(i) => {
            crate::wavefunction::select(&mut state.wavefunctions, Some(i));
            None
        }
        Entry::Volume(i) => {
            crate::volume::show_and_focus(state, scene, updates, i);
            redraw.set_all();
            None
        }
        Entry::Density(i) => {
            let maps = &mut state.density_maps;
            maps.active = Some(i);
            if !maps.items[i].display.dots && !maps.items[i].display.surface {
                maps.items[i].display.surface = true;
                maps.surfaces_dirty = true;
            }
            crate::reflection::frame_map(state, scene, updates, i);
            None
        }
    };

    if let Some((kind, i)) = molecule {
        let md = &mut state.volatile.md_local;
        if md.draw_md_mols {
            md.draw_md_mols = false;
            md.viewer.playing = false;
            scene.entities.clear();
            updates.entities = EntityUpdate::All;
            redraw.set_all();
        }

        if let Some((old, _)) = state.volatile.active_mol {
            redraw.set(old);
        }
        redraw.set_from_sel(&state.ui.selection);
        state.ui.selection = Selection::None;
        state.select_sequence(None);
        state.ui.mol_picker.topologies.active = None;
        state.volatile.active_mol = molecule;
        state.get_mol_mut(kind, i).unwrap().common_mut().visibility = MolVisibility::Visible;
        if kind == MolType::Peptide {
            state.volatile.active_peptide = Some(i);
            state.volatile.set_aa_seq(Some(&state.peptides[i]));
            state.volatile.flags.ss_mesh_created = false;
            state.volatile.flags.sas_mesh_created = false;
        }
        redraw.set(kind);
        move_cam_to_mol_front(state, scene, (kind, i), updates);
    }

    Ok(())
}

pub(super) fn show(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    redraw: &mut RedrawFlags,
    ctx: &Context,
) {
    if !state.ui.project_table.open || state.volatile.operating_mode != OperatingMode::Primary {
        return;
    }

    let mut table = std::mem::take(&mut state.ui.project_table);
    let mut open = true;
    let mut clicked = None;
    let window = egui::Window::new("Project Table")
        .open(&mut open)
        .default_size([860., 370.]);

    window.show(ctx, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Export experiment…").clicked() {
                state.ui.experiment_export.open = true;
            }

            let Some(i) = table.result else { return };
            let Some(run) = state.experiment.runs.get(i) else {
                return;
            };

            ui.separator();
            ui.strong(run.backend_name());
            if run.geometry.is_some() && ui.button("View saved geometry").clicked() {
                clicked = Some(Entry::Geometry(i));
            }

            let dir = run.directory.clone();
            if run.kind == Kind::Energy {
                let help =
                    "Restore the force field and MD selection, then use the saved coordinates.";
                if ui.button("Rerun energy").on_hover_text(help).clicked()
                    && let Err(e) = rerun_energy(state, &dir, redraw)
                {
                    handle_err(&mut state.ui, e.to_string());
                }
            } else if matches!(run.kind, Kind::Quantum | Kind::Dynamics)
                && ui.button("Open saved run").clicked()
            {
                if run.kind == Kind::Dynamics {
                    runs::open(state, scene, updates, &dir, None);
                } else if !dir.is_dir() {
                    handle_err(
                        &mut state.ui,
                        format!("Missing run folder {}", dir.display()),
                    );
                } else if let Err(e) = state.open_file(&dir, scene, updates) {
                    handle_err(&mut state.ui, e.to_string());
                }
            }
        });

        let entries = rows(state, table.result);
        clicked = table.draw(entries, ui).or(clicked);
    });
    table.open = open;

    if let Some(entry) = clicked {
        table.result = if let Entry::Run(i) | Entry::Geometry(i) = entry {
            Some(i)
        } else {
            None
        };
        if let Err(error) = select(state, scene, updates, redraw, entry) {
            handle_err(&mut state.ui, error.to_string());
        }
    }

    state.ui.project_table = table;
}
