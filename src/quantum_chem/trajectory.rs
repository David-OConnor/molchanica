//! Single-point ligand energies and bond indices along a loaded trajectory.

mod bond_changes;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use bond_changes::BondAnalysis;
use dynamics::snapshot::Snapshot;
use egui::{ComboBox, DragValue, RichText, ScrollArea, TextEdit, Ui};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{MolType, MoleculeGeneric, small::MoleculeSmall};
use na_seq::Element;

use super::{
    axtb_qc::{self, AxtbMethod},
    default_threads, input_geometry, orca, runs,
    xtb_qc::{self, XtbMethod, XtbProgram},
};
use crate::{
    external_tools::{RunControl, Tool, find_executable},
    md::{trajectory::TrajFormat, viewer::ViewerMolecule},
    project::qc,
    state::State,
    ui::COLOR_ACTION,
};

/// Program and electronic structure method used to evaluate each selected frame.
#[derive(Clone, Copy, PartialEq)]
enum Method {
    Axtb(AxtbMethod),
    Xtb(XtbMethod),
    /// g-xTB's program, running g-xTB.
    Gxtb,
    Orca(XtbMethod),
    Native,
}

impl Default for Method {
    fn default() -> Self {
        Self::Axtb(AxtbMethod::Gfn2)
    }
}

impl Method {
    fn label(self) -> String {
        match self {
            Self::Axtb(m) => format!("axtb / {}", m.label()),
            Self::Xtb(m) => format!("xTB / {}", m.label()),
            Self::Gxtb => "g-xTB program".into(),
            Self::Orca(m) => format!("ORCA / {}", m.label()),
            Self::Native => "ORCA / GFN2-xTB (native)".into(),
        }
    }

    fn index(self) -> &'static str {
        if self == Self::Native {
            "Mayer"
        } else {
            "Wiberg"
        }
    }

    fn calculate(
        self,
        geometry: String,
        dir: &Path,
        charge: i32,
        multiplicity: u32,
        control: &RunControl,
    ) -> io::Result<(f64, Orders)> {
        let threads = default_threads();
        let xtb = |program, method: XtbMethod, path: PathBuf, executable: &Path| {
            let params = xtb_qc::XtbParams {
                program,
                method,
                electronic_temp: method.default_etemp(),
                geometry: geometry.clone(),
                charge,
                multiplicity,
                threads,
                molden: false,
                ..Default::default()
            };
            xtb_qc::run_in(
                xtb_qc::XtbJob::new(&params, "MD frame", None)?,
                control,
                path,
                executable,
            )
        };

        let result = match self {
            Self::Axtb(m) => {
                let mut params = axtb_qc::AxtbParams {
                    geometry: geometry.clone(),
                    charge,
                    multiplicity,
                    threads,
                    molden: false,
                    ..Default::default()
                };
                params.set_method(m);

                axtb_qc::run_in(
                    axtb_qc::AxtbJob::new(&params, "MD frame", None)?,
                    control,
                    dir.into(),
                )?
            }
            Self::Xtb(m) => xtb(XtbProgram::Xtb, m, dir.into(), &find_executable(Tool::Xtb)?)?,
            Self::Gxtb => xtb(
                XtbProgram::Gxtb,
                XtbMethod::Gxtb,
                dir.into(),
                &find_executable(Tool::Gxtb)?,
            )?,
            Self::Native | Self::Orca(_) => {
                let method = match self {
                    Self::Orca(m) => format!("XTB{}", m.keyword()),
                    _ => "Native-GFN2-xTB".into(),
                };
                let mut params = orca::OrcaParams {
                    method,
                    geometry: geometry.clone(),
                    charge,
                    multiplicity,
                    mayer_thresh: MAYER_CUTOFF as f32,
                    ..Default::default()
                };
                params.plots.wavefunction = false;

                orca::run_in(
                    orca::OrcaJob::from_params(&params, "MD frame", None),
                    control,
                    dir.into(),
                )?
            }
        };
        let energy = result.details["energy_hartree"]
            .as_f64()
            .filter(|e| e.is_finite())
            .ok_or_else(|| io::Error::other("Missing single-point energy"))?;
        let mut details = if let Self::Orca(m) = self {
            // ORCA removes the external program's wbo file. Repeat the same geometry with that binary.
            let log = fs::read_to_string(dir.join("input.out"))?;
            let path = log
                .lines()
                .filter_map(|line| line.trim().strip_prefix("program call"))
                .filter_map(|line| line.trim_start().strip_prefix(':'))
                .find_map(|line| {
                    line.split_once("input_XTB.xyz")
                        .map(|(path, _)| path.trim().trim_matches('"'))
                })
                .ok_or_else(|| {
                    io::Error::other("ORCA did not identify its external xTB executable")
                })?;
            let executable = Path::new(path);
            let path = dir.join("bond-indices");
            fs::create_dir(&path)?;
            xtb(XtbProgram::Xtb, m, path, executable)?.details
        } else {
            result.details
        };
        let field = if self == Self::Native {
            "mayer_bond_orders"
        } else {
            "wiberg_bond_orders"
        };
        let values: Vec<(usize, usize, f64)> = serde_json::from_value(details[field].take())
            .map_err(|_| io::Error::other(format!("Missing {} bond indices", self.index())))?;

        Ok((
            energy,
            values
                .into_iter()
                .map(|(a, b, v)| ((a.min(b), a.max(b)), v))
                .collect(),
        ))
    }
}

const MAYER_CUTOFF: f64 = 0.01;

type Pair = (usize, usize);
type Orders = BTreeMap<Pair, f64>;

/// A trajectory snapshot with its original frame number and any simulation step and time.
struct Frame {
    number: usize,
    step: Option<i64>,
    time: Option<f64>,
    snapshot: Arc<Snapshot>,
}

/// Energy, atom positions and bond indices for one evaluated frame.
struct Row {
    number: usize,
    step: Option<i64>,
    time: Option<f64>,
    energy: f64,
    positions: Vec<Vec3>,
    orders: Orders,
}

impl Row {
    fn length(&self, (a, b): Pair) -> f64 {
        (self.positions[a] - self.positions[b]).magnitude()
    }

    fn location(&self) -> String {
        let mut text = format!("Frame {}", self.number);
        if let Some(step) = self.step {
            text.push_str(&format!(" · step {step}"));
        }
        if let Some(time) = self.time {
            text.push_str(&format!(" · {time:.5} ps"));
        }

        text
    }
}

/// Per-frame results and the atom pairs selected for plotting and bond analysis.
struct Results {
    backend: &'static str,
    analysis: BondAnalysis,
    title: String,
    index: &'static str,
    directory: PathBuf,
    atoms: Vec<(Element, u32)>,
    rows: Vec<Row>,
    pairs: Vec<Pair>,
    shown: Vec<Pair>,
    serial_input: [String; 2],
    bond_input_error: Option<String>,
}

impl Results {
    fn label(&self, (a, b): Pair) -> String {
        format!("{}–{}", self.atom_label(a), self.atom_label(b))
    }

    fn atom_label(&self, i: usize) -> String {
        let (element, serial) = self.atoms[i];

        format!("{}{serial}", element.to_letter())
    }

    fn entered_pair(&self) -> Result<Pair, String> {
        let atom_index = |text: &str| {
            let serial = text
                .trim()
                .parse::<u32>()
                .map_err(|_| "Enter two atom serial numbers.".to_owned())?;
            let mut indices = self
                .atoms
                .iter()
                .enumerate()
                .filter(|(_, atom)| atom.1 == serial);
            let (index, _) = indices
                .next()
                .ok_or_else(|| format!("Atom serial {serial} is not in the selected molecule."))?;
            if indices.next().is_some() {
                return Err(format!(
                    "Atom serial {serial} occurs more than once in the selected molecule."
                ));
            }

            Ok(index)
        };

        let a = atom_index(&self.serial_input[0])?;
        let b = atom_index(&self.serial_input[1])?;
        if a == b {
            return Err("Enter two different atom serial numbers.".into());
        }

        Ok((a.min(b), a.max(b)))
    }

    fn bonds_ui(&mut self, ui: &mut Ui) {
        egui::menu::MenuButton::new("Bonds")
            .config(
                egui::menu::MenuConfig::new()
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
            )
            .ui(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Atom serials");
                    for (input, hint) in self.serial_input.iter_mut().zip(["First", "Second"]) {
                        if ui
                            .add(
                                TextEdit::singleline(input)
                                    .hint_text(hint)
                                    .desired_width(62.),
                            )
                            .changed()
                        {
                            self.bond_input_error = None;
                        }
                    }
                    if ui.button("Add pair").clicked() {
                        match self.entered_pair() {
                            Ok(pair) => {
                                if !self.shown.contains(&pair) {
                                    self.shown.push(pair);
                                }
                                self.bond_input_error = None;
                            }
                            Err(error) => self.bond_input_error = Some(error),
                        }
                    }
                });
                if let Some(error) = &self.bond_input_error {
                    ui.label(error);
                }

                let mut remove = None;
                ScrollArea::vertical()
                    .id_salt("shown_bonds")
                    .max_height(160.)
                    .show(ui, |ui| {
                        for &pair in &self.shown {
                            ui.horizontal(|ui| {
                                ui.label(self.label(pair));
                                if ui.small_button("Remove").clicked() {
                                    remove = Some(pair);
                                }
                            });
                        }
                    });
                if let Some(pair) = remove {
                    self.shown.retain(|&shown| shown != pair);
                }

                ui.collapsing("Ligand atom serials", |ui| {
                    ScrollArea::vertical()
                        .id_salt("ligand_atoms")
                        .max_height(160.)
                        .show_rows(
                            ui,
                            ui.text_style_height(&egui::TextStyle::Body),
                            self.atoms.len(),
                            |ui, visible| {
                                for i in visible {
                                    ui.label(self.atom_label(i));
                                }
                            },
                        );
                });
            });
    }

    fn cells(&self, row: &Row, pairs: &[Pair]) -> Vec<String> {
        let mut cells = vec![
            row.number.to_string(),
            row.step.map_or_else(|| "—".into(), |s| s.to_string()),
            row.time.map_or_else(|| "—".into(), |t| format!("{t:.5}")),
            format!("{:.9}", row.energy),
        ];
        for &pair in pairs {
            cells.push(format!("{:.4}", row.length(pair)));
            cells.push(
                row.orders
                    .get(&pair)
                    .map_or_else(|| "—".into(), |v| format!("{v:.4}")),
            );
        }

        cells
    }

    fn headers(&self, pairs: &[Pair]) -> Vec<String> {
        let mut cells = ["Frame", "MD step", "Time (ps)", "Energy (Eh)"]
            .map(String::from)
            .to_vec();
        for &p in pairs {
            cells.push(format!("{} length (Å)", self.label(p)));
            cells.push(format!("{} {}", self.label(p), self.index));
        }

        cells
    }

    fn save(&self, name: &str, pairs: &[Pair]) -> io::Result<PathBuf> {
        let path = self.directory.join(name);
        let mut file = io::BufWriter::new(fs::File::create(&path)?);
        writeln!(file, "# {}", self.title)?;
        writeln!(file, "{}", self.headers(pairs).join("\t"))?;
        for row in &self.rows {
            writeln!(file, "{}", self.cells(row, pairs).join("\t"))?;
        }
        file.flush()?;

        Ok(path)
    }
}

/// Background trajectory calculation with a frame counter and cancellation control.
struct Run {
    worker: JoinHandle<io::Result<Results>>,
    done: Arc<AtomicUsize>,
    total: usize,
    control: RunControl,
}

/// Tracks frame selection, calculation settings, the running job and its results.
#[derive(Default)]
pub struct Workflow {
    molecule: usize,
    method: Method,
    stride: Option<usize>,
    range: Option<(usize, usize)>,
    charge: i32,
    unpaired: u32,
    run: Option<Run>,
    results: Option<Results>,
    open: bool,
    message: String,
}

pub fn controls(state: &mut State, ui: &mut Ui) {
    let md = &mut state.volatile.md_local;
    let viewer = &md.viewer;
    let Some(set) = viewer.get_active_mol_set() else {
        return;
    };
    if set.range_overlaps || !set.mols.iter().any(|m| m.mol_type == MolType::Peptide) {
        return;
    }

    let candidates = set.mols.iter().enumerate().filter(|(_, m)| {
        matches!(m.mol_type, MolType::Ligand | MolType::NucleicAcid) && m.can_extract()
    });
    let Some((first, _)) = candidates.clone().next() else {
        return;
    };
    let workflow = &mut md.quantum_workflow;
    if !candidates.clone().any(|(i, _)| i == workflow.molecule) {
        workflow.molecule = first;
    }

    let last = viewer.snapshots.len() - 1;
    let name = |m: &ViewerMolecule| format!("{} ({}–{})", m.mol.ident, m.range.0 + 1, m.range.1);
    ui.horizontal_wrapped(|ui| {
        ui.label("Compute energy and bond orders of a ligand:");
        ComboBox::from_id_salt("md_qc_molecule")
            .selected_text(name(&set.mols[workflow.molecule]))
            .show_ui(ui, |ui| {
                for (i, m) in candidates {
                    ui.selectable_value(&mut workflow.molecule, i, name(m));
                }
            });
        ComboBox::from_id_salt("md_qc_method")
            .selected_text(workflow.method.label())
            .show_ui(ui, |ui| {
                for m in [
                    Method::Axtb(AxtbMethod::Gfn2),
                    Method::Axtb(AxtbMethod::Gxtb),
                    Method::Axtb(AxtbMethod::GxtbV11),
                    Method::Xtb(XtbMethod::Gfn0),
                    Method::Xtb(XtbMethod::Gfn1),
                    Method::Xtb(XtbMethod::Gfn2),
                    Method::Gxtb,
                    Method::Orca(XtbMethod::Gfn0),
                    Method::Orca(XtbMethod::Gfn1),
                    Method::Orca(XtbMethod::Gfn2),
                    Method::Native,
                ] {
                    ui.selectable_value(&mut workflow.method, m, m.label());
                }
            });
        let stride = workflow.stride.get_or_insert(10);
        ui.add(
            DragValue::new(stride)
                .range(1..=usize::MAX)
                .prefix("Every ")
                .suffix(" frames"),
        );
        let mut all = workflow.range.is_none();
        if ui
            .checkbox(&mut all, "All frames")
            .on_hover_text("Inclusive range in the loaded frames, numbered from zero.")
            .changed()
        {
            workflow.range = (!all).then_some((0, last));
        }
        if let Some((start, end)) = &mut workflow.range {
            *start = (*start).min(last);
            *end = (*end).clamp(*start, last);
            ui.add(DragValue::new(start).range(0..=last).prefix("From "));
            ui.add(DragValue::new(end).range(*start..=last).prefix("To "));
        }
        ui.menu_button("Electronic state", |ui| {
            ui.add(DragValue::new(&mut workflow.charge).prefix("Charge "));
            ui.add(
                DragValue::new(&mut workflow.unpaired)
                    .range(0..=100)
                    .prefix("Unpaired electrons "),
            );
        });
        if let Some(run) = &workflow.run {
            ui.label(format!(
                "{}/{} frames",
                run.done.load(Ordering::Relaxed),
                run.total
            ));
            if ui.button("Cancel").clicked() {
                run.control.cancel();
            }
        } else if ui
            .button(RichText::new("Compute").color(COLOR_ACTION))
            .on_hover_text("Single points on the selected molecule alone. Supply whole molecules when the trajectory lacks periodic cell data.")
            .clicked()
        {
            let (start, end) = workflow.range.unwrap_or((0, last));
            let traj = state.trajectories.iter().find(|t| t.ui_active);
            let frames: Vec<_> = (start..=end)
                .step_by(*stride)
                .map(|i| {
                    let snapshot = viewer.snapshots[i].clone();
                    let number = traj.map_or(i, |t| t.frame_index(i));
                    let step =
                        traj.filter(|t| t.save_interval_steps > 0)
                            .and_then(|t| match t.format {
                                TrajFormat::Trr | TrajFormat::Dcd => Some(
                                    t.start_step as i64 + (number * t.save_interval_steps) as i64,
                                ),
                                TrajFormat::InMemory if t.dt > 0. => Some(
                                    (snapshot.time * t.save_interval_steps as f64 / t.dt as f64)
                                        .round() as i64,
                                ),
                                _ => None,
                            });
                    Frame {
                        number,
                        step,
                        time: traj.is_none_or(|t| t.has_times()).then_some(snapshot.time),
                        snapshot,
                    }
                })
                .collect();
            let total = frames.len();
            let mol = set.mols[workflow.molecule].clone();
            let method = workflow.method;
            let charge = workflow.charge;
            let multiplicity = workflow.unpaired + 1;
            let title = format!(
                "{} · {} · {} · {} · charge {charge}, multiplicity {multiplicity}",
                traj.map_or("MD trajectory", |t| &t.display_name),
                set.name,
                name(&mol),
                method.label()
            );
            let done = Arc::new(AtomicUsize::new(0));
            let progress = done.clone();
            let control = RunControl::default();
            let signal = control.clone();
            let worker = thread::spawn(move || {
                analyze(
                    frames,
                    mol,
                    method,
                    charge,
                    multiplicity,
                    title,
                    progress,
                    signal,
                )
            });
            workflow.run = Some(Run {
                worker,
                done,
                total,
                control,
            });
            workflow.message.clear();
            workflow.results = None;
            workflow.open = false;
        }
        if workflow.results.is_some() && ui.button("Results").clicked() {
            workflow.open = true;
        }
    });

    let tools: &[Tool] = match workflow.method {
        Method::Axtb(_) => &[],
        Method::Xtb(_) => &[Tool::Xtb],
        Method::Gxtb => &[Tool::Gxtb],
        Method::Orca(_) => &[Tool::Orca, Tool::Xtb],
        Method::Native => &[Tool::Orca],
    };
    for &tool in tools {
        crate::ui::popup::external_tools::backend_ui(state, tool, ui);
    }
}

fn analyze(
    frames: Vec<Frame>,
    mol: ViewerMolecule,
    method: Method,
    charge: i32,
    multiplicity: u32,
    title: String,
    progress: Arc<AtomicUsize>,
    control: RunControl,
) -> io::Result<Results> {
    let directory = runs::create_results_dir("md_quantum_chem_workflows")?;
    let atoms: Vec<_> = mol.mol.atoms.iter().map(|a| a.element).collect();
    let electrons = atoms
        .iter()
        .map(|a| i64::from(a.atomic_number()))
        .sum::<i64>()
        - i64::from(charge);
    let unpaired = i64::from(multiplicity) - 1;
    if electrons < unpaired || (electrons - unpaired) % 2 != 0 {
        return Err(io::Error::other(
            "The charge and unpaired electron count are incompatible with the selected atoms.",
        ));
    }

    let mut neighbors = vec![Vec::new(); atoms.len()];
    let mut candidates = BTreeSet::new();
    for bond in &mol.mol.bonds {
        let (a, b) = (bond.atom_0, bond.atom_1);
        if a >= atoms.len() || b >= atoms.len() {
            return Err(io::Error::other("Invalid bond in MD molecule set"));
        }

        neighbors[a].push(b);
        neighbors[b].push(a);
        candidates.insert((a.min(b), a.max(b)));
    }

    let mut rows = Vec::with_capacity(frames.len());
    let mut spans = BTreeMap::<Pair, (f64, f64, usize)>::new();

    // The MD viewer retains the atoms and bonds shared by all frames.
    let mut reference = qc::Source {
        molecule: MoleculeGeneric::Small(MoleculeSmall {
            common: mol.mol,
            ..Default::default()
        }),
        indices: (0..atoms.len()).collect(),
        parameters: None,
    };
    let file = match method {
        Method::Native | Method::Orca(_) => "input.inp",
        _ => "geometry.xyz",
    };

    for frame in frames {
        if control.is_abort_requested() {
            return Err(io::Error::other("Calculation cancelled"));
        }

        let coordinates = frame
            .snapshot
            .atom_posits
            .get(mol.range.0..mol.range.1)
            .filter(|p| p.len() == atoms.len())
            .ok_or_else(|| {
                io::Error::other(format!("Atom range mismatch in frame {}", frame.number))
            })?;
        let mut positions = coordinates.to_vec();
        if let Some(cell) = &frame.snapshot.cell {
            let mut visited = vec![false; atoms.len()];
            for root in 0..atoms.len() {
                if visited[root] {
                    continue;
                }

                visited[root] = true;
                let mut stack = vec![root];
                while let Some(a) = stack.pop() {
                    for &b in &neighbors[a] {
                        if !visited[b] {
                            positions[b] =
                                positions[a] + cell.min_image(coordinates[b] - coordinates[a]);
                            visited[b] = true;
                            stack.push(b);
                        }
                    }
                }
            }
        }
        let positions: Vec<Vec3> = positions.into_iter().map(Into::into).collect();
        if positions
            .iter()
            .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
        {
            return Err(io::Error::other(format!(
                "Invalid geometry in frame {}",
                frame.number
            )));
        }

        let geometry = input_geometry::xyz_rows(
            &atoms
                .iter()
                .copied()
                .zip(positions.iter().copied())
                .collect::<Vec<_>>(),
        );
        let path = directory.join(format!("frame-{}", frame.number));
        fs::create_dir(&path)?;

        reference
            .molecule
            .common_mut()
            .atom_posits
            .clone_from(&positions);
        qc::files::write(
            &path.join(qc::files::DIR),
            file,
            std::slice::from_ref(&reference),
        )?;

        let (energy, orders) = method
            .calculate(geometry, &path, charge, multiplicity, &control)
            .map_err(|e| {
                io::Error::other(format!("Frame {}: {e}\n{}", frame.number, path.display()))
            })?;
        for (&pair, &order) in &orders {
            if pair.1 >= atoms.len() {
                return Err(io::Error::other("Invalid atom index in backend output"));
            }

            let span = spans.entry(pair).or_insert((order, order, 0));
            span.0 = span.0.min(order);
            span.1 = span.1.max(order);
            span.2 += 1;
            candidates.insert(pair);
        }
        rows.push(Row {
            number: frame.number,
            step: frame.step,
            time: frame.time,
            energy,
            positions,
            orders,
        });
        progress.fetch_add(1, Ordering::Relaxed);
    }

    let score = |p: &Pair| {
        spans.get(p).map_or(
            0.,
            |&(low, high, n)| {
                if n < rows.len() { high } else { high - low }
            },
        )
    };
    let mut pairs: Vec<_> = candidates.into_iter().collect();
    pairs.sort_by(|a, b| score(b).total_cmp(&score(a)));
    let shown = pairs.iter().take(5).copied().collect();
    let cutoff = match method {
        Method::Native => MAYER_CUTOFF,
        Method::Axtb(_) => axtb_qc::BOND_ORDER_THRESHOLD,
        Method::Xtb(_) | Method::Gxtb | Method::Orca(_) => 0.1, // xTB wbo file cutoff.
    };
    let result = Results {
        backend: match method {
            Method::Native | Method::Orca(_) => "orca",
            Method::Xtb(_) => "xtb",
            Method::Gxtb => "gxtb",
            Method::Axtb(_) => "axtb",
        },
        analysis: BondAnalysis::new(&rows, &pairs, cutoff),
        title,
        index: method.index(),
        directory,
        atoms: reference
            .molecule
            .common()
            .atoms
            .iter()
            .map(|a| (a.element, a.serial_number))
            .collect(),
        rows,
        pairs,
        shown,
        serial_input: Default::default(),
        bond_input_error: None,
    };
    result.save("results.tsv", &result.pairs)?;

    Ok(result)
}

impl Workflow {
    pub fn show_results(
        &mut self,
        ui: &mut Ui,
        experiment: &mut crate::project::experiment::Experiment,
    ) {
        if self.run.as_ref().is_some_and(|r| r.worker.is_finished()) {
            let run = self.run.take().unwrap();
            match run.worker.join().unwrap_or_else(|_| {
                Err(io::Error::other(
                    "Quantum chemistry worker stopped unexpectedly",
                ))
            }) {
                Ok(result) => {
                    use crate::project::experiment::{Kind, Run};

                    let mut record = Run::new(
                        Kind::FrameAnalysis,
                        &result.directory,
                        result.backend,
                        result.title.clone(),
                    );
                    record
                        .properties
                        .insert("Frames".into(), result.rows.len().to_string());
                    if let Some(row) = result.rows.first() {
                        let frame = PathBuf::from(format!("frame-{}", row.number));
                        record.version = crate::project::experiment::recorded_version(
                            &result.directory.join(&frame),
                            result.backend,
                        );
                        record.geometry = ["geometry.xyz", "input.xyz"]
                            .iter()
                            .map(|name| frame.join(name))
                            .find(|p| result.directory.join(p).is_file());
                    }
                    experiment.add(record);

                    self.message =
                        format!("Saved {}", result.directory.join("results.tsv").display());
                    self.results = Some(result);
                }
                Err(e) => self.message = e.to_string(),
            }
            self.open = true;
        }
        if self.run.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(150));
        }
        if !self.open {
            return;
        }

        egui::Window::new("Trajectory energy and bond indices")
            .open(&mut self.open)
            .default_width(850.)
            .show(ui.ctx(), |ui| {
                ui.label(&self.message);
                let Some(results) = &mut self.results else {
                    return;
                };
                ui.label(&results.title);
                ui.horizontal(|ui| {
                    results.bonds_ui(ui);
                    if ui.button("Save displayed columns").clicked() {
                        self.message = match results.save("selected.tsv", &results.shown) {
                            Ok(path) => format!("Saved {}", path.display()),
                            Err(e) => format!("Save failed: {e}"),
                        };
                    }
                    ui.label("—  Unreported").on_hover_text(
                        "An omitted index can be below the backend’s reporting threshold.",
                    );
                });
                let jump = results.bond_analysis_ui(ui);
                if let Some((pair, _)) = jump
                    && !results.shown.contains(&pair)
                {
                    results.shown.push(pair);
                }

                let pairs = &results.shown;
                let headers = results.headers(&pairs);
                ScrollArea::horizontal().show(ui, |ui| {
                    let mut table = egui_extras::TableBuilder::new(ui)
                        .id_salt(("md_qc_table", pairs))
                        .striped(true)
                        .auto_shrink([true, false])
                        .columns(egui_extras::Column::auto(), headers.len());

                    if let Some((_, row)) = jump {
                        table = table.scroll_to_row(row, Some(egui::Align::Center));
                    }

                    table
                        .header(22., |mut header| {
                            for column in headers {
                                header.col(|ui| {
                                    ui.strong(column);
                                });
                            }
                        })
                        .body(|body| {
                            body.rows(20., results.rows.len(), |mut row| {
                                for cell in results.cells(&results.rows[row.index()], pairs) {
                                    row.col(|ui| {
                                        ui.label(cell);
                                    });
                                }
                            });
                        });
                });
            });
    }
}

impl Drop for Workflow {
    fn drop(&mut self) {
        if let Some(run) = &self.run {
            run.control.cancel();
        }
    }
}
