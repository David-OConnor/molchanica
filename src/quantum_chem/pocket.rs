//! Step a prepared system through local ORCA jobs and replay their checks.

mod analysis;
mod connectivity;
mod model;
mod progress;

use std::{
    fs,
    hash::{DefaultHasher, Hash, Hasher},
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

use bio_files::orca::output;
pub(crate) use connectivity::{Observations, ObservedBond};
use lin_alg::f64::Vec3;
pub(crate) use model::{
    BondRule, Change, Method, Model, Residue, Settings, Shell, Signature, Site, residues,
};
use na_seq::Element;
pub(crate) use progress::{Progress, RunStatus, StageStatus};
use serde::{Deserialize, Serialize};

use super::{
    KCAL_PER_HARTREE, input_geometry,
    orca::{self, OrcaJob, OrcaParams, OrcaTask, ScanCoord, Solvation, qmmm::ranges},
    runs,
};
use crate::{external_tools::RunControl, project::qc};

type Atoms = Vec<(Element, Vec3)>;
const FF: &str = "system.ORCAFF.prms";
const MANIFEST: &str = "pocket.json";

pub(crate) const STAGES: [&str; 5] = [
    "Relax",
    "Scan",
    "Transition state",
    "Downhill A",
    "Downhill B",
];

fn validate(valid: bool, reason: &str) -> io::Result<()> {
    if !valid {
        return Err(io::Error::other(reason));
    }

    Ok(())
}

/// Captured molecules, settings and optional force field and starting guess for a new workflow.
pub(crate) struct Prepared {
    pub inputs: qc::Inputs,
    pub settings: Settings,
    pub force_field: Option<Arc<str>>,
    pub name: String,
    pub seed: Option<Seed>,
}

/// Initial transition state guess from a full geometry file or ligand coordinates.
pub(crate) enum Seed {
    Full(PathBuf),
    Ligand(Atoms),
}

/// How far to run before pausing for review.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Until {
    Next,
    Scan,
    End,
}

/// Starts, opens or resumes a pocket workflow, optionally retrying a stage.
pub(crate) enum Request {
    Start(Prepared, Until),
    Open(PathBuf),
    Continue {
        root: PathBuf,
        until: Until,
        retry: Option<usize>,
        frame: Option<usize>,
    },
}

/// Saved inputs and stage records needed to verify and resume a pocket workflow.
#[derive(Serialize, Deserialize)]
struct Manifest {
    version: u32,
    name: String,
    settings: Settings,
    seed: bool,
    #[serde(default)]
    align_ligand: bool,
    frame: Option<usize>,
    stages: [Option<String>; 5],
    #[serde(default)]
    results: [Option<CheckedStage>; 5],
    fingerprint: u64,
}

/// Records the checked geometry, energy and output hash so a saved stage can be verified.
#[derive(Serialize, Deserialize)]
struct CheckedStage {
    orca: Option<(u32, u32, u32)>,
    energy_hartree: f64,
    geometry: String,
    output_hash: u64,
}

/// Geometry, energy and monitored bond distances at one stage of the reaction path.
pub(crate) struct Point {
    pub dir: PathBuf,
    pub xyz: PathBuf,
    pub distances: Vec<f64>,
    pub energy: f64,
    pub product: Option<bool>,
}

/// Collects the checked results, any problem and the next stage for a pocket reaction.
pub(crate) struct Report {
    pub root: PathBuf,
    pub name: String,
    pub settings: Settings,
    pub signature: Signature,
    pub seeded: bool,
    pub mm_charge: Option<f64>,
    pub scan_dir: Option<PathBuf>,
    pub points: [Option<Point>; 5],
    pub energies: Vec<f64>,
    pub frame: Option<usize>,
    pub frequency: Option<f64>,
    pub version: Option<(u32, u32, u32)>,
    pub problem: Option<String>,
    pub next: usize,
    pub mode: Option<[Atoms; 2]>,
    pub pairs: Vec<[usize; 2]>,
    pub rule_pairs: Vec<[usize; 2]>,
    pub observations: Observations,
    pub atom_labels: Vec<String>,
    elements: Vec<Element>,
}

impl Report {
    pub fn ligand_seed(&self, model: &Model, s: &Settings) -> Result<Seed, String> {
        if self.signature.ligands != model.signature.ligands
            || self.signature.bonds != model.signature.bonds
            || s.changes != self.settings.changes
            || s.connectivity != self.settings.connectivity
            || s.ligand_charge != self.settings.ligand_charge
        {
            return Err(
                "The reference has different reactants, atom mapping, charge or bond changes."
                    .into(),
            );
        }

        let [a, b] = self
            .mode
            .as_ref()
            .ok_or("No checked mode in the reference.")?;

        let mut xyz = model.atoms.clone();
        let n = xyz.len() - model.first_ligand;
        for (i, atom) in xyz[model.first_ligand..].iter_mut().enumerate() {
            atom.1 = (a[a.len() - n + i].1 + b[b.len() - n + i].1) * 0.5;
        }

        Ok(Seed::Ligand(xyz))
    }

    pub fn ends(&self) -> Option<(&Point, &Point)> {
        if self.next != 5 || self.problem.is_some() {
            return None;
        }

        let (a, b) = (self.points[3].as_ref()?, self.points[4].as_ref()?);

        match (a.product?, b.product?) {
            (false, true) => Some((a, b)),
            (true, false) => Some((b, a)),
            _ => None,
        }
    }

    pub fn barrier(&self) -> Option<f64> {
        let (reactant, _) = self.ends()?;

        Some((self.points[2].as_ref()?.energy - reactant.energy) * KCAL_PER_HARTREE)
    }

    pub fn reaction_energy(&self) -> Option<f64> {
        let (reactant, product) = self.ends()?;

        Some((product.energy - reactant.energy) * KCAL_PER_HARTREE)
    }

    pub fn comparison(&self, reference: &Self) -> io::Result<f64> {
        let (a, b) = (&self.settings, &reference.settings);
        validate(
            self.signature.ligands == reference.signature.ligands
                && self.signature.bonds == reference.signature.bonds
                && a.changes == b.changes
                && a.connectivity == b.connectivity
                && a.ligand_charge == b.ligand_charge
                && a.multiplicity == b.multiplicity
                && a.method.matches(&b.method)
                && self.version == reference.version,
            "Reaction, substrate mapping, charge, spin or method differs from the reference.",
        )?;
        if !a.water && !b.water {
            validate(
                self.signature.quantum == reference.signature.quantum
                    && self.signature.movable == reference.signature.movable,
                "Review mismatched QM or movable residues before comparing.",
            )?;
        }

        let (Some(current), Some(other)) = (self.barrier(), reference.barrier()) else {
            return Err(io::Error::other("Both paths need checked endpoints."));
        };

        validate(
            self.endpoint_graphs() == reference.endpoint_graphs(),
            "The observed endpoint connectivity differs from the reference.",
        )?;

        Ok(current - other)
    }
}

fn fingerprint(root: &Path, manifest: &Manifest) -> io::Result<u64> {
    let mut hash = DefaultHasher::new();
    serde_json::to_vec(&manifest.settings)?.hash(&mut hash);
    manifest.align_ligand.hash(&mut hash);
    fs::read(root.join(qc::FILE))?.hash(&mut hash);
    fs::read(root.join("reactant.xyz"))?.hash(&mut hash);
    if !manifest.settings.water {
        fs::read(root.join(FF))?.hash(&mut hash);
    }

    if manifest.seed {
        fs::read(root.join("seed.xyz"))?.hash(&mut hash);
    }

    Ok(hash.finish())
}

fn save(root: &Path, manifest: &Manifest) -> io::Result<()> {
    let tmp = root.join("pocket.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(manifest)?)?;

    fs::rename(tmp, root.join(MANIFEST))
}

fn create(prepared: Prepared) -> io::Result<(PathBuf, Manifest)> {
    let model = Model::build(&prepared.inputs, &prepared.settings)?;
    let align_ligand = matches!(prepared.seed, Some(Seed::Ligand(_)));
    let guess = match prepared.seed {
        Some(Seed::Full(path)) => Some(analysis::geometry(&path, &model)?),
        Some(Seed::Ligand(xyz)) => Some(xyz),
        None => None,
    };

    if let Some(guess) = &guess {
        validate(
            guess
                .iter()
                .zip(&model.atoms)
                .enumerate()
                .all(|(i, ((_, a), (_, b)))| {
                    model.active.contains(&i) || (*a - *b).magnitude_squared() < 1e-8
                }),
            "TS guess moves fixed atoms. Supply a full XYZ from this prepared complex.",
        )?;
    }

    let root = runs::create_results_dir("pocket")?;
    qc::save(&root, "reactant.xyz", &prepared.inputs)?;
    fs::write(
        root.join("reactant.xyz"),
        input_geometry::xyz_file(&input_geometry::xyz_rows(&model.atoms), "Prepared reactant"),
    )?;
    if let Some(ff) = prepared.force_field {
        fs::write(root.join(FF), ff.as_bytes())?;
    }

    if let Some(atoms) = &guess {
        fs::write(
            root.join("seed.xyz"),
            input_geometry::xyz_file(&input_geometry::xyz_rows(atoms), "TS guess"),
        )?;
    }

    let mut manifest = Manifest {
        version: 2,
        settings: prepared.settings,
        name: prepared.name,
        seed: guess.is_some(),
        align_ligand,
        frame: None,
        stages: Default::default(),
        results: Default::default(),
        fingerprint: 0,
    };
    manifest.fingerprint = fingerprint(&root, &manifest)?;
    save(&root, &manifest)?;

    Ok((root, manifest))
}

fn open(root: &Path) -> io::Result<Manifest> {
    let path = root.join(MANIFEST);
    let bytes = fs::read(&path).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            io::Error::new(
                e.kind(),
                format!("Select a workflow folder containing {MANIFEST}."),
            )
        } else {
            e
        }
    })?;
    let mut manifest: Manifest = serde_json::from_slice(&bytes)?;

    let s = &manifest.settings;
    let compatible = match manifest.version {
        1 => s.legacy_dft.is_some() && s.method == Method::default(),
        2 => s.legacy_dft.is_none() && !s.method.keyword.is_empty(),
        _ => false,
    };

    validate(
        compatible
            && manifest
                .stages
                .iter()
                .flatten()
                .all(|v| orca::is_bare_file_name(v) && v.starts_with("stage-"))
            && fingerprint(root, &manifest)? == manifest.fingerprint,
        "Workflow model has changed or is incompatible. Prepare a new run.",
    )?;

    if let Some(dft) = manifest.settings.legacy_dft.take() {
        manifest.settings.method.keyword = if dft { "r2SCAN-3c" } else { "XTB2" }.into();
        manifest.version = 2;
        manifest.fingerprint = fingerprint(root, &manifest)?;
    }

    Ok(manifest)
}

fn stage_params(s: &Settings, stage: usize) -> OrcaParams {
    let task = match stage {
        1 => OrcaTask::Scan,
        2 => OrcaTask::TransitionState,
        _ => OrcaTask::Optimize,
    };

    OrcaParams {
        task: if s.water { task } else { OrcaTask::Qmmm },
        qmmm_calculation: task,
        qmmm_opt: stage >= 3,
        solvation: if s.water {
            orca::water_solvation(&s.method.keyword)
        } else {
            Solvation::None
        },
        charge: s.qm_charge(),
        multiplicity: s.multiplicity,
        nprocs: s.cores,
        opt_max_iter: if stage == 1 || stage >= 3 { 500 } else { 0 },
        ..s.method.params()
    }
}

fn params(
    s: &Settings,
    model: &Model,
    ff: Option<Arc<str>>,
    x: &Atoms,
    stage: usize,
) -> io::Result<OrcaParams> {
    let mut p = OrcaParams {
        geometry: input_geometry::xyz_rows(x),
        qmmm_ff: FF.into(),
        prepared_qmmm_ff: ff,
        qm_atoms: ranges(model.qm.iter().copied()),
        active_atoms: ranges(model.active.iter().copied()),
        scan: Vec::new(),
        scan_simultaneous: true,
        ..stage_params(s, stage)
    };
    p.plots.wavefunction = false;

    if stage == 1 {
        for ((&[a, b], change), start) in model.pairs.iter().zip(&s.changes).zip(model.distances(x))
        {
            validate(
                if change.forming {
                    start > change.end
                } else {
                    start < change.end
                },
                "Scan target is on the wrong side of the relaxed distance.",
            )?;
            p.scan.push(ScanCoord {
                atoms: [a as u32, b as u32, 0, 0],
                start: orca::round_to(start, 3),
                end: change.end,
                steps: s.steps,
                ..Default::default()
            });
        }
    }

    Ok(p)
}

pub(crate) fn preview(p: &Prepared, model: &Model) -> io::Result<String> {
    Ok(
        params(&p.settings, model, p.force_field.clone(), &model.atoms, 0)?
            .make_input_abridged("Pocket or TS reaction", 8),
    )
}

fn job(root: &Path, stage: usize, params: &OrcaParams, coords: &Atoms) -> io::Result<OrcaJob> {
    let mut sources = qc::load(root)?;
    let mut atoms = coords.iter();
    for src in &mut sources {
        let m = src.molecule.common_mut();
        for &i in &src.indices {
            let Some(&(el, pos)) = atoms.next() else {
                return Err(io::Error::other("Incomplete stage geometry."));
            };

            validate(m.atoms[i].element == el, "Stage atom order changed.")?;
            m.atom_posits[i] = pos;
            m.atoms[i].posit = pos;
        }
        m.path = None;
    }

    validate(atoms.next().is_none(), "Unexpected extra atoms.")?;
    let mut job = OrcaJob::from_params(params, STAGES[stage], None);
    job.add_inputs(
        if params.task == OrcaTask::Qmmm {
            "reactant.xyz"
        } else {
            "input.inp"
        },
        sources.into(),
    );

    Ok(job)
}

/// Runs and checks the ORCA stages, updating the saved manifest and progress display.
struct Workflow<'a> {
    manifest: Manifest,
    report: Report,
    model: Model,
    ff: Option<Arc<str>>,
    control: &'a RunControl,
    progress: &'a Progress,
    until: Option<Until>,
}

impl Workflow<'_> {
    fn stage(&mut self, index: usize, x: &Atoms) -> io::Result<Option<Atoms>> {
        let r = &mut self.report;
        let s = &r.settings;
        r.next = index;

        if self.control.is_abort_requested() {
            return Err(io::Error::other(
                "Stopped. Completed stages can be resumed.",
            ));
        }

        let p = params(s, &self.model, self.ff.clone(), x, index)?;
        let done = self.manifest.stages[index].is_some();
        let dir = if let Some(name) = &self.manifest.stages[index] {
            r.root.join(name)
        } else {
            if self.until.is_none() || (self.until == Some(Until::Scan) && index > 1) {
                return Ok(None);
            }

            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let name = format!("stage-{}-{stamp}", index + 1);
            let dir = r.root.join(&name);
            fs::create_dir(&dir)?;
            self.control.set_note("Starting calculation…");
            self.progress.stage(index, StageStatus::Running, r, &p);
            orca::run_in(job(&r.root, index, &p, x)?, self.control, dir.clone())?;
            self.manifest.stages[index] = Some(name);
            save(&r.root, &self.manifest)?;
            if self.until == Some(Until::Next) {
                self.until = None;
            }

            dir
        };

        self.progress.stage(index, StageStatus::Checking, r, &p);
        if let Some(ff) = &self.ff {
            validate(
                fs::read(dir.join(FF))? == ff.as_bytes(),
                "Force field changed between stages.",
            )?;
        }

        if done {
            validate(
                fs::read_to_string(dir.join("input.inp"))? == p.make_input(STAGES[index]),
                "Saved input does not match its parent. Retry this stage.",
            )?;
            if !s.water {
                let input = analysis::geometry(&dir.join("reactant.xyz"), &self.model)?;
                validate(
                    analysis::close(x, &input, 0.000002),
                    "Input geometry disagrees with its parent.",
                )?;
            }
        }

        let text = fs::read_to_string(dir.join("input.out"))?;
        let version = output::version(&text);
        if index == 0 {
            r.version = version;
        }

        validate(
            version == r.version,
            "ORCA version changed within this path.",
        )?;

        let mut energy = analysis::energy(
            &text,
            s.water,
            if index == 1 { s.steps as usize } else { 1 },
        )?;

        let xyz = if index == 1 {
            let profile = analysis::scan(&dir, &text, &self.model, s, x)?;
            r.energies = profile.energies;
            validate(
                (r.energies.last().unwrap() - energy).abs() < 1e-5,
                "Last scan point disagrees with the output.",
            )?;
            r.scan_dir = Some(dir.clone());
            r.observations.changes.extend(profile.observations.changes);
            r.observations.jumps = profile.observations.jumps;
            if let Some(j) = r.observations.jumps.first()
                && self.manifest.frame.is_none()
            {
                return Err(io::Error::other(format!(
                    "Frame {} · {} changed by {:.2} Å. Review observed changes before selecting a frame.",
                    j.frame,
                    r.pair_label(j.pair),
                    (j.after - j.before).abs()
                )));
            }

            let frame = analysis::peak(&r.energies, self.manifest.frame)?;
            r.frame = Some(frame);
            energy = r.energies[frame - 1];

            dir.join(format!("input.{frame:03}.xyz"))
        } else {
            dir.join("input.xyz")
        };

        let result = analysis::geometry(&xyz, &self.model)?;
        let mut hash = DefaultHasher::new();
        text.hash(&mut hash);
        if index == 1 {
            for n in 1..=r.energies.len() {
                fs::read(dir.join(format!("input.{n:03}.xyz")))?.hash(&mut hash);
                r.energies[n - 1].to_bits().hash(&mut hash);
            }
        } else {
            fs::read(&xyz)?.hash(&mut hash);
        }

        if index == 2 {
            fs::read(dir.join("input.hess"))?.hash(&mut hash);
        }

        let output_hash = hash.finish();
        if let Some(previous) = &self.manifest.results[index] {
            validate(
                previous.output_hash == output_hash,
                "Saved output changed. Retry this stage.",
            )?;
        }

        validate(
            x.iter()
                .zip(&result)
                .enumerate()
                .all(|(i, ((_, p), (_, q)))| {
                    self.model.active.contains(&i) || (*p - *q).magnitude_squared() < 1e-8
                }),
            "Fixed atoms moved. Check the region or atom ordering.",
        )?;

        r.points[index] = Some(Point {
            dir: dir.clone(),
            xyz,
            energy,
            distances: self.model.distances(&result),
            product: None,
        });

        if index != 1 {
            connectivity::Tracker::default().observe(
                &self.model,
                &self.model.atoms,
                &result,
                index,
                None,
                &mut r.observations,
            );
        }

        match index {
            0 => validate(
                !analysis::endpoint(&self.model, s, &result)?,
                "Relaxation did not retain the reactant.",
            )?,
            2 => {
                let (frequency, mode) =
                    analysis::displacements(&dir, &text, &self.model, s, &result)?;
                r.frequency = Some(frequency);
                r.mode = Some(mode);
            }
            3 | 4 => {
                let product = analysis::endpoint(&self.model, s, &result)?;
                r.points[index].as_mut().unwrap().product = Some(product);
                validate(
                    energy < r.points[2].as_ref().unwrap().energy,
                    "Endpoint is above the saddle.",
                )?;
                if index == 4 {
                    validate(
                        r.points[3].as_ref().unwrap().product != Some(product),
                        "Both branches lead to the same side.",
                    )?;
                }
            }
            _ => {}
        }

        if !done || (self.until.is_some() && (self.manifest.results[index].is_none() || index == 1))
        {
            let geometry = r.points[index]
                .as_ref()
                .unwrap()
                .xyz
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            self.manifest.results[index] = Some(CheckedStage {
                orca: version,
                energy_hartree: energy,
                geometry,
                output_hash,
            });
            save(&r.root, &self.manifest)?;
        }

        r.next = index + 1;
        self.progress.stage(index, StageStatus::Complete, r, &p);

        Ok(Some(result))
    }

    fn advance(&mut self) -> io::Result<()> {
        let initial = self.model.atoms.clone();
        let Some(relaxed) = self.stage(0, &initial)? else {
            return Ok(());
        };

        let seed = if self.manifest.seed {
            let mut guess = analysis::geometry(&self.report.root.join("seed.xyz"), &self.model)?;
            if self.manifest.align_ligand {
                let first = self.model.first_ligand;
                let heavy = |x: &Atoms| {
                    x[first..]
                        .iter()
                        .filter(|a| a.0 != Element::Hydrogen)
                        .map(|a| a.1)
                        .collect::<Vec<_>>()
                };

                let fit = crate::superposition::fit(&heavy(&relaxed), &heavy(&guess))
                    .map_err(io::Error::other)?;
                guess[..first].clone_from_slice(&relaxed[..first]);
                for (_, p) in &mut guess[first..] {
                    *p = fit.apply(*p);
                }
            }

            guess
        } else if let Some(peak) = self.stage(1, &relaxed)? {
            peak
        } else {
            return Ok(());
        };

        if self.stage(2, &seed)?.is_none() {
            return Ok(());
        }

        for i in 0..2 {
            let x = self.report.mode.as_ref().unwrap()[i].clone();
            if self.stage(3 + i, &x)?.is_none() {
                break;
            }
        }

        Ok(())
    }
}

pub(crate) fn run(
    request: Request,
    control: &RunControl,
    progress: &Progress,
) -> io::Result<Report> {
    let (root, manifest, until) = match request {
        Request::Start(prepared, until) => {
            let (root, manifest) = create(prepared)?;

            (root, manifest, Some(until))
        }
        Request::Open(root) => {
            let manifest = open(&root)?;

            (root, manifest, None)
        }
        Request::Continue {
            root,
            until,
            retry,
            frame,
        } => {
            let mut manifest = open(&root)?;

            if let Some(i) = retry {
                validate(i < 5, "Invalid stage.")?;
                if i == 1 && manifest.seed {
                    manifest.seed = false;
                    manifest.align_ligand = false;
                    manifest.fingerprint = fingerprint(&root, &manifest)?;
                }

                manifest.stages[i] = None;
                manifest.results[i] = None;
                if i <= 2 {
                    manifest.stages[i..].fill(None);
                    manifest.results[i..].fill_with(|| None);
                    manifest.frame = if i == 2 { frame } else { None };
                }
                save(&root, &manifest)?;
            }

            (root, manifest, Some(until))
        }
    };

    control.set_directory(&root);
    progress.begin(&manifest, until);

    let inputs = qc::load(&root)?;
    let model = Model::build(&inputs, &manifest.settings)?;
    let atom_labels = connectivity::labels(&inputs, manifest.settings.water);
    drop(inputs);
    let ff: Option<Arc<str>> = if manifest.settings.water {
        None
    } else {
        Some(Arc::from(fs::read_to_string(root.join(FF))?))
    };

    let mm_charge = ff
        .as_deref()
        .map(|ff| model.partial_charge(ff))
        .transpose()?;

    let report = Report {
        root,
        name: manifest.name.clone(),
        settings: manifest.settings.clone(),
        signature: model.signature.clone(),
        seeded: manifest.seed,
        points: Default::default(),
        energies: Vec::new(),
        frame: None,
        frequency: None,
        version: None,
        problem: None,
        next: 0,
        mode: None,
        pairs: model.pairs.clone(),
        rule_pairs: model.rule_pairs.clone(),
        observations: Observations::default(),
        atom_labels,
        elements: model.atoms.iter().map(|a| a.0).collect(),
        mm_charge,
        scan_dir: None,
    };

    let mut workflow = Workflow {
        report,
        manifest,
        model,
        ff,
        control,
        progress,
        until,
    };

    if let Err(e) = workflow.advance() {
        let r = &mut workflow.report;
        r.problem = Some(format!("{} · {e}", STAGES[r.next.min(4)]));
    }

    Ok(workflow.report)
}
