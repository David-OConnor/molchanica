//! Sampled ORCA energies and their corresponding geometries.

use std::{
    fs::{self, File},
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
};

use bio_files::{Xyz, orca::output};
use lin_alg::f64::Vec3;
use na_seq::Element;

use super::{
    KCAL_PER_HARTREE,
    orca::{frame_energy, scan_coordinates},
    pocket::{self, Point, Report},
};
use crate::external_tools::RunControl;

const SCAN: &str = ".relaxscanact.dat";
const IRC: &str = "_IRC_Full_trj.xyz";

pub(crate) fn is_pes_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|name| {
            name.ends_with(SCAN)
                || name.ends_with(".allxyz")
                || (name.contains("_IRC_") && name.ends_with("_trj.xyz"))
        })
}

/// ORCA output used to load a downhill path, trajectory or relaxed scan.
#[derive(Clone)]
pub(crate) enum Source {
    Downhill(PathBuf),
    Trajectory(PathBuf),
    Scan(PathBuf),
}

impl Source {
    pub fn direct(path: &Path) -> Option<Self> {
        let name = path.file_name()?.to_str()?;
        if name == "pocket.json" {
            return Some(Self::Downhill(path.to_owned()));
        }
        if name.ends_with("_trj.xyz") {
            return Some(Self::Trajectory(path.to_owned()));
        }
        if name.ends_with(SCAN) || name.ends_with(".allxyz") {
            return Some(Self::Scan(path.to_owned()));
        }

        None
    }

    pub fn companions(path: &Path, has_scan: bool) -> Vec<Self> {
        let mut sources = Vec::new();
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            return sources;
        };

        let file = |suffix: &str| path.with_file_name(format!("{stem}{suffix}"));
        if let Some(dir) = path.parent()
            && let Some(root) = dir.parent()
            && dir
                .file_name()
                .is_some_and(|s| s.to_string_lossy().starts_with("stage-"))
            && root.join("pocket.json").is_file()
        {
            sources.push(Self::Downhill(root.join("pocket.json")));
        }

        let full = file(IRC);
        if full.is_file() {
            sources.push(Self::Trajectory(full));
        } else {
            for side in ["_IRC_B_trj.xyz", "_IRC_F_trj.xyz"] {
                let path = file(side);
                if path.is_file() {
                    sources.push(Self::Trajectory(path));
                }
            }
        }

        if has_scan || file(SCAN).is_file() || file(".allxyz").is_file() {
            sources.push(Self::Scan(file(SCAN)));
        }
        if sources.is_empty() && file("_trj.xyz").is_file() {
            sources.push(Self::Trajectory(file("_trj.xyz")));
        }

        sources
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Downhill(_) => "Reaction profile",
            Self::Trajectory(path) => match path.to_string_lossy() {
                s if s.ends_with(IRC) => "IRC profile",
                s if s.ends_with("_IRC_F_trj.xyz") => "Forward IRC",
                s if s.ends_with("_IRC_B_trj.xyz") => "Backward IRC",
                _ => "Optimization profile",
            },
            Self::Scan(_) => "Relaxed scan",
        }
    }

    pub fn load(&self, log: &str, report: Option<&Report>) -> io::Result<Data> {
        match self {
            Self::Downhill(path) => {
                if let Some(r) = report {
                    return downhill(r);
                }

                let root = path
                    .parent()
                    .ok_or_else(|| io::Error::other("No workflow folder."))?;
                let r = pocket::run(
                    pocket::Request::Open(root.to_owned()),
                    &RunControl::default(),
                    &pocket::Progress::default(),
                )?;

                downhill(&r)
            }
            Self::Trajectory(path) => {
                let mut reader = Geometries::default();
                let samples = reader.trajectory(path)?;
                if samples.len() < 2 || samples.iter().all(|s| s.energy == 0.) {
                    return Err(io::Error::other(
                        "Need two or more trajectory frames with energies.",
                    ));
                }

                Ok(Data::new(self.label(), samples, reader, Vec::new()))
            }
            Self::Scan(path) => scan(path, log),
        }
    }
}

/// Energy, geometry and any scan coordinates at one point on the potential energy surface.
pub(crate) struct Sample {
    pub energy: f64,
    pub coordinates: Vec<f64>,
    pub positions: Vec<Vec3>,
}

/// Samples and axis labels for a potential energy plot, with indices of the energy extrema.
pub(crate) struct Data {
    pub title: &'static str,
    pub samples: Vec<Sample>,
    pub elements: Vec<Element>,
    pub indices: Vec<usize>,
    pub axes: Vec<String>,
    pub ts: Option<usize>,
    pub grid: Option<Grid>,
    pub warning: Option<String>,
    pub subset: Option<&'static str>,
    pub paired: bool,
    pub distance: Vec<f64>,
    pub lowest: usize,
    pub highest: usize,
}

impl Data {
    fn new(
        title: &'static str,
        samples: Vec<Sample>,
        reader: Geometries,
        axes: Vec<String>,
    ) -> Self {
        let mut distance = vec![0.];
        for pair in samples.windows(2) {
            let step = pair[0]
                .positions
                .iter()
                .zip(&pair[1].positions)
                .map(|(a, b)| (*a - *b).magnitude_squared())
                .sum::<f64>()
                .sqrt();
            distance.push(distance.last().unwrap() + step);
        }

        let lowest = (0..samples.len())
            .min_by(|&i, &j| samples[i].energy.total_cmp(&samples[j].energy))
            .unwrap();
        let highest = (0..samples.len())
            .max_by(|&i, &j| samples[i].energy.total_cmp(&samples[j].energy))
            .unwrap();

        let subset = if reader.ligand_count.is_some() {
            Some("Ligand atoms")
        } else if reader.keep.len() < reader.order.len() {
            Some("Atoms within 4 Å of the initial scan sites")
        } else {
            None
        };

        Self {
            title,
            samples,
            elements: reader.elements,
            indices: reader.keep,
            axes,
            ts: None,
            grid: None,
            warning: None,
            subset,
            paired: false,
            distance,
            lowest,
            highest,
        }
    }

    pub fn relative(&self, i: usize, zero: usize) -> f64 {
        (self.samples[i].energy - self.samples[zero].energy) * KCAL_PER_HARTREE
    }
}

/// Maps two scan coordinates to samples and marks interior energy minima.
pub(crate) struct Grid {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Scan row at each (x, y), with y varying fastest.
    pub rows: Vec<usize>,
    /// Interior samples lower than all eight neighbors.
    pub lows: Vec<usize>,
}

impl Grid {
    fn from_samples(samples: &[Sample]) -> Option<Self> {
        fn axis(samples: &[Sample], k: usize) -> Vec<f64> {
            let mut a: Vec<_> = samples.iter().map(|s| s.coordinates[k]).collect();
            a.sort_by(f64::total_cmp);
            a.dedup();

            a
        }

        let x = axis(samples, 0);
        let y = axis(samples, 1);
        if x.len() < 2 || y.len() < 2 || x.len().checked_mul(y.len())? != samples.len() {
            return None;
        }

        let mut rows = vec![usize::MAX; samples.len()];
        for (row, s) in samples.iter().enumerate() {
            let i = x
                .binary_search_by(|v| v.total_cmp(&s.coordinates[0]))
                .ok()?;
            let j = y
                .binary_search_by(|v| v.total_cmp(&s.coordinates[1]))
                .ok()?;
            let cell = &mut rows[i * y.len() + j];
            if *cell != usize::MAX {
                return None;
            }

            *cell = row;
        }

        let mut lows = Vec::new();
        for i in 1..x.len() - 1 {
            for j in 1..y.len() - 1 {
                let row = rows[i * y.len() + j];
                if (i - 1..=i + 1).all(|a| {
                    (j - 1..=j + 1).all(|b| {
                        let other = rows[a * y.len() + b];

                        other == row || samples[row].energy < samples[other].energy
                    })
                }) {
                    lows.push(i * y.len() + j);
                }
            }
        }

        lows.sort_by(|&i, &j| samples[rows[i]].energy.total_cmp(&samples[rows[j]].energy));

        Some(Self { x, y, rows, lows })
    }
}

/// Checks atom order and keeps the same subset of atoms across trajectory frames.
#[derive(Default)]
struct Geometries {
    order: Vec<Element>,
    elements: Vec<Element>,
    // In a pocket workflow the reactants occupy the last atoms.
    ligand_count: Option<usize>,
    center_atoms: Vec<usize>,
    keep: Vec<usize>,
}

impl Geometries {
    fn positions(&mut self, xyz: &Xyz) -> io::Result<Vec<Vec3>> {
        let atoms = &xyz.atoms;
        if atoms.is_empty()
            || atoms
                .iter()
                .any(|a| !a.posit.magnitude_squared().is_finite())
        {
            return Err(io::Error::other(
                "Missing or invalid trajectory coordinates.",
            ));
        }

        if self.order.is_empty() {
            self.order = atoms.iter().map(|a| a.element).collect();
            let n = atoms.len();
            if let Some(count) = self.ligand_count {
                if count == 0 || count > n {
                    return Err(io::Error::other("Invalid ligand atom count."));
                }

                self.keep = (n - count..n).collect();
            } else if n > 250
                && !self.center_atoms.is_empty()
                && self.center_atoms.iter().all(|&i| i < n)
            {
                self.keep = (0..n)
                    .filter(|&i| {
                        self.center_atoms
                            .iter()
                            .any(|&j| (atoms[i].posit - atoms[j].posit).magnitude_squared() <= 16.)
                    })
                    .collect();
            } else {
                self.keep = (0..n).collect();
            }

            self.elements = self.keep.iter().map(|&i| atoms[i].element).collect();
        } else if self
            .order
            .iter()
            .copied()
            .ne(atoms.iter().map(|a| a.element))
        {
            return Err(io::Error::other(
                "Atom count or order changed between frames.",
            ));
        }

        Ok(self.keep.iter().map(|&i| atoms[i].posit).collect())
    }

    fn trajectory(&mut self, path: &Path) -> io::Result<Vec<Sample>> {
        let mut frames = Vec::new();
        read_frames(path, |xyz| {
            let energy = frame_energy(&xyz.comment)
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    io::Error::other(format!(
                        "Missing energy in {} at frame {}.",
                        path.display(),
                        frames.len() + 1
                    ))
                })?;
            frames.push(Sample {
                energy,
                coordinates: Vec::new(),
                positions: self.positions(&xyz)?,
            });

            Ok(())
        })?;

        Ok(frames)
    }
}

/// Stream ORCA XYZ and allxyz files one structure at a time.
fn read_frames(path: &Path, mut visit: impl FnMut(Xyz) -> io::Result<()>) -> io::Result<()> {
    let mut input = BufReader::new(File::open(path)?);
    let mut frame = String::new();
    loop {
        frame.clear();
        if input.read_line(&mut frame)? == 0 {
            break;
        }
        if matches!(frame.trim(), "" | ">") {
            continue;
        }

        let n = frame
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| io::Error::other("Expected XYZ atom count."))?;
        for _ in 0..=n {
            if input.read_line(&mut frame)? == 0 {
                return Err(io::Error::other("Truncated XYZ trajectory."));
            }
        }

        let xyz = Xyz::new(&frame)?;
        if xyz.atoms.len() != n {
            return Err(io::Error::other("Wrong atom count in trajectory."));
        }

        visit(xyz)?;
    }

    Ok(())
}

fn downhill(r: &Report) -> io::Result<Data> {
    let (left, right) = r.ends().ok_or_else(|| {
        io::Error::other(r.problem.clone().unwrap_or_else(|| {
            "Finish both downhill optimizations to view the reaction profile.".into()
        }))
    })?;
    let ts = r.points[2]
        .as_ref()
        .ok_or_else(|| io::Error::other("Missing TS geometry."))?;

    let mut reader = Geometries {
        ligand_count: Some(r.signature.ligands.iter().map(Vec::len).sum()),
        ..Default::default()
    };
    let reference = reader.positions(&Xyz::load(&ts.xyz)?)?;
    let mut missing = false;

    let mut branch = |end: &Point| -> io::Result<Vec<Sample>> {
        let positions = reader.positions(&Xyz::load(&end.xyz)?)?;
        let path = end.dir.join("input_trj.xyz");
        if !path.is_file() {
            missing = true;

            return Ok(vec![Sample {
                energy: end.energy,
                coordinates: Vec::new(),
                positions,
            }]);
        }

        let frames = reader.trajectory(&path)?;
        if !frames.last().is_some_and(|last| {
            (last.energy - end.energy).abs() < 1e-5
                && last
                    .positions
                    .iter()
                    .zip(&positions)
                    .all(|(p, q)| (*p - *q).magnitude_squared() < 1e-6)
        }) {
            return Err(io::Error::other(format!(
                "Trajectory does not end at the checked geometry and energy in {}.",
                end.dir.display()
            )));
        }

        Ok(frames)
    };

    let mut samples = branch(left)?;
    samples.reverse();
    let center = samples.len();
    samples.push(Sample {
        energy: ts.energy,
        positions: reference,
        coordinates: Vec::new(),
    });
    samples.extend(branch(right)?);

    let first = reader.order.len() - reader.elements.len();
    let mut axes = Vec::new();
    for (&[a, b], change) in r.pairs.iter().zip(&r.settings.changes) {
        if a < first || b < first || a >= reader.order.len() || b >= reader.order.len() {
            continue;
        }

        let action = if change.forming { "Form" } else { "Break" };
        axes.push(format!(
            "{action} {}–{} (Å)",
            reader.order[a].to_letter(),
            reader.order[b].to_letter()
        ));
        for s in &mut samples {
            s.coordinates
                .push((s.positions[a - first] - s.positions[b - first]).magnitude());
        }
    }

    let mut data = Data::new("Downhill optimizations", samples, reader, axes);
    data.ts = Some(center);
    if missing {
        data.warning =
            Some("Missing trajectory. Only the checked endpoint is shown on that side.".into());
    }

    Ok(data)
}

fn scan(path: &Path, log: &str) -> io::Result<Data> {
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::other("No scan directory."))?;
    let name = path.file_name().unwrap().to_string_lossy();
    let base = name
        .strip_suffix(SCAN)
        .or_else(|| name.strip_suffix(".allxyz"))
        .unwrap_or(&name);
    let file = |suffix: &str| dir.join(format!("{base}{suffix}"));
    let input = fs::read_to_string(file(".inp")).unwrap_or_else(|_| {
        let Some((head, _)) = log.rsplit_once("****END OF INPUT****") else {
            return String::new();
        };

        head.rsplit_once("INPUT FILE")
            .map_or("", |(_, s)| s)
            .lines()
            .filter_map(|line| {
                line.trim_start()
                    .strip_prefix('|')?
                    .split_once('>')
                    .map(|(_, s)| s)
            })
            .collect::<Vec<_>>()
            .join("\n")
    });
    let (coords, simultaneous) = scan_coordinates(&input);
    let mut reader = Geometries {
        center_atoms: coords
            .iter()
            .flat_map(|c| c.atoms().iter().map(|&i| i as usize))
            .collect(),
        ..Default::default()
    };

    let mut rows = output::relaxed_scan(dir, base, log);
    if rows.is_none()
        && log.is_empty()
        && let Ok(out) = fs::read_to_string(file(".out"))
    {
        rows = output::relaxed_scan(dir, base, &out);
    }
    let from_xyz = rows.is_none();
    let mut samples: Vec<_> = rows
        .unwrap_or_default()
        .into_iter()
        .map(|mut row| {
            let energy = row.pop().unwrap();

            Sample {
                energy,
                coordinates: row,
                positions: Vec::new(),
            }
        })
        .collect();

    let all = file(".allxyz");
    let mut warning = None;
    if all.is_file() {
        let mut n = 0;
        let result = read_frames(&all, |xyz| {
            let energy = frame_energy(&xyz.comment).filter(|e| e.is_finite());
            if from_xyz {
                let positions: Vec<_> = xyz.atoms.iter().map(|a| a.posit).collect();
                let coordinates = coords
                    .iter()
                    .map(|c| c.measure(&positions))
                    .collect::<Option<Vec<_>>>()
                    .unwrap_or_default();
                // Use requested values to avoid splitting grid lines on coordinate rounding.
                let coordinates = coordinates
                    .into_iter()
                    .zip(&coords)
                    .map(|(v, c)| {
                        let step = (c.end - c.start) / c.steps.saturating_sub(1).max(1) as f64;
                        if step == 0. {
                            return v;
                        }

                        let nearest = c.start + step * ((v - c.start) / step).round();

                        if (nearest - v).abs() < 0.001 {
                            nearest
                        } else {
                            v
                        }
                    })
                    .collect();
                samples.push(Sample {
                    energy: energy
                        .ok_or_else(|| io::Error::other("Missing allxyz frame energy."))?,
                    coordinates,
                    positions: Vec::new(),
                });
            }

            let sample = samples
                .get_mut(n)
                .ok_or_else(|| io::Error::other("Extra allxyz frames."))?;
            if energy.is_some_and(|e| (e - sample.energy).abs() > 1e-5) {
                return Err(io::Error::other("Scan and allxyz energies disagree."));
            }

            sample.positions = reader.positions(&xyz)?;
            n += 1;

            Ok(())
        });
        if let Err(e) = result {
            if from_xyz {
                return Err(e);
            }

            warning = Some(format!("{e} Ignoring allxyz frames."));
            for s in &mut samples {
                s.positions.clear();
            }
            reader.order.clear();
            reader.elements.clear();
            reader.keep.clear();
        }
    }

    if samples.is_empty() {
        return Err(io::Error::other(
            "No relaxed scan energies. Open the matching .relaxscanact.dat or ORCA output.",
        ));
    }

    if from_xyz && samples.iter().all(|s| s.energy == 0.) {
        return Err(io::Error::other(
            "Only zero placeholder energies in allxyz. Open the actual energy table or ORCA output.",
        ));
    }

    for (i, s) in samples
        .iter_mut()
        .enumerate()
        .filter(|(_, s)| s.positions.is_empty())
    {
        let path = file(&format!(".{:03}.xyz", i + 1));
        if path.is_file() {
            let xyz = Xyz::load(&path)?;
            // Some QM/MM runs put placeholder zeros in numbered XYZ files.
            if frame_energy(&xyz.comment).is_some_and(|e| e != 0. && (e - s.energy).abs() > 1e-5) {
                warning = Some(
                    "Skipped numbered geometries whose energies disagree with the scan.".into(),
                );
                continue;
            }

            s.positions = reader.positions(&xyz)?;
        }
    }

    let n = samples[0].coordinates.len();
    if samples
        .iter()
        .any(|s| s.coordinates.len() != n || s.coordinates.iter().any(|v| !v.is_finite()))
    {
        return Err(io::Error::other("Inconsistent scan coordinates."));
    }

    let axes = (0..n)
        .map(|i| {
            if coords.len() == n {
                let c = &coords[i];

                format!("{} ({})", c.name(), c.kind.unit().trim())
            } else {
                format!("Coordinate {}", i + 1)
            }
        })
        .collect();
    let mut data = Data::new("Relaxed scan", samples, reader, axes);
    data.paired = simultaneous && n > 1;
    if n == 2 && !data.paired {
        data.grid = Grid::from_samples(&data.samples);
        if let [x, y] = coords.as_slice()
            && data.grid.is_some()
            && u64::from(x.steps) * u64::from(y.steps) != data.samples.len() as u64
        {
            warning = Some("Partial scan. Only the sampled rectangle is shown.".into());
        }
    }

    data.warning = warning;

    Ok(data)
}
