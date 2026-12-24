//! Progress notes for a running calculation, read from its output as the program writes it, e.g.
//! "Optimization cycle 3 (max 78) · SCF iteration 7".

mod goat;

use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use crate::external_tools::{RunControl, Tool};

/// How often the output is checked for new lines.
const POLL_INTERVAL: Duration = Duration::from_millis(500);

/// Turns a program's output, a line at a time, into a progress summary.
pub trait ProgressParser: Send {
    fn line(&mut self, line: &str);

    /// Returns whether auxiliary files or time may have changed the summary.
    fn poll(&mut self) -> bool {
        false
    }

    fn summary(&self) -> Option<String>;
}

/// Reads a program's output as it grows, and posts its progress as the run's note. Stops when
/// dropped.
pub struct ProgressWatcher {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ProgressWatcher {
    /// `locate` finds the output, which may appear only after the run starts.
    pub fn start(
        control: &RunControl,
        mut parser: impl ProgressParser + 'static,
        mut locate: impl FnMut() -> Option<PathBuf> + Send + 'static,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let control = control.clone();

        let thread = thread::Builder::new()
            .name("progress".into())
            .spawn(move || {
                let mut tail = None;
                let mut posted = None;

                while !stopped.load(Ordering::Acquire) {
                    if tail.is_none() {
                        tail = locate()
                            .and_then(|path| File::open(path).ok())
                            .map(Tail::new);
                    }

                    let read = tail
                        .as_mut()
                        .is_some_and(|tail| tail.read(|line| parser.line(line)));
                    if (parser.poll() || read)
                        && let Some(summary) = parser.summary()
                        && posted.as_ref() != Some(&summary)
                    {
                        control.set_note(summary.clone());
                        posted = Some(summary);
                    }

                    thread::park_timeout(POLL_INTERVAL);
                }
            })
            .ok();

        Self { stop, thread }
    }

    /// The main output of a run in `directory`, if `tool` writes one we can read.
    pub fn for_tool(tool: Tool, directory: &Path, control: &RunControl) -> Option<Self> {
        let run_logs = directory.join("run_logs");

        match tool {
            Tool::Psi4 => Some(Self::start(control, Psi4::default(), move || {
                psi4_output(&run_logs)
            })),
            Tool::PyScf => Some(Self::start(control, PyScf::default(), move || {
                newest_run_log(&run_logs, "stdout.txt")
            })),
            _ => None,
        }
    }
}

impl Drop for ProgressWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);

        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

/// A growing file, read a line at a time.
struct Tail {
    file: File,
    /// Bytes read past the last complete line.
    partial: Vec<u8>,
}

impl Tail {
    fn new(file: File) -> Self {
        Self {
            file,
            partial: Vec::new(),
        }
    }

    /// Pass each line completed since the last read to `line`. Returns whether there were any.
    fn read(&mut self, mut line: impl FnMut(&str)) -> bool {
        // Rewritten from the start, e.g. by a later run in the same folder.
        let position = self.file.stream_position().unwrap_or_default();
        if self.file.metadata().is_ok_and(|meta| meta.len() < position) {
            let _ = self.file.seek(SeekFrom::Start(0));
            self.partial.clear();
        }

        let before = self.partial.len();
        if self.file.read_to_end(&mut self.partial).is_err() || self.partial.len() == before {
            return false;
        }

        let Some(end) = self.partial.iter().rposition(|&byte| byte == b'\n') else {
            return false;
        };
        let complete: Vec<u8> = self.partial.drain(..=end).collect();

        for raw in complete[..end].split(|&byte| byte == b'\n') {
            let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
            line(&String::from_utf8_lossy(raw));
        }

        true
    }
}

/// The run-log folder `bio_tools` made most recently, under `run_logs/<tool>/`, if it has `file`.
fn newest_run_log(run_logs: &Path, file: &str) -> Option<PathBuf> {
    let mut runs: Vec<PathBuf> = fs::read_dir(run_logs)
        .ok()?
        .flatten()
        .filter_map(|tool| fs::read_dir(tool.path()).ok())
        .flatten()
        .flatten()
        .map(|run| run.path().join(file))
        .filter(|path| path.is_file())
        .collect();
    runs.sort();

    runs.pop()
}

/// Psi4 writes `output.dat` in a temporary folder; the run log's artifact list names it.
fn psi4_output(run_logs: &Path) -> Option<PathBuf> {
    let manifest = fs::read_to_string(newest_run_log(run_logs, "artifacts.txt")?).ok()?;

    manifest
        .lines()
        .filter_map(|line| line.split_once(": "))
        .find(|(entry, _)| entry.ends_with("-psi4"))
        .map(|(_, folder)| Path::new(folder.trim()).join("output.dat"))
        .filter(|path| path.is_file())
}

/// What a run is doing, from the outermost loop in.
#[derive(Default)]
struct Stages {
    /// E.g. a scan step, an NEB or IRC iteration, or a finite-difference displacement.
    outer: Option<String>,
    /// A geometry optimization cycle.
    cycle: Option<String>,
    /// The step in progress, e.g. an SCF iteration.
    step: Option<String>,
}

impl Stages {
    fn summary(&self) -> Option<String> {
        let parts: Vec<&str> = [&self.outer, &self.cycle, &self.step]
            .into_iter()
            .flatten()
            .map(String::as_str)
            .collect();

        (!parts.is_empty()).then(|| parts.join(" · "))
    }

    fn set_step(&mut self, step: impl Into<String>) {
        self.step = Some(step.into());
    }
}

/// E.g. "Optimization cycle 3 (max 78)".
fn counted(label: &str, n: u32, max: Option<u32>) -> String {
    match max {
        Some(max) => format!("{label} {n} (max {max})"),
        None => format!("{label} {n}"),
    }
}

/// The unsigned integers in `text`, in order.
fn integers(text: &str) -> impl Iterator<Item = u32> + '_ {
    text.split(|c: char| !c.is_ascii_digit())
        .filter_map(|part| part.parse().ok())
}

fn last_integer(text: &str) -> Option<u32> {
    integers(text).last()
}

fn is_number(token: &str) -> bool {
    token.parse::<f64>().is_ok()
}

/// "Displacement 3 of 40", or ORCA's "Calculating on displaced geometry 3 (of 40)", as (3, 40).
fn displacement(text: &str) -> Option<(u32, u32)> {
    if !text.contains("isplace") {
        return None;
    }

    let lower = text.to_ascii_lowercase();
    let (_, rest) = lower
        .split_once("displaced geometry")
        .or_else(|| lower.split_once("displacement "))?;
    let words: Vec<&str> = rest
        .split(|c: char| c.is_whitespace() || c == '(' || c == ')')
        .filter(|word| !word.is_empty())
        .collect();

    match words.as_slice() {
        [n, "of", total, ..] => Some((n.parse().ok()?, total.parse().ok()?)),
        _ => None,
    }
}

/// Tracks calculation stages and iteration counts from ORCA's `input.out` and GOAT worker logs.
#[derive(Default)]
pub struct Orca {
    stages: Stages,
    goat: Option<goat::Progress>,
    scf_table: bool,
    neb_table: bool,
    irc_table: bool,
    /// Geometry optimization or IRC cycles allowed.
    max_cycles: Option<u32>,
    max_neb: Option<u32>,
    scan_steps: Option<u32>,
    /// "Forward IRC" or "Backward IRC".
    irc: Option<&'static str>,
    /// The optimization is the TS search that follows an NEB.
    ts: bool,
}

impl Orca {
    pub fn new(goat: Option<(&Path, &'static str)>) -> Self {
        Self {
            goat: goat.map(|(directory, label)| goat::Progress::new(directory, label)),
            ..Self::default()
        }
    }

    /// A row of a table being printed.
    fn table_row(&mut self, tokens: &[&str]) -> bool {
        let numeric = |from: usize| tokens[from..].iter().all(|token| is_number(token));
        let first = tokens.first().and_then(|token| token.parse::<u32>().ok());

        // E.g. "LBFGS  13  5  0.100261  0.011014  0.002415  20.4334"
        if self.neb_table
            && tokens.len() >= 6
            && tokens[0].chars().all(|c| c.is_ascii_uppercase())
            && let Ok(n) = tokens[1].parse::<u32>()
            && numeric(2)
        {
            self.stages.outer = Some(counted("NEB iteration", n, self.max_neb));
            self.stages.step = None;
            return true;
        }

        // Iteration, E(Eh), dE(kcal/mol), max(|G|), RMS(G)
        if self.irc_table
            && tokens.len() == 5
            && let Some(n) = first
            && numeric(1)
        {
            let label = format!("{} iteration", self.irc.unwrap_or("IRC"));
            self.stages.outer = Some(counted(&label, n, self.max_cycles));
            self.stages.step = None;
            return true;
        }

        if self.scf_table
            && tokens.len() >= 6
            && let Some(n) = first
            && numeric(1)
        {
            self.stages.set_step(format!("SCF iteration {n}"));
            return true;
        }

        false
    }
}

impl ProgressParser for Orca {
    fn line(&mut self, line: &str) {
        let text = line.trim();
        if text.is_empty() {
            return;
        }

        let tokens: Vec<&str> = text.split_whitespace().collect();
        if let Some(goat) = &mut self.goat {
            goat.line(text, &tokens);
        }
        if self.table_row(&tokens) {
            return;
        }

        // Banners, e.g. "*   GEOMETRY OPTIMIZATION CYCLE   3   *".
        let boxed = text.trim_matches(|c: char| c == '*' || c.is_whitespace());
        let stages = &mut self.stages;

        if boxed.starts_with("SCF CONVERGED AFTER") {
            self.scf_table = false;
            stages.set_step("SCF converged");
        } else if boxed.starts_with("SCF NOT CONVERGED") {
            self.scf_table = false;
            stages.set_step("SCF not converged");
        } else if (text.starts_with("Iteration") || text.starts_with("ITER"))
            && text.contains("Energy")
        {
            // A second header continues the same SCF, e.g. once SOSCF starts.
            if !self.scf_table {
                stages.set_step("SCF");
            }
            self.scf_table = true;
        } else if text.starts_with("Iteration") && text.contains("E(Eh)") {
            self.irc_table = true;
        } else if boxed.starts_with("GEOMETRY OPTIMIZATION CYCLE") {
            let label = if self.ts {
                "TS optimization cycle"
            } else {
                "Optimization cycle"
            };
            stages.cycle = last_integer(boxed).map(|n| counted(label, n, self.max_cycles));
            stages.step = None;
        } else if boxed.starts_with("RELAXED SURFACE SCAN STEP") {
            stages.outer = last_integer(boxed).map(|n| match self.scan_steps {
                Some(total) => format!("Scan step {n}/{total}"),
                None => format!("Scan step {n}"),
            });
            stages.cycle = None;
            stages.step = None;
        } else if text.starts_with("There will be") && text.contains("constrained geometry opt") {
            self.scan_steps = integers(text).next();
        } else if text.starts_with("Max. no of cycles") {
            self.max_cycles = last_integer(text);
        } else if text.starts_with("Max. iterations") {
            self.max_neb = last_integer(text);
        } else if text == "NEB OPTIMIZATION" {
            stages.outer = Some("NEB".to_owned());
        } else if text == "Starting iterations:" {
            self.neb_table = true;
        } else if boxed.contains("THE NEB OPTIMIZATION HAS CONVERGED") {
            self.neb_table = false;
            stages.outer = Some("NEB converged".to_owned());
        } else if boxed == "TS OPTIMIZATION" {
            self.neb_table = false;
            self.ts = true;
        } else if boxed.contains("THE OPTIMIZATION HAS CONVERGED") {
            stages.cycle = Some("Optimization converged".to_owned());
            stages.step = None;
        } else if boxed.contains("FINAL ENERGY EVALUATION AT THE STATIONARY POINT") {
            stages.cycle = Some("Final energy evaluation".to_owned());
            stages.step = None;
        } else if boxed == "FORWARD IRC" || boxed == "BACKWARD IRC" {
            let irc = if boxed.starts_with('F') {
                "Forward IRC"
            } else {
                "Backward IRC"
            };
            self.irc = Some(irc);
            stages.outer = Some(irc.to_owned());
            stages.cycle = None;
            stages.step = None;
        } else if let Some((n, total)) = displacement(text) {
            stages.outer = Some(format!("Displaced geometry {n}/{total}"));
        } else if text.contains("CP-SCF ITERATION")
            && let Some(n) = integers(text).next()
        {
            stages.set_step(format!("CP-SCF iteration {n}"));
        } else if let Some(module) = text.strip_prefix("ORCA ")
            && module.len() < 60
            && !module.contains("TERMINATED")
            && !module.chars().any(char::is_lowercase)
        {
            self.scf_table = false;
            stages.set_step(orca_module(module));
        }
    }

    fn poll(&mut self) -> bool {
        if let Some(goat) = &mut self.goat {
            goat.poll();
        }

        self.goat.is_some()
    }

    fn summary(&self) -> Option<String> {
        let stages = self.stages.summary();

        match &self.goat {
            Some(goat) => Some(goat.summary(stages.as_deref())),
            None => stages,
        }
    }
}

/// A readable name for an ORCA module banner, e.g. "ORCA SCF GRADIENT CALCULATION".
fn orca_module(name: &str) -> &str {
    match name {
        "SCF GRADIENT CALCULATION" => "Gradient",
        "GEOMETRY RELAXATION STEP" => "Geometry step",
        "LEAN-SCF" => "SCF",
        "GUESS" => "Initial guess",
        "STARTUP CALCULATIONS" => "Setup",
        "OPTIMIZATION COORDINATE SETUP" => "Coordinate setup",
        "PROPERTY INTEGRAL CALCULATIONS" => "Property integrals",
        "PROPERTY CALCULATIONS" => "Properties",
        "SCF HESSIAN" => "Hessian",
        "NUMERICAL FREQUENCIES" => "Numerical frequencies",
        _ => name,
    }
}

/// Tracks SCF, geometry optimization and displacement progress from Psi4's `output.dat`.
#[derive(Default)]
pub struct Psi4 {
    stages: Stages,
}

impl ProgressParser for Psi4 {
    fn line(&mut self, line: &str) {
        let text = line.trim();
        let stages = &mut self.stages;

        // E.g. "@DF-RKS iter   3:  -838.16517737006268 ..."
        if text.starts_with('@')
            && let Some((_, rest)) = text.split_once(" iter ")
        {
            let iteration = rest.split(':').next().unwrap_or_default().trim();
            match iteration.parse::<u32>() {
                Ok(n) => stages.set_step(format!("SCF iteration {n}")),
                Err(_) => stages.set_step("SCF guess"),
            }
        } else if text == "==> Iterations <==" {
            stages.set_step("SCF");
        } else if text.starts_with("Energy and wave function converged") {
            stages.set_step("SCF converged");
        } else if text.ends_with('~')
            && let Some(n) = text
                .split_whitespace()
                .next()
                .and_then(|token| token.parse::<u32>().ok())
        {
            // Optking's convergence row, printed after each step's gradient.
            stages.cycle = Some(format!("Optimization step {}", n + 1));
            stages.step = None;
        } else if text.contains("Optimization is complete") {
            stages.cycle = Some("Optimization converged".to_owned());
            stages.step = None;
        } else if let Some((n, total)) = displacement(text) {
            stages.outer = Some(format!("Displacement {n}/{total}"));
        }
    }

    fn summary(&self) -> Option<String> {
        self.stages.summary()
    }
}

/// Tracks SCF and geometry optimization cycles from PySCF's standard output.
#[derive(Default)]
pub struct PyScf {
    stages: Stages,
}

impl ProgressParser for PyScf {
    fn line(&mut self, line: &str) {
        let text = line.trim();
        let stages = &mut self.stages;

        // "cycle= 3 E= -76.02 ...", at verbose 4 and up.
        if let Some(rest) = text.strip_prefix("cycle=")
            && let Some(n) = integers(rest).next()
        {
            stages.set_step(format!("SCF iteration {n}"));
        } else if text.starts_with("converged SCF energy") {
            stages.set_step("SCF converged");
        } else if text.starts_with("SCF not converged") {
            stages.set_step("SCF not converged");
        } else if text.starts_with("Geometry optimization cycle") {
            stages.cycle = last_integer(text).map(|n| format!("Optimization cycle {n}"));
            stages.step = None;
        }
    }

    fn summary(&self) -> Option<String> {
        self.stages.summary()
    }
}

/// Reads iteration counts and calculation stages from xTB or g-xTB output.
#[derive(Default)]
pub struct Xtb {
    stages: Stages,
    scf_table: bool,
    scf_rows: bool,
    max_cycles: Option<u32>,
}

impl ProgressParser for Xtb {
    fn line(&mut self, line: &str) {
        let text = line.trim();
        if text.is_empty() {
            return;
        }

        let tokens: Vec<&str> = text.split_whitespace().collect();
        let stages = &mut self.stages;

        if self.scf_table {
            // xtb: "13  -190.15  -0.139E+02  0.200E+00  0.08  1.0  T"; g-xTB: 4 columns.
            if tokens.len() >= 4
                && let Ok(n) = tokens[0].parse::<u32>()
                && tokens[1].contains('.')
                && is_number(tokens[1])
            {
                self.scf_rows = true;
                stages.set_step(format!("SCF iteration {n}"));
                return;
            }

            // Past the header's rule, the table ends at its first line that isn't a row.
            if self.scf_rows {
                self.scf_table = false;
            }
        }

        if (text.starts_with("iter") && text.contains("dE"))
            || (text.starts_with("cycle") && text.contains("total energy"))
        {
            self.scf_table = true;
            self.scf_rows = false;
            stages.set_step("SCF");
        } else if text.contains("convergence criteria satisfied") {
            stages.set_step("SCF converged");
        } else if text.contains("max. optcycles") {
            self.max_cycles = last_integer(text);
        } else if text.starts_with('.') && text.contains("CYCLE") {
            stages.cycle =
                last_integer(text).map(|n| counted("Optimization cycle", n, self.max_cycles));
            stages.step = None;
        } else if text.contains("GEOMETRY OPTIMIZATION CONVERGED") {
            stages.cycle = Some("Optimization converged".to_owned());
            stages.step = None;
        }
    }

    fn summary(&self) -> Option<String> {
        self.stages.summary()
    }
}
