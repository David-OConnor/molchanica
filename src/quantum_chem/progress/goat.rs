use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::{Instant, SystemTime},
};

use super::last_integer;

/// Tracks GOAT's global iterations and activity across worker processes.
pub(super) struct Progress {
    directory: PathBuf,
    label: &'static str,
    completed: u32,
    expected_workers: Option<u32>,
    workers: HashMap<String, Worker>,
    finalizing: bool,
    last_activity: Instant,
}

impl Progress {
    pub(super) fn new(directory: &Path, label: &'static str) -> Self {
        Self {
            directory: directory.to_owned(),
            label,
            completed: 0,
            expected_workers: None,
            workers: HashMap::new(),
            finalizing: false,
            last_activity: Instant::now(),
        }
    }

    pub(super) fn line(&mut self, text: &str, tokens: &[&str]) {
        self.last_activity = Instant::now();

        if text.starts_with("Final number of workers") {
            self.expected_workers = last_integer(text);
        } else if let Some(completed) = text.strip_prefix("GOAT Global Iter")
            && let Ok(completed) = completed.trim().parse()
        {
            // Some versions reuse the same filenames in consecutive iterations.
            self.workers
                .retain(|_, worker| worker.batch == self.completed);
            self.completed = completed;
        } else if text == "Global minimum found!"
            || text.starts_with("Writing final ensemble to ")
            || text == "# Final ensemble info #"
        {
            self.finalizing = true;
            self.workers.clear();
        } else if let Some(name) = worker_output(tokens) {
            let worker = self.workers.entry(name.to_owned()).or_default();
            if worker.batch != self.completed {
                worker.batch = self.completed;
                worker.cycle = None;
                worker.failed = false;
            }
        }
    }

    pub(super) fn poll(&mut self) {
        for (name, worker) in &mut self.workers {
            if worker.batch != self.completed {
                continue;
            }

            let stdout = worker.stdout.read(&self.directory.join(name));
            let optimizer = worker
                .optimizer
                .read(&self.directory.join(format!("{name}.gopt")));
            for tail in [stdout, optimizer].into_iter().flatten() {
                self.last_activity = Instant::now();
                for line in tail.lines() {
                    let line = line.trim_matches(|c: char| c == '*' || c.is_whitespace());
                    if let Some(cycle) = line
                        .strip_prefix("GEOMETRY OPTIMIZATION CYCLE")
                        .and_then(last_integer)
                    {
                        worker.cycle = worker.cycle.max(Some(cycle));
                    }
                    if line.starts_with("ORCA finished with an error")
                        || line.starts_with("ORCA finished by error termination")
                    {
                        worker.failed = true;
                    }
                }
            }
        }
    }

    pub(super) fn summary(&self, initial: Option<&str>) -> String {
        let workers = || {
            self.workers
                .values()
                .filter(|worker| worker.batch == self.completed)
        };
        let started = workers().count();
        let mut parts = Vec::new();

        if self.finalizing {
            parts.push(format!("{} · Writing results", self.label));
        } else if started > 0 {
            parts.push(format!("{} iteration {}", self.label, self.completed + 1));
            parts.push(match self.expected_workers {
                Some(total) if started < total as usize => {
                    format!("{started}/{total} workers started")
                }
                _ if started == 1 => "1 worker".to_owned(),
                _ => format!("{started} workers"),
            });
            if let Some(cycle) = workers().filter_map(|worker| worker.cycle).max() {
                parts.push(format!("Worker cycles up to {cycle}"));
            }
            match workers().filter(|worker| worker.failed).count() {
                0 => (),
                1 => parts.push("1 worker error".to_owned()),
                count => parts.push(format!("{count} worker errors")),
            }
        } else if self.completed > 0 {
            parts.push(format!(
                "{} iteration {} complete",
                self.label, self.completed
            ));
        } else {
            parts.push(self.label.to_owned());
            parts.push(initial.unwrap_or("Preparing search").to_owned());
        }

        let idle_minutes = self.last_activity.elapsed().as_secs() / 60;
        if idle_minutes > 0 {
            parts.push(format!("No log updates for {idle_minutes}m"));
        }

        parts.join(" · ")
    }
}

fn worker_output<'a>(tokens: &[&'a str]) -> Option<&'a str> {
    let row_worker = tokens.first()?.parse::<u32>().ok()?;
    let name = *tokens.last()?;
    let (_, suffix) = name.strip_suffix(".out")?.rsplit_once(".goat.")?;
    let (iteration, worker) = suffix.split_once('.')?;

    if Path::new(name).file_name()?.to_str()? != name
        || iteration.parse::<u32>().is_err()
        || worker.parse::<u32>().ok()? != row_worker
    {
        return None;
    }

    Some(name)
}

/// Tracks one GOAT worker's batch, optimization cycle, failure status and logs.
#[derive(Default)]
struct Worker {
    batch: u32,
    cycle: Option<u32>,
    failed: bool,
    stdout: WorkerLog,
    optimizer: WorkerLog,
}

/// Remembers file size and modification time to skip unchanged worker logs.
#[derive(Default)]
struct WorkerLog {
    last_read: Option<(u64, Option<SystemTime>)>,
}

impl WorkerLog {
    /// Worker logs can be large. Only inspect the end of files that have changed.
    fn read(&mut self, path: &Path) -> Option<String> {
        const TAIL_BYTES: u64 = 16 * 1024;
        let mut file = File::open(path).ok()?;
        let meta = file.metadata().ok()?;
        let signature = (meta.len(), meta.modified().ok());
        if self.last_read == Some(signature) {
            return None;
        }

        file.seek(SeekFrom::Start(meta.len().saturating_sub(TAIL_BYTES)))
            .ok()?;
        let mut bytes = Vec::new();
        file.take(TAIL_BYTES).read_to_end(&mut bytes).ok()?;
        self.last_read = Some(signature);

        Some(String::from_utf8_lossy(&bytes).into_owned())
    }
}
