//! The third-party tools status panel. Used to install, uninstall, and view the
//! status of each of these tools. These include MD engines, ML-based protein
//! design tools, ORCA, Gemmi, and others.
//!
//! The core tool functionality is handled by the [`bio_tools`] dependency; Molchanica-native
//! functionality is primarily for the UI, and integrating tool inputs and outputs
//! with Molchanica's native types and molecule state.

use std::{
    collections::{HashMap, VecDeque},
    fs, io, mem,
    panic::{self, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc},
    thread,
    time::Duration,
};

use egui::{Color32, RichText, ScrollArea, Ui};

use crate::{
    button,
    external_tools::{
        self, CheckResult, Tool, ToolCheckUpdate, ToolStatus,
        paths::{Executable, ExecutableSource, native_executable_if_ready},
    },
    file_io::FileDialog,
    state::{ComputationType, Computations},
    ui::{
        COL_SPACING, COLOR_ACTION, COLOR_AMBER, COLOR_HIGHLIGHT, COLOR_INACTIVE, ROW_SPACING,
        util::open_dir,
    },
};

type DiskUsage = Result<Option<u64>, String>;

/// Panel state: the last probe's results, the probes in flight, and the install queue.
#[derive(Default)]
pub struct ExternalToolsUi {
    statuses: HashMap<Tool, ToolStatus>,
    /// Probes in flight: a full one from [`Self::start_probe`], and single-tool ones started as
    /// each queued job finishes.
    probes: Vec<(mpsc::Receiver<ToolCheckUpdate>, Vec<Tool>)>,
    executable_dialog: Option<(Tool, FileDialog)>,
    executable_edits: HashMap<Tool, String>,
    executable_probe: Option<(Tool, mpsc::Receiver<io::Result<PathBuf>>)>,
    executable_error: Option<(Tool, String)>,
    refresh_surff_executable: bool,
    queue: JobQueue,
    install_results: HashMap<Tool, InstallResult>,
    disk_usage: HashMap<Tool, DiskUsage>,
    uninstall_results: HashMap<Tool, UninstallResult>,
    confirm_uninstall: Option<Tool>,
    /// Set once, so opening the panel runs a probe without the user having to ask.
    probed_once: bool,
    /// Tool whose full detail text is expanded.
    expanded: Option<Tool>,
    /// Case-insensitive filter for the tool list.
    search: String,
    /// Error from attempting to open the managed installation directory.
    install_folder_error: Option<String>,
}

enum InstallResult {
    Success,
    Failed(String),
}

enum UninstallResult {
    Success,
    Failed(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JobKind {
    Install,
    Uninstall,
}

impl JobKind {
    fn verb(self) -> &'static str {
        match self {
            Self::Install => "install",
            Self::Uninstall => "uninstall",
        }
    }

    fn progress(self) -> &'static str {
        match self {
            Self::Install => "Installing",
            Self::Uninstall => "Uninstalling",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ToolJob {
    tool: Tool,
    kind: JobKind,
}

impl ToolJob {
    /// Blocks for as long as the installer or uninstaller runs.
    fn run(self) -> Result<(), String> {
        let result = match self.kind {
            JobKind::Install => external_tools::install(self.tool),
            JobKind::Uninstall => external_tools::uninstall(self.tool),
        };
        result.map_err(|error| error.to_string())
    }
}

/// The install queue's state, shared between the panel and its worker thread.
#[derive(Default)]
struct QueueState {
    /// Jobs not yet started, in the order they will run.
    waiting: VecDeque<ToolJob>,
    running: Option<ToolJob>,
    /// Finished jobs the panel has not collected yet.
    finished: Vec<(ToolJob, Result<(), String>)>,
    /// Whether a worker thread is draining `waiting`. There is at most one, so installers never
    /// compete with each other for the network, the disk, or uv's cache.
    worker_running: bool,
}

/// Installs and uninstalls, run one at a time on a worker thread, in the order they were queued.
///
/// A locked queue rather than a channel, so waiting jobs can be cancelled. The worker owns a
/// handle to it, so the queue keeps draining while the panel is closed.
#[derive(Clone, Default)]
struct JobQueue {
    state: Arc<Mutex<QueueState>>,
}

impl JobQueue {
    fn lock(&self) -> MutexGuard<'_, QueueState> {
        // The lock is never held across a job, so a poisoned one still holds a consistent queue.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn snapshot(&self) -> QueueSnapshot {
        let state = self.lock();
        QueueSnapshot {
            running: state.running,
            waiting: state.waiting.iter().copied().collect(),
        }
    }

    /// Queue a job, starting the worker if it is idle. Does nothing if the tool already has a job
    /// running or waiting.
    fn push(&self, job: ToolJob, context: &egui::Context, computations: &Computations) {
        let mut state = self.lock();
        let already_queued = state.running.is_some_and(|queued| queued.tool == job.tool)
            || state.waiting.iter().any(|queued| queued.tool == job.tool);
        if already_queued {
            return;
        }

        state.waiting.push_back(job);
        if state.worker_running {
            return;
        }
        state.worker_running = true;
        drop(state);

        let queue = self.clone();
        let context = context.clone();
        let computations = computations.clone();
        thread::spawn(move || queue.drain(&context, &computations));
    }

    /// Remove a tool's job, if it has not started yet. A running installer can't be interrupted.
    fn cancel(&self, tool: Tool) {
        self.lock().waiting.retain(|job| job.tool != tool);
    }

    fn cancel_waiting(&self) {
        self.lock().waiting.clear();
    }

    fn take_finished(&self) -> Vec<(ToolJob, Result<(), String>)> {
        mem::take(&mut self.lock().finished)
    }

    /// The worker: run waiting jobs one after another, until none are left.
    fn drain(&self, context: &egui::Context, computations: &Computations) {
        loop {
            let job = {
                let mut state = self.lock();
                let Some(job) = state.waiting.pop_front() else {
                    // Cleared under the same lock `push` checks, so a job pushed after this
                    // starts a new worker rather than waiting on this one.
                    state.worker_running = false;
                    return;
                };
                state.running = Some(job);
                job
            };

            let computation = computations.start(
                ComputationType::Install,
                job.tool.spec().name(),
                Some(job.kind.progress().to_lowercase()),
            );

            // A panicking installer must not take the worker down with it, or every job queued
            // behind it would wait forever.
            let result = panic::catch_unwind(AssertUnwindSafe(|| job.run())).unwrap_or_else(|_| {
                Err(format!(
                    "the {}er stopped without reporting a result",
                    job.kind.verb()
                ))
            });
            drop(computation);

            {
                let mut state = self.lock();
                state.running = None;
                state.finished.push((job, result));
            }
            context.request_repaint();
        }
    }
}

/// The queue as of this frame, so drawing the rows doesn't take the lock once per tool.
struct QueueSnapshot {
    running: Option<ToolJob>,
    waiting: Vec<ToolJob>,
}

/// Where a tool's job is in the queue.
enum QueuePlace {
    Running(JobKind),
    /// 1-based position among the waiting jobs.
    Waiting(JobKind, usize),
}

impl QueueSnapshot {
    fn is_empty(&self) -> bool {
        self.running.is_none() && self.waiting.is_empty()
    }

    fn place(&self, tool: Tool) -> Option<QueuePlace> {
        if let Some(job) = self.running.filter(|job| job.tool == tool) {
            return Some(QueuePlace::Running(job.kind));
        }

        self.waiting
            .iter()
            .position(|job| job.tool == tool)
            .map(|i| QueuePlace::Waiting(self.waiting[i].kind, i + 1))
    }
}

impl ExternalToolsUi {
    pub(super) fn has_pending_job(&self, tool: Tool) -> bool {
        self.queue.snapshot().place(tool).is_some()
    }

    fn is_probing(&self) -> bool {
        !self.probes.is_empty()
    }

    fn check_selection(&mut self, tool: Tool, path: PathBuf, ctx: &egui::Context) {
        let (sender, receiver) = mpsc::channel();
        let ctx = ctx.clone();
        thread::spawn(move || {
            let _ = sender.send(verify_executable_selection(tool, &path));
            ctx.request_repaint();
        });
        self.executable_probe = Some((tool, receiver));
        self.executable_error = None;
    }

    fn executable_label(
        &mut self,
        tool: Tool,
        resolved: &io::Result<Executable>,
        ui: &Ui,
    ) -> RichText {
        let found = match resolved {
            Ok(found) => found,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                return RichText::new(format!("{tool} · Checking…")).color(COLOR_ACTION);
            }
            Err(_) => return RichText::new(format!("{tool} · Not available")).color(COLOR_AMBER),
        };

        let source = match found.source {
            ExecutableSource::Managed => "Managed by bio_tools".to_owned(),
            ExecutableSource::Path => "Found on system PATH".to_owned(),
            ExecutableSource::Saved => "Found at saved path".to_owned(),
            ExecutableSource::Environment(name) => format!("Set by {name}"),
            #[cfg(target_os = "linux")]
            ExecutableSource::SystemDirectory => "Found in system directory".to_owned(),
        };
        let status = self
            .statuses
            .get(&tool)
            .filter(|s| s.path.as_ref() == Some(&found.path));

        match status.map(|s| s.result) {
            Some(CheckResult::Pass) => {
                RichText::new(format!("{tool} · {source}")).color(Color32::LIGHT_GREEN)
            }
            Some(_) => {
                RichText::new(format!("{tool} · Unavailable · {source}")).color(Color32::ORANGE)
            }
            None => {
                if !self.has_pending_job(tool)
                    && !self
                        .probes
                        .iter()
                        .any(|(_, pending)| pending.contains(&tool))
                {
                    self.recheck(tool);
                }
                ui.request_repaint_after(Duration::from_millis(50));

                RichText::new(format!("{tool} · {source} · Checking…")).color(COLOR_ACTION)
            }
        }
    }

    fn executable_controls(&mut self, tool: Tool, saved: Option<&Path>, ui: &mut Ui) -> bool {
        if !tool.can_locate_executable() {
            return false;
        }

        let resolved = native_executable_if_ready(tool);
        let active = resolved.as_ref().ok().map(|found| found.path.as_path());
        if active.is_none()
            && self
                .statuses
                .get(&tool)
                .is_some_and(|status| status.path.is_some())
            && !self.has_pending_job(tool)
        {
            self.recheck(tool);
        }

        let idle = self.executable_probe.is_none() && self.executable_dialog.is_none();
        let mut clear = false;

        ui.horizontal_wrapped(|ui| {
            ui.label(self.executable_label(tool, &resolved, ui));

            if ui
                .add_enabled(idle, egui::Button::new("Locate executable"))
                .on_hover_text(
                    "Choose a file for all local runs. This leaves system PATH unchanged.",
                )
                .clicked()
            {
                let mut dialog = FileDialog::new().title(&format!("Locate {tool} executable"));
                if let Some(parent) = saved
                    .or(active)
                    .and_then(Path::parent)
                    .filter(|p| p.is_dir())
                {
                    dialog.initial_directory = Some(parent.to_owned());
                }

                dialog.pick_file();
                self.executable_dialog = Some((tool, dialog));
                self.executable_error = None;
            }

            self.executable_field(tool, saved, active, idle, ui);

            if saved.is_some() {
                clear = ui
                    .add_enabled(idle, egui::Button::new("Revert to PATH"))
                    .on_hover_text(
                        "Clear the saved path. Environment overrides and managed installs still take priority.",
                    )
                    .clicked();
            }

            if self
                .executable_probe
                .as_ref()
                .is_some_and(|(pending, _)| *pending == tool)
            {
                ui.spinner();
                ui.label("Checking executable…");
            }
        });

        if let Some(path) = active
            && (self.executable_edits.contains_key(&tool) || saved.is_some_and(|p| p != path))
        {
            ui.small(format!("In use · {}", path.display()));
        }

        let env = tool
            .spec()
            .exe_override_env
            .filter(|name| std::env::var_os(name).is_some());
        if let Some(name) = env {
            ui.small(format!("{name} takes precedence over the saved path."));
        }
        if let Err(error) = &resolved
            && error.kind() != io::ErrorKind::WouldBlock
            && (saved.is_some() || env.is_some())
        {
            ui.colored_label(Color32::ORANGE, error.to_string());
        }

        if let Some((_, error)) = self
            .executable_error
            .as_ref()
            .filter(|(failed, _)| *failed == tool)
        {
            ui.colored_label(Color32::ORANGE, format!("Path not saved. {error}"));
        }

        clear
    }

    fn executable_field(
        &mut self,
        tool: Tool,
        saved: Option<&Path>,
        active: Option<&Path>,
        idle: bool,
        ui: &mut Ui,
    ) {
        const APPLY_WIDTH: f32 = 60.;

        if ui.available_size_before_wrap().x < 100. + APPLY_WIDTH {
            ui.end_row();
        }

        let width = (ui.available_size_before_wrap().x - APPLY_WIDTH).clamp(100., 260.);
        let current = saved.or(active);
        let mut value = self
            .executable_edits
            .remove(&tool)
            .unwrap_or_else(|| current.map(|p| p.display().to_string()).unwrap_or_default());
        let field = ui.add_enabled(
            idle,
            egui::TextEdit::singleline(&mut value)
                .id_salt(("executable_path", tool))
                .desired_width(width)
                .hint_text(format!("Paste a path to the {tool} executable")),
        );
        let entered = field.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
        let focused = field.has_focus();
        let path = Path::new(value.trim().trim_matches('"'));
        if let Some(active) = active {
            field.on_hover_text(format!("In use: {}", active.display()));
        }

        let changed = !path.as_os_str().is_empty() && Some(path) != current;
        if ui
            .add_enabled(idle && changed, egui::Button::new("Apply"))
            .clicked()
            || (idle && changed && entered)
        {
            self.check_selection(tool, path.to_owned(), ui.ctx());
        }

        if changed && ui.add_enabled(idle, egui::Button::new("Cancel")).clicked() {
            self.executable_error = None;

            return;
        }

        if changed || focused {
            self.executable_edits.insert(tool, value);
        }
    }

    fn poll_executable_picker(&mut self, ctx: &egui::Context) -> Option<(Tool, PathBuf)> {
        if let Some((tool, dialog)) = &mut self.executable_dialog {
            dialog.update(ctx);
            if let Some(path) = dialog.take_picked() {
                let tool = *tool;
                self.check_selection(tool, path, ctx);
                self.executable_dialog = None;
            } else if !dialog.is_open() {
                self.executable_dialog = None;
            }
        }

        let (tool, receiver) = self.executable_probe.as_ref()?;
        let tool = *tool;
        let result = match receiver.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => {
                Err(io::Error::other("Executable check stopped"))
            }
        };
        self.executable_probe = None;

        match result {
            Ok(path) => Some((tool, path)),
            Err(error) => {
                self.executable_error = Some((tool, error.to_string()));
                None
            }
        }
    }

    /// Start a probe of every tool on a worker thread, superseding any probe in flight.
    ///
    /// Off the UI thread because a probe launches a subprocess per tool, and the Python-based ones
    /// import Torch before answering — seconds each, on a cold cache. Blocking the UI for that
    /// would be worse than the problem this panel solves.
    fn start_probe(&mut self) {
        self.probes.clear();
        self.statuses.clear();
        self.disk_usage.clear();
        self.probes
            .push((external_tools::check_all(), Tool::ALL.to_vec()));
        self.probed_once = true;
        self.confirm_uninstall = None;
    }

    /// Re-probe one tool without disturbing the other rows, e.g. once its queued job finishes.
    fn recheck(&mut self, tool: Tool) {
        self.statuses.remove(&tool);
        self.disk_usage.remove(&tool);
        for (_, tools) in &mut self.probes {
            tools.retain(|&pending| pending != tool);
        }
        self.probes.retain(|(_, tools)| !tools.is_empty());
        self.probes
            .push((external_tools::check_tools(vec![tool]), vec![tool]));
    }

    fn poll(&mut self) {
        let statuses = &mut self.statuses;
        let disk_usage = &mut self.disk_usage;

        self.probes.retain(|(receiver, tools)| {
            loop {
                match receiver.try_recv() {
                    Ok(ToolCheckUpdate::Status(status)) if tools.contains(&status.tool) => {
                        statuses.insert(status.tool, status);
                    }
                    Ok(ToolCheckUpdate::ManagedDiskUsage { tool, result })
                        if tools.contains(&tool) =>
                    {
                        disk_usage.insert(tool, result.map_err(|error| error.to_string()));
                    }
                    Ok(_) => (),
                    Err(mpsc::TryRecvError::Empty) => break true,
                    // The worker either finished normally or died. In either case, drop the
                    // receiver so the panel can be retried rather than showing "checking" forever.
                    Err(mpsc::TryRecvError::Disconnected) => break false,
                }
            }
        });
    }

    /// Queue one installer. Installers can download large model environments, so they run on the
    /// queue's worker thread and never block egui's render thread.
    fn queue_install(&mut self, tool: Tool, context: &egui::Context, computations: &Computations) {
        if !tool.spec().can_install_here() {
            return;
        }

        self.confirm_uninstall = None;
        self.install_results.remove(&tool);
        self.uninstall_results.remove(&tool);

        let job = ToolJob {
            tool,
            kind: JobKind::Install,
        };
        self.queue.push(job, context, computations);
    }

    fn queue_uninstall(
        &mut self,
        tool: Tool,
        context: &egui::Context,
        computations: &Computations,
    ) {
        let has_managed_files =
            matches!(self.disk_usage.get(&tool), Some(Ok(Some(_))) | Some(Err(_)));
        if !tool.spec().molchanica_managed || !has_managed_files {
            return;
        }

        self.confirm_uninstall = None;
        self.install_results.remove(&tool);
        self.uninstall_results.remove(&tool);

        let job = ToolJob {
            tool,
            kind: JobKind::Uninstall,
        };
        self.queue.push(job, context, computations);
    }

    /// Record the results of jobs that finished since the last frame, and return those jobs.
    fn collect_finished(&mut self) -> Vec<ToolJob> {
        let mut jobs = Vec::new();

        for (job, result) in self.queue.take_finished() {
            match job.kind {
                JobKind::Install => {
                    let result = match result {
                        Ok(()) => InstallResult::Success,
                        Err(error) => InstallResult::Failed(error),
                    };
                    self.install_results.insert(job.tool, result);
                }
                JobKind::Uninstall => {
                    let result = match result {
                        Ok(()) => UninstallResult::Success,
                        Err(error) => UninstallResult::Failed(error),
                    };
                    self.uninstall_results.insert(job.tool, result);
                }
            }
            jobs.push(job);
        }

        jobs
    }

    /// How many tools are ready, for a one-line summary elsewhere in the UI.
    pub fn ready_count(&self) -> usize {
        self.statuses
            .values()
            .filter(|status| status.result == CheckResult::Pass)
            .count()
    }
}

fn verify_executable_selection(tool: Tool, path: &Path) -> io::Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    if absolute.to_str().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "The path must be valid UTF-8 to save it.",
        ));
    }

    let executable = external_tools::paths::tool_executable_path(tool, &absolute)?;
    external_tools::status::probe_version(tool, &executable)?;

    Ok(absolute)
}

/// Where a tool's job is in the queue, with a way to take it back out while it waits.
fn queue_place_ui(ui: &mut Ui, queue: &JobQueue, place: &QueuePlace, tool: Tool) {
    match place {
        QueuePlace::Running(kind) => {
            ui.spinner();
            ui.label(RichText::new(format!("{}…", kind.progress())).color(COLOR_ACTION));
        }
        QueuePlace::Waiting(kind, position) => {
            ui.label(
                RichText::new(format!("Queued to {} (#{position})", kind.verb()))
                    .color(COLOR_ACTION),
            );
            if ui
                .small_button("Cancel")
                .on_hover_text("Remove this from the queue.")
                .clicked()
            {
                queue.cancel(tool);
            }
        }
    }
}

/// A tool's official links (docs, examples, home page etc), laid out in the current row.
pub(in crate::ui) fn tool_links(tool: Tool, ui: &mut Ui) {
    for (label, url) in tool.spec().links() {
        ui.hyperlink_to(label, url);
        ui.add_space(COL_SPACING / 2.);
    }
}

fn result_color(result: CheckResult) -> Color32 {
    match result {
        CheckResult::Pass => Color32::LIGHT_GREEN,
        // Installed but not working is the state worth reading about, so it is the loud one.
        CheckResult::Error => Color32::ORANGE,
        CheckResult::CantFind => COLOR_INACTIVE,
    }
}

fn format_disk_size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;

    while value >= 1_024.0 && unit < UNITS.len() - 1 {
        value /= 1_024.0;
        unit += 1;
    }

    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

fn open_install_folder() -> io::Result<()> {
    let data_root = external_tools::data_root().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "unable to determine Molchanica's data directory",
        )
    })?;

    let folder = data_root.join("process_executables");
    fs::create_dir_all(&folder)?;

    open_dir(&folder)
}

/// Record finished jobs, and apply what they change elsewhere in the app. Runs every frame, since
/// jobs also finish with the window closed.
pub(in crate::ui) fn process_finished_jobs(state: &mut crate::state::State, ctx: &egui::Context) {
    if let Some((tool, path)) = state.ui.external_tools.poll_executable_picker(ctx) {
        save_executable(state, tool, Some(path));
    }

    if external_tools::paths::orca_lookup_pending() {
        state.ui.external_tools.refresh_surff_executable = true;
        ctx.request_repaint_after(Duration::from_millis(50));
    } else if mem::take(&mut state.ui.external_tools.refresh_surff_executable)
        && state.force_fields.external_tool() == Some(Tool::Orca)
    {
        state.force_fields.invalidate();
    }

    state.ui.external_tools.poll();
    let finished = state.ui.external_tools.collect_finished();
    if finished.is_empty() {
        return;
    }

    if finished.iter().any(|job| job.tool == Tool::RdKit) {
        // A Python executable can exist before pip finishes. Revisit any diagrams that
        // fell back to ChEBI during installation, including reinstalls at the same path.
        state.ui.reactions.diagrams = Default::default();
    }

    for job in &finished {
        refresh_executable(state, job.tool);
    }

    let tools = &mut state.ui.external_tools;
    if !state.ui.popup.external_tools {
        tools.probed_once = false;
        for job in &finished {
            tools.statuses.remove(&job.tool);
        }

        return;
    }

    if tools.queue.snapshot().is_empty() {
        tools.start_probe();
    } else {
        // While the queue still runs, re-probe only the finished tools, so their rows stop
        // offering the action just taken; the full probe waits until the queue is empty.
        for job in &finished {
            tools.recheck(job.tool);
        }
    }
}

fn refresh_executable(state: &mut crate::state::State, tool: Tool) {
    if tool == Tool::Orca {
        state.ui.external_tools.refresh_surff_executable = true;
    }

    if matches!(tool, Tool::Xtb | Tool::Gxtb) && state.force_fields.external_tool() == Some(tool) {
        state.force_fields.invalidate();
        state.ui.ff_params.gfnff_report = None;
        state.ui.ff_params.gfnff_error = None;
        state.ui.ff_params.gfnff_job = None;
    }
}

fn save_executable(state: &mut crate::state::State, tool: Tool, path: Option<PathBuf>) {
    let paths = &mut state.to_save.external_executables;
    if let Some(path) = path {
        paths.insert(tool, path);
    } else {
        paths.remove(&tool);
    }

    external_tools::paths::set_saved_executables(paths);
    #[cfg(target_os = "linux")]
    if tool == Tool::Orca {
        external_tools::paths::refresh_orca_lookup();
    }

    state.ui.external_tools.executable_edits.remove(&tool);
    state.ui.external_tools.executable_error = None;
    refresh_executable(state, tool);
    state.ui.external_tools.recheck(tool);
    state.update_save_prefs();
}

pub(in crate::ui) fn backend_menu(state: &mut crate::state::State, tool: Tool, ui: &mut Ui) {
    let resolved = native_executable_if_ready(tool);
    let label = state
        .ui
        .external_tools
        .executable_label(tool, &resolved, ui);
    ui.menu_button(label, |ui| {
        ui.set_width(430.);
        backend_ui(state, tool, ui);
    });
}

/// Local backend controls, shared with External tools.
pub fn backend_ui(state: &mut crate::state::State, tool: Tool, ui: &mut Ui) {
    if tool.can_locate_executable() {
        let saved = state
            .to_save
            .external_executables
            .get(&tool)
            .map(PathBuf::as_path);
        if state.ui.external_tools.executable_controls(tool, saved, ui) {
            save_executable(state, tool, None);

            return;
        }

        if let Some(status) = state.ui.external_tools.statuses.get(&tool)
            && status.result == CheckResult::Error
            && status.path.is_some()
        {
            ui.colored_label(Color32::ORANGE, &status.detail);
        }

        if tool == Tool::Orca && external_tools::paths::orca_lookup_pending() {
            return;
        }
    }

    if state.ui.external_tools.has_pending_job(tool) || !external_tools::is_installed(tool) {
        install_btn(state, tool, ui);
    }
}

fn install_btn(state: &mut crate::state::State, tool: Tool, ui: &mut Ui) {
    let computations = &state.volatile.ongoing_computations;
    let tools = &mut state.ui.external_tools;
    let spec = tool.spec();

    if !spec.can_install_here() {
        ui.label(RichText::new(spec.install_command()).color(COLOR_INACTIVE));

        return;
    }

    if let Some(place) = tools.queue.snapshot().place(tool) {
        queue_place_ui(ui, &tools.queue, &place, tool);

        return;
    }

    ui.horizontal_wrapped(|ui| {
        if !tool.can_locate_executable() {
            ui.label(format!("{} isn't installed.", spec.name()));
        }
        if button!(ui, "Install", COLOR_AMBER, spec.summary()).clicked() {
            tools.queue_install(tool, ui.ctx(), computations);
        }
    });

    if let Some(InstallResult::Failed(error)) = tools.install_results.get(&tool) {
        ui.label(RichText::new("Install failed").color(Color32::ORANGE))
            .on_hover_text(error);
    }
}

pub fn external_tools_window(state: &mut crate::state::State, ui: &mut Ui) {
    let context = ui.ctx().clone();
    let computations = &state.volatile.ongoing_computations;
    let tools = &mut state.ui.external_tools;

    if !tools.probed_once {
        tools.start_probe();
    }
    if tools.is_probing() {
        context.request_repaint_after(Duration::from_millis(50));
    }

    let queue = tools.queue.snapshot();

    ui.horizontal(|ui| {
        ui.heading("Third-party tools");
        ui.add_space(ROW_SPACING);
        if tools.is_probing() {
            ui.label(RichText::new("Checking…").color(COLOR_ACTION));
        } else if ui
            .add_enabled(
                queue.is_empty(),
                egui::Button::new(RichText::new("Re-check").color(COLOR_HIGHLIGHT)),
            )
            .on_hover_text(
                "Run every tool's version probe again. Do this after installing something, or \
                 after changing an override environment variable.",
            )
            .clicked()
        {
            #[cfg(target_os = "linux")]
            {
                external_tools::paths::refresh_orca_lookup();
                tools.refresh_surff_executable = true;
            }
            tools.start_probe();
        }
    });

    if !queue.is_empty() {
        ui.add_space(ROW_SPACING);
        ui.horizontal_wrapped(|ui| {
            if let Some(job) = queue.running {
                ui.spinner();
                ui.label(
                    RichText::new(format!(
                        "{} {}…",
                        job.kind.progress(),
                        job.tool.spec().name()
                    ))
                    .color(COLOR_ACTION),
                );
            }

            if !queue.waiting.is_empty() {
                let waiting: Vec<_> = queue
                    .waiting
                    .iter()
                    .map(|job| format!("{} {}", job.kind.verb(), job.tool.spec().name()))
                    .collect();

                ui.label(
                    RichText::new(format!("Queued: {}", waiting.join(", "))).color(COLOR_INACTIVE),
                );
                if ui
                    .button("Cancel queued")
                    .on_hover_text(
                        "Remove every job that has not started yet. The one in progress runs to \
                         completion.",
                    )
                    .clicked()
                {
                    tools.queue.cancel_waiting();
                }
            }
        });
    }

    ui.add_space(ROW_SPACING);

    ui.horizontal(|ui| {
        ui.label("Search:");
        ui.add(
            egui::TextEdit::singleline(&mut tools.search)
                .hint_text("Filter tools by name")
                .desired_width(220.0),
        );
        if ui.button("Open install folder").clicked() {
            tools.install_folder_error = open_install_folder().err().map(|error| error.to_string());
        }
    });

    if let Some(error) = &tools.install_folder_error {
        ui.label(
            RichText::new(format!("Could not open install folder: {error}"))
                .color(Color32::ORANGE)
                .small(),
        );
    }

    ui.add_space(ROW_SPACING);
    let saved_paths = &state.to_save.external_executables;
    let mut clear_saved = None;
    ScrollArea::vertical()
        .auto_shrink([false, true])
        .show(ui, |ui| {
            let statuses = tools.statuses.clone();
            let mut ordered_tools = Tool::ALL;
            ordered_tools.sort_by_key(|tool| {
                statuses
                    .get(tool)
                    .map_or(u8::MAX, |status| status.result.rank())
            });

            let search = tools.search.trim().to_lowercase();
            let mut visible_tools = 0;

            for tool in ordered_tools {
                let spec = tool.spec();
                if !search.is_empty() && !spec.name().to_lowercase().contains(&search) {
                    continue;
                }
                visible_tools += 1;
                let saved = saved_paths.get(&tool).map(PathBuf::as_path);
                let Some(status) = statuses.get(&tool) else {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("[Checking…]").color(COLOR_ACTION).monospace());
                        ui.label(RichText::new(spec.name()).strong());
                        if let Some(label) = spec.platform_label() {
                            ui.label(RichText::new(label).color(Color32::LIGHT_BLUE).small());
                        }
                        ui.spinner();
                    });
                    ui.indent(spec.slug(), |ui| {
                        ui.horizontal_wrapped(|ui| tool_links(tool, ui));
                        ui.label(RichText::new(spec.summary()).color(COLOR_INACTIVE));
                        if tools.executable_controls(tool, saved, ui) {
                            clear_saved = Some(tool);
                        }
                    });
                    ui.add_space(6.0);
                    continue;
                };

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("[{}]", status.result.label()))
                            .color(result_color(status.result))
                            .monospace(),
                    );
                    ui.label(RichText::new(spec.name()).strong());
                    if let Some(label) = spec.platform_label() {
                        ui.label(RichText::new(label).color(Color32::LIGHT_BLUE).small());
                    }

                    if ui
                        .small_button("?")
                        .on_hover_text(format!(
                            "{}\n\nLicence: {} — {}\n{}",
                            spec.summary(),
                            spec.license(),
                            spec.license_details(),
                            spec.url()
                        ))
                        .clicked()
                    {
                        tools.expanded = if tools.expanded == Some(status.tool) {
                            None
                        } else {
                            Some(status.tool)
                        };
                    }

                    if status.result != CheckResult::CantFind {
                        let place = queue.place(status.tool);
                        let confirming = tools.confirm_uninstall == Some(status.tool);
                        let (has_managed_files, disk_text, disk_hover) = if !spec.molchanica_managed
                        {
                            (
                                false,
                                "Disk: managed externally".to_owned(),
                                Some(
                                    "Molchanica cannot estimate a system- or vendor-managed \
                                         installation."
                                        .to_owned(),
                                ),
                            )
                        } else {
                            match tools.disk_usage.get(&status.tool) {
                                Some(Ok(Some(bytes))) => (
                                    true,
                                    format!("Disk: ~{}", format_disk_size(*bytes)),
                                    Some(
                                        "Molchanica-managed files only; upstream model caches \
                                             outside Molchanica's data directory are excluded."
                                            .to_owned(),
                                    ),
                                ),
                                Some(Ok(None)) => (
                                    false,
                                    "Disk: no managed files".to_owned(),
                                    Some(
                                        "The tool was found, but it is not installed in \
                                             Molchanica's managed data directory."
                                            .to_owned(),
                                    ),
                                ),
                                Some(Err(error)) => {
                                    (true, "Disk: unavailable".to_owned(), Some(error.clone()))
                                }
                                None => (false, "Disk: calculating…".to_owned(), None),
                            }
                        };

                        let button_text = if confirming {
                            "Confirm uninstall"
                        } else {
                            "Uninstall"
                        };

                        let uninstall_hint = if !spec.molchanica_managed {
                            "This installation is managed outside Molchanica.".to_owned()
                        } else if !has_managed_files {
                            "No Molchanica-managed files were found for this tool.".to_owned()
                        } else if confirming {
                            "Click again to remove this tool's Molchanica-managed files.".to_owned()
                        } else {
                            "Remove this tool's Molchanica-managed files.".to_owned()
                        };

                        let response = ui
                            .add_enabled(
                                spec.molchanica_managed && has_managed_files && place.is_none(),
                                egui::Button::new(button_text),
                            )
                            .on_hover_text(uninstall_hint);
                        if response.clicked() {
                            if confirming {
                                tools.queue_uninstall(status.tool, &context, computations);
                            } else {
                                tools.confirm_uninstall = Some(status.tool);
                            }
                        }
                        if let Some(place) = &place {
                            queue_place_ui(ui, &tools.queue, place, status.tool);
                        }
                        let size_response =
                            ui.label(RichText::new(disk_text).color(COLOR_INACTIVE).small());
                        if let Some(hover) = disk_hover {
                            size_response.on_hover_text(hover);
                        }
                    }
                });

                ui.indent(spec.slug(), |ui| {
                    ui.horizontal_wrapped(|ui| tool_links(tool, ui));
                    ui.label(RichText::new(spec.summary()).color(COLOR_INACTIVE));
                    if tools.executable_controls(tool, saved, ui) {
                        clear_saved = Some(tool);
                    }

                    match status.result {
                        CheckResult::Pass => {
                            ui.label(RichText::new(&status.detail).small());
                        }
                        CheckResult::Error => {
                            ui.label(
                                RichText::new(&status.detail)
                                    .color(result_color(status.result))
                                    .small(),
                            );
                        }
                        CheckResult::CantFind => {
                            if !spec.is_supported() {
                                ui.label(
                                    RichText::new("Installation is unavailable on this platform.")
                                        .color(COLOR_INACTIVE)
                                        .small(),
                                );
                            } else {
                                let place = queue.place(status.tool);
                                ui.horizontal(|ui| {
                                    let response = ui
                                        .add_enabled(
                                            spec.molchanica_managed && place.is_none(),
                                            egui::Button::new("Install"),
                                        )
                                        .on_hover_text(if spec.molchanica_managed {
                                            spec.install_command()
                                        } else {
                                            spec.install_hint.to_owned()
                                        });
                                    if response.clicked() {
                                        tools.queue_install(status.tool, &context, computations);
                                    }
                                    if let Some(place) = &place {
                                        queue_place_ui(ui, &tools.queue, place, status.tool);
                                    } else if !spec.molchanica_managed {
                                        ui.label(
                                            RichText::new(spec.install_hint)
                                                .color(COLOR_INACTIVE)
                                                .small(),
                                        );
                                    }
                                });
                            }
                        }
                    }

                    if let Some(result) = tools.install_results.get(&status.tool) {
                        match result {
                            InstallResult::Success => {
                                ui.label(
                                    RichText::new("Successfully installed")
                                        .color(Color32::LIGHT_GREEN),
                                );
                            }
                            InstallResult::Failed(error) => {
                                ui.label(
                                    RichText::new(format!("Failed to install. Error: {error}"))
                                        .color(Color32::ORANGE),
                                );
                            }
                        }
                    }

                    if let Some(result) = tools.uninstall_results.get(&status.tool) {
                        match result {
                            UninstallResult::Success => {
                                ui.label(
                                    RichText::new("Successfully uninstalled")
                                        .color(Color32::LIGHT_GREEN),
                                );
                            }
                            UninstallResult::Failed(error) => {
                                ui.label(
                                    RichText::new(format!("Failed to uninstall. Error: {error}"))
                                        .color(Color32::ORANGE),
                                );
                            }
                        }
                    }

                    if tools.expanded == Some(status.tool) {
                        if !tool.can_locate_executable()
                            && let Some(path) = &status.path
                        {
                            ui.label(
                                RichText::new(format!("Found at {}", path.display()))
                                    .color(COLOR_INACTIVE)
                                    .small(),
                            );
                        }
                        if let Some(name) = spec.exe_override_env {
                            ui.label(
                                RichText::new(format!("Override with {name}"))
                                    .color(COLOR_INACTIVE)
                                    .small(),
                            );
                        }
                        if let Some(name) = spec.root_override_env {
                            ui.label(
                                RichText::new(format!("Environment root override: {name}"))
                                    .color(COLOR_INACTIVE)
                                    .small(),
                            );
                        }
                        if let Some(name) = spec.bundle_root_override_env {
                            ui.label(
                                RichText::new(format!("Tool/data root override: {name}"))
                                    .color(COLOR_INACTIVE)
                                    .small(),
                            );
                        }

                        ui.label(
                            RichText::new(format!(
                                "Licence: {} — {}",
                                spec.license(),
                                spec.license_details()
                            ))
                            .color(COLOR_INACTIVE)
                            .small(),
                        );
                        ui.hyperlink(spec.url());
                    }
                });
                ui.add_space(6.0);
            }
            if visible_tools == 0 {
                ui.label(RichText::new("No tools match the search.").color(COLOR_INACTIVE));
            }
        });

    if let Some(tool) = clear_saved {
        save_executable(state, tool, None);
    }

    ui.add_space(ROW_SPACING);
    ui.label(
        RichText::new(
            "Install buttons use the shared bio_tools Rust recipes and place each tool in \
             Molchanica's managed data directory. Installs and uninstalls are queued, and run one \
             at a time in the order clicked; they keep running if this window is closed.",
        )
        .color(COLOR_INACTIVE),
    );
}
