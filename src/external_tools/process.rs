//! Running a tool: the scratch directory its files are exchanged through, the process runner, and
//! the cancellation signal the UI holds.
//!
//! Every adapter, native or shared, runs a tool the same way:
//!
//! 1. Write inputs into a [`ToolWorkspace`] (or, for `bio_tools` adapter runs, a durable results
//!    directory).
//! 2. Build a [`Command`] and hand it to [`run_tool`], which streams the head of the tool's output
//!    to the terminal, honours an optional [`RunControl`], and folds the output into the error on
//!    failure.
//! 3. Read results back out of files the tool wrote. Nothing parses the tool's stdout.

use std::{
    env,
    ffi::OsStr,
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use super::registry::Tool;

/// A scratch directory for one tool run, removed when dropped.
pub struct ToolWorkspace {
    tool: Tool,
    root: PathBuf,
}

impl ToolWorkspace {
    pub fn new(tool: Tool) -> io::Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);

        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();

        for _ in 0..100 {
            let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = env::temp_dir().join(format!(
                "molchanica-{}-{}-{timestamp}-{counter}",
                tool.spec().slug(),
                std::process::id()
            ));
            match fs::create_dir(&root) {
                Ok(()) => return Ok(Self { tool, root }),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }

        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "unable to allocate a unique tool workspace",
        ))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn path(&self, relative: impl AsRef<Path>) -> PathBuf {
        self.root.join(relative)
    }

    pub fn create_dir(&self, relative: impl AsRef<Path>) -> io::Result<PathBuf> {
        let path = self.path(relative);
        fs::create_dir_all(&path)?;
        Ok(path)
    }

    /// Write an input file, returning its path for the command line.
    pub fn write(
        &self,
        relative: impl AsRef<Path>,
        contents: impl AsRef<[u8]>,
    ) -> io::Result<PathBuf> {
        let path = self.path(relative);
        fs::write(&path, contents)?;
        Ok(path)
    }

    /// Read a file the tool was expected to write, saying which tool failed to write it.
    pub fn read_output(&self, path: &Path) -> io::Result<String> {
        fs::read_to_string(path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!(
                    "{} finished but did not write {}: {error}",
                    self.tool.spec().name(),
                    path.display()
                ),
            )
        })
    }
}

impl Drop for ToolWorkspace {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.root)
            && error.kind() != io::ErrorKind::NotFound
        {
            eprintln!(
                "Unable to remove tool workspace {}: {error}",
                self.root.display()
            );
        }
    }
}

/// A cloneable cancellation signal shared by the UI and a worker running a tool, a short
/// status note the worker may post, e.g. a remote job's place in its queue, and the run folder,
/// for tools that write their output there as they go.
#[derive(Clone, Debug, Default)]
pub struct RunControl {
    cancel_requested: Arc<AtomicBool>,
    note: Arc<Mutex<Option<String>>>,
    directory: Arc<Mutex<Option<PathBuf>>>,
}

impl RunControl {
    pub fn cancel(&self) {
        self.cancel_requested.store(true, Ordering::Release);
    }

    pub fn is_abort_requested(&self) -> bool {
        self.cancel_flag().load(Ordering::Acquire)
    }

    pub(crate) fn cancel_flag(&self) -> &AtomicBool {
        &self.cancel_requested
    }

    pub fn set_note(&self, note: impl Into<String>) {
        if let Ok(mut current) = self.note.lock() {
            *current = Some(note.into());
        }
    }

    pub fn note(&self) -> Option<String> {
        self.note.lock().ok().and_then(|note| note.clone())
    }

    pub fn set_directory(&self, directory: &Path) {
        if let Ok(mut current) = self.directory.lock() {
            *current = Some(directory.to_owned());
        }
    }

    /// The running job's folder, if it writes output there while running.
    pub fn directory(&self) -> Option<PathBuf> {
        self.directory.lock().ok().and_then(|dir| dir.clone())
    }

    fn check_cancelled(&self, tool: Tool) -> io::Result<()> {
        if self.is_abort_requested() {
            Err(cancelled(tool))
        } else {
            Ok(())
        }
    }
}

fn cancelled(tool: Tool) -> io::Error {
    io::Error::new(
        io::ErrorKind::Interrupted,
        format!("the {} run was cancelled", tool.spec().name()),
    )
}

/// Output kept from each stream for the error message, beyond which it is only forwarded.
const MAX_CAPTURED_BYTES: usize = 64 * 1024;

/// Output included in an error message, per stream.
const MAX_REPORTED_BYTES: usize = 16 * 1024;

/// Output forwarded to Molchanica's terminal, per stream. Beyond this it is dropped, so a verbose
/// tool can't flood the terminal, or stall the run on a slow console.
const MAX_FORWARDED_BYTES: usize = 256 * 1024;

/// Run a tool to completion.
///
/// The head of each output stream is forwarded to Molchanica's own as the tool produces it, under
/// a banner naming the workflow and the command, so a GUI-launched run is diagnosable from the
/// terminal. Both pipes are read concurrently, which avoids the deadlock of waiting on one full
/// pipe. On failure, the head of each stream is folded into the error.
///
/// `control`, where given, kills the process tree as soon as cancellation is requested.
pub fn run_tool(
    command: &mut Command,
    tool: Tool,
    workflow: &str,
    control: Option<&RunControl>,
) -> io::Result<()> {
    run_tool_logged(command, tool, workflow, control, None)
}

/// [`run_tool`], writing the tool's whole stdout to `stdout_log` instead of the terminal. For tools
/// that report results on stdout, e.g. ORCA.
pub fn run_tool_logged(
    command: &mut Command,
    tool: Tool,
    workflow: &str,
    control: Option<&RunControl>,
    stdout_log: Option<&Path>,
) -> io::Result<()> {
    run_tool_with_io(command, tool, workflow, control, Stdio::null(), stdout_log)
}

pub(crate) fn run_tool_with_io(
    command: &mut Command,
    tool: Tool,
    workflow: &str,
    control: Option<&RunControl>,
    stdin: Stdio,
    stdout_log: Option<&Path>,
) -> io::Result<()> {
    run_with_cancel(
        command,
        tool,
        workflow,
        control,
        stdin,
        stdout_log,
        terminate_child,
    )
}

pub(super) fn run_with_cancel(
    command: &mut Command,
    tool: Tool,
    workflow: &str,
    control: Option<&RunControl>,
    stdin: Stdio,
    stdout_log: Option<&Path>,
    terminate: impl FnOnce(&mut Child) -> io::Result<()>,
) -> io::Result<()> {
    let name = tool.spec().name();
    if let Some(control) = control {
        control.check_cancelled(tool)?;
    }

    prepare_python_environment(command);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    command
        .stdin(stdin)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let _banner = RunBanner::new(workflow, name, command, stdout_log);

    let mut captured = Captured {
        log: stdout_log.map(fs::File::create).transpose()?,
        ..Default::default()
    };
    let mut child = command.spawn().map_err(|error| {
        io::Error::new(error.kind(), format!("unable to start {name}: {error}"))
    })?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other(format!("unable to capture {name} stdout")))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| io::Error::other(format!("unable to capture {name} stderr")))?;

    let (output_tx, output_rx) = mpsc::channel();
    let readers = [
        spawn_output_reader(stdout, Stream::Stdout, output_tx.clone()),
        spawn_output_reader(stderr, Stream::Stderr, output_tx),
    ];

    let status = loop {
        while let Ok(chunk) = output_rx.try_recv() {
            captured.forward(&chunk);
        }

        if control.is_some_and(RunControl::is_abort_requested) {
            terminate(&mut child)?;
            let _ = child.wait();
            join_output_readers(readers, name)?;
            output_rx
                .try_iter()
                .for_each(|chunk| captured.forward(&chunk));
            return Err(cancelled(tool));
        }

        if let Some(status) = child.try_wait()? {
            break status;
        }

        if let Ok(chunk) = output_rx.recv_timeout(Duration::from_millis(100)) {
            captured.forward(&chunk);
        }
    };

    join_output_readers(readers, name)?;
    output_rx
        .try_iter()
        .for_each(|chunk| captured.forward(&chunk));

    if status.success() {
        return Ok(());
    }

    let stdout = String::from_utf8_lossy(&captured.stdout);
    let stderr = String::from_utf8_lossy(&captured.stderr);

    Err(io::Error::other(format!(
        "{name} exited with {status}\nstdout:\n{}\nstderr:\n{}",
        truncate_output(&stdout),
        truncate_output(&stderr),
    )))
}

#[derive(Clone, Copy)]
enum Stream {
    Stdout,
    Stderr,
}

struct Chunk {
    stream: Stream,
    bytes: Vec<u8>,
}

/// The head of each stream, kept for the error message, and optionally all of stdout.
#[derive(Default)]
struct Captured {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    /// Bytes received: stdout, stderr.
    received: [usize; 2],
    log: Option<fs::File>,
}

impl Captured {
    /// Keep a chunk if there is room, and forward it to Molchanica's corresponding stream until
    /// [`MAX_FORWARDED_BYTES`]. Stdout going to the log is not forwarded.
    fn forward(&mut self, chunk: &Chunk) {
        let len = chunk.bytes.len();
        let logged = match (chunk.stream, &mut self.log) {
            (Stream::Stdout, Some(log)) => {
                let _ = log.write_all(&chunk.bytes);
                true
            }
            _ => false,
        };

        let (output, captured, received): (&mut dyn Write, &mut Vec<u8>, &mut usize) =
            match chunk.stream {
                Stream::Stdout => (&mut io::stdout(), &mut self.stdout, &mut self.received[0]),
                Stream::Stderr => (&mut io::stderr(), &mut self.stderr, &mut self.received[1]),
            };

        let remaining = MAX_CAPTURED_BYTES.saturating_sub(captured.len());
        captured.extend_from_slice(&chunk.bytes[..len.min(remaining)]);

        let before = *received;
        *received += len;
        if logged || before > MAX_FORWARDED_BYTES {
            return;
        }

        let shown = len.min(MAX_FORWARDED_BYTES - before);
        let _ = output.write_all(&chunk.bytes[..shown]);
        if shown < len {
            let _ = output.write_all(b"\n[Further output not shown]\n");
        }
        let _ = output.flush();
    }
}

fn spawn_output_reader(
    mut pipe: impl Read + Send + 'static,
    stream: Stream,
    tx: mpsc::Sender<Chunk>,
) -> thread::JoinHandle<io::Result<()>> {
    thread::spawn(move || {
        let mut buffer = [0; 4096];
        loop {
            let byte_count = pipe.read(&mut buffer)?;
            if byte_count == 0 {
                return Ok(());
            }

            let chunk = Chunk {
                stream,
                bytes: buffer[..byte_count].to_vec(),
            };
            if tx.send(chunk).is_err() {
                return Ok(());
            }
        }
    })
}

fn join_output_readers(
    readers: [thread::JoinHandle<io::Result<()>>; 2],
    name: &str,
) -> io::Result<()> {
    for reader in readers {
        reader.join().map_err(|_| {
            io::Error::other(format!(
                "{name} output reader thread terminated unexpectedly"
            ))
        })??;
    }
    Ok(())
}

pub(super) fn terminate_child(child: &mut Child) -> io::Result<()> {
    // The coordinator starts Python and model workers beneath it. They inherit
    // the isolated process group created by run_tool, including both output pipes.
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn kill(pid: i32, signal: i32) -> i32;
        }
        let group = i32::try_from(child.id())
            .map_err(|_| io::Error::other("Child process ID exceeds the platform limit"))?;
        // SIGKILL prevents a worker ignoring SIGTERM from keeping cancellation blocked.
        if unsafe { kill(-group, 9) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(3) {
            return Err(error);
        }
    }
    if child.try_wait()?.is_some() {
        return Ok(());
    }

    // Python console-script launchers on Windows may leave their Python child alive if only the
    // launcher is killed. `taskkill /T` terminates that process tree; `Child::kill` is the fallback.
    #[cfg(target_os = "windows")]
    {
        let status = Command::new("taskkill")
            .arg("/PID")
            .arg(child.id().to_string())
            .arg("/T")
            .arg("/F")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if status.is_ok_and(|status| status.success()) {
            return Ok(());
        }
    }

    match child.kill() {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::InvalidInput => Ok(()),
        Err(error) => Err(error),
    }
}

fn truncate_output(output: &str) -> &str {
    if output.len() <= MAX_REPORTED_BYTES {
        return output;
    }

    let mut boundary = MAX_REPORTED_BYTES;
    while !output.is_char_boundary(boundary) {
        boundary -= 1;
    }
    &output[..boundary]
}

/// Prints a header naming the run before it starts, and a rule under its output when dropped.
struct RunBanner;

impl RunBanner {
    fn new(workflow: &str, tool_name: &str, command: &Command, stdout_log: Option<&Path>) -> Self {
        let mut output = io::stdout().lock();
        let _ = writeln!(
            output,
            "\nRunning {workflow} with {tool_name}\n============\nCommand: {}",
            display_command(command)
        );
        if let Some(directory) = command.get_current_dir() {
            let _ = writeln!(output, "Working directory: {}", directory.display());
        }
        if let Some(log) = stdout_log {
            let _ = writeln!(output, "Output: {}", log.display());
        }
        let _ = output.flush();
        Self
    }
}

impl Drop for RunBanner {
    fn drop(&mut self) {
        let mut output = io::stdout().lock();
        let _ = writeln!(output, "\n============\n");
        let _ = output.flush();
    }
}

/// A command rendered for a person to read, quoting arguments that need it. Not for a shell.
pub fn display_command(command: &Command) -> String {
    std::iter::once(command.get_program())
        .chain(command.get_args())
        .map(display_command_argument)
        .collect::<Vec<_>>()
        .join(" ")
}

fn display_command_argument(argument: &OsStr) -> String {
    let value = argument.to_string_lossy();
    if value.is_empty() {
        return "\"\"".to_owned();
    }

    if value
        .chars()
        .any(|character| character.is_whitespace() || character == '"')
    {
        format!("\"{}\"", value.replace('"', "\\\""))
    } else {
        value.into_owned()
    }
}

/// Keep activated virtualenvs, Conda, and user Python settings from leaking into a managed tool,
/// and make Python flush output as it is written rather than when its buffer fills — otherwise a
/// run's progress arrives all at once at the end, and a probe can look like a hang.
///
/// Explicit venv interpreters and console-script launchers do not need activation. Harmless for
/// tools that are not Python at all.
pub(super) fn prepare_python_environment(command: &mut Command) {
    for variable in [
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
        "CONDA_PREFIX",
        "PYTHONHOME",
        "PYTHONPATH",
    ] {
        command.env_remove(variable);
    }

    command
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONUNBUFFERED", "1");
}
