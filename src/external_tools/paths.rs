//! Where Molchanica keeps its data, and how a tool is resolved to a file on disk.

use std::{
    collections::HashMap,
    env,
    ffi::OsStr,
    fs, io,
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex, OnceLock, PoisonError},
};
#[cfg(target_os = "linux")]
use std::{collections::HashSet, sync::Arc, thread};

use super::registry::{Tool, ToolKind, ToolSpec};

static SYSTEM_RDKIT: OnceLock<Option<PathBuf>> = OnceLock::new();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ExecutableSource {
    Saved,
    Environment(&'static str),
    Managed,
    Path,
    #[cfg(target_os = "linux")]
    SystemDirectory,
}

#[derive(Clone, Debug)]
pub(crate) struct Executable {
    pub path: PathBuf,
    pub source: ExecutableSource,
}

#[cfg(target_os = "linux")]
type OrcaLookup = OnceLock<Result<Executable, (io::ErrorKind, String)>>;

#[derive(Default)]
struct ExecutablePreferences {
    saved: HashMap<Tool, PathBuf>,
    #[cfg(target_os = "linux")]
    orca: Arc<OrcaLookup>,
}

static EXECUTABLE_PREFERENCES: LazyLock<Mutex<ExecutablePreferences>> =
    LazyLock::new(Default::default);

pub(crate) fn set_saved_executables(paths: &HashMap<Tool, PathBuf>) {
    let mut prefs = EXECUTABLE_PREFERENCES
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    #[cfg(target_os = "linux")]
    if prefs.saved.get(&Tool::Orca) != paths.get(&Tool::Orca) {
        prefs.orca = Default::default();
    }

    prefs.saved.clone_from(paths);
}

#[cfg(target_os = "linux")]
fn orca_lookup() -> (Arc<OrcaLookup>, Option<PathBuf>) {
    let prefs = EXECUTABLE_PREFERENCES
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    (
        Arc::clone(&prefs.orca),
        prefs.saved.get(&Tool::Orca).cloned(),
    )
}

#[cfg(target_os = "linux")]
pub(crate) fn refresh_orca_lookup() {
    EXECUTABLE_PREFERENCES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .orca = Default::default();
    start_orca_lookup();
}

#[cfg(target_os = "linux")]
pub(crate) fn start_orca_lookup() {
    let (lookup, saved) = orca_lookup();
    thread::spawn(move || {
        lookup.get_or_init(|| resolve_orca(saved.as_deref()));
    });
}

pub(crate) fn orca_lookup_pending() -> bool {
    #[cfg(target_os = "linux")]
    return orca_lookup().0.get().is_none();

    #[cfg(not(target_os = "linux"))]
    false
}

#[cfg(target_os = "linux")]
fn resolve_orca(saved: Option<&Path>) -> Result<Executable, (io::ErrorKind, String)> {
    resolve_native(Tool::Orca, saved).map_err(|error| (error.kind(), error.to_string()))
}

#[cfg(target_os = "linux")]
fn orca_lookup_result(
    result: &Result<Executable, (io::ErrorKind, String)>,
) -> io::Result<Executable> {
    match result {
        Ok(found) if is_executable(&found.path) => Ok(found.clone()),
        Ok(found) => Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "{} is no longer executable. Re-check ORCA in External tools.",
                found.path.display()
            ),
        )),
        Err((kind, message)) => Err(io::Error::new(*kind, message.clone())),
    }
}

/// Resolve without waiting for Linux ORCA's version probe.
pub(crate) fn native_executable_if_ready(tool: Tool) -> io::Result<Executable> {
    #[cfg(target_os = "linux")]
    if tool == Tool::Orca {
        let (lookup, _) = orca_lookup();

        return lookup.get().map_or_else(
            || {
                Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "Looking for ORCA",
                ))
            },
            orca_lookup_result,
        );
    }

    native_executable(tool)
}

pub(crate) fn find_executable_if_ready(tool: Tool) -> io::Result<PathBuf> {
    if tool.can_locate_executable() {
        return native_executable_if_ready(tool).map(|found| found.path);
    }

    find_executable(tool)
}

/// RDKit is a small CPU library, so an existing system installation is also usable.
/// Probe it once per session, off the UI thread. Managed installs and explicit overrides win.
pub fn find_rdkit_python() -> io::Result<PathBuf> {
    if let Ok(python) = find_executable(Tool::RdKit) {
        return Ok(python);
    }
    if env::var_os("RDKIT_PYTHON").is_some() || env::var_os("MOLCHANICA_RDKIT_ROOT").is_some() {
        return find_executable(Tool::RdKit);
    }

    SYSTEM_RDKIT.get_or_init(|| {
        let mut candidates = Vec::new();
        for directory in env::split_paths(&env::var_os("PATH").unwrap_or_default()) {
            for name in ["python", "python3"] {
                if let Some(python) = executable_in(&directory, name)
                    && !candidates.contains(&python)
                {
                    // Do not canonicalize: resolving a venv's symlink can select the base
                    // interpreter and lose the environment containing RDKit.
                    candidates.push(python);
                }
            }
        }

        candidates.into_iter().find(|python| {
            let probe = bio_tools::run::CommandSpec::new(python.as_os_str())
                .args(["-E", "-c", bio_tools::rdkit::PROBE])
                .timeout(std::time::Duration::from_secs(10));
            bio_tools::run::run(&probe).is_ok_and(|output| output.stdout_lossy().contains("RDKit"))
        })
    });
    find_executable(Tool::RdKit)
}

/// The single directory Molchanica keeps everything it writes in.
///
/// The preferences file, `managed_molecules/`, `gpu_cache/`, `process_executables/`, and
/// `datasets/` all live here, beside the executable itself, so an install is one folder that can
/// be found, backed up, or deleted in one place instead of data scattered across several per-user
/// OS locations. The Windows installer and Linux setup script install somewhere the user can write
/// for exactly this reason: `%LOCALAPPDATA%\Programs\Molchanica` on Windows, `~/molchanica` on
/// Linux. `install_scripts/molchanica.iss` lists these items for uninstall; keep it in sync.
///
/// Resolution order:
///
/// 1. `MOLCHANICA_DATA_DIR`, for putting multi-GB tool installs on another drive.
/// 2. The executable's own directory.
/// 3. The working directory, when the executable is in a Cargo build tree. `target/` is the wrong
///    place for this: `cargo clean` would delete multi-GB tool installs, and debug and release
///    builds would each keep a separate copy. The checkout keeps the one-folder property.
/// 4. The platform per-user data directory, as a last resort for an install into somewhere the
///    process cannot write, such as `Program Files` or a packaged `/usr/bin`.
///
/// Resolved once per run: the answer involves probing the filesystem, and it must not change
/// underneath a running session.
pub fn data_root() -> Option<PathBuf> {
    static ROOT: OnceLock<Option<PathBuf>> = OnceLock::new();

    ROOT.get_or_init(|| {
        let root = resolve_data_root()?;
        // The prefs file and the tool installers all assume this exists.
        if let Err(error) = fs::create_dir_all(&root) {
            eprintln!(
                "Unable to create the data directory {}: {error}",
                root.display()
            );
            return None;
        }
        Some(root)
    })
    .clone()
}

/// [`data_root`], as an error rather than an `Option`, for the code paths that cannot continue
/// without it.
pub fn require_data_root() -> io::Result<PathBuf> {
    data_root().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "unable to determine Molchanica's data directory",
        )
    })
}

/// `<data root>/process_executables`: managed installs, bio_tools adapter runs, and their results.
pub fn process_executables_dir() -> io::Result<PathBuf> {
    Ok(require_data_root()?.join("process_executables"))
}

/// `<data root>/process_executables/python_envs/<slug>`: where a managed uv environment lives.
pub(super) fn managed_venv_dir(data_root: &Path, slug: &str) -> PathBuf {
    data_root
        .join("process_executables")
        .join("python_envs")
        .join(slug)
}

fn resolve_data_root() -> Option<PathBuf> {
    if let Some(configured) = env::var_os("MOLCHANICA_DATA_DIR") {
        return Some(PathBuf::from(configured));
    }

    let exe_dir = env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));

    let candidate = match exe_dir {
        Some(dir) if in_cargo_build_dir(&dir) => env::current_dir().ok(),
        other => other,
    };

    if let Some(dir) = candidate
        && is_writable(&dir)
    {
        return Some(dir);
    }

    platform_data_dir()
}

/// Whether `dir` is a Cargo build output directory: `.../target[/<triple>]/{debug,release}`.
fn in_cargo_build_dir(dir: &Path) -> bool {
    let is_profile_dir = dir
        .file_name()
        .and_then(OsStr::to_str)
        .is_some_and(|name| name == "debug" || name == "release");

    // Two levels covers both the plain layout and the one `--target <triple>` produces. Searching
    // further up would match an unrelated directory that happens to be called `target`.
    is_profile_dir
        && dir
            .ancestors()
            .skip(1)
            .take(2)
            .any(|ancestor| ancestor.file_name().and_then(OsStr::to_str) == Some("target"))
}

/// Whether files can actually be created in `dir`, creating the directory itself if needed.
///
/// Probed rather than inferred from metadata: on Windows a read-only location such as
/// `Program Files` reports nothing useful until the write is attempted.
fn is_writable(dir: &Path) -> bool {
    if fs::create_dir_all(dir).is_err() {
        return false;
    }

    // Named per-process so two copies running at once cannot delete each other's probe.
    let probe = dir.join(format!(".molchanica-write-probe-{}", std::process::id()));
    match fs::File::create(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// The OS convention for per-user application data: `%LOCALAPPDATA%` on Windows,
/// `~/Library/Application Support` on macOS, and `$XDG_DATA_HOME` (defaulting to
/// `~/.local/share`) elsewhere.
///
/// Only used as a fallback, and to find data left behind by versions that always wrote here. See
/// [`migrate_legacy_data`].
fn platform_data_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    let base = env::var_os("LOCALAPPDATA").map(PathBuf::from);

    #[cfg(target_os = "macos")]
    let base = home_directory().map(|home| home.join("Library/Application Support"));

    #[cfg(all(unix, not(target_os = "macos")))]
    let base = env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| home_directory().map(|home| home.join(".local/share")));

    base.map(|base| base.join("molchanica"))
}

/// Top-level folders under the data root that earlier versions kept in the per-user data
/// directory instead.
const MIGRATED_DIRS: &[&str] = &["process_executables", "datasets"];

/// Move data written by a version that used the per-user data directory into the data root.
///
/// Without this, an upgrade silently loses every installed tool and offers to download several GB
/// again. A rename is instantaneous within a volume, which is the normal case — both paths are
/// under `%LOCALAPPDATA%` on Windows and under `$HOME` on Linux. Across volumes it fails, and
/// copying gigabytes at startup is not something to do unasked, so we say where the files are and
/// leave them alone.
///
/// Call once, before anything reads the data root.
pub fn migrate_legacy_data() {
    let (Some(root), Some(legacy)) = (data_root(), platform_data_dir()) else {
        return;
    };
    if legacy == root || !legacy.is_dir() {
        return;
    }

    for name in MIGRATED_DIRS {
        let from = legacy.join(name);
        let to = root.join(name);
        if !from.is_dir() || to.exists() {
            continue;
        }

        match fs::rename(&from, &to) {
            Ok(()) => println!("Moved {} to {}", from.display(), to.display()),
            Err(error) => {
                eprintln!(
                    "Could not move {} to {}: {error}",
                    from.display(),
                    to.display()
                );
                eprintln!(
                    "Move it there yourself, or set MOLCHANICA_DATA_DIR to {}.",
                    legacy.display()
                );
            }
        }
    }

    // Leaves the directory itself behind when anything else is in it.
    let _ = fs::remove_dir(&legacy);
}

pub fn home_directory() -> Option<PathBuf> {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

/// Resolve a tool to an absolute path, or explain what to do about it.
///
/// Check environment overrides, saved paths, managed tools, then system installations.
/// Linux ORCA may need a version probe; UI code uses [`find_executable_if_ready`].
pub fn find_executable(tool: Tool) -> io::Result<PathBuf> {
    if tool.can_locate_executable() {
        return native_executable(tool).map(|found| found.path);
    }

    let spec = tool.spec();

    if let Some(name) = spec.exe_override_env
        && let Some(configured) = env::var_os(name)
    {
        return configured_executable(tool, Path::new(&configured), name);
    }

    let found = match spec.kind {
        // Deliberately no PATH fallback for either Python kind. Even a console launcher ultimately
        // selects a Python interpreter, and running third-party model code under whatever `python`
        // happens to be first on PATH is how the earlier Boltz-2 and ESMFold integrations broke.
        ToolKind::VenvScript => spec
            .venv_root()
            .and_then(|root| executable_in(&venv_bin(&root), spec.executable)),
        ToolKind::VenvPython => spec
            .venv_root()
            .and_then(|root| executable_in(&venv_bin(&root), "python")),
        ToolKind::CondaScript => {
            let installer = super::manage::managed_installer()?;
            spec.recipe()
                .filter(|&recipe| {
                    Path::new(&installer.tool_python_command(recipe).program).is_file()
                })
                .map(|recipe| installer.executable_path(recipe))
                .filter(|path| path.is_file())
        }
        ToolKind::Executable | ToolKind::Library => None,
    };

    let found = found.or_else(|| {
        if tool == Tool::RdKit && env::var_os("MOLCHANICA_RDKIT_ROOT").is_none() {
            SYSTEM_RDKIT
                .get()
                .cloned()
                .flatten()
                .filter(|python| python.is_file())
        } else {
            None
        }
    });

    found.ok_or_else(|| not_found(spec))
}

fn not_found(spec: &ToolSpec) -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        format!("{} was not found. {}", spec.name(), spec.install_command()),
    )
}

fn native_executable(tool: Tool) -> io::Result<Executable> {
    debug_assert!(tool.can_locate_executable());

    #[cfg(target_os = "linux")]
    if tool == Tool::Orca {
        let (lookup, saved) = orca_lookup();

        return orca_lookup_result(lookup.get_or_init(|| resolve_orca(saved.as_deref())));
    }

    let saved = saved_executable(tool);

    resolve_native(tool, saved.as_deref())
}

fn saved_executable(tool: Tool) -> Option<PathBuf> {
    EXECUTABLE_PREFERENCES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .saved
        .get(&tool)
        .cloned()
}

/// Keep an explicit path even if it disappeared. These callers interpret None as "try PATH".
pub(crate) fn executable_for_library(tool: Tool) -> Option<PathBuf> {
    find_executable(tool).ok().or_else(|| configured_path(tool))
}

pub(crate) fn configured_path(tool: Tool) -> Option<PathBuf> {
    tool.spec()
        .exe_override_env
        .and_then(env::var_os)
        .map(PathBuf::from)
        .or_else(|| saved_executable(tool))
}

fn resolve_native(tool: Tool, saved: Option<&Path>) -> io::Result<Executable> {
    let spec = tool.spec();
    if let Some(name) = spec.exe_override_env
        && let Some(configured) = env::var_os(name)
    {
        return Ok(Executable {
            path: configured_executable(tool, Path::new(&configured), name)?,
            source: ExecutableSource::Environment(name),
        });
    }

    if let Some(path) = saved {
        return Ok(Executable {
            path: configured_executable(tool, path, "The saved path")?,
            source: ExecutableSource::Saved,
        });
    }

    let managed = if tool == Tool::Gemmi {
        spec.venv_root()
            .and_then(|root| executable_in(&venv_bin(&root), spec.executable))
    } else {
        spec.bundle_root().and_then(|root| {
            executable_in(&root, spec.executable)
                .or_else(|| executable_in(&root.join("bin"), spec.executable))
        })
    };
    if let Some(path) = managed {
        return Ok(Executable {
            path: std::path::absolute(path)?,
            source: ExecutableSource::Managed,
        });
    }

    #[cfg(target_os = "linux")]
    if tool == Tool::Orca {
        return find_linux_orca().ok_or_else(|| not_found(spec));
    }

    // Never mistake a regular xtb on PATH for g-xTB.
    let on_path = if tool == Tool::Gxtb {
        find_on_path("gxtb").or_else(|| find_on_path("g-xtb"))
    } else {
        find_on_path(spec.executable)
    };
    if let Some(path) = on_path {
        return Ok(Executable {
            path: std::path::absolute(path)?,
            source: ExecutableSource::Path,
        });
    }

    #[cfg(target_os = "linux")]
    if tool == Tool::Gromacs
        && let Some(path) = find_linux_gromacs()
    {
        return Ok(Executable {
            path,
            source: ExecutableSource::SystemDirectory,
        });
    }

    Err(not_found(spec))
}

fn configured_executable(tool: Tool, path: &Path, source: &str) -> io::Result<PathBuf> {
    if !path.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "{source} points to {}, but that file does not exist",
                path.display()
            ),
        ));
    }

    if !tool.can_locate_executable() {
        return Ok(path.to_owned());
    }

    let path = tool_executable_path(tool, path)?;
    #[cfg(target_os = "linux")]
    if tool == Tool::Orca {
        super::status::probe_version(tool, &path)?;
    }

    Ok(path)
}

pub(crate) fn tool_executable_path(tool: Tool, path: &Path) -> io::Result<PathBuf> {
    if !is_executable(path) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("{} is not an executable file.", path.display()),
        ));
    }

    if cfg!(target_os = "linux") && tool == Tool::Orca {
        return path.canonicalize();
    }

    std::path::absolute(path)
}

#[cfg(target_os = "linux")]
fn find_linux_gromacs() -> Option<PathBuf> {
    let system_paths = ["/usr/local/bin", "/usr/bin", "/usr/local/gromacs/bin"];
    let user_bin = home_directory().map(|home| home.join(".local/bin"));

    user_bin
        .into_iter()
        .chain(system_paths.map(PathBuf::from))
        .map(|directory| directory.join("gmx"))
        .find(|path| is_executable(path))
        .and_then(|path| std::path::absolute(path).ok())
}

#[cfg(target_os = "linux")]
fn find_linux_orca() -> Option<Executable> {
    let search_path = env::var_os("PATH");
    let mut directories = Vec::new();
    let mut roots = Vec::new();
    if let Some(home) = home_directory() {
        directories.push(home.join(".local/bin"));
        roots.push(home.join("software"));
        roots.push(home);
    }
    directories.extend(["/usr/local/bin", "/opt/orca", "/opt/orca/bin"].map(PathBuf::from));
    roots.extend(["/opt/orca", "/opt", "/usr/local"].map(PathBuf::from));

    let mut seen = HashSet::new();
    let mut resolve = |directory: PathBuf| {
        let path = directory.join("orca");
        if !is_executable(&path) {
            return None;
        }

        let path = path.canonicalize().ok()?;
        (seen.insert(path.clone()) && super::status::probe_version(Tool::Orca, &path).is_ok())
            .then_some(path)
    };

    if let Some(path) = search_path
        .iter()
        .flat_map(env::split_paths)
        .find_map(&mut resolve)
    {
        return Some(Executable {
            path,
            source: ExecutableSource::Path,
        });
    }

    let path = directories.into_iter().find_map(&mut resolve).or_else(|| {
        roots.into_iter().find_map(|root| {
            if let Some(path) = resolve(root.join("orca")) {
                return Some(path);
            }

            let mut directories: Vec<_> = fs::read_dir(&root)
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .filter(|entry| {
                    let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                    if name == "orca" {
                        return true;
                    }
                    let version = name.strip_prefix("orca").unwrap_or_else(|| {
                        if root == Path::new("/opt/orca") {
                            &name
                        } else {
                            ""
                        }
                    });

                    version
                        .trim_start_matches(['-', '_'])
                        .starts_with(|c: char| c.is_ascii_digit())
                })
                .map(|entry| entry.path())
                .collect();
            directories.sort_unstable();

            directories.into_iter().rev().find_map(&mut resolve)
        })
    })?;

    Some(Executable {
        path,
        source: ExecutableSource::SystemDirectory,
    })
}

fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        path.metadata()
            .is_ok_and(|metadata| metadata.is_file() && metadata.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    path.is_file()
}

/// The directory a bundled tool's data files sit in, which several tools need passed to them
/// explicitly (the MPNN checkouts' model parameters).
pub fn bundle_root(tool: Tool) -> io::Result<PathBuf> {
    let spec = tool.spec();
    spec.bundle_root()
        .filter(|root| root.is_dir())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "{} is not installed. {}",
                    spec.name(),
                    spec.install_command()
                ),
            )
        })
}

fn venv_bin(root: &Path) -> PathBuf {
    if cfg!(target_os = "windows") {
        root.join("Scripts")
    } else {
        root.join("bin")
    }
}

pub fn find_on_path(name: &str) -> Option<PathBuf> {
    env::var_os("PATH")
        .and_then(|path| env::split_paths(&path).find_map(|dir| executable_in(&dir, name)))
}

/// A file named `name` in `directory` that we could plausibly execute.
fn executable_in(directory: &Path, name: &str) -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    let names = [
        format!("{name}.exe"),
        format!("{name}.cmd"),
        format!("{name}.bat"),
        name.to_owned(),
    ];
    #[cfg(not(target_os = "windows"))]
    let names = [name.to_owned()];

    names
        .into_iter()
        .map(|name| directory.join(name))
        .find(|candidate| is_executable(candidate))
}
