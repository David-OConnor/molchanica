//! Downloads the built-in molecule databases (HMDB, ChEBI) from the Molchanica GitHub release into
//! the data root. They're too large to ship in the executable.

use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::Path,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver},
    },
    thread,
    time::Duration,
};

use super::{CHEBI_DB_FILE, HMDB_DB_FILE};

const RELEASE_URL: &str =
    "https://github.com/David-OConnor/molchanica/releases/download/molecule-db-v1";

/// The built-in DB files, in download order. Release assets must use these names.
const BUILTIN_DB_FILES: [&str; 2] = [HMDB_DB_FILE, CHEBI_DB_FILE];

/// The file currently downloading; shared with the UI.
#[derive(Clone, Default)]
pub struct DownloadProgress {
    pub file: &'static str,
    pub bytes_done: u64,
    /// `None` if the server sent no length.
    pub bytes_total: Option<u64>,
}

/// A running download. `rx` yields once: when every file is done, or one fails.
pub struct MolDbDownload {
    pub progress: Arc<Mutex<DownloadProgress>>,
    pub rx: Receiver<Result<(), String>>,
}

/// Download each built-in DB file missing from `dir`, on a background thread.
pub fn start(dir: &Path) -> MolDbDownload {
    let dir = dir.to_owned();
    let progress = Arc::new(Mutex::new(DownloadProgress::default()));
    let (tx, rx) = mpsc::channel();

    let progress_thread = progress.clone();
    thread::spawn(move || {
        let result = BUILTIN_DB_FILES
            .into_iter()
            .filter(|file| !dir.join(file).is_file())
            .try_for_each(|file| download_file(&dir, file, &progress_thread))
            .map_err(|e| e.to_string());

        let _ = tx.send(result);
    });

    MolDbDownload { progress, rx }
}

/// Download one file. Written to a `.part` file, and renamed when complete, so an interrupted
/// download is never mistaken for a database.
fn download_file(
    dir: &Path,
    file: &'static str,
    progress: &Mutex<DownloadProgress>,
) -> io::Result<()> {
    let url = format!("{RELEASE_URL}/{file}");

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .build()
        .into();

    let mut response = agent
        .get(&url)
        .header("User-Agent", "Molchanica")
        .call()
        .map_err(|e| io::Error::other(format!("Unable to download {file}: {e}")))?;

    let status = response.status();
    if !status.is_success() {
        return Err(io::Error::other(format!(
            "Unable to download {file}: HTTP {status}"
        )));
    }

    *progress.lock().unwrap() = DownloadProgress {
        file,
        bytes_done: 0,
        bytes_total: response.body().content_length(),
    };

    let part = dir.join(format!("{file}.part"));
    if let Err(e) = write_body(&mut response.body_mut().as_reader(), &part, progress) {
        let _ = fs::remove_file(&part);
        return Err(e);
    }

    fs::rename(&part, dir.join(file))
}

fn write_body(
    reader: &mut impl Read,
    path: &Path,
    progress: &Mutex<DownloadProgress>,
) -> io::Result<()> {
    let mut out = File::create(path)?;
    let mut buf = vec![0; 1 << 16];

    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };

        out.write_all(&buf[..n])?;
        progress.lock().unwrap().bytes_done += n as u64;
    }

    out.sync_all()
}
