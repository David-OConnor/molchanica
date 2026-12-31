//! Windows launcher for the Linux quantum chemistry programs.

use std::{
    fs, io,
    os::windows::process::CommandExt,
    path::Path,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use super::{RunControl, Tool, process};

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub(crate) struct Settings {
    pub orca: bool,
    pub distro: String,
    pub orca_path: String,
    pub pauli_path: String,
    pub libraries: String,
}

pub(crate) enum Job<'a> {
    Orca {
        parallel: bool,
        gxtb: bool,
        files: Vec<&'a str>,
    },
    Molden,
    Plot,
    #[cfg(cuest)]
    Pauli,
}

impl Settings {
    pub fn run(
        &self,
        job: Job<'_>,
        directory: &Path,
        control: &RunControl,
        log: &Path,
    ) -> io::Result<()> {
        let (tool, program, path) = match job {
            Job::Orca { .. } => (Tool::Orca, "orca", &self.orca_path),
            Job::Molden => (Tool::Orca, "orca_2mkl", &self.orca_path),
            Job::Plot => (Tool::Orca, "orca_plot", &self.orca_path),
            #[cfg(cuest)]
            Job::Pauli => (Tool::Cuest, "pauli_effect", &self.pauli_path),
        };

        // WSL translates the Windows working directory. All job files have relative names.
        let temp = tempfile::Builder::new()
            .prefix(".wsl-")
            .tempdir_in(directory)?;
        let script = temp.path().join("run.sh");
        fs::write(&script, include_str!("wsl.sh").replace("\r\n", "\n"))?;
        let relative = format!(
            "./{}/run.sh",
            temp.path().file_name().unwrap().to_string_lossy()
        );

        let mut command = Command::new("wsl.exe");
        command
            .current_dir(directory)
            .env("WSL_UTF8", "1")
            .creation_flags(0x08000000); // CREATE_NO_WINDOW
        let distro = self.distro.trim();
        if !distro.is_empty() {
            command.args(["--distribution", distro]);
        }

        command.args([
            "--exec",
            "/bin/bash",
            &relative,
            program,
            path.trim(),
            self.libraries.trim(),
        ]);
        if let Job::Orca {
            parallel,
            gxtb,
            files,
        } = job
        {
            command.arg(if parallel { "parallel" } else { "serial" });
            command.arg(if gxtb { "gxtb" } else { "default" });
            command.args(files);
        }

        control.set_note(format!("Starting {program} in WSL"));

        process::run_with_cancel(
            &mut command,
            tool,
            program,
            Some(control),
            Stdio::null(),
            Some(log),
            |child| {
                // Let the supervisor signal the Linux process group before stopping wsl.exe.
                if fs::write(temp.path().join("cancel"), []).is_ok() {
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_secs(5) {
                        if child.try_wait()?.is_some() {
                            return Ok(());
                        }

                        thread::sleep(Duration::from_millis(50));
                    }
                }

                process::terminate_child(child)
            },
        )
    }
}
