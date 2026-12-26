//! Desktop pickers with the same result handling as egui-file-dialog.

use std::{
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
};

use egui_file_dialog::{DialogState, FileDialogConfig, Filter};

#[derive(Clone, Copy, PartialEq)]
enum Pick {
    File,
    Files,
    Folder,
    Folders,
    Save,
}

struct Repaint(egui::Context);

impl Wake for Repaint {
    fn wake(self: Arc<Self>) {
        self.0.request_repaint();
    }
}

#[derive(Default)]
enum Picker {
    #[default]
    Closed,
    Egui,
    Pending(Pin<Box<dyn Future<Output = DialogState> + Send>>),
    Finished(DialogState),
}

#[derive(Default)]
pub struct FileDialog {
    egui: egui_file_dialog::FileDialog,
    // egui stores opaque predicates. Native dialogs need the extensions themselves.
    filters: Vec<(String, Vec<String>)>,
    picker: Picker,
}

impl FileDialog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: FileDialogConfig) -> Self {
        Self {
            egui: egui_file_dialog::FileDialog::with_config(config),
            ..Self::default()
        }
    }

    pub fn config_mut(&mut self) -> &mut FileDialogConfig {
        self.egui.config_mut()
    }

    pub fn id(mut self, id: egui::Id) -> Self {
        self.egui = self.egui.id(id);

        self
    }

    pub fn title(mut self, title: &str) -> Self {
        self.egui = self.egui.title(title);

        self
    }

    pub fn default_file_name(mut self, name: &str) -> Self {
        self.egui = self.egui.default_file_name(name);

        self
    }

    pub fn default_file_filter(mut self, name: &str) -> Self {
        self.egui = self.egui.default_file_filter(name);

        self
    }

    pub fn add_save_extension(mut self, name: &str, ext: &str) -> Self {
        self.egui = self.egui.add_save_extension(name, ext);

        self
    }

    pub fn default_save_extension(mut self, name: &str) -> Self {
        self.egui = self.egui.default_save_extension(name);

        self
    }

    pub fn set_open_directory_filter(&mut self, filter: Filter<Path>) {
        self.egui.set_open_directory_filter(filter);
    }

    pub fn add_file_filter_extensions(mut self, name: &str, extensions: Vec<&'static str>) -> Self {
        self.filters.push((
            name.into(),
            extensions.iter().map(|s| s.to_string()).collect(),
        ));
        self.egui = self.egui.add_file_filter_extensions(name, extensions);

        self
    }

    pub fn add_file_filter(
        mut self,
        name: &str,
        extensions: &[&str],
        filter: Filter<Path>,
    ) -> Self {
        self.filters.push((
            name.into(),
            extensions.iter().map(|s| s.to_string()).collect(),
        ));
        self.egui = self.egui.add_file_filter(name, filter);

        self
    }

    pub fn clear_filters(&mut self) {
        self.filters.clear();
        self.config_mut().file_filters.clear();
        self.config_mut().default_file_filter = None;
    }

    /// Replace the filter when reusing a picker for a different input field.
    pub fn set_extensions(&mut self, name: &str, extensions: Vec<String>) {
        self.clear_filters();

        if extensions.is_empty() {
            return;
        }

        self.filters.push((name.into(), extensions.clone()));
        let filter = Filter::new(move |path: &Path| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| {
                    extensions
                        .iter()
                        .any(|wanted| ext.eq_ignore_ascii_case(wanted))
                })
        });
        let config = self.config_mut();
        *config = std::mem::take(config).add_file_filter(name, filter);
        config.default_file_filter = Some(name.into());
    }

    pub fn pick_file(&mut self) {
        self.open(Pick::File);
    }

    pub fn pick_multiple(&mut self) {
        self.open(Pick::Files);
    }

    pub fn pick_directory(&mut self) {
        self.open(Pick::Folder);
    }

    pub fn pick_directories(&mut self) {
        self.open(Pick::Folders);
    }

    pub fn save_file(&mut self) {
        self.open(Pick::Save);
    }

    fn open(&mut self, pick: Pick) {
        if *self.state() == DialogState::Open {
            return;
        }

        #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
        if std::env::var("MOLCHANICA_EGUI_FILE_DIALOGS").as_deref() != Ok("1") {
            self.open_native(pick);

            return;
        }

        self.picker = Picker::Egui;
        match pick {
            Pick::File => self.egui.pick_file(),
            Pick::Files | Pick::Folders => self.egui.pick_multiple(),
            Pick::Folder => self.egui.pick_directory(),
            Pick::Save => self.egui.save_file(),
        }
    }

    pub fn state(&self) -> &DialogState {
        match &self.picker {
            Picker::Closed => &DialogState::Closed,
            Picker::Egui => self.egui.state(),
            Picker::Pending(_) => &DialogState::Open,
            Picker::Finished(state) => state,
        }
    }

    pub fn update(&mut self, ctx: &egui::Context) {
        let pending = match &mut self.picker {
            Picker::Closed | Picker::Finished(_) => return,
            Picker::Egui => {
                self.egui.update(ctx);

                return;
            }
            Picker::Pending(pending) => pending,
        };

        let waker = Waker::from(Arc::new(Repaint(ctx.clone())));
        match pending.as_mut().poll(&mut Context::from_waker(&waker)) {
            Poll::Pending => {
                // Keep the selection and save target stable while the OS window is open.
                egui::Modal::new(egui::Id::unique("native_file_dialog"))
                    .frame(egui::Frame::NONE)
                    .show(ctx, |_| {});
            }
            Poll::Ready(state) => {
                let path = match &state {
                    DialogState::Picked(path) => Some(path),
                    DialogState::PickedMultiple(paths) => paths.first(),
                    _ => None,
                };

                if let Some(dir) = path.and_then(|p| p.parent()) {
                    self.egui.storage_mut().last_picked_dir = Some(dir.to_owned());
                }

                self.picker = Picker::Finished(state);
            }
        }
    }

    pub fn take_picked(&mut self) -> Option<PathBuf> {
        match &mut self.picker {
            Picker::Finished(DialogState::Picked(path)) => {
                let path = std::mem::take(path);
                self.picker = Picker::Closed;

                Some(path)
            }
            Picker::Egui => self.egui.take_picked(),
            _ => None,
        }
    }

    pub fn take_picked_multiple(&mut self) -> Option<Vec<PathBuf>> {
        match &mut self.picker {
            Picker::Finished(DialogState::PickedMultiple(paths)) => {
                let paths = std::mem::take(paths);
                self.picker = Picker::Closed;

                Some(paths)
            }
            Picker::Egui => self.egui.take_picked_multiple(),
            _ => None,
        }
    }
}

#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
impl FileDialog {
    fn open_native(&mut self, pick: Pick) {
        let (dialog, default_ext) = self.native_dialog(pick);
        self.picker = Picker::Pending(Box::pin(async move {
            let result = match pick {
                Pick::File => dialog
                    .pick_file()
                    .await
                    .map(|file| DialogState::Picked(file.into())),
                Pick::Folder => dialog
                    .pick_folder()
                    .await
                    .map(|dir| DialogState::Picked(dir.into())),
                Pick::Files | Pick::Folders => {
                    let files = if pick == Pick::Folders {
                        dialog.pick_folders().await
                    } else {
                        dialog.pick_files().await
                    };

                    files.filter(|v| !v.is_empty()).map(|files| {
                        DialogState::PickedMultiple(files.into_iter().map(PathBuf::from).collect())
                    })
                }
                Pick::Save => Self::save(dialog, default_ext)
                    .await
                    .map(DialogState::Picked),
            };

            result.unwrap_or(DialogState::Cancelled)
        }));
    }

    fn native_dialog(&mut self, pick: Pick) -> (rfd::AsyncFileDialog, Option<String>) {
        use egui_file_dialog::OpeningMode;

        // Some callers restore their defaults immediately after save_file().
        let last = self.egui.storage_mut().last_picked_dir.clone();
        let config = self.egui.config_mut();
        let dir = last
            .as_ref()
            .filter(|d| config.opening_mode != OpeningMode::AlwaysInitialDir && d.is_dir())
            .unwrap_or(&config.initial_directory);

        let mut dialog = rfd::AsyncFileDialog::new().set_can_create_directories(true);
        if dir.is_dir() {
            dialog = dialog.set_directory(dir);
        }
        if let Some(title) = &config.title {
            dialog = dialog.set_title(title);
        }

        let mut default_ext = None;
        match pick {
            Pick::Save => {
                let name = &config.default_file_name;
                let ext = Path::new(name).extension();
                let mut formats: Vec<_> = config.save_extensions.iter().collect();
                formats.sort_by_key(|f| {
                    let matches_name =
                        ext.is_some_and(|e| e.eq_ignore_ascii_case(&f.file_extension));

                    (
                        !matches_name,
                        Some(&f.name) != config.default_save_extension.as_ref(),
                    )
                });

                default_ext = formats.first().map(|f| f.file_extension.clone());
                for format in formats {
                    dialog = dialog.add_filter(&format.name, &[&format.file_extension]);
                }

                if !name.is_empty() {
                    dialog = dialog.set_file_name(name);
                }
            }
            Pick::File | Pick::Files if !self.filters.is_empty() => {
                let mut filters: Vec<_> = self.filters.iter().collect();
                filters.sort_by_key(|(name, _)| Some(name) != config.default_file_filter.as_ref());
                for (name, extensions) in filters {
                    dialog = dialog.add_filter(name, extensions);
                }

                // macOS merges the extensions and treats a wildcard as a literal type.
                #[cfg(not(target_os = "macos"))]
                {
                    dialog = dialog.add_filter("All files", &["*"]);
                }
            }
            _ => {}
        }

        (dialog, default_ext)
    }

    async fn save(dialog: rfd::AsyncFileDialog, default_ext: Option<String>) -> Option<PathBuf> {
        let mut path = PathBuf::from(dialog.save_file().await?);

        // Some Linux pickers leave off the extension. Their overwrite check used the old path.
        if path.extension().is_none()
            && let Some(ext) = default_ext
        {
            path.set_extension(ext);

            if path.exists() {
                let answer = rfd::AsyncMessageDialog::new()
                    .set_title("Replace file?")
                    .set_description(format!("{} already exists. Replace it?", path.display()))
                    .set_buttons(rfd::MessageButtons::YesNo)
                    .show()
                    .await;

                if answer != rfd::MessageDialogResult::Yes {
                    return None;
                }
            }
        }

        Some(path)
    }
}
