//! Asynchronous native file and folder dialogs.

use std::{
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
};

use rfd::AsyncFileDialog;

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
    Pending(Pin<Box<dyn Future<Output = Option<Self>> + Send>>),
    Picked(PathBuf),
    PickedMultiple(Vec<PathBuf>),
}

#[derive(Default)]
pub struct FileDialog {
    title: Option<String>,
    pub initial_directory: Option<PathBuf>,
    pub always_initial_dir: bool,
    last_picked_dir: Option<PathBuf>,
    filters: Vec<(String, Vec<String>)>,
    pub default_filter: Option<&'static str>,
    save_extensions: Vec<(&'static str, &'static str)>,
    picker: Picker,
}

impl FileDialog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn title(mut self, title: &str) -> Self {
        self.title = Some(title.into());

        self
    }

    pub fn add_save_extension(mut self, name: &'static str, ext: &'static str) -> Self {
        self.save_extensions.push((name, ext));

        self
    }

    pub fn add_file_filter(mut self, name: &str, extensions: &[&str]) -> Self {
        self.filters.push((
            name.into(),
            extensions.iter().map(|s| s.to_string()).collect(),
        ));

        self
    }

    pub fn clear_filters(&mut self) {
        self.filters.clear();
        self.default_filter = None;
    }

    /// Replace the filter when reusing a picker for a different input field.
    pub fn set_extensions(&mut self, name: &str, extensions: Vec<String>) {
        self.clear_filters();

        if !extensions.is_empty() {
            self.filters.push((name.into(), extensions));
        }
    }

    fn native_dialog(&self) -> AsyncFileDialog {
        let mut dialog = AsyncFileDialog::new().set_can_create_directories(true);
        let dir = self
            .last_picked_dir
            .as_ref()
            .filter(|dir| !self.always_initial_dir && dir.is_dir())
            .or_else(|| self.initial_directory.as_ref().filter(|dir| dir.is_dir()));

        if let Some(dir) = dir {
            dialog = dialog.set_directory(dir);
        } else if let Ok(dir) = std::env::current_dir() {
            dialog = dialog.set_directory(dir);
        }

        if let Some(title) = &self.title {
            dialog = dialog.set_title(title);
        }

        dialog
    }

    fn file_dialog(&self) -> AsyncFileDialog {
        let mut dialog = self.native_dialog();
        if self.filters.is_empty() {
            return dialog;
        }

        let mut filters: Vec<_> = self.filters.iter().collect();
        filters.sort_by_key(|(name, _)| Some(name.as_str()) != self.default_filter);
        for (name, extensions) in filters {
            dialog = dialog.add_filter(name, extensions);
        }

        // macOS merges the extensions and treats a wildcard as a literal type.
        #[cfg(not(target_os = "macos"))]
        {
            dialog = dialog.add_filter("All files", &["*"]);
        }

        dialog
    }

    pub fn pick_file(&mut self) {
        let dialog = self.file_dialog();
        self.open(async move { Some(Picker::Picked(dialog.pick_file().await?.into())) });
    }

    pub fn pick_multiple(&mut self) {
        let dialog = self.file_dialog();
        self.open(async move { Self::multiple(dialog.pick_files().await?) });
    }

    pub fn pick_directory(&mut self) {
        let dialog = self.native_dialog();
        self.open(async move { Some(Picker::Picked(dialog.pick_folder().await?.into())) });
    }

    pub fn pick_directories(&mut self) {
        let dialog = self.native_dialog();
        self.open(async move { Self::multiple(dialog.pick_folders().await?) });
    }

    fn multiple(files: Vec<rfd::FileHandle>) -> Option<Picker> {
        if files.is_empty() {
            return None;
        }

        Some(Picker::PickedMultiple(
            files.into_iter().map(PathBuf::from).collect(),
        ))
    }

    pub fn save_file(&mut self, name: &str) {
        let (dialog, default_ext) = self.save_dialog(name);
        self.open(async move { Self::save(dialog, default_ext).await.map(Picker::Picked) });
    }

    fn save_dialog(&self, name: &str) -> (AsyncFileDialog, Option<&'static str>) {
        let mut dialog = self.native_dialog();
        let ext = Path::new(name).extension();
        let mut formats = self.save_extensions.clone();
        formats.sort_by_key(|(_, format)| !ext.is_some_and(|e| e.eq_ignore_ascii_case(format)));

        let default_ext = formats.first().map(|&(_, ext)| ext);
        for (label, ext) in formats {
            dialog = dialog.add_filter(label, &[ext]);
        }

        if !name.is_empty() {
            dialog = dialog.set_file_name(name);
        }

        (dialog, default_ext)
    }

    fn open(&mut self, pick: impl Future<Output = Option<Picker>> + Send + 'static) {
        if self.is_open() {
            return;
        }

        self.picker = Picker::Pending(Box::pin(pick));
    }

    pub fn is_open(&self) -> bool {
        matches!(self.picker, Picker::Pending(_))
    }

    pub fn update(&mut self, ctx: &egui::Context) {
        let Picker::Pending(pending) = &mut self.picker else {
            return;
        };

        let waker = Waker::from(Arc::new(Repaint(ctx.clone())));
        match pending.as_mut().poll(&mut Context::from_waker(&waker)) {
            Poll::Pending => {
                // Keep the selection and save target stable while the OS window is open.
                egui::Modal::new(egui::Id::unique("native_file_dialog"))
                    .frame(egui::Frame::NONE)
                    .show(ctx, |_| {});
            }
            Poll::Ready(result) => {
                let state = result.unwrap_or_default();
                let path = match &state {
                    Picker::Picked(path) => Some(path),
                    Picker::PickedMultiple(paths) => paths.first(),
                    _ => None,
                };

                if let Some(dir) = path.and_then(|p| p.parent()) {
                    self.last_picked_dir = Some(dir.to_owned());
                }

                self.picker = state;
            }
        }
    }

    pub fn take_picked(&mut self) -> Option<PathBuf> {
        match &mut self.picker {
            Picker::Picked(path) => {
                let path = std::mem::take(path);
                self.picker = Picker::Closed;

                Some(path)
            }
            _ => None,
        }
    }

    pub fn take_picked_multiple(&mut self) -> Option<Vec<PathBuf>> {
        match &mut self.picker {
            Picker::PickedMultiple(paths) => {
                let paths = std::mem::take(paths);
                self.picker = Picker::Closed;

                Some(paths)
            }
            _ => None,
        }
    }

    async fn save(dialog: AsyncFileDialog, default_ext: Option<&str>) -> Option<PathBuf> {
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
