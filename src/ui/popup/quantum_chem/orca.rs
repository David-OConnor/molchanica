//! ORCA form and results.

mod goat;

use std::path::{Path, PathBuf};

use bio_files::orca::{GeomOptThresh, basis_sets::BasisSet};
use egui::{
    Button, CollapsingHeader, Color32, ComboBox, DragValue, Frame, Grid, RichText, ScrollArea,
    TextEdit, TextWrapMode, Ui,
};
use egui_file_dialog::{FileDialogConfig, Filter};
use lin_alg::f64::Vec3;
use na_seq::Element;
use serde_json::Value;

use super::{
    Dropdown, GeometryFrom, InputPreview, QcRequest, TWO_COLUMN_MIN_WIDTH,
    forms::{
        GeometryInfo, GeometrySource, GeometrySources, InputMode, PREVIEW_MAX_ATOMS,
        code_rows_height, geometry_buttons, heading, keyword_combo, molecule_heading, molecule_ui,
    },
    input_preview_ui, override_box,
    qmmm::Regions,
    zero_is_default,
};
use crate::{
    project::qc,
    quantum_chem::{
        KCAL_PER_HARTREE,
        atom_order::{AtomOrder, match_atoms},
        electron_count,
        input_geometry::{
            self, OrcaGeometry, geometry_atoms, geometry_elements, geometry_positions,
            reorder_rows, xyz_file,
        },
        orca::{
            AuxBasis, BASIS_CATEGORIES, COSMORS_SOLVENTS, ChargeScheme, DftGrid, Dispersion,
            FreqKind, GOAT_ENSEMBLE_INPUT, IrcDirection, JobFile, JobFileSource, MAX_SCAN_COORDS,
            METHODS, MdThermostat, NEB_PRODUCT, NebKind, OPT_THRESHOLDS, OrcaJob, OrcaParams,
            OrcaTask, QmmmMm, Reference, RiApprox, SOLVENTS, ScanCoord, ScanKind, ScfAid, ScfConv,
            Solvation, referenced_files, round_to,
        },
        runs::{MolTarget, SavedInput},
    },
    ui::{
        COLOR_AMBER, ROW_SPACING,
        misc::{corner_resizable_text_edit, resizable_text_edit, selector_box, selector_option},
        popup::flex_lists::PageLists,
    },
};

/// A geometry or file of the form's, other than the parameters' geometry.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::ui::popup) enum GeometrySlot {
    /// The NEB product.
    Product,
    /// A file the entered input refers to, by name.
    File(String),
}

/// What to put in the run folder under an [`InputFile`]'s name.
enum FileSource {
    /// Copied from disk.
    Path(PathBuf),
    /// Molecules' atoms, as an XYZ file. `label` names them.
    Written {
        label: String,
        text: String,
        inputs: qc::Inputs,
    },
}

impl FileSource {
    fn from_disk(path: PathBuf) -> Self {
        Self::Path(std::path::absolute(&path).unwrap_or(path))
    }
}

/// A file the entered input refers to by name.
struct InputFile {
    name: String,
    source: Option<FileSource>,
}

/// The ORCA form's state.
#[derive(Default)]
pub(in crate::ui::popup) struct OrcaForm {
    pub mode: InputMode,
    pub params: OrcaParams,
    /// A complete input, for [`InputMode::Text`].
    text: String,
    /// Files [`Self::text`] refers to by name, and what to put in the run folder for each.
    files: Vec<InputFile>,
    /// For [`InputMode::Upload`].
    pub input_file: String,
    /// The parameters [`Self::text`] was last written from; regenerated on switching to the text
    /// mode if they have changed since.
    text_source: Option<OrcaParams>,
    inline_inputs: qc::Inputs,
    /// The input the parameters make, shown above them.
    pub preview: InputPreview,
    /// The parameters the preview was made from.
    preview_source: Option<OrcaParams>,
    /// The geometry rows' elements, as of the preview.
    elements: Vec<Option<Element>>,
    /// The geometry rows' positions, as of the preview. For measuring scan coordinates.
    positions: Option<Vec<Vec3>>,
    geometry_source: Option<GeometrySource>,
    pub(super) qmmm_regions: Regions,
    /// What the pickers added to the QM/MM regions, to label them.
    region_origins: RegionOrigins,
    pub(super) geometry_from: Option<GeometryFrom>,
    /// The NEB product's molecules, and the rows taken from them.
    product_source: Option<(String, String, qc::Inputs)>,
    /// The NEB product's atom count, and why it can't be used, as of the preview.
    product_count: usize,
    neb_error: Option<&'static str>,
    /// How the NEB product's rows match the geometry's.
    product_order: Option<AtomOrder>,
    /// The geometry and product [`Self::product_order`] is for.
    order_source: Option<(String, String)>,
}

impl OrcaForm {
    /// Why Run is unavailable, if it is.
    pub fn not_ready(&self) -> Option<&'static str> {
        match self.mode {
            InputMode::Parameters if self.params.geometry.trim().is_empty() => {
                Some("Enter a geometry, or use the active molecule.")
            }
            InputMode::Parameters
                if self.params.task == OrcaTask::Qmmm
                    && !self.params.qm_surff()
                    && self.params.prepared_qmmm_ff.is_some()
                    && self.params.qmmm_ff == "system.ORCAFF.prms"
                    && self
                        .source()
                        .is_none_or(|s| !s.unedited(&self.params.geometry)) =>
            {
                Some("Reselect the molecules to rebuild their matching force field.")
            }
            InputMode::Parameters => self
                .params
                .irc_error(self.elements.len())
                .or_else(|| self.params.qmmm_error(self.elements.len()))
                .or(self.neb_error)
                .or_else(|| self.params.goat_error(self.elements.len()))
                .or_else(|| self.params.cosmors_error())
                .or_else(|| self.params.plot_error()),
            InputMode::Text if self.text.trim().is_empty() => Some("Enter an ORCA input."),
            InputMode::Text if self.files.iter().any(|file| file.source.is_none()) => {
                Some("Set each file the input refers to.")
            }
            InputMode::Upload if self.input_file.trim().is_empty() => {
                Some("Choose an ORCA input file.")
            }
            _ => None,
        }
    }

    /// Default parameters, keeping the CPU cores and the other input modes' inputs.
    pub fn reset(&mut self) {
        let nprocs = self.params.nprocs;

        *self = Self {
            mode: self.mode,
            text: std::mem::take(&mut self.text),
            files: std::mem::take(&mut self.files),
            input_file: std::mem::take(&mut self.input_file),
            text_source: self.text_source.take(),
            inline_inputs: std::mem::take(&mut self.inline_inputs),
            ..Default::default()
        };
        self.params.nprocs = nprocs;
    }

    /// The form as a saved run had it, keeping the CPU cores. Enter input gets the run's input,
    /// with the files it refers to from the run folder. Parameters are restored for runs made from
    /// them: exactly if their form was saved, otherwise approximately, from the input. Returns a
    /// note if approximate.
    pub fn restore(&mut self, saved: &SavedInput) -> Option<&'static str> {
        let input = saved.file("input.inp").unwrap_or_default();
        let mode = saved.input_mode().unwrap_or("parameters");
        let mut note = None;

        if mode == "parameters" {
            let params = saved.params().unwrap_or_else(|| {
                note = Some(
                    "This run's parameters weren't saved, so they're read from its input, and \
                     may differ from it. Enter input has the exact input.",
                );
                OrcaParams::from_input(&input, saved.summary(), &saved.directory)
            });
            let nprocs = self.params.nprocs;
            let rows = params.geometry.clone();
            // Inputs written by Molchanica start with `# <title>`.
            let header = input
                .lines()
                .next()
                .and_then(|line| line.strip_prefix("# "))
                .filter(|_| input.contains("# Written by Molchanica"))
                .map(|title| title.trim().to_owned());
            let title = saved.form["title"]
                .as_str()
                .map(str::to_owned)
                .or(header)
                .or_else(|| saved.title())
                .unwrap_or_else(|| "Molecule".into());

            // Not `set_geometry`, which clears the QM/MM regions.
            *self = Self {
                geometry_source: Some(GeometrySource::saved(rows, title, saved)),
                params,
                ..Default::default()
            };
            self.params.nprocs = nprocs;

            if saved.details["input_molecules"].is_number()
                && self
                    .geometry_source
                    .as_ref()
                    .is_none_or(|s| s.inputs.is_empty())
            {
                note = Some(
                    "Couldn't restore the run's input molecules. Reselect them before rerunning.",
                );
            }

            if self.params.qmmm_ff == "system.ORCAFF.prms" {
                self.params.prepared_qmmm_ff = saved.file(&self.params.qmmm_ff).map(Into::into);
            }
            let ensemble = saved.directory.join(GOAT_ENSEMBLE_INPUT);
            if ensemble.is_file() && self.params.task == OrcaTask::ConformerSearch {
                self.params.goat.read_ensemble = Some(ensemble);
            }
        }

        self.set_text_from_disk(input, &saved.directory);
        self.inline_inputs = if mode == "parameters" {
            self.geometry_source
                .as_ref()
                .map(|s| s.inputs.clone())
                .unwrap_or_default()
        } else {
            qc::load(&saved.directory).unwrap_or_default().into()
        };

        // The file chosen, if it's still there.
        let input_file = saved.form["input_file"]
            .as_str()
            .filter(|path| mode == "upload" && Path::new(path).is_file());
        self.mode = match (mode, input_file) {
            ("parameters", _) => InputMode::Parameters,
            (_, Some(path)) => {
                self.input_file = path.to_owned();
                InputMode::Upload
            }
            _ => InputMode::Text,
        };

        note
    }

    /// Write the input and its files from the parameters.
    pub fn set_text_from_params(&mut self) {
        self.text = self.params.make_input(self.title());
        self.text_source = Some(self.params.clone());
        self.inline_inputs = self.inputs();
        self.sync_files();

        let product = self.product_name().unwrap_or("Product").to_owned();
        for (name, contents) in self.params.input_files(self.title()) {
            let count = contents.lines().next().unwrap_or_default().trim();
            let label = if name == NEB_PRODUCT {
                format!("{product}, {count} atoms")
            } else {
                name.clone()
            };
            self.set_file(
                &name,
                FileSource::Written {
                    label,
                    text: contents,
                    inputs: match name.as_str() {
                        "reactant.xyz" => self.inline_inputs.clone(),
                        NEB_PRODUCT => self.product_inputs(),
                        _ => Default::default(),
                    },
                },
            );
        }

        if self.params.task == OrcaTask::ConformerSearch
            && let Some(path) = self.params.goat.read_ensemble.clone()
        {
            self.set_file(GOAT_ENSEMBLE_INPUT, FileSource::from_disk(path));
        }
    }

    pub fn edit_input_file(&mut self) -> std::io::Result<()> {
        let path = PathBuf::from(self.input_file.trim());
        let text = std::fs::read_to_string(&path)?;

        self.set_text_from_disk(text, path.parent().unwrap_or(Path::new(".")));
        self.mode = InputMode::Text;

        Ok(())
    }

    fn set_text_from_disk(&mut self, text: String, directory: &Path) {
        self.text = text;
        self.inline_inputs = Default::default();
        self.text_source = Some(self.params.clone());
        self.files.clear();
        self.sync_files();

        for file in &mut self.files {
            let sibling = directory.join(&file.name);
            if sibling.is_file() {
                file.source = Some(FileSource::from_disk(sibling));
            }
        }
    }

    /// Keep selections only for names still in the input.
    fn sync_files(&mut self) {
        let mut old = std::mem::take(&mut self.files);
        for name in referenced_files(&self.text) {
            let source = old
                .iter_mut()
                .find(|file| file.name == name)
                .and_then(|file| file.source.take());

            self.files.push(InputFile { name, source });
        }
    }

    fn set_file(&mut self, name: &str, source: FileSource) {
        if let Some(file) = self.files.iter_mut().find(|file| file.name == name) {
            file.source = Some(source);
        }
    }

    pub(super) fn parameters_job(&self) -> OrcaJob {
        let mut job = OrcaJob::from_params(&self.params, self.title(), self.target());
        let file = if self.params.task == OrcaTask::Qmmm {
            "reactant.xyz"
        } else {
            "input.inp"
        };
        job.add_inputs(file, self.inputs());

        if self.params.task == OrcaTask::Neb {
            job.add_inputs(NEB_PRODUCT, self.product_inputs());
        }

        job
    }

    pub(super) fn text_job(&self) -> OrcaJob {
        let mut job = OrcaJob::from_text(self.text.clone(), "text", self.job_files());
        let mut files: Vec<_> = self.files.iter().collect();

        match input_geometry::orca(&self.text) {
            Ok(OrcaGeometry::Rows(body))
                if qc::matches_rows(&self.inline_inputs, &self.text[body.clone()]) =>
            {
                job.add_inputs("input.inp", self.inline_inputs.clone());
            }
            Ok(OrcaGeometry::File(main)) => files.sort_by_key(|f| f.name != main),
            _ => {}
        }

        for file in files {
            match &file.source {
                Some(FileSource::Written { inputs, .. }) => {
                    job.add_inputs(&file.name, inputs.clone())
                }
                Some(FileSource::Path(path))
                    if !self.inline_inputs.is_empty()
                        && file.name.ends_with(".xyz")
                        && read_xyz_rows(path)
                            .is_ok_and(|rows| qc::matches_rows(&self.inline_inputs, &rows)) =>
                {
                    job.add_inputs(&file.name, self.inline_inputs.clone());
                }
                _ => {}
            }
        }

        job
    }

    fn job_files(&self) -> Vec<JobFile> {
        self.files
            .iter()
            .filter_map(|file| {
                let source = match file.source.as_ref()? {
                    FileSource::Path(path) => JobFileSource::Copy(path.clone()),
                    FileSource::Written { text, .. } => JobFileSource::Text(text.clone()),
                };

                Some(JobFile {
                    name: file.name.clone(),
                    source,
                })
            })
            .collect()
    }

    /// Put molecules' atoms, as `* xyz` rows, in the NEB product, or in a file the input refers to.
    pub fn set_atoms(
        &mut self,
        slot: GeometrySlot,
        rows: String,
        name: String,
        inputs: qc::Inputs,
    ) {
        match slot {
            GeometrySlot::Product => self.set_product(rows, name, inputs),
            GeometrySlot::File(file) => {
                let label = format!("{name}, {} atoms", rows.lines().count());
                let text = xyz_file(&rows, &name);
                self.set_file(
                    &file,
                    FileSource::Written {
                        label,
                        text,
                        inputs,
                    },
                );
            }
        }
    }

    /// Replace the entered input's molecule with `* xyz` rows: its own rows, or the file its
    /// `* xyzfile` reads.
    pub fn set_text_geometry(
        &mut self,
        rows: String,
        name: String,
        inputs: qc::Inputs,
    ) -> Result<(), String> {
        match input_geometry::orca(&self.text)? {
            OrcaGeometry::Rows(body) => {
                self.text = input_geometry::set_orca_rows(&self.text, body, &rows);
                self.inline_inputs = inputs;
                self.sync_files();
            }
            OrcaGeometry::File(file) => {
                if !self.files.iter().any(|f| f.name == file) {
                    return Err("Use a bare file name in * xyzfile, e.g. reactant.xyz.".into());
                }

                self.set_atoms(GeometrySlot::File(file), rows, name, inputs);
            }
        }

        Ok(())
    }

    pub fn set_amber_file(&mut self, file: &str, contents: &str, label: String) {
        self.set_file(
            file,
            FileSource::Written {
                text: contents.to_owned(),
                label,
                inputs: Default::default(),
            },
        );
    }

    /// Use a file from disk for the NEB product, or for a file the input refers to.
    pub fn set_from_disk(&mut self, slot: GeometrySlot, path: PathBuf) -> std::io::Result<()> {
        match slot {
            GeometrySlot::Product => {
                let rows = read_xyz_rows(&path)?;
                let name = path.file_name().map_or_else(
                    || "Product".to_owned(),
                    |name| name.to_string_lossy().into(),
                );
                self.set_product(rows, name, Default::default());
            }
            GeometrySlot::File(file) => self.set_file(&file, FileSource::from_disk(path)),
        }

        Ok(())
    }

    fn set_product(&mut self, rows: String, name: String, inputs: qc::Inputs) {
        self.product_source = Some((name, rows.clone(), inputs));
        self.params.neb_product = rows;
    }

    fn product_inputs(&self) -> qc::Inputs {
        self.product_source
            .as_ref()
            .filter(|_| self.product_name().is_some())
            .map(|(_, _, inputs)| inputs.clone())
            .unwrap_or_default()
    }

    /// The molecules the NEB product came from, while its rows are unedited.
    fn product_name(&self) -> Option<&str> {
        let (name, rows, _) = self.product_source.as_ref()?;

        rows.split_whitespace()
            .eq(self.params.neb_product.split_whitespace())
            .then_some(name.as_str())
    }

    /// Replace the geometry with molecules' atoms.
    pub(super) fn set_geometry(&mut self, source: GeometrySource) {
        if self.params.task != OrcaTask::Qmmm {
            source.suggest(
                self.geometry_source.as_ref(),
                &mut self.params.charge,
                &mut self.params.multiplicity,
            );
        }

        self.params.geometry = source.rows.clone();
        self.geometry_source = Some(source);
        self.qmmm_regions = Default::default();
        self.geometry_from = None;
        if self.params.prepared_qmmm_ff.take().is_some()
            && self.params.qmmm_ff == "system.ORCAFF.prms"
        {
            self.params.qmmm_ff.clear();
        }
        self.params.qm_atoms.clear();
        self.params.active_atoms.clear();
        self.region_origins = Default::default();
        // The title may change with the geometry unchanged.
        self.preview_source = None;
    }

    pub fn set_irc_start(&mut self, geometry: &Path, hessian: PathBuf) -> std::io::Result<()> {
        let rows = read_xyz_rows(geometry)
            .map_err(|_| std::io::Error::other("The transition-state XYZ is invalid."))?;

        self.set_geometry(GeometrySource::new(
            rows,
            "Transition state".into(),
            None,
            None,
            Default::default(),
        ));
        self.params.irc_hessian = Some(hessian);
        self.params.task = OrcaTask::Irc;
        self.mode = InputMode::Parameters;

        Ok(())
    }

    /// Where the geometry came from, while its elements still match.
    fn source(&self) -> Option<&GeometrySource> {
        self.geometry_source
            .as_ref()
            .filter(|source| source.elements == self.elements)
    }

    pub(super) fn inputs(&self) -> crate::project::qc::Inputs {
        self.source()
            .filter(|s| s.unedited(&self.params.geometry))
            .map(|s| s.inputs.clone())
            .unwrap_or_default()
    }

    /// The molecule to apply results to.
    pub fn target(&self) -> Option<MolTarget> {
        self.source()?.target(&self.params.geometry)
    }

    /// The input's title: the molecules the geometry came from.
    pub fn title(&self) -> &str {
        self.source_name().unwrap_or("Molecule")
    }

    /// The molecules the geometry came from, while it's still theirs.
    pub fn source_name(&self) -> Option<&str> {
        self.source().map(|source| source.name.as_str())
    }

    /// Remake the preview, and reread the geometry, if the parameters changed. Very large molecules
    /// are cut short, as previewing every atom would be slow to draw.
    pub fn refresh(&mut self) {
        if self.preview_source.as_ref() == Some(&self.params) {
            return;
        }

        self.elements = geometry_elements(&self.params.geometry);
        self.positions = geometry_positions(&self.params.geometry);
        self.product_count = geometry_elements(&self.params.neb_product).len();
        self.neb_error = self.params.neb_error(&self.elements);
        self.match_product();
        let text = self
            .params
            .make_input_abridged(self.title(), PREVIEW_MAX_ATOMS);

        self.preview.set(text);
        self.preview_source = Some(self.params.clone());
    }

    /// Match the NEB product's rows to the geometry's, if either changed.
    fn match_product(&mut self) {
        if self.params.task != OrcaTask::Neb {
            return;
        }

        let source = (
            self.params.geometry.clone(),
            self.params.neb_product.clone(),
        );
        if self.order_source.as_ref() == Some(&source) {
            return;
        }

        self.product_order = geometry_atoms(&source.0)
            .zip(geometry_atoms(&source.1))
            .and_then(|(reactant, product)| match_atoms(&reactant, &product));
        self.order_source = Some(source);
    }
}

/// The rows of an XYZ file's first frame.
fn read_xyz_rows(path: &Path) -> std::io::Result<String> {
    let xyz = std::fs::read_to_string(path)?;
    let count = xyz
        .lines()
        .next()
        .and_then(|line| line.trim().parse::<usize>().ok())
        .filter(|&count| count > 0);
    let rows = count.map(|count| {
        xyz.lines()
            .skip(2)
            .take(count)
            .collect::<Vec<_>>()
            .join("\n")
    });

    match (count, rows) {
        (Some(count), Some(rows))
            if geometry_positions(&rows).is_some_and(|rows| rows.len() == count) =>
        {
            Ok(rows)
        }
        _ => Err(std::io::Error::other(format!(
            "{} isn't a valid XYZ file.",
            path.display()
        ))),
    }
}

/// What the form asks of the window, which it can't do itself.
#[derive(Default)]
pub(in crate::ui::popup) struct FormEvent {
    pub pick_file: bool,
    pub pick_hessian: bool,
    pub pick_goat_ensemble: bool,
    pub pick_qmmm_ff: bool,
    pub build_qmmm_ff: bool,
    pub edit_input: bool,
    /// Write the input text from the parameters.
    pub make_text: bool,
    /// Replace the geometry with these molecules'.
    pub use_geometry: Option<GeometryFrom>,
    /// Replace the entered input's molecule with these molecules'.
    pub text_geometry: Option<GeometryFrom>,
    /// Put these molecules' atoms in a product or file.
    pub use_atoms: Option<(GeometrySlot, GeometryFrom)>,
    /// Choose a file from disk for a product or file.
    pub pick_from_disk: Option<GeometrySlot>,
}

/// The input mode selector, and the selected mode's inputs.
pub(in crate::ui::popup) fn form_ui(
    form: &mut OrcaForm,
    sources: &GeometrySources,
    footer_height: f32,
    ui: &mut Ui,
) -> FormEvent {
    let mut event = FormEvent::default();
    let had_force_field_model = form.params.task == OrcaTask::Qmmm && !form.params.qm_surff();

    ui.horizontal_wrapped(|ui| {
        ui.label("Input mode");
        selector_box().show(ui, |ui| {
            for mode in InputMode::ALL {
                if selector_option(ui, form.mode == mode, mode.label()).clicked()
                    && form.mode != mode
                {
                    form.mode = mode;
                    let stale = form.text_source.as_ref() != Some(&form.params);
                    if mode == InputMode::Text && (form.text.trim().is_empty() || stale) {
                        event.make_text = true;
                    }
                }
            }
        });

        if form.mode == InputMode::Parameters && super::reset_btn(ui) {
            form.reset();
        }
    });
    ui.add_space(ROW_SPACING);

    // Fill the window, less the footer.
    let height = ui.available_height() - footer_height - ui.spacing().item_spacing.y;

    match form.mode {
        InputMode::Parameters => {
            form.refresh();

            // Start from the active molecule, once there is one.
            if form.params.geometry.trim().is_empty()
                && form.geometry_source.is_none()
                && sources.active.is_some()
            {
                event.use_geometry = Some(GeometryFrom::Active);
            }

            input_preview_ui(&form.preview, "orca_input_preview", height, ui);

            // What the preview left, including the gap below it. Overflowing this grows the window
            // a little each frame.
            let height = ui.available_height() - footer_height - ui.spacing().item_spacing.y;

            // Decided outside the scroll area, so its scroll bar coming and going can't flip it.
            let two_columns = ui.available_width() >= TWO_COLUMN_MIN_WIDTH;
            ScrollArea::vertical()
                .id_salt("orca_form_scroll")
                .max_height(height)
                .auto_shrink([true, false])
                .show(ui, |ui| {
                    parameters_ui(form, sources, two_columns, &mut event, ui);
                });
        }
        InputMode::Text => {
            ScrollArea::vertical()
                .id_salt("orca_text_form")
                .max_height(height.max(0.))
                .min_scrolled_height(0.)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    text_input_ui(form, sources, &mut event, ui);
                });
        }
        InputMode::Upload => {
            ui.horizontal(|ui| {
                ui.label("ORCA input file");
                ui.add(TextEdit::singleline(&mut form.input_file).desired_width(300.));
                if ui.button("Choose…").clicked() {
                    event.pick_file = true;
                }
            });
            if !form.input_file.trim().is_empty() && ui.button("Set input molecules…").clicked() {
                event.edit_input = true;
            }
            if let Some(name) = Path::new(form.input_file.trim()).file_name() {
                ui.colored_label(Color32::WHITE, name.to_string_lossy());
            }
            ui.label(
                RichText::new(
                    "Runs in a new folder, as input.inp. Files it refers to by name, e.g. with \
                    xyzfile, are copied there from its folder.",
                )
                .small(),
            );
        }
    }

    if form.mode == InputMode::Parameters
        && form.params.task == OrcaTask::Qmmm
        && !form.params.qm_surff()
        && form.params.qmmm_ff.trim().is_empty()
        && form.geometry_from.is_some()
        && !form.qmmm_regions.standalone_xyz
        && !had_force_field_model
    {
        event.build_qmmm_ff = true;
    }

    event
}

fn text_input_ui(
    form: &mut OrcaForm,
    sources: &GeometrySources,
    event: &mut FormEvent,
    ui: &mut Ui,
) {
    ui.horizontal_wrapped(|ui| {
        ui.style_mut().wrap_mode = Some(TextWrapMode::Extend);
        ui.label("ORCA input");
        if ui
            .button("Write from parameters")
            .on_hover_text(
                "Replace this text with an input made from the Set parameters here settings.",
            )
            .clicked()
        {
            event.make_text = true;
        }
        if super::text_input_btns(&mut form.text, ui) {
            form.files.clear();
        }

        ui.hyperlink_to(
            "Input reference",
            "https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/input.html",
        );
    });
    event.text_geometry = super::text_geometry_btns(sources, ui);
    ui.label(
        RichText::new("Runs as written. Edits here don't carry back to the parameters.").small(),
    );

    // Reserve room for wrapped file rows, the heading, and the resize bar.
    let height = ui.available_height();
    let row_height = ui.spacing().interact_size.y + ui.spacing().item_spacing.y;
    let lines_per_file = if ui.available_width() < TWO_COLUMN_MIN_WIDTH {
        3.
    } else {
        2.
    };
    let files_height =
        (row_height * (lines_per_file * form.files.len() as f32 + 2.)).min(height * 0.6);
    let max_height = (height - files_height).max(64.);

    let editor = TextEdit::multiline(&mut form.text)
        .code_editor()
        .desired_rows(20)
        .desired_width(f32::INFINITY);
    let id = ui.make_persistent_id("orca_text");
    if resizable_text_edit(ui, id, editor, max_height, max_height).changed() {
        form.sync_files();
    }

    input_files_ui(&form.files, sources, event, ui);
}

/// The files an entered input refers to by name, each from molecules or from disk.
fn input_files_ui(
    files: &[InputFile],
    sources: &GeometrySources,
    event: &mut FormEvent,
    ui: &mut Ui,
) {
    let help = "Put in the run folder under these names before ORCA starts: written from \
        molecules' current atoms, or copied from disk.";

    if files.is_empty() {
        ui.label(
            RichText::new(
                "Files the input refers to by name, e.g. * xyzfile 0 1 reactant.xyz, are listed \
                here, to take from a molecule or from disk.",
            )
            .small(),
        );

        return;
    }

    ui.label("Files the input refers to").on_hover_text(help);

    for file in files {
        ui.horizontal_wrapped(|ui| {
            ui.style_mut().wrap_mode = Some(TextWrapMode::Wrap);
            ui.label(RichText::new(&file.name).monospace().color(Color32::WHITE));

            match &file.source {
                None => {
                    ui.colored_label(COLOR_AMBER, "Not set");
                }
                Some(FileSource::Path(path)) => {
                    ui.colored_label(Color32::GREEN, path.display().to_string());
                }
                Some(FileSource::Written { label, .. }) => {
                    ui.colored_label(Color32::GREEN, label);
                }
            }

            ui.style_mut().wrap_mode = Some(TextWrapMode::Extend);
            let slot = GeometrySlot::File(file.name.clone());
            let xyz = Path::new(&file.name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("xyz"));
            let force_field = file.name.ends_with(".ORCAFF.prms");

            if (xyz || force_field)
                && let Some(from) = geometry_buttons(sources, ui)
            {
                event.use_atoms = Some((slot.clone(), from));
            }
            if ui.button("Choose file…").clicked() {
                event.pick_from_disk = Some(slot);
            }
        });
    }
}

const DOCS: &str = "https://www.faccts.de/docs/orca/7.0/manual/";

const GEOMETRY_HELP: &str = "One atom per row: element, then x, y, z in Å. Or a Gaussian-style \
    Z-matrix (first row the element alone), written as * gzmt. For other coordinate formats, use \
    Enter input.";

/// The geometry's atoms, for naming and measuring scan coordinates.
struct Atoms<'a> {
    elements: &'a [Option<Element>],
    positions: Option<&'a [Vec3]>,
    /// While the geometry is unedited.
    regions: Option<&'a Regions>,
    can_build_force_field: bool,
}

/// Picks added to the QM/MM regions: name, ranges.
#[derive(Default)]
struct RegionOrigins {
    qm: Vec<(String, String)>,
    active: Vec<(String, String)>,
}

impl Atoms<'_> {
    /// E.g. `O0`, as ORCA numbers atoms.
    fn name(&self, index: u32) -> String {
        match self.elements.get(index as usize) {
            Some(Some(element)) => format!("{}{index}", element.to_letter()),
            Some(None) => format!("#{index}"),
            None => format!("{index}?"),
        }
    }
}

/// The NEB product, as of the preview.
struct ProductInfo<'a> {
    /// The molecules it came from, while its rows are unedited.
    name: Option<String>,
    atom_count: usize,
    error: Option<&'static str>,
    order: Option<&'a AtomOrder>,
}

/// Every section, in two columns where there's room: what's computed on the left, and how on the
/// right.
fn parameters_ui(
    form: &mut OrcaForm,
    sources: &GeometrySources,
    two_columns: bool,
    event: &mut FormEvent,
    ui: &mut Ui,
) {
    let mut geometry = GeometryInfo::new(&form.elements, form.source(), &form.params.geometry);
    if form.params.task == OrcaTask::Qmmm {
        geometry.estimate = if geometry.exact_name.is_some()
            && form.params.qmmm_error(geometry.atom_count).is_none()
            && !form.params.qm_surff()
        {
            let selected = atom_mask(&form.params.qm_atoms, geometry.atom_count);
            form.qmmm_regions.estimate(&selected)
        } else {
            None
        };
        geometry.nuclear = geometry.estimate.map(|q| q.nuclear);
    }
    let electrons = form
        .elements
        .iter()
        .copied()
        .collect::<Option<Vec<_>>>()
        .and_then(electron_count);
    let product = ProductInfo {
        name: form.product_name().map(str::to_owned),
        atom_count: form.product_count,
        error: form.neb_error,
        order: form.product_order.as_ref(),
    };
    let exact = geometry.exact_name.is_some();
    let atoms = Atoms {
        elements: &form.elements,
        positions: form.positions.as_deref(),
        regions: exact.then_some(&form.qmmm_regions),
        can_build_force_field: form.geometry_from.is_some() && exact,
    };
    let params = &mut form.params;
    let origins = &mut form.region_origins;

    if two_columns {
        // `vertical`, as columns are justified, which would widen links and checkboxes' click
        // areas to the column.
        ui.columns_const(|[left, right]| {
            left.vertical(|ui| {
                system_sections_ui(
                    params, origins, sources, &geometry, &atoms, &product, event, ui,
                )
            });
            right.vertical(|ui| setup_sections_ui(params, ui));
        });
    } else {
        system_sections_ui(
            params, origins, sources, &geometry, &atoms, &product, event, ui,
        );
        setup_sections_ui(params, ui);
    }

    for warning in params.warnings(atoms.elements.len(), electrons) {
        ui.colored_label(COLOR_AMBER, warning);
    }
    if let Some(error) = params.plot_error() {
        ui.colored_label(COLOR_AMBER, error);
    }
}

pub(super) fn method_ui(params: &mut OrcaParams, ui: &mut Ui) {
    Dropdown::Method.with_override(
        ui,
        "orca_method",
        METHODS,
        &mut params.method,
        &mut params.method_custom,
    );
}

pub(super) fn basis_ui(params: &mut OrcaParams, allow_none: bool, ui: &mut Ui) {
    const OMIT: &str = "No separate basis";

    ui.horizontal_wrapped(|ui| {
        ui.label("Basis");
        ComboBox::from_id_salt("orca_basis_cat")
            .selected_text(params.basis_cat.to_string())
            .show_ui(ui, |ui| {
                for cat in BASIS_CATEGORIES {
                    ui.selectable_value(&mut params.basis_cat, cat, cat.to_string());
                }
            })
            .response
            .on_hover_text("The basis set family, to narrow the list to its right.");

        let overridden = !params.basis_custom.trim().is_empty();
        let mut text = if params.basis == BasisSet::None {
            RichText::new(OMIT)
        } else {
            RichText::new(params.basis.keyword())
        };
        if overridden {
            text = text.strikethrough().weak();
        }

        ComboBox::from_id_salt("orca_basis")
            .height(500.)
            .selected_text(text)
            .show_ui(ui, |ui| {
                if allow_none
                    && ui
                        .selectable_label(!overridden && params.basis == BasisSet::None, OMIT)
                        .clicked()
                {
                    params.basis = BasisSet::None;
                    params.basis_custom.clear();
                }

                for basis in params.basis_cat.get_sets() {
                    if basis == BasisSet::None {
                        continue;
                    }

                    if ui
                        .selectable_label(!overridden && params.basis == basis, basis.keyword())
                        .clicked()
                    {
                        params.basis = basis;
                        params.basis_custom.clear();
                    }
                }
            });
        override_box(ui, &mut params.basis_custom);
    });

    keyword_combo!(
        ui,
        "Dispersion",
        "orca_disp",
        &mut params.dispersion,
        Dispersion,
        "Dispersion correction. Composite methods, and functionals named with -D \
        or -V, include one."
    );
}

pub(super) fn aux_basis_ui(params: &mut OrcaParams, ui: &mut Ui) {
    keyword_combo!(
        ui,
        "Auxiliary basis",
        "orca_aux",
        &mut params.aux_basis,
        AuxBasis,
        "Fitting basis for the RI approximation."
    );
}

/// The molecule, the calculation, and the solvent.
fn system_sections_ui(
    params: &mut OrcaParams,
    origins: &mut RegionOrigins,
    sources: &GeometrySources,
    geometry: &GeometryInfo,
    atoms: &Atoms,
    product: &ProductInfo,
    event: &mut FormEvent,
    ui: &mut Ui,
) {
    // QM/MM shows this by its QM atoms instead.
    let size_warning = match params.task {
        OrcaTask::Qmmm => None,
        _ => params.size_warning(geometry.atom_count),
    };

    molecule_heading("orca", geometry, ui, |ui| {
        let use_geometry = molecule_ui(
            &mut params.geometry,
            &mut params.charge,
            &mut params.multiplicity,
            geometry,
            sources,
            GEOMETRY_HELP,
            size_warning.as_deref(),
            ui,
        );
        if use_geometry.is_some() {
            event.use_geometry = use_geometry;
        }
    });

    heading(
        "orca",
        "Calculation",
        &format!("{DOCS}/quickstartguide/recommendations.html"),
        ui,
        |ui| {
            keyword_combo!(
                ui,
                "Task",
                "orca_task",
                &mut params.task,
                OrcaTask,
                params.task.help(),
                Some(params.task.docs_url())
            );

            if params.task == OrcaTask::CosmoRs {
                ui.horizontal(|ui| {
                    ui.label("Solvent");
                    Dropdown::Standard.with_override(
                        ui,
                        "orca_cosmors_solvent",
                        &COSMORS_SOLVENTS,
                        &mut params.cosmors_solvent,
                        &mut params.cosmors_solvent_custom,
                    );
                });
                ui.small(format!(
                    "ORCA uses {}/{} for openCOSMO-RS.",
                    params.method(),
                    params.basis()
                ));

                return;
            }

            task_options_ui(params, origins, atoms, product, sources, event, ui);

            ui.horizontal_wrapped(|ui| {
                ui.label("Method").on_hover_text(
                    "The Hamiltonian: HF, a DFT functional, a wavefunction method, or a \
                    composite or semi-empirical method that includes its own basis.",
                );
                method_ui(params, ui);
            });

            if params.uses_basis() {
                basis_ui(params, false, ui);
            } else {
                ui.label(RichText::new("This method includes its basis set.").small());
            }

            keyword_combo!(
                ui,
                "Reference",
                "orca_ref",
                &mut params.reference,
                Reference,
                "Restricted or unrestricted orbitals."
            );
        },
    );

    if params.task == OrcaTask::CosmoRs {
        return;
    }

    heading(
        "orca",
        "Solvation",
        &format!("{DOCS}/essentialelements/solvationmodels.html"),
        ui,
        |ui| {
            keyword_combo!(
                ui,
                "Model",
                "orca_solv",
                &mut params.solvation,
                Solvation,
                "Implicit solvent model."
            );
            if params.solvation != Solvation::None {
                ui.horizontal(|ui| {
                    ui.label("Solvent");
                    Dropdown::Standard.with_override(
                        ui,
                        "orca_solvent",
                        SOLVENTS,
                        &mut params.solvent,
                        &mut params.solvent_custom,
                    );
                });
            }
        },
    );
}

fn scf_section_ui(params: &mut OrcaParams, ui: &mut Ui) {
    heading(
        "orca",
        "SCF and numerics",
        &format!("{DOCS}/essentialelements/scfconvergence.html"),
        ui,
        |ui| {
            keyword_combo!(
                ui,
                "SCF convergence",
                "orca_scfconv",
                &mut params.scf_conv,
                ScfConv,
                "SCF convergence thresholds."
            );
            keyword_combo!(
                ui,
                "Convergence aid",
                "orca_scfaid",
                &mut params.scf_aid,
                ScfAid,
                "Damping for SCFs that oscillate or diverge."
            );
            keyword_combo!(
                ui,
                "Integration grid",
                "orca_grid",
                &mut params.grid,
                DftGrid,
                "DFT integration grid."
            );
            #[cfg(target_os = "linux")]
            {
                use crate::quantum_chem::orca::OrcaGpu;

                if let Some(reason) = params.gpu_unavailable() {
                    ui.weak(reason);
                } else {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("ORCA 7 GPU").on_hover_text(
                            "Requires the Linux GPU build of ORCA 7, NVIDIA drivers, matching CUDA 12 or 13 and cuEST 0.3+. Only RI-JK and its first derivatives use the GPU. Keep CPU cores available.",
                        );
                        ComboBox::from_id_salt("orca_gpu")
                            .selected_text(params.gpu_aux().unwrap_or("Off"))
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut params.gpu, OrcaGpu::Off, "Off");
                                ui.selectable_value(&mut params.gpu, OrcaGpu::Small, "def2/JKsmall");
                                ui.selectable_value(&mut params.gpu, OrcaGpu::Full, "def2/JK");
                            });
                        ui.hyperlink_to("GPU setup", "https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/gpu.html");
                    });
                }
            }

            if params.gpu_aux().is_some() {
                ui.weak("GPU RI-JK · Requires the ORCA 7 CUDA build and cuEST. Use CPU cores for the other terms.");
            } else {
                keyword_combo!(
                    ui,
                    "RI approximation",
                    "orca_ri",
                    &mut params.ri,
                    RiApprox,
                    "Resolution of the identity, to speed up the Coulomb and exchange integrals."
                );
                if params.uses_basis() {
                    aux_basis_ui(params, ui);
                }
            }
        },
    );

    ui.add_enabled_ui(params.supports_mayer_bond_orders(), |ui| {
        ui.horizontal(|ui| {
            let help = "Mayer bond orders below this aren't reported. ORCA's default is 0.1; \
                lower it to follow bonds forming or breaking, e.g. in a scan.";
            ui.label("Mayer bond-order threshold")
                .on_hover_text(help)
                .on_disabled_hover_text("Not reported by xTB, conformer searches, or MD.");
            ui.add(
                DragValue::new(&mut params.mayer_thresh)
                    .range(0.0..=1.0)
                    .speed(0.001)
                    .max_decimals(4),
            )
            .on_hover_text(help);
        });
    });
}

/// SCF and numerics, resources, plots, and anything else to add to the input.
fn setup_sections_ui(params: &mut OrcaParams, ui: &mut Ui) {
    if params.task != OrcaTask::CosmoRs {
        scf_section_ui(params, ui);
    }

    heading("orca", "Resources", "", ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("CPU cores").on_hover_text(
                "Parallel runs need MPI: Microsoft MPI on Windows, Open MPI elsewhere. Each core \
                 uses its own memory allowance.",
            );
            ui.add(DragValue::new(&mut params.nprocs).range(1..=256));
            ui.add_space(8.);
            ui.label("Memory per core (MB)")
                .on_hover_text("%maxcore. 0 for ORCA's default.");
            ui.add(
                DragValue::new(&mut params.maxcore_mb)
                    .range(0..=1_000_000)
                    .speed(50)
                    .custom_formatter(zero_is_default),
            );
        });
    });

    if params.task == OrcaTask::CosmoRs {
        return;
    }

    if params.supports_plots() {
        heading(
            "orca",
            "Plots",
            &format!("{DOCS}/utilitiesvisualization/plots.html"),
            ui,
            |ui| {
                let plots = &mut params.plots;
                ui.checkbox(
                    &mut plots.wavefunction,
                    "Save orbital coefficients (Molden)",
                );
                ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut plots.density, "Electron density");
                ui.checkbox(&mut plots.esp, "Electrostatic potential")
                    .on_hover_text("Requires ORCA 6.1 or later. Also exports the matching electron density cube.");
            });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Alpha orbitals");
                    ui.add(
                        TextEdit::singleline(&mut plots.alpha)
                            .hint_text("0, 1")
                            .desired_width(105.),
                    );
                    ui.label("Beta orbitals");
                    ui.add(
                        TextEdit::singleline(&mut plots.beta)
                            .hint_text("Unrestricted only")
                            .desired_width(105.),
                    );
                });
                ui.small("Orbital indices start at 0 and match the ORCA output table.");
                ui.horizontal(|ui| {
                    ui.label("Grid points per axis");
                    ui.add(DragValue::new(&mut plots.grid_points).range(8..=160));
                });
            },
        );
    }

    heading(
        "orca",
        "Additional input",
        &format!("{DOCS}/essentialelements/input.html"),
        ui,
        |ui| {
            ui.horizontal(|ui| {
                ui.label("Keywords").on_hover_text(
                    "Any other simple-input keywords, added to the ! lines. E.g. NBO, or KDIIS.",
                );
                ui.add(
                    TextEdit::singleline(&mut params.extra_keywords)
                        .hint_text("e.g. NBO")
                        .desired_width(ui.available_width().min(300.)),
                );
            });
            ui.label("Blocks")
                .on_hover_text("Input blocks, written as-is.");
            ui.add(
                TextEdit::multiline(&mut params.extra_blocks)
                    .code_editor()
                    .hint_text("%scf\n  MaxIter 500\nend")
                    .desired_rows(3)
                    .desired_width(f32::INFINITY),
            );
        },
    );
}

/// The geometry convergence and step limit. `help`: the convergence dropdown's.
fn opt_convergence_ui(params: &mut OrcaParams, help: &str, ui: &mut Ui) {
    let goat = params.task == OrcaTask::ConformerSearch;
    let goat_default = goat && params.opt_thresh == GeomOptThresh::Opt && !params.goat.normal_opt;
    let selected = if goat_default {
        "ORCA default".to_owned()
    } else {
        params.opt_thresh.to_string()
    };

    ui.horizontal(|ui| {
        ui.label("Convergence");
        ComboBox::from_id_salt("orca_opt_thresh")
            .selected_text(selected)
            .show_ui(ui, |ui| {
                if goat && ui.selectable_label(goat_default, "ORCA default").clicked() {
                    params.opt_thresh = GeomOptThresh::Opt;
                    params.goat.normal_opt = false;
                }
                for thresh in OPT_THRESHOLDS {
                    let selected = !goat_default && thresh == params.opt_thresh;
                    if ui.selectable_label(selected, thresh.to_string()).clicked() {
                        params.opt_thresh = thresh;
                        if goat {
                            params.goat.normal_opt = thresh == GeomOptThresh::Opt;
                        }
                    }
                }
            })
            .response
            .on_hover_text(help);
        ui.add_space(8.);
        ui.label("Max steps")
            .on_hover_text("Maximum optimization cycles. 0 for ORCA's default.");
        ui.add(
            DragValue::new(&mut params.opt_max_iter)
                .range(0..=10_000)
                .custom_formatter(zero_is_default),
        );
    });
}

/// How frequencies are computed.
pub(super) fn freq_ui(params: &mut OrcaParams, ui: &mut Ui) {
    if params.numeric_frequencies_required() {
        ui.label("Frequencies: numeric (xTB)");
    } else {
        keyword_combo!(
            ui,
            "Frequencies",
            "orca_freq",
            &mut params.freq,
            FreqKind,
            "How the Hessian is computed."
        );
    }
}

/// A QM/MM region's atoms, boxed: pickers, what they added, and the ranges.
fn qmmm_region_ui(
    label: &str,
    value: &mut String,
    origins: &mut Vec<(String, String)>,
    atoms: &Atoms,
    ui: &mut Ui,
) {
    let count = atoms.elements.len();
    let present = atom_mask(value, count);
    let picks = atoms.regions.map_or(&[][..], |r| r.picks.as_slice());
    let shortcuts = atoms.regions.map_or(&[][..], |r| r.shortcuts.as_slice());
    // Name, ranges.
    let mut chosen = None;
    let mut clear = false;

    Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(label);
            let button = ui
                .add_enabled(!picks.is_empty(), Button::new(format!("Add to {label}…")))
                .on_disabled_hover_text("Choose molecules for the current geometry.");
            egui::Popup::menu(&button)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    let id = ui.make_persistent_id(("region_filter", label));
                    let mut filter = ui.data(|d| d.get_temp::<String>(id).unwrap_or_default());
                    let search =
                        TextEdit::singleline(&mut filter).hint_text("Find residue or molecule");
                    if ui.add(search).changed() {
                        ui.data_mut(|d| d.insert_temp(id, filter.clone()));
                    }

                    let needle = filter.trim().to_lowercase();
                    ScrollArea::vertical().max_height(300.).show(ui, |ui| {
                        for (name, range) in picks {
                            if name.to_lowercase().contains(&needle) && ui.button(name).clicked() {
                                chosen = Some((name, range));
                                ui.close();
                            }
                        }
                    });
                });

            if !value.trim().is_empty() {
                clear = ui.button("Clear").clicked();
            }
        });

        if !shortcuts.is_empty() {
            ui.horizontal_wrapped(|ui| {
                for shortcut in shortcuts {
                    let added = range_atoms(&shortcut.atoms, count).all(|i| present[i]);
                    let response = ui
                        .add_enabled(!added, Button::new(&shortcut.button))
                        .on_hover_text(&shortcut.hover)
                        .on_disabled_hover_text("Already added.");
                    if response.clicked() {
                        chosen = Some((&shortcut.name, &shortcut.atoms));
                    }
                }
            });
        }

        if clear {
            value.clear();
            origins.clear();
        }
        if let Some((name, ranges)) = chosen {
            if !value.is_empty() {
                value.push(' ');
            }
            value.push_str(ranges);
            origins.push((name.clone(), ranges.clone()));
        }

        if atoms.regions.is_some()
            && let Some(origin) = origin_label(value, origins, count)
        {
            ui.colored_label(Color32::GREEN, origin);
        }
        ui.add(
            TextEdit::singleline(value)
                .hint_text("0:23 31 44:56")
                .desired_width(f32::INFINITY),
        );
    });
}

/// The atoms in ranges like `0:23 31`, skipping those not below `count`.
fn range_atoms(ranges: &str, count: usize) -> impl Iterator<Item = usize> + '_ {
    ranges.split_whitespace().flat_map(move |token| {
        let (a, b) = token.split_once(':').unwrap_or((token, token));
        match (a.parse::<usize>(), b.parse::<usize>()) {
            (Ok(a), Ok(b)) if a <= b && b < count => a..b + 1,
            _ => 0..0,
        }
    })
}

/// Which of `count` atoms are in `ranges`.
fn atom_mask(ranges: &str, count: usize) -> Vec<bool> {
    let mut mask = vec![false; count];
    for i in range_atoms(ranges, count) {
        mask[i] = true;
    }

    mask
}

/// Name selections still wholly in the region and count its other atoms.
fn origin_label(value: &str, origins: &[(String, String)], count: usize) -> Option<String> {
    let all = atom_mask(value, count);
    let mut rest = all.clone();
    let mut names = Vec::new();

    for (name, ranges) in origins {
        let ids: Vec<_> = range_atoms(ranges, count).collect();
        // Skip picks partly removed, or already covered by earlier ones.
        if ids.iter().all(|&i| all[i]) && ids.iter().any(|&i| rest[i]) {
            names.push(name.as_str());
            for i in ids {
                rest[i] = false;
            }
        }
    }
    if names.is_empty() {
        return None;
    }

    let mut label = names.join(", ");
    let others = rest.iter().filter(|&&r| r).count();
    if others > 0 {
        let comma = if names.len() > 1 { "," } else { "" };
        let plural = if others == 1 { "" } else { "s" };
        label.push_str(&format!("{comma} and {others} other atom{plural}"));
    }

    Some(label)
}

/// Options that only apply to some tasks.
fn task_options_ui(
    params: &mut OrcaParams,
    origins: &mut RegionOrigins,
    atoms: &Atoms,
    product: &ProductInfo,
    sources: &GeometrySources,
    event: &mut FormEvent,
    ui: &mut Ui,
) {
    let freq = matches!(
        params.task,
        OrcaTask::OptFreq | OrcaTask::TransitionState | OrcaTask::Frequencies
    );

    ui.indent("orca_task_options", |ui| {
        if params.task.optimizes() {
            let help = if params.task == OrcaTask::ConformerSearch {
                "Convergence for each geometry optimization in the GOAT search."
            } else {
                "Optimization convergence criteria. Tight for frequencies."
            };
            opt_convergence_ui(params, help, ui);
        }
        if freq {
            freq_ui(params, ui);
        }

        match params.task {
            OrcaTask::Qmmm => {
                ComboBox::from_label("QM/MM calculation").selected_text(params.qmmm_calculation.label()).show_ui(ui, |ui| {
                    for task in [OrcaTask::SinglePoint, OrcaTask::Gradient, OrcaTask::Optimize, OrcaTask::Scan, OrcaTask::TransitionState, OrcaTask::Frequencies] {
                        ui.selectable_value(&mut params.qmmm_calculation, task, task.label());
                    }
                });
                if params.qmmm_calculation.optimizes() {
                    opt_convergence_ui(params, "QM/MM optimization convergence", ui);
                }
                if params.qmmm_calculation == OrcaTask::Optimize {
                    ui.checkbox(&mut params.qmmm_opt, "Use Opt instead of L-Opt");
                }
                if params.qmmm_calculation == OrcaTask::Scan { scan_ui(params, atoms, ui); }
                keyword_combo!(
                    ui,
                    "MM model",
                    "orca_qmmm_mm",
                    &mut params.qmmm_mm,
                    QmmmMm,
                    "The force field for atoms outside the QM region."
                );
                if params.qm_surff() {
                    ui.horizontal(|ui| {
                        ui.label("Total charge");
                        ui.add(DragValue::new(&mut params.qmmm_total_charge).range(-50..=50))
                            .on_hover_text("The whole system's charge. Charge below is the QM region's.");
                    });
                } else {
                    if params.qmmm_ff.trim().is_empty() {
                        ui.label("Select molecules to generate Amber parameters, or choose a matching force-field file.");
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.label("ORCA force field");
                        ui.text_edit_singleline(&mut params.qmmm_ff);
                        if ui.button("Choose…").clicked() {
                            event.pick_qmmm_ff = true;
                        }
                        if params.qmmm_ff.trim().is_empty() && atoms.can_build_force_field
                            && ui.button("Build from molecules").clicked()
                        {
                            event.build_qmmm_ff = true;
                        }
                    });
                }
                for (label, value, origins) in [
                    ("QM atoms", &mut params.qm_atoms, &mut origins.qm),
                    ("Active atoms", &mut params.active_atoms, &mut origins.active),
                ] {
                    qmmm_region_ui(label, value, origins, atoms, ui);
                }
                if let Some(warning) = params.size_warning(atoms.elements.len()) {
                    ui.colored_label(COLOR_AMBER, warning);
                }
                ui.label("Indices start at 0. Empty active atoms lets all atoms move. Charge and multiplicity apply to the QM region.");
            }
            OrcaTask::Scan => scan_ui(params, atoms, ui),
            OrcaTask::Irc => irc_ui(params, atoms, &mut event.pick_hessian, ui),
            OrcaTask::Neb => neb_ui(params, product, sources, event, ui),
            OrcaTask::ConformerSearch => goat::parameters_ui(&mut params.goat, &mut event.pick_goat_ensemble, ui),
            OrcaTask::Charges => {
                keyword_combo!(
                    ui,
                    "Scheme",
                    "orca_charges",
                    &mut params.charge_scheme,
                    ChargeScheme,
                    "Population analysis scheme. Mulliken and Löwdin charges are always \
                    reported too."
                );
            }
            OrcaTask::ExcitedStates => {
                ui.horizontal(|ui| {
                    ui.label("States");
                    ui.add(DragValue::new(&mut params.tddft_roots).range(1..=200));
                    ui.checkbox(&mut params.tddft_triplets, "Triplets");
                });
            }
            OrcaTask::Dynamics => {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Steps");
                    ui.add(DragValue::new(&mut params.md_steps).range(1..=1_000_000));
                    ui.label("Timestep (fs)");
                    ui.add(
                        DragValue::new(&mut params.md_timestep_fs)
                            .range(0.05..=5.)
                            .speed(0.05),
                    );
                    ui.label("Temperature (K)");
                    ui.add(DragValue::new(&mut params.md_temp_k).range(0.0..=5_000.));
                });
                keyword_combo!(
                    ui,
                    "Thermostat",
                    "orca_thermostat",
                    &mut params.md_thermostat,
                    MdThermostat,
                    "Temperature control."
                );
                if params.md_thermostat != MdThermostat::None {
                    ui.horizontal(|ui| {
                        ui.label("Time constant (fs)");
                        ui.add(DragValue::new(&mut params.md_timecon_fs).range(1.0..=10_000.))
                            .on_hover_text("Thermostat coupling time. Smaller couples more tightly.");
                    });
                }
            }
            _ => {}
        }
    });
}

/// The NEB variant and its settings, and the product geometry.
fn neb_ui(
    params: &mut OrcaParams,
    product: &ProductInfo,
    sources: &GeometrySources,
    event: &mut FormEvent,
    ui: &mut Ui,
) {
    keyword_combo!(
        ui,
        "Variant",
        "orca_neb_kind",
        &mut params.neb_kind,
        NebKind,
        params.neb_kind.help()
    );
    ui.horizontal(|ui| {
        ui.label("Images")
            .on_hover_text("Movable images between the reactant and product.");
        ui.add(DragValue::new(&mut params.neb_images).range(1..=100));
        ui.add_space(8.);
        ui.checkbox(&mut params.neb_preopt, "Pre-optimize ends")
            .on_hover_text("Optimize the reactant and product before the NEB. PreOpt.");
    });
    opt_convergence_ui(
        params,
        "%geom convergence, for pre-optimizing the ends and the TS optimization.",
        ui,
    );
    if params.neb_kind.finds_ts() {
        ui.checkbox(&mut params.neb_freq, "Frequencies at the TS")
            .on_hover_text("Confirm a single imaginary mode, and get thermochemistry.");
        if params.neb_freq {
            freq_ui(params, ui);
        }
    }

    ui.add_space(ROW_SPACING);
    ui.horizontal_wrapped(|ui| {
        ui.label("Product geometry").on_hover_text(format!(
            "The molecule above is the reactant. The product needs the same atoms, in the same \
            order. Written to {NEB_PRODUCT}."
        ));
        if let Some(name) = &product.name {
            ui.colored_label(Color32::GREEN, name);
        }

        if let Some(from) = geometry_buttons(sources, ui) {
            event.use_atoms = Some((GeometrySlot::Product, from));
        }
        if ui.button("Choose XYZ…").clicked() {
            event.pick_from_disk = Some(GeometrySlot::Product);
        }
    });

    let editor = TextEdit::multiline(&mut params.neb_product)
        .code_editor()
        .hint_text("Element, then x, y, z in Å, one atom per row")
        .desired_rows(5)
        .desired_width(f32::INFINITY);
    let id = ui.make_persistent_id("orca_neb_product");
    let shrink = matches!(event.use_atoms, Some((GeometrySlot::Product, _)))
        .then(|| code_rows_height(2, ui));
    corner_resizable_text_edit(ui, id, editor, 150., shrink);

    let count = product.atom_count;
    let mut summary = match &product.name {
        Some(name) => format!("{count} atoms, from {name}"),
        None => format!("{count} atoms"),
    };
    if let Some(changes) = product
        .order
        .filter(|order| !order.reorder)
        .and_then(|order| order.listed_changes)
    {
        summary += &format!("; {changes} bonds form or break");
    }
    ui.label(RichText::new(summary).small());

    if let Some(error) = product.error {
        ui.colored_label(COLOR_AMBER, error);
    }
    if let Some(order) = product.order.filter(|order| order.reorder) {
        product_order_ui(params, order, ui);
    }
}

/// A warning that the product's rows don't match the molecule's atoms, and a button to reorder
/// them. Where the elements don't line up, the NEB error says so instead.
fn product_order_ui(params: &mut OrcaParams, order: &AtomOrder, ui: &mut Ui) {
    let found = if order.proven {
        ""
    } else {
        " (best found; search cut short)"
    };
    let warning = match order.listed_changes {
        Some(listed) if listed > order.changes => Some(format!(
            "The product's atoms seem to be in a different order from the molecule's: as \
            listed, {listed} bonds form or break; reordered, {}{found}.",
            order.changes
        )),
        Some(_) => Some(
            "Equivalent atoms in the product seem swapped, e.g. H's on one carbon; reordering \
            shortens the path."
                .to_owned(),
        ),
        None => None,
    };
    if let Some(warning) = warning {
        ui.colored_label(COLOR_AMBER, warning);
    }

    let reorder = ui.button("Reorder product atoms").on_hover_text(format!(
        "Put the product's rows in the molecule's atom order: fewest bonds formed or broken \
        ({}{found}), then least movement. Or reorder the rows yourself.",
        order.changes
    ));
    if reorder.clicked() {
        params.neb_product = reorder_rows(&params.neb_product, &order.order);
    }
}

fn irc_ui(params: &mut OrcaParams, atoms: &Atoms, pick_hessian: &mut bool, ui: &mut Ui) {
    keyword_combo!(
        ui,
        "Direction",
        "orca_irc_direction",
        &mut params.irc_direction,
        IrcDirection,
        params.irc_direction.help()
    );
    ui.horizontal(|ui| {
        ui.label("Max IRC steps per direction")
            .on_hover_text("0 uses ORCA's default.");
        ui.add(
            DragValue::new(&mut params.irc_max_iter)
                .range(0..=10_000)
                .custom_formatter(zero_is_default),
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Initial Hessian");
        if ui.button("Choose Hessian…").clicked() {
            *pick_hessian = true;
        }
        if let Some(path) = &params.irc_hessian {
            if let Some(name) = path.file_name() {
                ui.label(name.to_string_lossy())
                    .on_hover_text(path.display().to_string());
            }
            if ui.small_button("Clear").clicked() {
                params.irc_hessian = None;
            }
        } else {
            ui.label("Calculate");
        }
    });

    let max_index = atoms.elements.len().saturating_sub(1) as u32;
    let mut remove = None;
    for (i, [a, b]) in params.irc_bonds.iter_mut().enumerate() {
        ui.push_id(("orca_irc_bond", i), |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Monitor bond")
                    .on_hover_text("Atom indices start at 0.");
                ui.add(DragValue::new(a).range(0..=max_index));
                ui.add(DragValue::new(b).range(0..=max_index));
                ui.small(format!("{}–{}", atoms.name(*a), atoms.name(*b)));
                if ui
                    .small_button("✕")
                    .on_hover_text("Remove this bond.")
                    .clicked()
                {
                    remove = Some(i);
                }
            });
        });
    }
    if let Some(i) = remove {
        params.irc_bonds.remove(i);
    }
    if ui
        .add_enabled(
            max_index > 0 && params.irc_bonds.len() < 3,
            Button::new("Add monitored bond"),
        )
        .clicked()
    {
        params.irc_bonds.push([0, 1]);
    }
}

/// The coordinates a relaxed surface scan steps.
fn scan_ui(params: &mut OrcaParams, atoms: &Atoms, ui: &mut Ui) {
    let max_index = atoms.elements.len().saturating_sub(1) as u32;
    let mut remove = None;

    for (i, coord) in params.scan.iter_mut().enumerate() {
        ui.push_id(("orca_scan", i), |ui| {
            ui.horizontal_wrapped(|ui| {
                let prev = coord.kind;
                ComboBox::from_id_salt("kind")
                    .selected_text(coord.kind.label())
                    .width(80.)
                    .show_ui(ui, |ui| {
                        for kind in ScanKind::ALL {
                            ui.selectable_value(&mut coord.kind, *kind, kind.label())
                                .on_hover_text(kind.help());
                        }
                    });
                if coord.kind != prev {
                    coord.reset_range(atoms.positions);
                }

                ui.label("Atoms")
                    .on_hover_text("Geometry row indices, from 0, as ORCA counts.");
                for index in coord.atoms_mut() {
                    ui.add(DragValue::new(index).range(0..=max_index));
                }

                let (range, speed) = match coord.kind {
                    ScanKind::Bond => (0.1..=20., 0.01),
                    ScanKind::Angle => (0.0..=180., 0.5),
                    ScanKind::Dihedral => (-360.0..=360., 0.5),
                };
                let unit = coord.kind.unit();
                ui.label("From");
                ui.add(
                    DragValue::new(&mut coord.start)
                        .range(range.clone())
                        .speed(speed)
                        .suffix(unit),
                );
                ui.label("to");
                ui.add(
                    DragValue::new(&mut coord.end)
                        .range(range)
                        .speed(speed)
                        .suffix(unit),
                );
                ui.label("Points")
                    .on_hover_text("Including both ends. Each is a constrained optimization.");
                ui.add(DragValue::new(&mut coord.steps).range(2..=500));

                if ui
                    .small_button("✕")
                    .on_hover_text("Remove this coordinate.")
                    .clicked()
                {
                    remove = Some(i);
                }
            });

            let names: Vec<String> = coord.atoms().iter().map(|&i| atoms.name(i)).collect();
            let names = names.join("–");
            ui.horizontal(|ui| match atoms.positions.and_then(|p| coord.measure(p)) {
                Some(value) => {
                    ui.small(format!("{names}: now {value:.3}{}", coord.kind.unit()));
                    if ui
                        .small_button("Start here")
                        .on_hover_text("Start the scan at the current value.")
                        .clicked()
                    {
                        coord.start = round_to(value, 3);
                    }
                }
                None => {
                    ui.small(names);
                }
            });
        });
    }

    if let Some(i) = remove {
        params.scan.remove(i);
    }

    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                params.scan.len() < MAX_SCAN_COORDS,
                Button::new("Add coordinate"),
            )
            .on_disabled_hover_text(format!("ORCA scans at most {MAX_SCAN_COORDS} coordinates."))
            .clicked()
        {
            params.scan.push(ScanCoord::default());
        }

        if params.scan.len() > 1 {
            ui.checkbox(&mut params.scan_simultaneous, "Simultaneous")
                .on_hover_text(
                    "Step every coordinate together, e.g. one bond breaking as another forms. \
                    Otherwise, every combination is scanned, as a grid.",
                );
            if params.scan_simultaneous {
                ui.weak("One path");
            } else if let [x, y] = params.scan.as_slice() {
                ui.weak(format!(
                    "3D PES  ·  {} × {} = {} optimizations",
                    x.steps,
                    y.steps,
                    u64::from(x.steps) * u64::from(y.steps)
                ));
            }
        }
    });
}

pub(in crate::ui::popup) fn filter_input_files(config: &mut FileDialogConfig) {
    *config = std::mem::take(config).add_file_filter(
        "ORCA inputs",
        Filter::new(|path: &Path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| {
                    ["inp", "txt", "in"]
                        .iter()
                        .any(|ext| ext.eq_ignore_ascii_case(extension))
                })
        }),
    );
    config.default_file_filter = Some("ORCA inputs".into());
}

pub(in crate::ui::popup) fn filter_hessian_files(config: &mut FileDialogConfig) {
    filter_extension(config, "hess");
}

/// Files for a product or file `slot`: XYZ, or files with the extension of the name the input
/// refers to.
pub(in crate::ui::popup) fn filter_slot_files(config: &mut FileDialogConfig, slot: &GeometrySlot) {
    let extension = match slot {
        GeometrySlot::Product => Some("xyz"),
        GeometrySlot::File(name) => Path::new(name).extension().and_then(|ext| ext.to_str()),
    };

    match extension {
        Some(extension) => filter_extension(config, extension),
        None => config.default_file_filter = None,
    }
}

pub(in crate::ui::popup) fn filter_extension(config: &mut FileDialogConfig, extension: &str) {
    let label = format!(".{} files", extension.to_ascii_lowercase());
    let wanted = extension.to_owned();

    *config = std::mem::take(config).add_file_filter(
        &label,
        Filter::new(move |path: &Path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case(&wanted))
        }),
    );
    config.default_file_filter = Some(label);
}

// ---------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------

/// How an output file is listed.
pub(in crate::ui::popup) fn output_name(path: &Path) -> Option<&'static str> {
    let name = path.file_name()?.to_str()?;

    Some(match name {
        "input.out" => "ORCA output",
        "geometry.xyz" => "Calculation geometry (XYZ)",
        "input.inp" => "ORCA input",
        "input.xyz" => "Final geometry (XYZ)",
        "input_trj.xyz" => "Optimization trajectory (XYZ)",
        "goat-lowest-energy.xyz" => "Lowest-energy conformer (XYZ)",
        name if name.ends_with(".globalminimum.xyz") => "Global minimum conformer (XYZ)",
        name if name.ends_with(".finalensemble.new.xyz") => "Refiltered conformer ensemble (XYZ)",
        name if name.ends_with(".finalensemble.xyz") && !name.contains(".goat.") => {
            "Conformer ensemble (XYZ)"
        }
        name if name.ends_with(".confrot.new.xyz") || name.ends_with(".confrot.xyz") => {
            "Conformers and rotamers (XYZ)"
        }
        name if name.ends_with(".products.unique.xyz") => "Unique reaction products (XYZ)",
        name if name.ends_with(".products.xyz") => "Reaction products and conformers (XYZ)",
        "input.md.xyz" => "MD trajectory (XYZ)",
        "input_IRC_Full_trj.xyz" => "Full IRC trajectory (XYZ)",
        "input_IRC_F_trj.xyz" => "Forward IRC trajectory (XYZ)",
        "input_IRC_B_trj.xyz" => "Backward IRC trajectory (XYZ)",
        "input_IRC_F.xyz" => "Forward IRC endpoint (XYZ)",
        "input_IRC_B.xyz" => "Backward IRC endpoint (XYZ)",
        "input_MEP_trj.xyz" => "Minimum energy path (XYZ)",
        "input_MEP_ALL_trj.xyz" => "NEB path, every iteration (XYZ)",
        "input_initial_path_trj.xyz" => "Initial NEB path (XYZ)",
        "input_NEB-CI_converged.xyz" => "Climbing image (XYZ)",
        "input_NEB-HEI_converged.xyz" => "Highest-energy image (XYZ)",
        "input_MEP.allxyz" => "NEB restart path",
        "input.interp" => "NEB energy profiles",
        "product.xyz" => "NEB product (XYZ)",
        "input.allxyz" => "Scan geometries (XYZ)",
        "input.relaxscanact.dat" => "Scan energies",
        "input.relaxscanscf.dat" => "Scan SCF energies",
        "input.hess" => "Hessian",
        name if name.ends_with(".hess") => "Hessian",
        name if name.ends_with(".carthess") => "Optimizer Hessian (approximate)",
        name if name.ends_with("g98.out") => "Frequencies, Gaussian format",
        "input.engrad" => "Energy and gradient",
        "input.property.txt" => "Properties",
        "input.gbw" => "Wavefunction (GBW)",
        "electron-density.cube" => "Electron density (Cube)",
        "input.scfp.esp.cube" => "Electrostatic potential (Cube)",
        "esp-plot.log" => "Electrostatic potential plot log",
        _ => return None,
    })
}

pub(in crate::ui::popup) fn is_goat_ensemble(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("xyz"))
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                name.contains(".finalensemble.")
                    || name.contains(".products.")
                    || name.ends_with(".confrot.xyz")
                    || name == GOAT_ENSEMBLE_INPUT
            })
}

/// The file selected first: the final geometry, else the output.
pub(in crate::ui::popup) fn primary_file(details: &Value, files: &[PathBuf]) -> Option<PathBuf> {
    for trajectory in ["input_IRC_Full_trj.xyz", "input_MEP_trj.xyz"] {
        if let Some(path) = files
            .iter()
            .find(|path| path.file_name().is_some_and(|name| name == trajectory))
        {
            return Some(path.clone());
        }
    }

    details["final_geometry"]
        .as_str()
        .map(PathBuf::from)
        .or_else(|| {
            files
                .iter()
                .find(|path| path.file_name().is_some_and(|name| name == "input.out"))
                .cloned()
        })
}

pub(in crate::ui::popup) fn details_ui(
    details: &Value,
    lists: &mut PageLists,
    ui: &mut Ui,
) -> Option<QcRequest> {
    let products = goat::summary_ui(details, lists, ui);

    if let Some(rows) = details["scan"].as_array() {
        scan_results_ui(rows, &details["summary"]["scan"], lists, ui);
    }
    if let Some(images) = details["neb_path"].as_array() {
        neb_path_ui(images, lists, ui);
    }

    products.map(QcRequest::OpenGoatProducts)
}

/// A NEB path's images, from ORCA's path summary.
fn neb_path_ui(images: &[Value], lists: &mut PageLists, ui: &mut Ui) {
    let relative = |image: &Value| image["relative_kcal_mol"].as_f64();
    let Some(barrier) = images.iter().filter_map(relative).reduce(f64::max) else {
        return;
    };
    let distances = images
        .iter()
        .any(|image| image["distance_angstrom"].is_number());

    let title = format!(
        "Reaction path · {} images, {barrier:.2} kcal/mol barrier",
        images.len()
    );
    CollapsingHeader::new(title)
        .id_salt("orca_neb_path")
        .default_open(true)
        .show(ui, |ui| {
            lists.show(ui, "orca_neb_path", 150.0, |ui| {
                Grid::new("orca_neb_path_grid")
                    .striped(true)
                    .show(ui, |ui| {
                        ui.strong("Image");
                        if distances {
                            ui.strong("Distance (Å)")
                                .on_hover_text("Along the path, from the reactant.");
                        }
                        ui.strong("Energy (E_h)");
                        ui.strong("Relative (kcal/mol)");
                        ui.strong("");
                        ui.end_row();

                        for image in images {
                            ui.label(image["image"].as_str().unwrap_or("—"));
                            if distances {
                                ui.label(
                                    image["distance_angstrom"]
                                        .as_f64()
                                        .map_or_else(|| "—".to_owned(), |d| format!("{d:.3}")),
                                );
                            }
                            ui.label(
                                image["energy_hartree"]
                                    .as_f64()
                                    .map_or_else(|| "—".to_owned(), |e| format!("{e:.8}")),
                            );

                            let value = relative(image).unwrap_or_default();
                            let text = RichText::new(format!("{value:.2}"));
                            ui.label(if value == barrier {
                                text.color(COLOR_AMBER)
                            } else {
                                text
                            })
                            .on_hover_text("Relative to the reactant. Amber: the highest.");
                            ui.label(image["marker"].as_str().unwrap_or_default());
                            ui.end_row();
                        }
                    });
            });
        });
}

/// A relaxed scan's points. `rows`: each coordinate's value, then the energy. `names`: the
/// coordinates', e.g. `B 0 6`, where known.
fn scan_results_ui(rows: &[Value], names: &Value, lists: &mut PageLists, ui: &mut Ui) {
    let rows: Vec<Vec<f64>> = rows
        .iter()
        .filter_map(Value::as_array)
        .map(|row| row.iter().filter_map(Value::as_f64).collect::<Vec<_>>())
        .filter(|row| row.len() >= 2)
        .collect();
    let Some(coords) = rows.first().map(|row| row.len() - 1) else {
        return;
    };

    let energies = rows.iter().filter_map(|row| row.last().copied());
    let min = energies.clone().fold(f64::INFINITY, f64::min);
    let max = energies.fold(f64::NEG_INFINITY, f64::max);

    let title = format!(
        "Surface scan · {} points, {:.2} kcal/mol range",
        rows.len(),
        (max - min) * KCAL_PER_HARTREE
    );
    CollapsingHeader::new(title)
        .id_salt("orca_scan")
        .default_open(true)
        .show(ui, |ui| {
            lists.show(ui, "orca_scan", 150.0, |ui| {
                Grid::new("orca_scan_grid").striped(true).show(ui, |ui| {
                    ui.strong("Point");
                    for i in 0..coords {
                        let name = names[i]
                            .as_str()
                            .map_or_else(|| format!("Coordinate {}", i + 1), str::to_owned);
                        ui.strong(name);
                    }
                    ui.strong("Energy (E_h)");
                    ui.strong("Relative (kcal/mol)");
                    ui.end_row();

                    for (i, row) in rows.iter().enumerate() {
                        let (values, energy) = row.split_at(row.len() - 1);
                        let energy = energy[0];

                        ui.label((i + 1).to_string());
                        for value in values.iter().take(coords) {
                            ui.label(format!("{value:.3}"));
                        }
                        ui.label(format!("{energy:.8}"));
                        let relative =
                            RichText::new(format!("{:.2}", (energy - min) * KCAL_PER_HARTREE));
                        ui.label(if energy == max {
                            relative.color(COLOR_AMBER)
                        } else {
                            relative
                        })
                        .on_hover_text("Relative to the lowest point. Amber: the highest.");
                        ui.end_row();
                    }
                });
            });
        });
}
