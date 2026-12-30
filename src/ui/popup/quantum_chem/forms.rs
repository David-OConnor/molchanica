//! Controls shared by quantum chemistry forms.

use egui::{
    Align, Button, CollapsingHeader, Color32, DragValue, FontSelection, RichText, TextEdit,
    TextStyle, Ui, text::LayoutJob,
};
use na_seq::Element;

use super::{GeometryFrom, NO_MD_MOLS, electronic::Estimate};
use crate::{
    project::qc,
    quantum_chem::{
        input_geometry::geometry_elements,
        runs::{MolTarget, SavedInput},
    },
    ui::{COLOR_AMBER, misc::corner_resizable_text_edit},
};

/// Atoms beyond this are left out of the preview.
pub(super) const PREVIEW_MAX_ATOMS: usize = 300;

pub(super) const GEOMETRY_HELP: &str = "One atom per row: element, then x, y, z in Å.";

/// Source of a calculation's input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::ui::popup) enum InputMode {
    #[default]
    Parameters,
    Text,
    Upload,
}

impl InputMode {
    pub(super) const ALL: [Self; 3] = [Self::Parameters, Self::Text, Self::Upload];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Parameters => "Set parameters here",
            Self::Text => "Enter input",
            Self::Upload => "Choose input file",
        }
    }
}

/// Molecules a geometry can be taken from, as the form describes them.
pub(in crate::ui::popup) struct MolSummary {
    pub name: String,
    pub atom_count: usize,
}

/// Where the geometry buttons can take atoms from. Set by the window each frame.
#[derive(Default)]
pub(in crate::ui::popup) struct GeometrySources {
    pub active: Option<MolSummary>,
    pub proteins: Vec<String>,
    pub ligands: Vec<MolSummary>,
    /// Every molecule selected for MD, together.
    pub md: Option<MolSummary>,
}

/// The molecules a form's geometry was taken from.
pub(in crate::ui::popup) struct GeometrySource {
    pub name: String,
    /// Set when from a single molecule.
    pub target: Option<MolTarget>,
    /// Its rows' elements; the geometry is still these molecules' while they match.
    pub elements: Vec<Option<Element>>,
    pub rows: String,
    pub inputs: qc::Inputs,
    estimate: Option<Estimate>,
}

impl GeometrySource {
    pub(super) fn new(
        rows: String,
        name: String,
        target: Option<MolTarget>,
        estimate: Option<Estimate>,
        inputs: qc::Inputs,
    ) -> Self {
        Self {
            name,
            target,
            elements: geometry_elements(&rows),
            rows,
            inputs,
            estimate,
        }
    }

    pub(in crate::ui::popup) fn suggest(
        &self,
        old: Option<&Self>,
        charge: &mut i32,
        multiplicity: &mut u32,
    ) {
        let Some(estimate) = self.estimate else {
            return;
        };

        let previous = old
            .and_then(|s| s.estimate)
            .map_or((0, 1), Estimate::values);
        if (*charge, *multiplicity) == previous && estimate.charge.abs() <= 20 {
            (*charge, *multiplicity) = estimate.values();
        }
    }

    pub fn saved(rows: String, name: String, saved: &SavedInput) -> Self {
        let inputs = qc::saved_inputs(&saved.directory, &rows);

        Self::new(rows, name, saved.target(), None, inputs)
    }

    /// Whether `geometry` is still the rows taken, whitespace aside.
    pub fn unedited(&self, geometry: &str) -> bool {
        self.rows.split_whitespace().eq(geometry.split_whitespace())
    }

    /// The molecule to apply results to. Its atom IDs are left out if `geometry` has been edited
    /// since, as bond orders then can't be mapped to its atoms.
    pub fn target(&self, geometry: &str) -> Option<MolTarget> {
        let mut target = self.target.clone()?;
        if !self.unedited(geometry) {
            target.atom_ids.clear();
        }

        Some(target)
    }
}

/// What a form knows of the geometry, as of the preview.
pub(super) struct GeometryInfo {
    pub atom_count: usize,
    pub has_hydrogens: bool,
    pub source: Option<String>,
    pub(super) estimate: Option<Estimate>,
    pub(super) nuclear: Option<i64>,
    /// The molecule it came from, while the rows are unedited.
    pub exact_name: Option<String>,
}

impl GeometryInfo {
    pub fn new(elements: &[Option<Element>], source: Option<&GeometrySource>, rows: &str) -> Self {
        Self {
            atom_count: elements.len(),
            has_hydrogens: elements.contains(&Some(Element::Hydrogen)),
            source: source.map(|source| source.name.clone()),
            estimate: source.filter(|s| s.unedited(rows)).and_then(|s| s.estimate),
            nuclear: elements.iter().try_fold(0i64, |sum, el| {
                let z = el.as_ref()?.atomic_number();

                (z > 0).then_some(sum + i64::from(z))
            }),
            exact_name: source
                .filter(|source| source.unedited(rows))
                .map(|source| source.name.clone()),
        }
    }
}

/// A collapsible form section, open at first, with a link to its documentation.
pub(super) fn heading(
    id: &str,
    title: &str,
    docs: &str,
    ui: &mut Ui,
    add_contents: impl FnOnce(&mut Ui),
) {
    CollapsingHeader::new(title)
        .id_salt((id, title))
        .default_open(true)
        .show(ui, |ui| {
            if !docs.is_empty() {
                ui.hyperlink_to("Documentation", docs);
            }
            add_contents(ui);
        });
}

/// The Molecule section's [`heading`], naming the molecule the geometry is, while unedited.
pub(super) fn molecule_heading(
    id: &str,
    geometry: &GeometryInfo,
    ui: &mut Ui,
    add_contents: impl FnOnce(&mut Ui),
) {
    let title = "Molecule";

    // As the header's own text.
    let font = FontSelection::Style(TextStyle::Button);
    let style = ui.style();
    let mut text = LayoutJob::default();
    RichText::new(title).append_to(&mut text, style, font.clone(), Align::Center);
    if let Some(name) = &geometry.exact_name {
        RichText::new(format!("   {name}"))
            .color(Color32::GREEN)
            .append_to(&mut text, style, font, Align::Center);
    }

    CollapsingHeader::new(text)
        .id_salt((id, title))
        .default_open(true)
        .show(ui, add_contents);
}

/// A dropdown over a keyword enum, or over `in` some of its values.
macro_rules! keyword_combo {
    ($ui:expr, $label:expr, $id:expr, $value:expr, in $options:expr, $help:expr $(, $docs:expr)?) => {{
        $ui.horizontal(|ui| {
            ui.label($label).on_hover_text($help);
            ComboBox::from_id_salt($id)
                .selected_text($value.label())
                .show_ui(ui, |ui| {
                    for option in $options {
                        let response = ui.selectable_value($value, *option, option.label());
                        if !option.help().is_empty() {
                            response.on_hover_text(option.help());
                        }
                    }
                })
                .response
                .on_hover_text($help);
            $(
                if let Some(url) = $docs {
                    ui.hyperlink_to("Task docs", url);
                }
            )?
        });
    }};
    ($ui:expr, $label:expr, $id:expr, $value:expr, $ty:ty, $help:expr $(, $docs:expr)?) => {
        keyword_combo!($ui, $label, $id, $value, in <$ty>::ALL, $help $(, $docs)?)
    };
}
pub(super) use keyword_combo;

/// A form's molecule: the geometry, buttons to replace it with loaded molecules', and the charge
/// and multiplicity, with `size_warning` if any. Returns which molecules to take the geometry
/// from, if a button for it was clicked.
#[allow(clippy::too_many_arguments)]
pub(super) fn molecule_ui(
    rows: &mut String,
    charge: &mut i32,
    multiplicity: &mut u32,
    geometry: &GeometryInfo,
    sources: &GeometrySources,
    geometry_help: &str,
    size_warning: Option<&str>,
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    let atom_count = geometry.atom_count;
    let source = &geometry.source;

    let use_geometry = ui
        .horizontal_wrapped(|ui| {
            ui.label("Molecular geometry").on_hover_text(geometry_help);
            geometry_buttons(sources, ui)
        })
        .inner;

    let id = ui.make_persistent_id("qc_geometry");
    // Auto-fill arrives on the next frame. Leave later manual resizes alone.
    let was_empty = ui.data_mut(|data| {
        let empty = data.get_temp_mut_or(id.with("empty"), true);

        std::mem::replace(empty, rows.trim().is_empty())
    });
    let auto_filled = was_empty
        && sources
            .active
            .as_ref()
            .is_some_and(|mol| geometry.exact_name.as_ref() == Some(&mol.name));
    let shrink = (use_geometry.is_some() || auto_filled).then(|| code_rows_height(2, ui));

    let editor = TextEdit::multiline(rows)
        .code_editor()
        .hint_text(
            "O    0.000000    0.000000    0.117300\n\
             H    0.000000    0.757200   -0.469200\n\
             H    0.000000   -0.757200   -0.469200",
        )
        .desired_rows(8)
        .desired_width(f32::INFINITY);
    corner_resizable_text_edit(ui, id, editor, 200., shrink);

    let summary = match source {
        Some(ident) => format!("{atom_count} atoms, from {ident}"),
        None => format!("{atom_count} atoms"),
    };
    ui.label(RichText::new(summary).small());

    if !geometry.has_hydrogens && atom_count > 1 {
        ui.colored_label(COLOR_AMBER, "No hydrogens. Add them before running.");
    }
    if let Some(warning) = size_warning {
        ui.colored_label(COLOR_AMBER, warning);
    }

    ui.horizontal_wrapped(|ui| {
        ui.label("Charge");
        ui.add(DragValue::new(charge).range(-20..=20));
        ui.add_space(8.);
        ui.label("Multiplicity")
            .on_hover_text("2S + 1. 1 for closed shells, 2 for one unpaired electron.");
        ui.add(DragValue::new(multiplicity).range(1..=11));

        if let Some(q) = geometry.estimate.filter(|q| q.charge.abs() <= 20) {
            let (c, m) = q.values();
            let label = format!("charge {c:+} · multiplicity {m}");
            let hint = "Estimated from explicit hydrogens and bonding. Verify protonation and any open shells.";
            if (*charge, *multiplicity) == (c, m) {
                ui.weak(format!("Estimated {label}")).on_hover_text(hint);
            } else if ui.small_button(format!("Use {label}")).on_hover_text(hint).clicked() {
                (*charge, *multiplicity) = (c, m);
            }
        } else if atom_count > 0 {
            ui.weak("Check charge and multiplicity manually.");
        }

        if let Some(n) = geometry.nuclear && atom_count > 0 {
            let electrons = n - i64::from(*charge);
            if electrons >= 0 && (electrons + i64::from(*multiplicity)) % 2 != 1 {
                let low = 1 + (electrons % 2) as u32;
                if ui.small_button(RichText::new(format!("Use multiplicity {low}")).color(COLOR_AMBER))
                    .on_hover_text("Current multiplicity disagrees with the electron count. Use the lowest compatible value and check for open shells.")
                    .clicked()
                {
                    *multiplicity = low;
                }
            }
        }
    });

    use_geometry
}

/// The height of a code editor showing `rows` rows: e.g. a geometry, shrunk after loading one.
pub(super) fn code_rows_height(rows: usize, ui: &Ui) -> f32 {
    let row_height = ui.text_style_height(&TextStyle::Monospace);

    // A text edit's frame takes the button padding, whatever its stroke.
    rows as f32 * row_height + 2. * ui.spacing().button_padding.y
}

/// Buttons to replace a geometry with the active molecule's atoms, or those of the molecules
/// selected for MD. Returns which was clicked.
pub(in crate::ui::popup) fn geometry_buttons(
    sources: &GeometrySources,
    ui: &mut Ui,
) -> Option<GeometryFrom> {
    let mut use_geometry = None;

    let active = sources.active.as_ref();
    let hover = active.map_or_else(String::new, |mol| {
        format!(
            "Replace the geometry with {}'s {} atoms.",
            mol.name, mol.atom_count
        )
    });
    if ui
        .add_enabled(active.is_some(), Button::new("Use active molecule"))
        .on_hover_text(hover)
        .on_disabled_hover_text("No active molecule. Select one first.")
        .clicked()
    {
        use_geometry = Some(GeometryFrom::Active);
    }

    if !sources.proteins.is_empty() {
        ui.menu_button("Choose protein…", |ui| {
            for (i, name) in sources.proteins.iter().enumerate() {
                if ui
                    .button(name)
                    .on_hover_text("Use prepared atoms in visible chains.")
                    .clicked()
                {
                    use_geometry = Some(GeometryFrom::Protein(i));
                    ui.close();
                }
            }
        });
    }

    if !sources.proteins.is_empty() && !sources.ligands.is_empty() {
        ui.menu_button("Protein + ligand…", |ui| {
            for (pi, protein) in sources.proteins.iter().enumerate() {
                ui.menu_button(protein, |ui| {
                    for (li, ligand) in sources.ligands.iter().enumerate() {
                        if ui.button(&ligand.name).clicked() {
                            use_geometry = Some(GeometryFrom::ProteinLigand(pi, li));
                            ui.close();
                        }
                    }
                });
            }
        });
    }

    let md = sources.md.as_ref();
    let hover = md.map_or_else(String::new, |mols| {
        format!(
            "Replace the geometry with the molecules selected for MD ({}): {} atoms, at \
            their current positions. Each is used once, whatever its MD copy count.",
            mols.name, mols.atom_count
        )
    });
    if ui
        .add_enabled(md.is_some(), Button::new("Use mols selected for MD"))
        .on_hover_text(hover)
        .on_disabled_hover_text(NO_MD_MOLS)
        .clicked()
    {
        use_geometry = Some(GeometryFrom::MdSelection);
    }

    use_geometry
}
