//! The superposition window, for proteins and small molecules: choose objects, fit, inspect
//! deviations, and undo.

use std::{
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
    time::Duration,
};

use egui::{Color32, ComboBox, DragValue, RichText, ScrollArea, TextEdit, Ui};
use egui_plot::{Line, Plot, PlotPoints};
use graphics::{EngineUpdates, Scene};
use lin_alg::f64::Vec3;
use mol_defs::molecules::MolType;

use crate::{
    cam,
    file_io::FileDialog,
    selection::expression,
    state::State,
    superposition::{
        self, Comparison, Correspondence, Kind, Options, Source, flexible, protein, small,
    },
    ui::{COLOR_ACTION, misc::selector},
    util::RedrawFlags,
};

const ROW_HEIGHT: f32 = 22.;

/// Shown when the comparison layers can't target the molecules.
const COLOR_BY_MOL_NOTE: &str = "Colored by molecule: another open object shares a compared \
    molecule's source path or identifier, so comparison layers can't target it.";

#[derive(Default)]
pub struct SourceChoice {
    /// Molecules may share a key, e.g. conformers loaded from one file; the index tells them
    /// apart. Checked against `key`, in case molecules were closed since.
    index: Option<usize>,
    key: String,
    chain: Option<usize>,
    selection: String,
}

impl SourceChoice {
    fn set(&mut self, state: &State, kind: Kind, i: usize) {
        let Some(mol) = superposition::mol(state, kind, i) else {
            return;
        };

        self.index = Some(i);
        self.key = expression::object_key(&mol);
        self.chain = first_chain(state, kind, i);
    }

    /// The chosen molecule's current index.
    fn locate(&self, state: &State, kind: Kind) -> Option<usize> {
        superposition::locate(state, kind, &self.key, self.index?).ok()
    }
}

/// Settings and the last result, for one kind of molecule.
pub struct Setup {
    reference: SourceChoice,
    mobile: SourceChoice,
    method: Correspondence,
    reject_outliers: bool,
    cutoff: f64,
    highlight_threshold: f64,
    pub result: Option<Comparison>,
}

impl Setup {
    fn new(kind: Kind) -> Self {
        let (cutoff, highlight_threshold) = match kind {
            Kind::Protein => (2., 2.),
            Kind::Small => (1., 0.5),
        };

        Self {
            reference: Default::default(),
            mobile: Default::default(),
            method: Correspondence::default_for(kind),
            reject_outliers: false,
            cutoff,
            highlight_threshold,
            result: None,
        }
    }
}

struct Pending {
    kind: Kind,
    rx: Receiver<Result<Comparison, String>>,
    apply: bool,
    flexible: bool,
}

pub struct Superposition {
    pub kind: Kind,
    pub protein: Setup,
    pub small: Setup,
    /// Small molecules: fit hydrogens too.
    hydrogens: bool,
    /// Small molecules, substructure matching: bond orders must match.
    bond_orders: bool,
    /// Small molecules: after the rigid fit, relax the mobile toward the reference with MD.
    flexible: bool,
    comparison_layers: bool,
    pending: Option<Pending>,
    message: String,
    export_dialog: FileDialog,
    export_kind: Option<Kind>,
    /// Frame the reference on the next draw.
    frame_reference: bool,
}

impl Default for Superposition {
    fn default() -> Self {
        Self {
            kind: Kind::Protein,
            protein: Setup::new(Kind::Protein),
            small: Setup::new(Kind::Small),
            hydrogens: false,
            bond_orders: false,
            flexible: false,
            comparison_layers: true,
            pending: None,
            message: String::new(),
            export_dialog: FileDialog::new(),
            export_kind: None,
            frame_reference: false,
        }
    }
}

impl Superposition {
    pub fn setup(&self, kind: Kind) -> &Setup {
        match kind {
            Kind::Protein => &self.protein,
            Kind::Small => &self.small,
        }
    }

    pub fn setup_mut(&mut self, kind: Kind) -> &mut Setup {
        match kind {
            Kind::Protein => &mut self.protein,
            Kind::Small => &mut self.small,
        }
    }

    fn options(&self, kind: Kind) -> Options {
        let setup = self.setup(kind);

        Options {
            method: setup.method,
            cutoff: setup.reject_outliers.then_some(setup.cutoff),
            hydrogens: self.hydrogens,
            bond_orders: self.bond_orders,
        }
    }
}

/// Open the window on this kind of molecule.
pub fn open(state: &mut State, kind: Kind) {
    state.ui.superposition.kind = kind;
    state.ui.popup.superposition = true;
}

pub(in crate::ui) fn open_for_mobile(state: &mut State, kind: Kind, i: usize) {
    let setup = state.ui.superposition.setup(kind);
    let reference = setup.reference.locate(state, kind);
    let mobile = setup.mobile.locate(state, kind);

    if reference.is_none() || reference == Some(i) {
        let other = mobile
            .filter(|&m| m != i)
            .unwrap_or(if i == 0 { 1 } else { 0 });
        let mut choice = SourceChoice::default();
        choice.set(state, kind, other);
        state.ui.superposition.setup_mut(kind).reference = choice;
    }

    if mobile != Some(i) {
        let mut choice = SourceChoice::default();
        choice.set(state, kind, i);
        state.ui.superposition.setup_mut(kind).mobile = choice;
    }

    open(state, kind);
}

/// Fit and superpose the objects two expressions select. For the CLI.
pub fn start_expressions(state: &mut State, mobile: &str, reference: &str) -> Result<(), String> {
    if state.ui.superposition.pending.is_some() {
        return Err("A superposition is already running".into());
    }

    let hydrogens = state.ui.superposition.hydrogens;
    let r = superposition::source_expression(state, reference, hydrogens)?;
    let m = superposition::source_expression(state, mobile, hydrogens)?;
    if r.kind != m.kind {
        return Err("Both expressions must select proteins, or both small molecules".into());
    }
    if r.index == m.index {
        return Err("Choose different reference and mobile objects".into());
    }

    let kind = r.kind;
    let choice = |src: &Source, selection: &str| SourceChoice {
        index: Some(src.index),
        key: src.key.clone(),
        chain: superposition::mol(state, kind, src.index)
            .and_then(|mol| mol.common().atoms[src.sites[0].atom].chain),
        selection: selection.into(),
    };
    let (r_choice, m_choice) = (choice(&r, reference), choice(&m, mobile));

    let editor = &mut state.ui.superposition;
    let setup = editor.setup_mut(kind);
    setup.reference = r_choice;
    setup.mobile = m_choice;
    setup.method = Correspondence::default_for(kind);

    editor.kind = kind;
    start(editor, kind, r, m, true);
    state.ui.popup.superposition = true;

    Ok(())
}

fn start(editor: &mut Superposition, kind: Kind, reference: Source, mobile: Source, apply: bool) {
    let (tx, rx) = mpsc::channel();
    let opts = editor.options(kind);

    thread::spawn(move || {
        let _ = tx.send(superposition::compare(reference, mobile, opts));
    });

    editor.pending = Some(Pending {
        kind,
        rx,
        apply,
        flexible: kind == Kind::Small && editor.flexible,
    });
    editor.message = format!("Computing {} correspondence and fit…", kind.site_name());
}

fn sources(state: &State, editor: &Superposition, kind: Kind) -> Result<(Source, Source), String> {
    let setup = editor.setup(kind);

    let source = |choice: &SourceChoice, role: &str| {
        let i = choice
            .locate(state, kind)
            .ok_or_else(|| format!("Choose a {role} molecule"))?;

        match kind {
            Kind::Protein => protein::source(state, i, choice.chain, &choice.selection),
            Kind::Small => small::source(state, i, &choice.selection, editor.hydrogens),
        }
    };

    Ok((
        source(&setup.reference, "reference")?,
        source(&setup.mobile, "mobile")?,
    ))
}

/// Poll even when the window is closed. Never apply a completed fit to coordinates that changed
/// while its worker was running.
pub fn poll(state: &mut State, ui: &Ui, redraw: &mut RedrawFlags) {
    let mut editor = std::mem::take(&mut state.ui.superposition);

    editor.export_dialog.update(ui.ctx());
    if let Some(mut path) = editor.export_dialog.take_picked()
        && let Some(kind) = editor.export_kind.take()
        && let Some(result) = &editor.setup(kind).result
    {
        if path.extension().is_none() {
            path.set_extension(match kind {
                Kind::Protein => "cif",
                Kind::Small => "sdf",
            });
        }
        editor.message = result
            .export(state, &path)
            .map(|()| format!("Exported fitted coordinates to {}", path.display()))
            .unwrap_or_else(|e| e);
    }

    if let Some(pending) = &editor.pending {
        match pending.rx.try_recv() {
            Ok(result) => {
                let pending = editor.pending.take().unwrap();
                match result {
                    Ok(mut result) => {
                        let flex_error = pending
                            .flexible
                            .then(|| flexible::relax(state, &mut result).err())
                            .flatten();

                        let status = if pending.apply {
                            result.apply(state, redraw, false)
                        } else {
                            result.validate(state).map(|_| ())
                        };

                        editor.message = match status {
                            Ok(()) => {
                                let layered = !(pending.apply && editor.comparison_layers)
                                    || result.comparison_view(state, redraw).unwrap_or(true);
                                if pending.apply && pending.kind == Kind::Small {
                                    editor.frame_reference = true;
                                }

                                let mut msg = String::from(if result.applied {
                                    "Mobile superposed. Reference unchanged."
                                } else {
                                    "Comparison calculated. Coordinates unchanged; after-fit \
                                     values describe the proposed fit."
                                });
                                if let Some(e) = flex_error {
                                    msg = format!("{msg} {e}; kept the rigid fit.");
                                }
                                if !layered {
                                    msg = format!("{msg} {COLOR_BY_MOL_NOTE}");
                                }
                                msg
                            }
                            Err(error) => error,
                        };
                        editor.setup_mut(pending.kind).result = Some(result);
                    }
                    Err(error) => editor.message = error,
                }
                ui.request_repaint();
            }
            Err(TryRecvError::Empty) => ui.request_repaint_after(Duration::from_millis(100)),
            Err(TryRecvError::Disconnected) => {
                editor.pending = None;
                editor.message = "Superposition worker stopped without a result".into();
            }
        }
    }

    state.ui.superposition = editor;
}

fn source_picker(state: &State, ui: &mut Ui, kind: Kind, label: &str, choice: &mut SourceChoice) {
    ui.push_id(label, |ui| {
        ui.horizontal(|ui| {
            ui.label(label);

            let current = choice.locate(state, kind);
            let selected = current
                .and_then(|i| superposition::mol(state, kind, i))
                .map(|mol| mol.name().into_owned())
                .unwrap_or_else(|| "Choose molecule…".into());

            ComboBox::from_id_salt("mol")
                .selected_text(selected)
                .show_ui(ui, |ui| {
                    for i in 0..superposition::count(state, kind) {
                        let Some(mol) = superposition::mol(state, kind, i) else {
                            continue;
                        };
                        ui.push_id(i, |ui| {
                            if ui
                                .selectable_label(current == Some(i), &*mol.name())
                                .clicked()
                            {
                                choice.set(state, kind, i);
                            }
                        });
                    }
                });

            if kind == Kind::Protein
                && let Some(i) = choice.locate(state, kind)
            {
                let chains = protein::chains(&state.peptides[i]);
                ComboBox::from_id_salt("chain")
                    .selected_text(
                        chains
                            .iter()
                            .find(|(i, _)| *i == choice.chain)
                            .map(|(_, name)| format!("Chain {name}"))
                            .unwrap_or_else(|| "Choose chain…".into()),
                    )
                    .show_ui(ui, |ui| {
                        for (i, name) in chains {
                            ui.selectable_value(&mut choice.chain, i, name);
                        }
                    });
            }
        });

        let hint = match kind {
            Kind::Protein => "Optional fitting region, e.g. resi 20-150 or %core",
            Kind::Small => "Optional fitting atoms, e.g. not elem Cl, or id 1-20",
        };
        ui.add(
            TextEdit::singleline(&mut choice.selection)
                .hint_text(hint)
                .desired_width(600.),
        );
    });
}

fn first_chain(state: &State, kind: Kind, i: usize) -> Option<usize> {
    match kind {
        Kind::Protein => protein::chains(&state.peptides[i])
            .first()
            .and_then(|(c, _)| *c),
        Kind::Small => None,
    }
}

fn details(ui: &mut Ui, kind: Kind) {
    ui.collapsing("Matching and fitting details", |ui| {
        for &method in Correspondence::options(kind) {
            ui.label(format!("{}: {}", method.label(), method.help()));
        }

        match kind {
            Kind::Protein => {
                ui.label(
                    "Sequence scores: identity +3, substitution −1, gap open −5, extension −1. \
                     Not a sequence-independent fold search. Missing Cα atoms are skipped; one \
                     alternate conformation per residue is used.",
                );
            }
            Kind::Small => {
                ui.label(
                    "Substructure atoms match by element (and aromaticity, with bond orders). \
                     Hydrogens, when fitted, pair by distance after a heavy-atom fit.",
                );
                ui.label(
                    "Flexible: after the rigid fit, MD with springs on paired atoms bends the \
                     mobile toward the reference; a restrained minimization relieves strain, \
                     then a rigid refit. Needs force-field parameters for the mobile molecule.",
                );
                ui.label(
                    "Shape Tanimoto: overlap of heavy-atom Gaussians; 1 is a perfect overlay.",
                );
            }
        }

        ui.label(
            "Optional rejection removes pairs beyond the cutoff and refits, up to five cycles. \
             All-pair RMSD still includes rejected pairs. At least three noncollinear pairs are \
             required.",
        );

        if kind == Kind::Protein {
            ui.label(
                "The fit moves embedded hetero residues too. Separately loaded molecules and \
                 density maps stay where they are. Export fitted mmCIF below to save the aligned \
                 coordinates; the ordinary protein Save preserves its source CIF.",
            );
        }
    });
}

fn frame_reference(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    result: &Comparison,
) {
    let Ok((r, _)) = result.validate(state) else {
        return;
    };

    match result.kind {
        Kind::Protein => {
            state.volatile.active_mol = Some((MolType::Peptide, r));
            cam::reset_camera(state, scene, updates, cam::VIEW_DIR_FRONT);
        }
        Kind::Small => {
            state.volatile.active_mol = Some((MolType::Ligand, r));
            cam::move_cam_to_active_mol(state, scene, Vec3::new_zero(), updates);
        }
    }
}

pub fn editor(
    state: &mut State,
    scene: &mut Scene,
    ui: &mut Ui,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
) {
    let mut editor = std::mem::take(&mut state.ui.superposition);

    ui.horizontal(|ui| {
        if let Some(kind) = selector(
            ui,
            editor.kind,
            &[
                (
                    Kind::Protein,
                    "Proteins",
                    "Fit corresponding Cα atoms from one chain in each protein.",
                ),
                (
                    Kind::Small,
                    "Small molecules",
                    "Fit corresponding atoms of two small molecules, rigidly or flexibly.",
                ),
            ],
        ) {
            editor.kind = kind;
        }
    });

    let kind = editor.kind;
    if superposition::count(state, kind) < 2 {
        ui.label(match kind {
            Kind::Protein => "Open two proteins to compare them.",
            Kind::Small => "Open two small molecules to compare them.",
        });
        state.ui.superposition = editor;
        return;
    }

    // Default to the first two molecules.
    for i in 0..2 {
        let setup = editor.setup_mut(kind);
        let choice = if i == 0 {
            &mut setup.reference
        } else {
            &mut setup.mobile
        };
        if choice.key.is_empty() {
            choice.set(state, kind, i);
        }
    }

    // Set only by small-molecule superpositions.
    if editor.frame_reference {
        editor.frame_reference = false;
        if let Some(result) = &editor.small.result {
            frame_reference(state, scene, updates, result);
        }
    }

    ui.label(match kind {
        Kind::Protein => {
            "Fit corresponding Cα atoms from one chain in each protein. The whole mobile object \
             moves rigidly; the reference stays fixed."
        }
        Kind::Small => {
            "Fit corresponding atoms of two molecules. The mobile moves rigidly, and, if \
             flexible, bends to fit; the reference stays fixed."
        }
    });

    ui.add_enabled_ui(editor.pending.is_none(), |ui| {
        let setup = editor.setup_mut(kind);
        source_picker(state, ui, kind, "Reference", &mut setup.reference);
        source_picker(state, ui, kind, "Mobile", &mut setup.mobile);

        if ui.button("Swap reference / mobile").clicked() {
            std::mem::swap(&mut setup.reference, &mut setup.mobile);
        }

        ui.horizontal(|ui| {
            ComboBox::from_id_salt("correspondence")
                .selected_text(setup.method.label())
                .show_ui(ui, |ui| {
                    for &method in Correspondence::options(kind) {
                        ui.selectable_value(&mut setup.method, method, method.label())
                            .on_hover_text(method.help());
                    }
                })
                .response
                .on_hover_text(setup.method.help());

            ui.checkbox(&mut setup.reject_outliers, "Reject outliers");
            ui.add_enabled(
                setup.reject_outliers,
                DragValue::new(&mut setup.cutoff)
                    .range(0.1..=50.)
                    .suffix(" Å")
                    .speed(0.1),
            );
        });

        if kind == Kind::Small {
            let substructure = setup.method == Correspondence::Substructure;
            ui.horizontal(|ui| {
                ui.checkbox(&mut editor.hydrogens, "Fit hydrogens");
                ui.add_enabled(
                    substructure,
                    egui::Checkbox::new(&mut editor.bond_orders, "Match bond orders"),
                )
                .on_hover_text(
                    "Substructure atoms must also agree in bond order and aromaticity. Off, any \
                     bond matches, which tolerates Kekulé and aromatic forms.",
                );
                ui.checkbox(&mut editor.flexible, "Flexible mobile (MD)")
                    .on_hover_text(
                        "After the rigid fit, bend the mobile toward the reference with MD, \
                         then relax it. Changes its conformation.",
                    );
            });
        }

        ui.checkbox(
            &mut editor.comparison_layers,
            "Create blue reference / orange mobile comparison layers when superposing",
        );
        details(ui, kind);

        ui.horizontal(|ui| {
            let apply = ui
                .button(RichText::new("Superpose").color(COLOR_ACTION))
                .clicked();
            let measure = ui
                .button(RichText::new("Compare without moving").color(COLOR_ACTION))
                .clicked();

            if apply || measure {
                match sources(state, &editor, kind) {
                    Ok((r, m)) => start(&mut editor, kind, r, m, apply),
                    Err(error) => editor.message = error,
                }
            }
        });
    });

    ui.label(&editor.message);
    if editor.pending.is_some() {
        ui.spinner();
        ui.request_repaint_after(Duration::from_millis(100));
    }

    results(state, scene, ui, redraw, updates, &mut editor, kind);

    state.ui.superposition = editor;
}

fn results(
    state: &mut State,
    scene: &mut Scene,
    ui: &mut Ui,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    editor: &mut Superposition,
    kind: Kind,
) {
    let pending = editor.pending.is_some();
    let comparison_layers = editor.comparison_layers;
    let setup = match kind {
        Kind::Protein => &mut editor.protein,
        Kind::Small => &mut editor.small,
    };
    let Some(result) = &mut setup.result else {
        return;
    };
    let site = kind.site_name();

    ui.separator();
    ui.label(format!(
        "{} → {} ({})",
        result.mobile.title(),
        result.reference.title(),
        result.method.label()
    ));

    let n = result.pairs.len();
    let retained = result.retained();
    let identity = match kind {
        Kind::Protein => format!(
            "; {:.1}% sequence identity",
            100. * result.identical() as f64 / n as f64
        ),
        Kind::Small => String::new(),
    };
    ui.label(format!(
        "{n} matched {site} pairs; {retained} retained, {} rejected{identity}",
        n - retained,
    ));
    ui.label(format!(
        "Coverage: reference {n}/{}; mobile {n}/{} selected {site}s",
        result.reference.sites.len(),
        result.mobile.sites.len()
    ));

    match &result.flexible {
        None => ui.label(format!(
            "Before: {:.3} Å   After fit (all pairs): {:.3} Å   After fit (retained): {:.3} Å",
            result.before_rmsd, result.all_rmsd, result.fit_rmsd
        )),
        Some(flex) => ui.label(format!(
            "Before: {:.3} Å   Rigid fit (retained): {:.3} Å   Flexible fit (all pairs): {:.3} Å   \
             Flexible fit (retained): {:.3} Å",
            result.before_rmsd, flex.rigid_rmsd, result.all_rmsd, result.fit_rmsd
        )),
    };

    if let Some(t) = result.shape_tanimoto {
        ui.label(format!("Shape Tanimoto (heavy atoms): {t:.3}"));
    }
    if let Some((before, after)) = result.flexible.as_ref().and_then(|f| f.energy) {
        ui.label(format!(
            "Mobile potential energy: {before:.1} → {after:.1} kcal/mol (Δ {:+.1})",
            after - before
        ));
    }
    for note in &result.notes {
        ui.colored_label(Color32::GRAY, note);
    }

    let valid = result.validate(state);
    if let Err(error) = &valid {
        ui.colored_label(Color32::YELLOW, format!("Stored result: {error}"));
    } else if !result.applied {
        ui.label("The fitted coordinates are not currently applied.");
    }

    ui.horizontal(|ui| {
        if ui.button("Copy pair CSV").clicked() {
            ui.ctx().copy_text(result.csv());
        }
        if ui
            .button("Copy transform")
            .on_hover_text(
                "The rigid placement, as a 4×4 row-major matrix. A flexible fit also changes \
                 the mobile's shape.",
            )
            .clicked()
        {
            ui.ctx().copy_text(result.transform.text());
        }
    });

    let deviations = PlotPoints::from_iter(
        result
            .pairs
            .iter()
            .enumerate()
            .map(|(i, p)| [i as f64 + 1., p.distance]),
    );
    Plot::new("comparison_deviations")
        .height(130.)
        .include_y(0.)
        .x_axis_label(match kind {
            Kind::Protein => "Matched residue pair",
            Kind::Small => "Matched atom pair",
        })
        .y_axis_label("Å")
        .show(ui, |plot| {
            plot.line(Line::new(
                format!("{site} deviation after fit (Å)"),
                deviations,
            ));
        });

    let mut message = None;
    let mut select = None;

    ui.add_enabled_ui(valid.is_ok() && !pending, |ui| {
        ui.horizontal(|ui| {
            let (export, format, ext) = match kind {
                Kind::Protein => ("Export fitted mmCIF", "mmCIF", "cif"),
                Kind::Small => ("Export fitted SDF", "SDF", "sdf"),
            };

            if ui
                .button(export)
                .on_hover_text(
                    "All mobile atoms in the fitted pose. Coordinates only for proteins: no \
                     source experimental metadata or density maps.",
                )
                .clicked()
            {
                editor.export_kind = Some(kind);
                editor.export_dialog = FileDialog::new().add_save_extension(format, ext);
                editor.export_dialog.save_file(result.export_name());
            }

            let undo = result.applied;
            if ui
                .button(if undo {
                    "Undo superposition"
                } else {
                    "Apply fitted coordinates"
                })
                .clicked()
            {
                message = Some(
                    result
                        .apply(state, redraw, undo)
                        .and_then(|()| {
                            if undo {
                                return Ok("Restored the mobile coordinates".into());
                            }

                            let layered =
                                !comparison_layers || result.comparison_view(state, redraw)?;

                            Ok(if layered {
                                "Applied the fitted coordinates".into()
                            } else {
                                format!("Applied the fitted coordinates. {COLOR_BY_MOL_NOTE}")
                            })
                        })
                        .unwrap_or_else(|e| e),
                );
            }

            if ui.button("Comparison layers").clicked() {
                message = Some(
                    result
                        .comparison_view(state, redraw)
                        .map(|layered| {
                            if layered {
                                "Comparison layers are editable in Selections / layers".into()
                            } else {
                                COLOR_BY_MOL_NOTE.into()
                            }
                        })
                        .unwrap_or_else(|e| e),
                );
            }

            if ui.button("Frame reference").clicked() {
                frame_reference(state, scene, updates, result);
            }
        });

        ui.horizontal(|ui| {
            if ui.button(format!("Select matched {site}s")).clicked() {
                select = Some((0..result.pairs.len()).collect());
            }
            if ui.button("Select rejected").clicked() {
                select = Some(
                    result
                        .pairs
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| !p.retained)
                        .map(|(i, _)| i)
                        .collect(),
                );
            }

            ui.add(
                DragValue::new(&mut setup.highlight_threshold)
                    .range(0.01..=100.)
                    .speed(0.05)
                    .suffix(" Å"),
            );
            if ui.button("Select above threshold").clicked() {
                select = Some(
                    result
                        .pairs
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| p.distance > setup.highlight_threshold)
                        .map(|(i, _)| i)
                        .collect(),
                );
            }
        });

        let unit = match kind {
            Kind::Protein => "residue",
            Kind::Small => "atom",
        };
        ui.label(format!(
            "Reference {unit} → Mobile {unit} | deviation after fit | click to select and focus \
             both"
        ));

        ScrollArea::vertical().max_height(260.).show_rows(
            ui,
            ROW_HEIGHT,
            result.pairs.len(),
            |ui, range| {
                for i in range {
                    let pair = &result.pairs[i];
                    let (r, m) = (
                        &result.reference.sites[pair.reference],
                        &result.mobile.sites[pair.mobile],
                    );
                    let text = format!(
                        "{} → {}    {:.3} Å    {}",
                        r.label(kind),
                        m.label(kind),
                        pair.distance,
                        if pair.retained { "fit" } else { "rejected" }
                    );
                    if ui.button(text).clicked() {
                        select = Some(vec![i]);
                    }
                }
            },
        );
    });

    if let Some(indices) = select {
        match result.selection(state, &indices) {
            Ok(selection) => {
                state.ui.selection = selection;
                if indices.len() == 1 {
                    cam::move_cam_to_sel(state, scene, updates);
                }
                redraw.set_all();
            }
            Err(error) => message = Some(error),
        }
    }

    if let Some(message) = message {
        editor.message = message;
    }
}
