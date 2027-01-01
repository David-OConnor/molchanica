use std::{
    fmt::Display,
    fs::File,
    io,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    slice,
    sync::mpsc,
    thread,
};

use bio_apis::{amber_geostd, bmrb, chebi, drugbank, emdb, lmsd, pdbe, pubchem, rcsb, uniprot};
use bio_files::MmCif;
use egui::{
    Button, Color32, FontId, OpenUrl, Resize, RichText, TextEdit, TextFormat, TextWrapMode, Ui,
    WidgetText, text::LayoutJob,
};
use graphics::{EngineUpdates, Scene};
use mol_defs::{
    molecules::{MolIdent, MolType, MoleculeGeneric, PeptideIdent, small::MoleculeSmall},
    smiles::is_smiles,
};
use na_seq::Element;

use crate::{
    cam::{VIEW_DIR_FRONT, reset_camera},
    drawing::{
        peptide::draw_peptide,
        wrappers::{draw_all_ligs, draw_all_lipids, draw_all_nucleic_acids, draw_all_pockets},
    },
    external_tools::home_directory,
    file_io::{
        download_mols::{
            CifSource, DownloadedSmallMol, load_cif, load_sdf_chebi, load_sdf_drugbank,
            load_sdf_pdbe, load_sdf_pubchem, open_atom_coords, open_geostd2,
        },
        managed_mols::{self, ManagedMolProvider},
        save_mol_set_as_gro,
    },
    md::{gromacs, viewer},
    mol_db::{CHEBI_DB_NAME, ParquetMolDb},
    mol_editor,
    pocket_render::PocketRender,
    prefs::OpenType,
    render::{Color, set_flashlight, set_static_light},
    state::{DbSel, OperatingMode, State},
    ui::{COLOR_ACTION, COLOR_HIGHLIGHT, set_window_title},
    util::{RedrawFlags, handle_err, handle_success, parse_smiles, reset_orbit_center},
};

/// For long identifiers, e.g. SMILES.
const LONG_IDENT_FONT_SIZE: f32 = 10.;

pub(super) fn pin_controls(
    ui: &mut Ui,
    selected: &[usize],
    pinned: &[usize],
    atoms: &[mol_defs::molecules::Atom],
) -> Option<(Vec<usize>, bool)> {
    let all_pinned = !selected.is_empty() && selected.iter().all(|i| pinned.contains(i));
    let toggle = ui
        .add_enabled(
            !selected.is_empty(),
            Button::new(if all_pinned {
                "Unpin selected"
            } else {
                "Pin selected"
            }),
        )
        .on_hover_text("Hold selected atoms fixed during interactive pulling.")
        .on_disabled_hover_text("Right-click an atom to pin it.");
    let clear = ui
        .add_enabled(
            !pinned.is_empty(),
            Button::new(format!("Unpin all ({})", pinned.len())),
        )
        .on_hover_ui(|ui| {
            let serials: Vec<_> = pinned
                .iter()
                .filter_map(|&i| atoms.get(i))
                .map(|a| a.serial_number.to_string())
                .collect();
            ui.label(format!("Pinned atoms: {}", serials.join(", ")));
        });

    if toggle.clicked() {
        return Some((selected.to_vec(), !all_pinned));
    }

    clear.clicked().then(|| (pinned.to_vec(), false))
}

/// A path formatted for display: the home directory abbreviated to "~", and forward slashes on all
/// platforms, e.g. "~/Desktop/4091.mol2".
pub(in crate::ui) fn display_path(path: &Path) -> String {
    let abbreviated = home_directory()
        .and_then(|home| {
            path.strip_prefix(&home)
                .ok()
                .map(|rel| Path::new("~").join(rel))
        })
        .unwrap_or_else(|| path.to_path_buf());

    abbreviated.to_string_lossy().replace('\\', "/")
}

pub(in crate::ui) fn open_dir(folder: &Path) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    if std::env::var_os("WSL_DISTRO_NAME").is_some() || std::env::var_os("WSL_INTEROP").is_some() {
        let folder = folder.canonicalize()?;
        if !folder.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotADirectory,
                folder.display().to_string(),
            ));
        }

        return open_wsl_dir(&folder).or_else(|explorer| {
            open_in_default_app(&folder).map_err(|xdg| {
                io::Error::other(format!(
                    "Windows Explorer failed ({explorer}). xdg-open failed ({xdg})."
                ))
            })
        });
    }

    open_in_default_app(folder)
}

/// WSLg can run the GUI without a Linux desktop file manager.
#[cfg(target_os = "linux")]
fn open_wsl_dir(folder: &Path) -> io::Result<()> {
    // wslpath handles both Linux filesystems and mounted Windows drives.
    let output = Command::new("wslpath").arg("-w").arg(folder).output()?;
    if !output.status.success() {
        return Err(io::Error::other(format!(
            "wslpath failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }

    let path = String::from_utf8(output.stdout).map_err(io::Error::other)?;
    let path = path.trim_end_matches(['\r', '\n']);
    if path.is_empty() {
        return Err(io::Error::other("wslpath returned an empty path."));
    }

    let mut child = Command::new("explorer.exe").arg(path).spawn()?;
    thread::spawn(move || {
        let _ = child.wait();
    });

    Ok(())
}

/// Open a file or folder with the system's default application.
pub(in crate::ui) fn open_in_default_app(path: &Path) -> io::Result<()> {
    #[cfg(target_os = "windows")]
    const OPENER: &str = "explorer.exe";
    #[cfg(target_os = "macos")]
    const OPENER: &str = "open";
    #[cfg(all(unix, not(target_os = "macos")))]
    const OPENER: &str = "xdg-open";

    let path = std::path::absolute(path)?;
    path.metadata()?;

    Command::new(OPENER).arg(path).spawn().map(|_| ())
}

/// Edit the optional display name. An empty field restores the generated label.
pub(in crate::ui) fn edit_mol_name(name: &Option<String>, ui: &mut Ui) -> Option<Option<String>> {
    let mut text = name.clone().unwrap_or_default();
    let mut changed = false;

    ui.horizontal(|ui| {
        crate::label!(ui, "Name:", Color32::GRAY);
        let width = ui.available_width().min(300.0);
        changed = ui
            .add_sized(
                [width, ui.spacing().interact_size.y],
                TextEdit::singleline(&mut text),
            )
            .changed();
    });

    changed.then(|| {
        if text.trim().is_empty() {
            None
        } else {
            Some(text)
        }
    })
}

/// Edit free-text notes, in a box resizable by its corner. Returns the new text on change.
fn edit_mol_notes(notes: &str, ui: &mut Ui) -> Option<String> {
    let mut text = notes.to_owned();
    let mut changed = false;

    // `Resize` only grows its stored height. When the notes are replaced from outside, e.g. by
    // selecting another molecule, a new id restarts it at one row, then fit to the new text.
    let id = ui.make_persistent_id("mol_notes");
    let shown_id = id.with("shown");
    let generation = ui.data_mut(|d| {
        let (shown, generation) = d.get_temp_mut_or_default::<(String, u64)>(shown_id);
        if shown != notes {
            *shown = notes.to_owned();
            *generation += 1;
        }

        *generation
    });

    ui.horizontal_top(|ui| {
        crate::label!(ui, "Notes:", Color32::GRAY);

        // Width tracks the panel, as the name field does; only the height is dragged, so the box
        // can't widen the sidebar.
        let width = ui.available_width().min(300.0);
        let row_height = ui.spacing().interact_size.y;

        Resize::default()
            .id(id.with(generation))
            .resizable([false, true])
            .with_stroke(false)
            .min_size([width, row_height])
            .max_width(width)
            .default_height(row_height)
            .show(ui, |ui| {
                changed = ui
                    .add_sized(
                        ui.available_size(),
                        TextEdit::multiline(&mut text).desired_rows(1),
                    )
                    .changed();
            });
    });

    // Our own edits aren't an outside replacement; don't reset the height for them.
    if changed {
        ui.data_mut(|d| d.insert_temp(shown_id, (text.clone(), generation)));
    }

    changed.then_some(text)
}

/// Changes made by `list_idents`, for the caller to apply after releasing molecule borrows.
#[derive(Default)]
pub(in crate::ui) struct IdentEdits {
    /// `Some(None)` clears the name override.
    pub name: Option<Option<String>>,
    pub notes: Option<String>,
}

#[derive(Clone, Copy)]
pub(in crate::ui) enum Idents<'a> {
    Small(&'a [MolIdent]),
    Peptide(&'a [PeptideIdent]),
    Lmsd(&'a str),
}

const OPEN_ENTRY: &str = "Open the database entry in your browser.";

/// Molecule details and database links.
pub(in crate::ui) fn list_idents(
    name: Option<&Option<String>>,
    notes: Option<&str>,
    description: Option<&str>,
    idents: Option<Idents>,
    path: &Option<PathBuf>,
    prefs_dir: &Path,
    ui: &mut Ui,
) -> IdentEdits {
    let edits = IdentEdits {
        name: name.and_then(|name| edit_mol_name(name, ui)),
        notes: notes.and_then(|notes| edit_mol_notes(notes, ui)),
    };

    if let Some(description) = description.map(str::trim).filter(|s| !s.is_empty()) {
        ui.horizontal_wrapped(|ui| {
            crate::label!(ui, "Description:", Color32::GRAY);
            ui.colored_label(Color32::WHITE, description);
        });
    }

    if let Some(p) = path {
        ui.horizontal_wrapped(|ui| {
            // Managed molecules were never saved to disk by the user; their cache path is an
            // implementation detail, so describe where they came from instead.
            crate::label!(ui, "File:", Color32::GRAY);
            if managed_mols::is_managed_path(prefs_dir, p) {
                ui.label(RichText::new("Downloaded; not saved permanently").color(Color32::WHITE))
                    .on_hover_text(p.to_string_lossy());
            } else {
                // The unabbreviated, native-separator path is available on hover.
                ui.label(RichText::new(display_path(p)).color(Color32::WHITE))
                    .on_hover_text(p.to_string_lossy());
            }

            if let Some(dir) = p.parent() {
                if ui
                    .button("Open dir")
                    .on_hover_text(
                        "Open your OS's file browser to the directory containing this file.",
                    )
                    .clicked()
                {
                    // No `handle_err` here: this is drawn while the molecule is borrowed from
                    // state, so the CLI output line is out of reach.
                    if let Err(e) = open_dir(dir) {
                        eprintln!("Error opening the folder {}: {e}", dir.display());
                    }
                }
            }
        });
    }

    match idents {
        Some(Idents::Small(idents)) => {
            let cid = idents.iter().find_map(|ident| match ident {
                MolIdent::PubChem(cid) if *cid > 0 => Some(*cid),
                _ => None,
            });

            for ident in idents {
                small_ident_button(ident, cid, ui);
            }
        }
        Some(Idents::Peptide(idents)) => {
            for ident in idents {
                if !ident_button(ident.ident_type(), ident.ident_inner(), OPEN_ENTRY, ui) {
                    continue;
                }

                match ident {
                    PeptideIdent::Rcsb(id) => rcsb::open_overview(id),
                    PeptideIdent::Pdbe(id) => pdbe::open_entry(id),
                    PeptideIdent::Uniprot(id) => uniprot::open_overview(id),
                    PeptideIdent::AlphaFoldDb(id) => uniprot::open_alphafold_view(id),
                    PeptideIdent::Emdb(id) => emdb::open_overview(id),
                    PeptideIdent::Bmrb(id) => bmrb::open_overview(id),
                }
            }
        }
        Some(Idents::Lmsd(id)) => {
            if ident_button("LMSD", id, OPEN_ENTRY, ui) {
                lmsd::open_overview(id);
            }
        }
        None => {}
    }

    edits
}

fn ident_button(
    label: impl Display,
    value: impl Into<WidgetText>,
    help: &str,
    ui: &mut Ui,
) -> bool {
    let value = value.into().color(Color32::WHITE);
    if value.text().trim().is_empty() {
        return false;
    }

    let response = ui
        .horizontal_wrapped(|ui| {
            crate::label!(ui, format!("{label}:"), Color32::GRAY);

            ui.add(Button::new(value.clone()).wrap())
        })
        .inner;

    if response.secondary_clicked() {
        ui.ctx().copy_text(value.text().to_owned());
    }

    response
        .on_hover_text(format!("{help}\nRight-click to copy."))
        .clicked()
}

fn small_ident_button(ident: &MolIdent, cid: Option<u32>, ui: &mut Ui) {
    let pubchem_help = if cid.is_some() {
        "Open this compound in PubChem."
    } else {
        "Search PubChem for this identifier."
    };
    let (value, help): (WidgetText, _) = match ident {
        MolIdent::Smiles(smiles) => (smiles_text(smiles, ui).into(), pubchem_help),
        MolIdent::InchIKey(_) | MolIdent::InchI(_) | MolIdent::IupacName(_) => {
            let text = RichText::new(ident.ident_inner()).size(LONG_IDENT_FONT_SIZE);

            (text.into(), pubchem_help)
        }
        MolIdent::PubchemTitle(title) => (title.into(), pubchem_help),
        _ => (ident.ident_inner().into(), OPEN_ENTRY),
    };

    if !ident_button(ident.ident_type(), value, help, ui) {
        return;
    }

    match ident {
        MolIdent::DrugBank(id) => drugbank::open_overview(id),
        MolIdent::PubChem(cid) => pubchem::open_overview(*cid),
        MolIdent::Chebi(id) => chebi::open_overview(*id),
        MolIdent::PdbeAmber(id) => pdbe::open_overview(id),
        MolIdent::Hmdb(_) => ui.ctx().open_url(OpenUrl::new_tab(format!(
            "https://hmdb.ca/metabolites/{}",
            ident.ident_inner()
        ))),
        MolIdent::Kegg(id) => ui.ctx().open_url(OpenUrl::new_tab(format!(
            "https://www.kegg.jp/entry/{}",
            urlencoding::encode(id)
        ))),
        MolIdent::Smiles(text)
        | MolIdent::InchI(text)
        | MolIdent::InchIKey(text)
        | MolIdent::IupacName(text)
        | MolIdent::PubchemTitle(text) => {
            if let Some(cid) = cid {
                pubchem::open_overview(cid);
            } else {
                ui.ctx().open_url(OpenUrl::new_tab(format!(
                    "https://pubchem.ncbi.nlm.nih.gov/#query={}",
                    urlencoding::encode(text)
                )));
            }
        }
    }
}

pub(super) fn element_text_color(element: Element) -> Color32 {
    if element == Element::Nitrogen {
        return Color32::from_rgb(110, 110, 255);
    }

    color_egui_from_f32(element.color())
}

fn smiles_text(v: &str, ui: &Ui) -> LayoutJob {
    let font_id = FontId::proportional(LONG_IDENT_FONT_SIZE);
    let valign = ui.text_valign();

    let mut job = LayoutJob::default();
    for ch in v.chars() {
        let mut encoded = [0; 4];
        let ch_text = ch.encode_utf8(&mut encoded);
        let mut color = match Element::from_letter(ch_text) {
            Ok(element) => element_text_color(element),
            _ => Color32::GRAY,
        };

        if ch.is_ascii_digit() {
            color = Color32::from_rgb(255, 180, 50);
        } else if ch == '@' {
            color = Color32::from_rgb(150, 170, 255);
        }

        job.append(
            ch_text,
            0.0,
            TextFormat {
                font_id: font_id.clone(),
                color,
                valign,
                ..Default::default()
            },
        );
    }

    job
}

/// Run this each frame, after all UI elements that affect it are rendered.
pub fn update_file_dialogs(
    state: &mut State,
    scene: &mut Scene,
    ui: &mut Ui,
    engine_updates: &mut EngineUpdates,
) -> io::Result<()> {
    let ctx = ui.ctx();

    state.volatile.dialogs.load.update(ctx);
    state.volatile.dialogs.save.update(ctx);
    state.volatile.dialogs.screening.update(ctx);
    state.volatile.dialogs.parquet_db_load.update(ctx);
    state.volatile.dialogs.parquet_db_save.update(ctx);
    state.volatile.dialogs.parquet_mols_dir.update(ctx);
    state.volatile.dialogs.parquet_mol_file.update(ctx);
    state.volatile.dialogs.save_md.update(ctx);
    state.volatile.dialogs.open_md_run.update(ctx);
    state.volatile.dialogs.open_gromacs.update(ctx);
    state.volatile.dialogs.save_gro.update(ctx);
    state.volatile.dialogs.save_seq.update(ctx);
    crate::ui::wavefunction::update_save_dialog(state, ctx);
    state.volatile.dialogs.ff_params.update(ctx);
    state.volatile.dialogs.project_load.update(ctx);
    state.volatile.dialogs.project_save.update(ctx);
    if let Some(path) = state.volatile.dialogs.project_save.take_picked() {
        crate::project::save(state, scene, &path)?;
        handle_success(&mut state.ui, format!("Saved project: {}", path.display()));
    }
    if let Some(path) = state.volatile.dialogs.project_load.take_picked() {
        crate::project::load(state, scene, engine_updates, &path)?;
        handle_success(&mut state.ui, format!("Opened project: {}", path.display()));
    }
    #[cfg(feature = "synthesis")]
    state.ui.synthesis_reactions.protocol_export.update(ctx);

    // File → Open, which can pick several files and folders.
    if let Some(paths) = state.volatile.dialogs.load.take_picked_multiple() {
        for path in &paths {
            if let Err(e) = state.open_file(path, scene, engine_updates) {
                handle_err(&mut state.ui, format!("{}: {e}", path.display()));
            }
        }

        set_flashlight(scene);
        engine_updates.lighting = true;
    }

    if let Some(path) = &state.volatile.dialogs.load.take_picked() {
        if let Err(e) = match state.volatile.operating_mode {
            OperatingMode::Primary => state.open_file(path, scene, engine_updates),
            OperatingMode::MolEditor => {
                crate::mol_manip::discard_editor_transform(state, scene);
                state.mol_editor.open_molecule(
                    path,
                    scene,
                    engine_updates,
                    &mut state.ui,
                    state.volatile.mol_manip.mode,
                )
            }
            OperatingMode::ProteinEditor => unimplemented!(),
        } {
            handle_err(&mut state.ui, e.to_string());
        }

        set_flashlight(scene);
        engine_updates.lighting = true;
    }

    if let Some(path) = &state.volatile.dialogs.save.take_picked() {
        match state.volatile.operating_mode {
            OperatingMode::Primary => state.save(path)?,
            OperatingMode::MolEditor => {
                let binding = path.extension().unwrap_or_default().to_ascii_lowercase();
                let extension = binding;

                // Deprecated, for now
                if extension == "pmp" {
                    let buf = state.mol_editor.mol.pharmacophore.to_bytes();
                    let mut file = File::create(path)?;
                    file.write_all(&buf)?;
                    println!("Saved Pharmacophore to {path:?}");
                } else {
                    mol_editor::save(state, path)?
                }
            }
            OperatingMode::ProteinEditor => (),
        }
    }

    // Perhaps deprecated in favor of using screening databases.
    // if let Some(path) = &state.volatile.dialogs.screening.take_picked() {
    // state.to_save.screening_path = Some(path.to_owned());
    // }

    if let Some(path) = &state.volatile.dialogs.parquet_db_save.take_picked() {
        match ParquetMolDb::new(path) {
            Ok(db) => {
                handle_success(
                    &mut state.ui,
                    format!("Created Parquet database at path {path:?}"),
                );

                state.volatile.parquet_dbs.push(db);
                state.volatile.parquet_db_active =
                    Some(DbSel::Loaded(state.volatile.parquet_dbs.len() - 1));

                // Record it in the open history, so it's reopened on the next launch (mirrors
                // `State::load_parquet_db`).
                state.update_history(path, OpenType::ParquetDb, None);
            }
            Err(e) => handle_err(
                &mut state.ui,
                format!("Error creating Parquet database: {e}"),
            ),
        }
    }

    if let Some(path) = &state.volatile.dialogs.parquet_db_load.take_picked() {
        state.load_parquet_db(path);
    }

    if let Some(path) = &state.volatile.dialogs.parquet_mols_dir.take_picked() {
        // The built-in DB is read-only, so only a loaded one can be populated.
        if let Some(DbSel::Loaded(i)) = state.volatile.parquet_db_active {
            let db = &mut state.volatile.parquet_dbs[i];
            match db.add_mols_from_dir(path) {
                Ok(()) => {
                    println!("Populated Parquet DB: {} molecules", db.index_meta.len());
                }
                Err(e) => {
                    eprintln!("Error populating parquet data: {e:?}")
                }
            }
        } else {
            handle_err(
                &mut state.ui,
                "Error: Missing the DB index to populate with mols".to_string(),
            );
        }
    }

    if let Some(path) = &state.volatile.dialogs.parquet_mol_file.take_picked() {
        // The built-in DB is read-only, so only a loaded one can be populated.
        if let Some(DbSel::Loaded(i)) = state.volatile.parquet_db_active {
            let db = &mut state.volatile.parquet_dbs[i];
            match db.add_mols_from_file(path) {
                Ok(()) => {
                    println!(
                        "Added mols from file. DB now has {} molecules",
                        db.index_meta.len()
                    );
                }
                Err(e) => {
                    eprintln!("Error adding mols from file: {e:?}")
                }
            }
        } else {
            handle_err(
                &mut state.ui,
                "Error: Missing the DB index to add a mol to".to_string(),
            );
        }
    }

    if let Some(path) = state.volatile.dialogs.open_md_run.take_picked() {
        crate::md::runs::open(state, scene, engine_updates, &path, None);
    }

    let dialogs = &mut state.volatile.dialogs;
    if let Some(file) = dialogs.gromacs_file {
        let setup = &mut state.volatile.md_local.gromacs_setup;
        let result = match file {
            gromacs::InputFile::Bundle => dialogs
                .open_gromacs
                .take_picked_multiple()
                .map(|paths| setup.load_files(paths)),
            _ => dialogs
                .open_gromacs
                .take_picked()
                .map(|path| file.select(setup, path)),
        };
        if let Some(result) = result {
            dialogs.gromacs_file = None;
            match result {
                Ok(()) => state.to_save.md.backend = crate::md::MdBackend::Gromacs,
                Err(error) => handle_err(
                    &mut state.ui,
                    format!("Could not load GROMACS input: {error}"),
                ),
            }
        }
    }

    if let Some(path) = &state.volatile.dialogs.save_md.take_picked() {
        let result = match state.to_save.md.backend {
            crate::md::MdBackend::xTb | crate::md::MdBackend::Gxtb => {
                crate::quantum_chem::xtb::save_input_files(state, path)
            }
            crate::md::MdBackend::Orca => crate::md::orca::save_input_files(state, path),
            _ => gromacs::save_input_files(state, path),
        };
        let format = match state.to_save.md.backend {
            crate::md::MdBackend::xTb => "xTB",
            crate::md::MdBackend::Gxtb => "g-xTB",
            crate::md::MdBackend::Orca => "ORCA",
            _ => "GROMACS",
        };
        match result {
            Ok(_) => {
                handle_success(&mut state.ui, format!("Saved MD files in {format} format"));
            }
            Err(e) => handle_err(&mut state.ui, format!("Error saving MD files: {e}")),
        }
    }

    if let Some(path) = state.volatile.dialogs.save_gro.take_picked() {
        let i = state.volatile.dialogs.save_gro_mol_set_i.take();
        if let Some(i) = i {
            let mol_sets = &state.volatile.md_local.viewer.mol_sets;
            if i < mol_sets.len() {
                match save_mol_set_as_gro(&mol_sets[i], &path) {
                    Ok(()) => handle_success(
                        &mut state.ui,
                        format!(
                            "Saved mol set as GRO: {:?}",
                            path.file_name().unwrap_or_default()
                        ),
                    ),
                    Err(e) => handle_err(&mut state.ui, format!("Error saving GRO: {e}")),
                }
            }
        }
    }

    if let Some(path) = state.volatile.dialogs.ff_params.take_picked()
        && let Some(op) = state.volatile.dialogs.ff_params_op.take()
    {
        crate::ui::popup::ff_params::on_file_picked(state, op, &path);
    }

    if let Some(path) = state.volatile.dialogs.save_seq.take_picked()
        && let Some(i) = state.volatile.dialogs.save_seq_i.take()
        && let Err(e) = state.save_sequence(i, &path)
    {
        handle_err(&mut state.ui, format!("Error saving the sequence: {e}"));
    }

    Ok(())
}

pub fn handle_redraw(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
) {
    if state.volatile.md_local.draw_md_mols
        && (redraw.peptide || redraw.ligand || redraw.lipid || redraw.na)
    {
        viewer::draw_mols(state, scene, updates);

        *redraw = Default::default();
        return;
    }

    if redraw.peptide {
        draw_peptide(state, scene, updates);

        if let Some(mol) = state
            .peptide_for_tools_i()
            .and_then(|i| state.peptides.get(i))
        {
            set_window_title(
                mol.common.name.as_deref().unwrap_or(&mol.common.ident),
                scene,
            );
        }

        // For docking light, but may be overkill here.
        if state.active_mol().is_some() {
            updates.lighting = true;
        }
    }

    if redraw.ligand {
        match state.volatile.operating_mode {
            OperatingMode::Primary => {
                draw_all_ligs(state, scene, updates);
            }
            OperatingMode::MolEditor => mol_editor::redraw(
                &mut scene.entities,
                &state.mol_editor,
                &state.ui,
                state.volatile.mol_manip.mode,
                updates,
            ),
            OperatingMode::ProteinEditor => unimplemented!(),
        }
    }

    if redraw.na {
        draw_all_nucleic_acids(state, scene, updates);
    }

    if redraw.lipid {
        draw_all_lipids(state, scene, updates);
    }

    if redraw.pocket {
        draw_all_pockets(state, scene, updates);
    }

    *redraw = Default::default();
}

/// Handles the case of opening a ligand remotely using the text input.
pub fn open_lig_from_input(
    state: &mut State,
    mol: MoleculeSmall,
    path: Option<&Path>,
    scene: &mut Scene,
    engine_updates: &mut EngineUpdates,
) {
    state.load_mol_to_state(MoleculeGeneric::Small(mol), scene, engine_updates, path);

    state.ui.db_input = String::new();
}

pub(in crate::ui) fn report_cache_result(
    state: &mut State,
    result: io::Result<PathBuf>,
) -> Option<PathBuf> {
    match result {
        Ok(path) => Some(path),
        Err(error) => {
            handle_err(
                &mut state.ui,
                format!("Could not save a restorable copy of this molecule: {error}"),
            );
            None
        }
    }
}

fn cache_sdf_source(
    state: &mut State,
    provider: ManagedMolProvider,
    key: &str,
    query: &str,
    source_text: &str,
) -> Option<PathBuf> {
    let result = managed_mols::store_text(
        &state.volatile.prefs_dir,
        provider,
        key,
        query,
        "sdf",
        source_text,
    );
    report_cache_result(state, result)
}

/// Finish session restoration after all worker results have been applied. Expensive entity rebuilds
/// are deliberately batched here instead of running once for every restored molecule.
pub(crate) fn finish_session_restore(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
) {
    // A restored project keeps its own camera and active molecule.
    let project_restored = state.project.is_some();

    // todo: Workaround to allow us to apply params to the ligand once it's loaded. Unfortunate we have
    // todo to double-load prefs.
    {
        // A default active small molecule.
        if !project_restored && !state.ligands.is_empty() {
            state.volatile.active_mol = Some((MolType::Ligand, 0));
        }
    }

    if let Some(pep) = state.peptide_for_tools() {
        set_static_light(
            scene,
            pep.common.centroid().into(),
            pep.common.bounding_radius() as f32,
        );
    } else if !state.ligands.is_empty() {
        let lig = &state.ligands[0];
        set_static_light(
            scene,
            lig.common.centroid().into(),
            3., // todo good enough?
        );

        //     let posit = state.to_save.per_mol[&mol.common.ident]
        //         .docking_site
        //         .site_center;
        //     // state.update_docking_site(posit);
    }

    // This updates the mesh and spheres after the initial prefs load, which may
    // have altered their posits. This prevents a visual jump upon the first re-render of pockets,
    // as the mesh moves to the correct location.
    let standalone_pocket_count = state.pockets.len();
    for (i, pocket) in state.pockets.iter_mut().enumerate() {
        pocket.mesh_i_rel = i;
        pocket.reset_post_manip(&mut scene.meshes, state.ui.mesh_coloring, updates);
    }
    // Same treatment for pockets embedded in ligand pharmacophores.
    for (lig_i, lig) in state.ligands.iter_mut().enumerate() {
        if let Some(pocket) = &mut lig.pharmacophore.pocket {
            pocket.mesh_i_rel = standalone_pocket_count + lig_i;
            pocket.reset_post_manip(&mut scene.meshes, state.ui.mesh_coloring, updates);
        }
    }

    if !project_restored {
        reset_orbit_center(state, scene);
        reset_camera(state, scene, updates, VIEW_DIR_FRONT);
    }

    draw_peptide(state, scene, updates);
    draw_all_ligs(state, scene, updates);
    draw_all_nucleic_acids(state, scene, updates);
    draw_all_lipids(state, scene, updates);
    draw_all_pockets(state, scene, updates);

    if state.to_save.ui_prefs.floor_visible && state.ui.floor.is_none() {
        state.ui.floor = Some(crate::drawing::floor::Floor::fit(state));
    }

    set_flashlight(scene);
    updates.lighting = true;
}

/// An assistant to make a colored label.
#[macro_export]
macro_rules! label {
    ($ui:expr, $text:expr, $color:expr) => {
        $ui.label(egui::RichText::new($text).color($color))
    };
}

/// An assistant to make a colored button.
#[macro_export]
macro_rules! button {
    ($ui:expr, $text:expr, $color:expr, $hover_text:expr) => {
        $ui.button(egui::RichText::new($text).color($color))
            .on_hover_text($hover_text)
    };
}

pub fn color_egui_from_f32(c: Color) -> Color32 {
    let (r, g, b) = c;
    Color32::from_rgb((r * 255.) as u8, (g * 255.) as u8, (b * 255.) as u8)
}

/// The most matches from the built-in database we'll offer as buttons at once. The query bar is a
/// single row, so a long list of them would push the remote-lookup buttons off screen.
const COMMON_DB_RESULTS_MAX: usize = 4;

/// Shortest query the Enter key acts on; below this it's ignored, so a one- or two-character input
/// isn't fired off at a database. The caller applies this when deciding whether Enter was pressed;
/// `query` applies it again to decide which button to highlight as the Enter target.
pub(in crate::ui) const QUERY_ENTER_LEN_MIN: usize = 3;

/// What the built-in database made of a query; see `query_common_db`.
enum CommonDbOutcome {
    /// A molecule was loaded from it. The caller must not also run a remote lookup.
    Loaded,
    /// Matches were shown but none chosen yet. Enter belongs to the top one, so the remote lookups
    /// below are reachable only by clicking their buttons.
    Matched,
    /// Nothing matched; the remote lookups own this query, including its Enter key.
    NoMatch,
}

/// Search the built-in ChEBI molecule database (`State::chebi_mol_db`) for the query text, matching
/// on CID, SMILES, or PubChem title, and draw a load button for each match. The top match is
/// highlighted: it's what Enter will load.
///
/// Enter loads the best match, which is why this runs ahead of the remote lookups in `query`: a
/// molecule we already have is always preferable to a network round trip. `ParquetMolDb::search`
/// ranks exact CID and title matches first.
// Temporarily unused: the caller's ChEBI integration is disabled because that DB is 2D-only. Kept
// (with its ranking wired to the shared `search`) so it can be switched back on with a 3D source.
#[allow(dead_code)]
fn query_common_db(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    ui: &mut Ui,
    inp: &str,
    enter_pressed: bool,
    // Whether Enter acts on this query at all; only affects which button is highlighted.
    enter_live: bool,
) -> CommonDbOutcome {
    let Some(db) = &state.chebi_mol_db else {
        return CommonDbOutcome::NoMatch;
    };

    // Gathered up front: loading borrows `state` mutably, and the search borrows the DB inside it.
    // (SMILES key, display name.)
    let hits: Vec<(String, String)> = db
        .search(inp, COMMON_DB_RESULTS_MAX)
        .iter()
        .map(|meta| {
            let name = match &meta.pubchem_title {
                Some(title) => title.clone(),
                None => meta.smiles.clone(),
            };
            (meta.smiles.clone(), name)
        })
        .collect();

    if hits.is_empty() {
        return CommonDbOutcome::NoMatch;
    }

    let mut to_load = None;

    for (i, (smiles, name)) in hits.iter().enumerate() {
        // The head is the best match, and so the one Enter loads; highlight it to show that.
        let color = if i == 0 && enter_live {
            COLOR_HIGHLIGHT
        } else {
            COLOR_ACTION
        };

        if button!(
            ui,
            name,
            color,
            "Open this molecule from the database built into the application. No internet \
             connection is used."
        )
        .clicked()
        {
            to_load = Some((smiles.clone(), name.clone()));
        }
    }

    // Ranked best-first, so the head is the best match.
    if to_load.is_none() && enter_pressed {
        to_load = Some(hits[0].clone());
    }

    let Some((smiles, name)) = to_load else {
        return CommonDbOutcome::Matched;
    };

    // Re-borrowed here rather than reused from above: `load_mol` needs the DB, and opening the
    // molecule needs `state`.
    let mol = {
        let Some(db) = &state.chebi_mol_db else {
            return CommonDbOutcome::Matched;
        };

        match db.load_mol(&smiles) {
            Ok(mut mol) => {
                // `mol_data` and the idents/metadata are separate columns; see the `mol_db` module
                // docs. Missing idents are not fatal — the molecule is still usable.
                if let Err(e) = db.apply_idents_meta(slice::from_mut(&mut mol)) {
                    eprintln!("Error loading idents for {smiles}: {e}");
                }
                mol
            }
            Err(e) => {
                handle_err(
                    &mut state.ui,
                    format!("Error loading {smiles} from the built-in database: {e}"),
                );
                return CommonDbOutcome::Matched;
            }
        }
    };

    let cache_result = managed_mols::store_sdf(
        &state.volatile.prefs_dir,
        ManagedMolProvider::BuiltIn,
        &managed_mols::text_key(&smiles),
        &smiles,
        &mol.to_sdf(),
    );
    let Some(cache_path) = report_cache_result(state, cache_result) else {
        return CommonDbOutcome::Matched;
    };
    open_lig_from_input(state, mol, Some(&cache_path), scene, updates);
    redraw.ligand = true;

    handle_success(
        &mut state.ui,
        format!("Loaded {name} ({smiles}) from {CHEBI_DB_NAME}."),
    );

    CommonDbOutcome::Loaded
}

/// Which of the query bar's remote lookups the Enter key acts on. Several lookups can match one
/// query — a 4-digit number is both a PubChem CID and an RCSB ident — but only one of them owns
/// Enter, and it's the only one drawn highlighted.
#[derive(Clone, Copy, PartialEq)]
enum EnterTarget {
    /// Enter does nothing: the query is too short, matches no lookup, or the built-in DB claimed it.
    None,
    PubchemCid,
    /// A `chebi:`-prefixed accession, which no other lookup competes for.
    ChebiId,
    /// A `pdbe:`-prefixed PDB ID, e.g. `pdbe:1crn`.
    PdbeStructure,
    /// A `pdbe:`-prefixed chemical component ID, e.g. `pdbe:ATP`.
    PdbeLigand,
    /// A UniProtKB accession, e.g. `P09838`, optionally `uniprot:`-prefixed.
    Uniprot,
    Rcsb,
    Geostd,
    DrugBank,
    Smiles,
    PubchemSearch,
}

/// Prefix that pins a query to ChEBI alone, e.g. `CHEBI:46195`. Matched case-insensitively, against
/// the lowercased query.
const CHEBI_PREFIX: &str = "chebi:";

/// Prefix that pins a query to PDBe alone: a structure for a PDB ID, e.g. `pdbe:1crn`, and a chemical
/// component otherwise, e.g. `pdbe:ATP`. Matched case-insensitively, against the lowercased query.
const PDBE_PREFIX: &str = "pdbe:";

/// Whether a query's text, less any `pdbe:` prefix, is a PDB ID rather than a chemical component ID:
/// the digit-leading, 4-character legacy form, or the 12-character `pdb_`-prefixed one.
pub(crate) fn is_pdb_id(inp_l: &str) -> bool {
    let is_legacy = inp_l.len() == 4
        && inp_l
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_digit() && b != b'0')
        && inp_l.bytes().all(|b| b.is_ascii_alphanumeric());
    let is_extended = inp_l.len() == 12
        && inp_l.starts_with("pdb_")
        && inp_l[4..].bytes().all(|b| b.is_ascii_alphanumeric());

    is_legacy || is_extended
}

/// Decide which lookup Enter activates, mirroring the order the buttons are drawn in below. This is
/// resolved once, ahead of drawing, so the highlighted button and the one Enter actually loads can't
/// disagree.
fn enter_target(inp: &str, inp_l: &str) -> EnterTarget {
    // An explicitly prefixed ChEBI accession names its database, so nothing else can claim it.
    if inp_l.starts_with(CHEBI_PREFIX) {
        return EnterTarget::ChebiId;
    }

    if let Some(id) = inp_l.strip_prefix(PDBE_PREFIX) {
        return match is_pdb_id(id.trim()) {
            true => EnterTarget::PdbeStructure,
            false => EnterTarget::PdbeLigand,
        };
    }

    // UniProt accessions have a fixed format that no other lookup's idents share.
    if uniprot::is_accession(inp) {
        return EnterTarget::Uniprot;
    }

    // A numeric query is a PubChem CID, and takes Enter even when it also looks like an RCSB ident
    // (4 digits) or a Geostd one (3 digits): those idents are alphanumeric in practice, so an
    // all-digit query is far more likely meant as a CID. Their buttons are still drawn, one click away.
    if inp.parse::<u32>().is_ok() {
        return EnterTarget::PubchemCid;
    }

    // An RCSB ident, in either the bare 4-character form or the 12-character `pdb_`-prefixed one.
    // Both belong to RCSB, so nothing below can claim them.
    if is_pdb_id(inp_l) {
        return EnterTarget::Rcsb;
    }

    // Uppercase three-character inputs conventionally denote PDB chemical components. Lowercase
    // inputs such as `trp` are more likely PubChem name searches; Geostd and PDBe remain available
    // as explicit buttons for either spelling.
    if inp.len() == 3
        && inp
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
    {
        return EnterTarget::Geostd;
    }

    if inp.len() > 4 && inp_l.starts_with("db") {
        return EnterTarget::DrugBank;
    }

    if is_smiles(inp) {
        return EnterTarget::Smiles;
    }

    if inp.len() >= QUERY_ENTER_LEN_MIN {
        return EnterTarget::PubchemSearch;
    }

    EnterTarget::None
}

/// Apply an already-downloaded ChEBI structure on the UI thread. Shared with the Rhea popup's
/// background downloads so identifiers, managed files, history, and rendering stay consistent.
pub(in crate::ui) fn open_chebi_download(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    id: u32,
    downloaded: DownloadedSmallMol,
) -> Result<(), String> {
    let key = id.to_string();
    // ChEBI's original file has no data fields; our SDF preserves the accession across restarts.
    let cache_path = managed_mols::store_sdf(
        &state.volatile.prefs_dir,
        ManagedMolProvider::Chebi,
        &key,
        &key,
        &downloaded.mol.to_sdf(),
    )
    .map_err(|error| format!("Downloaded CHEBI:{id}, but could not cache it: {error}"))?;

    open_lig_from_input(state, downloaded.mol, Some(&cache_path), scene, updates);
    redraw.ligand = true;
    handle_success(
        &mut state.ui,
        format!(
            "Loaded CHEBI:{id} from ChEBI (over the internet). Note that ChEBI structures are 2D."
        ),
    );
    Ok(())
}

/// How many proteins to find by name: we load the closest, and list the others.
const PROTEIN_NAME_MATCHES: u32 = 5;

enum QueryRequest {
    Protein(CifSource, String),
    Uniprot(String),
    /// A protein's name, e.g. "IL-10" or "Interleukin-10".
    ProteinSearch(String),
    PubchemCid(u32),
    /// A small molecule's name, falling back to a protein's.
    PubchemSearch(String),
    Chebi(u32),
    PdbeLigand(String),
    Drugbank(String),
    Geostd(String),
    Smiles(String),
}

pub(crate) enum QueryResult {
    Protein {
        source: CifSource,
        ident: String,
        cif: MmCif,
        cif_text: String,
        message: Option<String>,
    },
    Small {
        downloaded: DownloadedSmallMol,
        provider: ManagedMolProvider,
        key: String,
        query: String,
        message: String,
        canonical_sdf: bool,
    },
    Geostd {
        ident: String,
        data: amber_geostd::GeostdData,
    },
    Smiles {
        input: String,
        mol: MoleculeSmall,
    },
    /// Holds a message saying where we looked.
    NoResults(String),
    Error(String),
}

fn start_query(state: &mut State, request: QueryRequest) {
    if state.volatile.thread_receivers.query.is_some() {
        return;
    }

    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(run_query(request));
    });
    state.volatile.thread_receivers.query = Some(rx);
}

fn run_query(request: QueryRequest) -> QueryResult {
    match request {
        QueryRequest::Protein(source, ident) => protein_query(source, ident, None),
        QueryRequest::Uniprot(input) => uniprot_query(&uniprot::parse_accession(&input), None),
        QueryRequest::ProteinSearch(name) => protein_name_query(&name),
        QueryRequest::PubchemCid(cid) => pubchem_query(cid, cid.to_string(), None),
        QueryRequest::PubchemSearch(input) => {
            // PubChem reports a name it doesn't know as an error.
            let cids = pubchem::find_cids_from_search(&input, false).unwrap_or_default();

            let Some(&cid) = cids.first() else {
                // Proteins are mostly absent from PubChem's compound database, e.g. IL-10. So,
                // try the name as a protein's.
                return match protein_name_query(&input) {
                    QueryResult::NoResults(_) => QueryResult::NoResults(format!(
                        "No molecule or protein named \"{input}\" found on PubChem or UniProt"
                    )),
                    protein => protein,
                };
            };

            let cids_str = cids
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            pubchem_query(
                cid,
                input,
                Some(format!(
                    "Found the following Pubchem CIDs: {cids_str}. Loaded {cid} from \
                     PubChem (over the internet)"
                )),
            )
        }
        QueryRequest::Chebi(id) => match load_sdf_chebi(id) {
            Ok(downloaded) => QueryResult::Small {
                downloaded,
                provider: ManagedMolProvider::Chebi,
                key: id.to_string(),
                query: id.to_string(),
                message: format!(
                    "Loaded CHEBI:{id} from ChEBI (over the internet). Note that ChEBI \
                     structures are 2D."
                ),
                canonical_sdf: true,
            },
            Err(error) => QueryResult::Error(format!("Error loading SDF file: {error:?}")),
        },
        QueryRequest::PdbeLigand(ident) => {
            let ident = ident.trim().to_uppercase();
            match load_sdf_pdbe(&ident) {
                Ok(downloaded) => QueryResult::Small {
                    downloaded,
                    provider: ManagedMolProvider::Pdbe,
                    key: ident.clone(),
                    query: ident.clone(),
                    message: format!(
                        "Loaded chemical component {ident} from PDBe (over the internet)"
                    ),
                    canonical_sdf: true,
                },
                Err(error) => QueryResult::Error(format!(
                    "Error loading chemical component {ident} from PDBe: {error:?}"
                )),
            }
        }
        QueryRequest::Drugbank(ident) => match load_sdf_drugbank(&ident) {
            Ok(downloaded) => QueryResult::Small {
                downloaded,
                provider: ManagedMolProvider::Drugbank,
                key: ident.clone(),
                query: ident.clone(),
                message: format!("Loaded {ident} from DrugBank (over the internet)"),
                canonical_sdf: false,
            },
            Err(error) => QueryResult::Error(format!("Error loading SDF file: {error:?}")),
        },
        QueryRequest::Geostd(ident) => match amber_geostd::load_mol_files(&ident) {
            Ok(data) => QueryResult::Geostd { ident, data },
            Err(error) => {
                QueryResult::Error(format!("Unable to load Amber Geostd data: {error:?}"))
            }
        },
        QueryRequest::Smiles(input) => {
            let mut common = match parse_smiles(&input) {
                Ok(common) => common,
                Err(error) => {
                    return QueryResult::Error(format!(
                        "Error loading a molecule from SMILES: {error:?}"
                    ));
                }
            };
            let smiles_start: String = input.chars().take(5).collect();
            common.ident = format!("From SMILES {smiles_start}");
            let mut mol = MoleculeSmall {
                common,
                idents: vec![MolIdent::Smiles(input.clone())],
                ..Default::default()
            };
            crate::chemistry::bridge::annotate(&mut mol);

            QueryResult::Smiles { input, mol }
        }
    }
}

fn protein_query(source: CifSource, ident: String, message: Option<String>) -> QueryResult {
    match load_cif(source, &ident) {
        Ok((cif, cif_text)) => QueryResult::Protein {
            source,
            ident,
            cif,
            cif_text,
            message,
        },
        Err(error) => QueryResult::Error(format!(
            "Problem loading {ident} from {}: {error:?}",
            source.name(),
        )),
    }
}

/// Load the best experimental structure of a UniProt entry, or its AlphaFold DB prediction if it
/// has none. `context`, e.g. how we found the entry, starts the success message.
fn uniprot_query(accession: &str, context: Option<String>) -> QueryResult {
    let pdb_ids = match uniprot::best_pdb_ids(accession) {
        Ok(ids) => ids,
        Err(error) => {
            return QueryResult::Error(format!(
                "Error finding structures of UniProt {accession}. Is the accession correct? \
                 {error:?}"
            ));
        }
    };

    let (source, ident, message) = match pdb_ids.first() {
        Some(pdb_id) => (
            CifSource::Rcsb,
            pdb_id.clone(),
            format!(
                "Loaded {}, the best of {} experimental structures of UniProt {accession} by \
                 sequence coverage and resolution, from RCSB (over the internet)",
                pdb_id.to_uppercase(),
                pdb_ids.len(),
            ),
        ),
        None => (
            CifSource::AlphaFold,
            accession.to_owned(),
            format!(
                "UniProt {accession} has no experimental structures; loaded its predicted \
                 structure from AlphaFold DB (over the internet)"
            ),
        ),
    };

    let message = match context {
        Some(context) => format!("{context}. {message}"),
        None => message,
    };

    protein_query(source, ident, Some(message))
}

/// Find a protein by name on UniProt, preferring human ones, and load the structure of the closest
/// match. We list the next-closest in the message, so the user can pick one instead.
fn protein_name_query(name: &str) -> QueryResult {
    let proteins =
        match uniprot::search_by_name(name, Some(uniprot::TAXON_HUMAN), PROTEIN_NAME_MATCHES) {
            Ok(proteins) => proteins,
            Err(error) => {
                return QueryResult::Error(format!(
                    "Error searching UniProt for a protein named \"{name}\": {error:?}"
                ));
            }
        };

    let Some((best, others)) = proteins.split_first() else {
        return QueryResult::NoResults(format!("No protein named \"{name}\" found on UniProt"));
    };

    let organism = best
        .organism
        .as_ref()
        .map(|o| o.scientific_name.as_str())
        .unwrap_or("unknown organism");
    let context = format!("Found {} ({organism}) for \"{name}\"", best.name());

    let mut result = uniprot_query(&best.primary_accession, Some(context));

    if let QueryResult::Protein {
        message: Some(message),
        ..
    } = &mut result
        && !others.is_empty()
    {
        let others: Vec<_> = others
            .iter()
            .map(|p| format!("{} ({})", p.entry_name, p.primary_accession))
            .collect();

        message.push_str(&format!(
            ". Other matches: {}. Enter an accession to load that protein instead",
            others.join(", ")
        ));
    }

    result
}

fn pubchem_query(cid: u32, query: String, message: Option<String>) -> QueryResult {
    match load_sdf_pubchem(cid) {
        Ok(downloaded) => QueryResult::Small {
            downloaded,
            provider: ManagedMolProvider::Pubchem,
            key: cid.to_string(),
            query,
            message: message
                .unwrap_or_else(|| format!("Loaded CID {cid} from PubChem (over the internet)")),
            canonical_sdf: false,
        },
        Err(error) => QueryResult::Error(format!("Error loading SDF file: {error:?}")),
    }
}

/// Finish a query on the UI thread, after the worker has sent its downloaded data.
pub(crate) fn apply_query_result(
    state: &mut State,
    scene: &mut Scene,
    redraw: &mut RedrawFlags,
    updates: &mut EngineUpdates,
    result: QueryResult,
) {
    match result {
        QueryResult::Protein {
            source,
            ident,
            cif,
            cif_text,
            message,
        } => {
            if open_atom_coords(
                source,
                &ident,
                Ok((cif, cif_text)),
                state,
                scene,
                updates,
                &mut redraw.peptide,
            ) {
                state.ui.db_input.clear();
                if let Some(message) = message {
                    handle_success(&mut state.ui, message);
                }
            }
        }
        QueryResult::Small {
            downloaded,
            provider,
            key,
            query,
            message,
            canonical_sdf,
        } => {
            let cache_path = if canonical_sdf {
                report_cache_result(
                    state,
                    managed_mols::store_sdf(
                        &state.volatile.prefs_dir,
                        provider,
                        &key,
                        &query,
                        &downloaded.mol.to_sdf(),
                    ),
                )
            } else {
                cache_sdf_source(state, provider, &key, &query, &downloaded.source_text)
            };
            let Some(cache_path) = cache_path else {
                return;
            };
            open_lig_from_input(state, downloaded.mol, Some(&cache_path), scene, updates);
            redraw.ligand = true;
            handle_success(&mut state.ui, message);
        }
        QueryResult::Geostd { ident, data } => {
            open_geostd2(state, scene, &ident, true, true, updates, Ok(data));
            state.ui.db_input.clear();
        }
        QueryResult::Smiles { input, mol } => {
            let cache_result = managed_mols::store_sdf(
                &state.volatile.prefs_dir,
                ManagedMolProvider::Smiles,
                &managed_mols::text_key(&input),
                &input,
                &mol.to_sdf(),
            );
            let Some(cache_path) = report_cache_result(state, cache_result) else {
                return;
            };
            open_lig_from_input(state, mol, Some(&cache_path), scene, updates);
            redraw.ligand = true;
            handle_success(
                &mut state.ui,
                "Built this molecule from the SMILES entered; no database".to_owned(),
            );
        }
        QueryResult::NoResults(message) => handle_success(&mut state.ui, message),
        QueryResult::Error(error) => handle_err(&mut state.ui, error),
    }
}

/// Handles a general query, which could be a name, identifier etc. Attempts to query
/// the correct database based on the  text.
///
/// inp is trimmed and case-preserving; inp_l is its ASCII-lowercase form.
pub(in crate::ui) fn load_mol_from_query(
    state: &mut State,
    ui: &mut Ui,
    inp: &str,
    inp_l: &str,
    enter_pressed: bool,
) {
    let query_enabled = state.volatile.thread_receivers.query.is_none();
    let enter_pressed = enter_pressed && query_enabled;

    // Add buttons directly to the toolbar so they can wrap to a new row.
    let query_btn = |ui: &mut Ui, text: &str, is_enter_target: bool| {
        let text = RichText::new(text);
        let text = if is_enter_target {
            text.color(COLOR_HIGHLIGHT)
        } else {
            text
        };
        let button = Button::new(text).wrap_mode(TextWrapMode::Extend);

        ui.add_enabled(query_enabled, button)
    };

    // Molecules we ship with the application. Checked ahead of the remote databases below, since
    // these load instantly and without an internet connection, and Enter picks the best local match
    // over any of them. Matches are still drawn as buttons, so a remote lookup stays one click away.
    // Whether Enter does anything at all for this query; a shorter one it ignores. Nothing is
    // highlighted as the Enter target when it isn't one.
    let enter_live = inp.len() >= QUERY_ENTER_LEN_MIN;

    // DB integration disabled for now: the built-in ChEBI database is 2D-only, so molecules loaded
    // from it lack the 3D coordinates the rest of the app expects. Re-enable once we have a 3D
    // source. The query then falls straight through to the remote lookups below.
    // let common = query_common_db(
    //     state,
    //     scene,
    //     redraw,
    //     updates,
    //     ui,
    //     inp,
    //     enter_pressed,
    //     enter_live,
    // );
    let common = CommonDbOutcome::NoMatch;

    // Which remote lookup below Enter activates — `None` unless Enter is live for this query and the
    // built-in DB didn't already claim the key. Drives both the highlight and the Enter handling in
    // each branch, so exactly one lookup responds to the key.
    let enter_tgt = match common {
        CommonDbOutcome::Loaded => return,
        CommonDbOutcome::Matched => EnterTarget::None,
        CommonDbOutcome::NoMatch => match enter_live {
            true => enter_target(inp, inp_l),
            false => EnterTarget::None,
        },
    };

    // A prefixed ChEBI accession, e.g. `CHEBI:46195`. This names one database, so unlike the bare
    // number below it queries ChEBI alone, and nothing further down is offered for it.
    if inp_l.starts_with(CHEBI_PREFIX) {
        let is_tgt = enter_tgt == EnterTarget::ChebiId;
        let button_clicked = query_btn(ui, "Load ChEBI", is_tgt).clicked();

        if button_clicked || (enter_pressed && is_tgt) {
            match chebi::parse_id(inp_l) {
                Ok(id) => start_query(state, QueryRequest::Chebi(id)),
                Err(e) => handle_err(
                    &mut state.ui,
                    format!("{inp} is not a valid ChEBI accession: {e:?}"),
                ),
            }
        }

        return;
    }

    // A `pdbe:`-prefixed ident, e.g. `pdbe:1crn` or `pdbe:ATP`. Like `chebi:`, this names one
    // database, so nothing further down is offered for it.
    if let Some(id) = inp_l.strip_prefix(PDBE_PREFIX) {
        let id = id.trim();
        if id.is_empty() {
            return;
        }

        if is_pdb_id(id) {
            let is_tgt = enter_tgt == EnterTarget::PdbeStructure;
            if query_btn(ui, "Load PDBe", is_tgt).clicked() || (enter_pressed && is_tgt) {
                start_query(state, QueryRequest::Protein(CifSource::Pdbe, id.to_owned()));
            }
        } else {
            let is_tgt = enter_tgt == EnterTarget::PdbeLigand;
            if query_btn(ui, "Load PDBe", is_tgt).clicked() || (enter_pressed && is_tgt) {
                start_query(state, QueryRequest::PdbeLigand(id.to_owned()));
            }
        }

        return;
    }

    // A UniProtKB accession, e.g. `P09838`. UniProt has no structures itself, so we load the best
    // experimental one from the PDB, or AlphaFold DB's prediction on request.
    if uniprot::is_accession(inp) {
        let is_tgt = enter_tgt == EnterTarget::Uniprot;
        let button_clicked = query_btn(ui, "Load UniProt", is_tgt)
            .on_hover_text(
                "Load the best experimental structure of this protein from the PDB, ranked by \
                 sequence coverage, then resolution. Loads the AlphaFold DB prediction if there \
                 are none.",
            )
            .clicked();

        if button_clicked || (enter_pressed && is_tgt) {
            start_query(state, QueryRequest::Uniprot(inp.to_owned()));
        }

        if query_btn(ui, "Load AlphaFold", false)
            .on_hover_text("Load the predicted structure of this protein from AlphaFold DB.")
            .clicked()
        {
            start_query(
                state,
                QueryRequest::Protein(CifSource::AlphaFold, uniprot::parse_accession(inp)),
            );
        }

        return;
    }

    // PubChem CID. Don't return early here; continue to allow for other
    if let Ok(cid) = inp.parse::<u32>() {
        let is_tgt = enter_tgt == EnterTarget::PubchemCid;
        if query_btn(ui, "Load PubChem", is_tgt).clicked() || (enter_pressed && is_tgt) {
            start_query(state, QueryRequest::PubchemCid(cid));
        }

        // A bare number is also a ChEBI accession. PubChem owns Enter, being the larger database;
        // ChEBI is one click away, or unambiguous with a `chebi:` prefix.
        if query_btn(ui, "Load ChEBI", false).clicked() {
            start_query(state, QueryRequest::Chebi(cid));
        }
    }

    if is_pdb_id(inp_l) {
        // Both ident forms load: the bare 4-character one, and the 12-character `pdb_`-prefixed one
        // RCSB has moved to. `files.rcsb.org` accepts either.
        let is_tgt = enter_tgt == EnterTarget::Rcsb;
        let button_clicked = query_btn(ui, "Load RCSB", is_tgt).clicked();
        if button_clicked || (enter_pressed && is_tgt) {
            start_query(
                state,
                QueryRequest::Protein(CifSource::Rcsb, inp_l.to_owned()),
            );
            return;
        }

        // The same entry, from PDBe's mirror of the archive. RCSB owns Enter.
        if query_btn(ui, "Load PDBe", false).clicked() {
            start_query(
                state,
                QueryRequest::Protein(CifSource::Pdbe, inp_l.to_owned()),
            );
        }

        return;
    }

    if inp.len() == 3 {
        let is_tgt = enter_tgt == EnterTarget::Geostd;
        let button_clicked = query_btn(ui, "Load Geostd", is_tgt).clicked();

        if button_clicked || (enter_pressed && is_tgt) {
            start_query(state, QueryRequest::Geostd(inp_l.to_owned()));
        }

        // A chemical component from PDBe, e.g. `ATP`. These share their IDs with Geostd, which owns
        // Enter as it also provides force field parameters; PDBe covers components Geostd doesn't.
        if query_btn(ui, "Load PDBe", false)
            .on_hover_text("Load this chemical component (e.g. a ligand) from PDBe.")
            .clicked()
        {
            start_query(state, QueryRequest::PdbeLigand(inp.to_owned()));
        }
    }

    if inp.len() > 4 && inp_l.starts_with("db") {
        let is_tgt = enter_tgt == EnterTarget::DrugBank;
        let button_clicked = query_btn(ui, "Load DrugBank", is_tgt).clicked();

        if button_clicked || (enter_pressed && is_tgt) {
            start_query(state, QueryRequest::Drugbank(inp_l.to_owned()));
        }

        return;
    }

    // Recognizing SMILES is cheap enough to do while drawing the input; building the molecule
    // happens only after submission, on the worker.
    if is_smiles(inp) {
        let is_tgt = enter_tgt == EnterTarget::Smiles;
        let button_clicked = query_btn(ui, "Load from SMILES", is_tgt).clicked();
        if (enter_pressed && is_tgt) || button_clicked {
            start_query(state, QueryRequest::Smiles(inp.to_owned()));
        }
        return;
    }

    // Name searches: small molecules on PubChem, and proteins on UniProt.
    let is_prefixed_database_query = inp_l.starts_with("pdb_") || inp_l.starts_with("db");
    if inp.len() >= QUERY_ENTER_LEN_MIN && !is_prefixed_database_query {
        let is_tgt = enter_tgt == EnterTarget::PubchemSearch;
        let button_clicked = query_btn(ui, "Search PubChem", is_tgt)
            .on_hover_text(
                "Find a small molecule by name on PubChem. If it has none by this name, find a \
                 protein instead, as with Search proteins.",
            )
            .clicked();
        if button_clicked || (enter_pressed && is_tgt) {
            start_query(state, QueryRequest::PubchemSearch(inp.to_owned()));
        }

        if query_btn(ui, "Search proteins", false)
            .on_hover_text(
                "Find a protein by name on UniProt, e.g. IL-10 or Interleukin-10, preferring human \
                 ones. Loads the best experimental structure of the closest match from the PDB, \
                 ranked by sequence coverage, then resolution; or its AlphaFold DB prediction if \
                 it has none.",
            )
            .clicked()
        {
            start_query(state, QueryRequest::ProteinSearch(inp.to_owned()));
        }
    }
}
