mod connectivity;
mod energies;
mod poses;

use std::{path::PathBuf, time::Duration};

use bio_files::{BondType, Xyz, create_bonds};
use egui::{Color32, Grid, RichText, Stroke, Ui};
use egui_plot::{Line, Plot, PlotPoints};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{Bond, small::MoleculeSmall};
use na_seq::Element;

use super::{Report, Request, Until, Window};
use crate::{
    external_tools::Tool,
    file_io::FileDialog,
    quantum_chem::{KCAL_PER_HARTREE, pocket::STAGES},
    state::State,
    ui::{COLOR_ACTION, COLOR_AMBER, ROW_SPACING, util::open_dir},
};

/// Temperature for rate estimates and the pending export of a stage geometry.
pub(super) struct Controls {
    temperature: f64,
    pub(super) export: Option<(FileDialog, usize)>,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            temperature: 298.15,
            export: None,
        }
    }
}

fn stage_name(r: &Report, index: usize) -> String {
    match (index, r.points[index].as_ref().and_then(|p| p.product)) {
        (1, _) => format!("Scan #{}", r.frame.unwrap_or_default()),
        (2, _) if r.mode.is_none() => "TS candidate".into(),
        (_, Some(true)) => "Product side".into(),
        (_, Some(false)) => "Reactant side".into(),
        _ => STAGES[index].into(),
    }
}

impl Window {
    pub(super) fn results(
        &mut self,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        ui: &mut Ui,
    ) -> Option<Request> {
        let r = self.report.as_deref()?;
        let mut request = None;
        let mut load: Option<(PathBuf, poses::Structure, String)> = None;
        let mut reuse = false;
        let mut pin = false;

        ui.heading(RichText::new(&r.name).color(Color32::WHITE));
        ui.horizontal_wrapped(|ui| {
            let method = r.settings.method.label();
            let model = if r.settings.water {
                "Water"
            } else {
                "Amber QM/MM"
            };

            ui.label(format!(
                "{method} · {model} · QM charge {:+}",
                r.settings.qm_charge()
            ));
            if let Some((a, b, c)) = r.version {
                ui.label(format!("ORCA {a}.{b}.{c}"));
            }

            if ui
                .button("Open workflow folder")
                .on_hover_text(r.root.display().to_string())
                .clicked()
                && let Err(e) = open_dir(&r.root)
            {
                self.message = e.to_string();
            }
        });
        if let Some(problem) = &r.problem {
            ui.colored_label(COLOR_AMBER, format!("Inconclusive · {problem}"));
        }

        ui.collapsing("Model and energy sources", |ui| {
            ui.label(format!(
                "Reactant charge {:+}  ·  multiplicity {}",
                r.settings.ligand_charge, r.settings.multiplicity
            ));
            if let Some(q) = r.mm_charge {
                ui.label(format!(
                    "Amber partial charges on the reactants sum to {q:+.3} e"
                ));
                ui.label(format!(
                    "Movable residues   {}",
                    energies::names(r, &r.signature.movable)
                ));
                ui.label(format!(
                    "QM side chains   {}",
                    energies::names(r, &r.signature.quantum)
                ));
                ui.label("Stationary points use FINAL SINGLE POINT ENERGY (QM/MM).");
            } else {
                ui.label("Stationary points use the final ORCA energy in implicit water.");
            }

            if !r.seeded {
                ui.label("The constrained profile uses the actual relaxed scan energies.");
            }

            ui.label("Both downhill starts use the imaginary mode with opposite signs.");
        });

        ui.horizontal_wrapped(|ui| {
            if let Some(ts) = &r.points[2] {
                let label = if r.mode.is_some() {
                    "View transition state"
                } else {
                    "View TS candidate"
                };

                if ui
                    .button(RichText::new(label).color(COLOR_ACTION))
                    .on_hover_text("Add copies and focus on the ligands. The TS view retains the reactant bonds.")
                    .clicked()
                {
                    load = Some((ts.xyz.clone(), poses::Structure::Stage(2), stage_name(r, 2)));
                }
                if ui
                    .button("Save TS project…")
                    .on_hover_text("Save a separate .mcproj for File > Open. Keep the workflow folder for energies and raw runs.")
                    .clicked()
                {
                    self.results.export = Some((poses::export_dialog(&stage_name(r, 2)), 2));
                }

                if ui.button("Vibrations").clicked() {
                    state.ui.view_vibrations(ts.dir.join("input.out"));
                }
                if r.ends().is_some()
                    && ui.button(RichText::new("Reaction profile").color(COLOR_ACTION)).clicked()
                {
                    state.ui.view_reaction(self.report.as_ref().unwrap().clone());
                }
            }
            if let Some(f) = r.frequency {
                ui.label(format!("Imaginary frequency   {:.2}i cm^-1", -f))
                    .on_hover_text("The single imaginary mode follows the selected bond changes.");
                ui.checkbox(&mut self.animate, "Animate ligand mode");
            }
        });
        if self.animate && r.frequency.is_some() {
            mode(ui, r, &mut self.rotation);
        }

        ui.add_space(ROW_SPACING);
        energies::show(
            r,
            self.reference.as_deref(),
            &mut self.results.temperature,
            ui,
        );

        ui.horizontal_wrapped(|ui| {
            let same = self.reference.as_ref().is_some_and(|b| b.root == r.root);
            pin = ui
                .add_enabled(
                    !same && r.barrier().is_some(),
                    egui::Button::new("Use as reference"),
                )
                .on_hover_text(
                    "Keep this result for comparison, then open or run another workflow.",
                )
                .clicked();
            reuse = ui
                .button("Reuse reaction on scene")
                .on_hover_text(
                    "Apply these bond changes and regions in setup. Check the protein and charges.",
                )
                .clicked();
            if r.next < 5 && r.problem.is_none() {
                if ui
                    .button(RichText::new("Continue to end").color(COLOR_ACTION))
                    .clicked()
                {
                    request = Some(Request::Continue {
                        root: r.root.clone(),
                        until: Until::End,
                        retry: None,
                        frame: None,
                    });
                }

                if ui
                    .button(RichText::new("Run next job").color(COLOR_ACTION))
                    .clicked()
                {
                    request = Some(Request::Continue {
                        root: r.root.clone(),
                        until: Until::Next,
                        retry: None,
                        frame: None,
                    });
                }
            }
        });
        if r.problem.is_some()
            && r.next < 5
            && ui
                .button(format!("Retry {} and continue", STAGES[r.next]))
                .clicked()
        {
            request = Some(Request::Continue {
                root: r.root.clone(),
                until: Until::End,
                retry: Some(r.next),
                frame: None,
            });
        }

        let zero = r
            .ends()
            .map(|(a, _)| a)
            .or(r.points[0].as_ref())
            .map_or(0., |a| a.energy);

        if !r.energies.is_empty() {
            ui.add_space(ROW_SPACING);
            ui.horizontal_wrapped(|ui| {
                ui.strong("Constrained scan");
                if let Some(dir) = &r.scan_dir {
                    if ui.button("Inspect scan").clicked() {
                        state.ui.browse_orca(Some(dir.join("input.relaxscanact.dat")));
                    }

                    if r.pairs.len() == 2 && ui.button("Set up 2D scan…")
                        .on_hover_text("Prepare an 11 × 11 grid in Single calculation. The ranges include both checked endpoints with 0.1 Å padding when available.")
                        .clicked()
                    {
                        match state.ui.tool_windows.quantum_chem().prepare_grid(r) {
                            Ok(()) => self.visible = false,
                            Err(e) => self.message = e,
                        }
                    }
                }
            });
            if r.mode.is_some() {
                ui.weak("The scan uses constrained geometries. The horizontal line marks the optimized transition state energy.");
            }
            let profile = PlotPoints::from_iter(
                r.energies
                    .iter()
                    .enumerate()
                    .map(|(i, v)| [(i + 1) as f64, (v - zero) * KCAL_PER_HARTREE]),
            );
            Plot::new(("pocket_energies", &r.root))
                .height(148.)
                .include_y(0.)
                .x_axis_label("Constrained scan frame")
                .y_axis_label("kcal/mol")
                .show(ui, |plot| {
                    plot.line(Line::new("Scan", profile));
                    plot.vline(
                        egui_plot::VLine::new("Selected frame", self.frame as f64)
                            .color(COLOR_ACTION),
                    );
                    if let Some(ts) = &r.points[2]
                        && r.mode.is_some()
                    {
                        plot.hline(
                            egui_plot::HLine::new(
                                "Optimized TS",
                                (ts.energy - zero) * KCAL_PER_HARTREE,
                            )
                            .color(COLOR_AMBER),
                        );
                    }
                });
            ui.horizontal_wrapped(|ui| {
                ui.add(egui::Slider::new(&mut self.frame, 1..=r.energies.len()).text("Frame"));
                ui.label(format!(
                    "{:+.2} kcal/mol",
                    (r.energies[self.frame - 1] - zero) * KCAL_PER_HARTREE
                ));
                if let Some(dir) = &r.scan_dir
                    && ui.button("View frame").clicked()
                {
                    load = Some((
                        dir.join(format!("input.{:03}.xyz", self.frame)),
                        poses::Structure::Frame(self.frame),
                        format!("Scan #{}", self.frame),
                    ));
                }

                if r.scan_dir.is_some()
                    && self.frame > 1
                    && self.frame < r.energies.len()
                    && ui.button("Refine from frame")
                        .on_hover_text("Run a new transition state search and both downhill calculations from this scan frame.")
                        .clicked()
                {
                    request = Some(Request::Continue {
                        root: r.root.clone(),
                        until: Until::End,
                        retry: Some(2),
                        frame: Some(self.frame),
                    });
                }
            });
        } else if r.seeded {
            ui.label("Supplied transition-state guess");
            if r.next >= 2
                && ui
                    .button("Try a fresh scan from relaxation")
                    .on_hover_text(
                        "Keep the relaxed complex. Replace the guess and rerun its dependent jobs.",
                    )
                    .clicked()
            {
                request = Some(Request::Continue {
                    root: r.root.clone(),
                    until: Until::End,
                    retry: Some(1),
                    frame: None,
                });
            }
        }

        connectivity::show(ui, r, &mut self.frame);

        ui.add_space(ROW_SPACING);
        ui.strong("Structures and ORCA calculations");
        if r.ends().is_some() {
            ui.weak("Energies are relative to the recovered reactant. Both endpoints passed the connectivity checks. Verify bond orders and stereochemistry.");
        } else {
            ui.weak("Provisional energies relative to the relaxed reactants. Endpoint checks are incomplete.");
        }

        let labels = r
            .settings
            .changes
            .iter()
            .zip(&r.pairs)
            .map(|(c, &pair)| {
                let action = if c.forming { "Form" } else { "Break" };

                format!("{action} {}", r.pair_label(pair))
            })
            .collect::<Vec<_>>();
        ui.label(format!("Scan distances in Å   {}", labels.join("   /   ")));
        Grid::new("pocket_stations").striped(true).show(ui, |ui| {
            ui.strong("Stage");
            ui.strong("kcal/mol");
            ui.strong("Distances");
            ui.strong("Structure");
            ui.strong("ORCA");
            ui.end_row();
            for (i, entry) in r.points.iter().enumerate() {
                let Some(point) = entry else {
                    continue;
                };

                let name = stage_name(r, i);
                ui.label(&name);
                ui.label(format!("{:+.2}", (point.energy - zero) * KCAL_PER_HARTREE))
                    .on_hover_text(format!("{:.12} Eh", point.energy));
                ui.label(
                    point
                        .distances
                        .iter()
                        .map(|v| format!("{v:.3}"))
                        .collect::<Vec<_>>()
                        .join(" / "),
                );
                ui.horizontal(|ui| {
                    if ui
                        .small_button("View")
                        .on_hover_text(
                            "Add copies and focus on this geometry. Check inferred bond orders.",
                        )
                        .clicked()
                    {
                        load = Some((point.xyz.clone(), poses::Structure::Stage(i), name.clone()));
                    }
                    if ui
                        .small_button("Save project…")
                        .on_hover_text("Save just this structure as a separate Molchanica project.")
                        .clicked()
                    {
                        self.results.export = Some((poses::export_dialog(&name), i));
                    }
                });

                ui.horizontal(|ui| {
                    if ui
                        .small_button("Inspect")
                        .on_hover_text("Inspect or fork this job in Single calculation.")
                        .clicked()
                    {
                        state
                            .ui
                            .tool_windows
                            .quantum_chem()
                            .load_saved_run(point.dir.clone(), Tool::Orca);
                        self.visible = false;
                    }

                    if ui.small_button("Browse .out").clicked() {
                        state.ui.browse_orca(Some(point.dir.join("input.out")));
                    }

                    if ui
                        .small_button("Open run folder")
                        .on_hover_text(point.dir.display().to_string())
                        .clicked()
                        && let Err(e) = open_dir(&point.dir)
                    {
                        self.message = e.to_string();
                    }
                });
                ui.end_row();
            }
        });

        ui.collapsing("Recalculate stages", |ui| {
            ui.label("Rerun a calculation and its dependent stages. Earlier folders are retained.");
            ui.horizontal_wrapped(|ui| {
                for (i, entry) in r.points.iter().enumerate() {
                    if entry.is_some() && ui.button(format!("Rerun {}", stage_name(r, i))).clicked()
                    {
                        request = Some(Request::Continue {
                            root: r.root.clone(),
                            until: Until::End,
                            retry: Some(i),
                            frame: r.frame,
                        });
                    }
                }
            });
        });

        if let Some((path, structure, label)) = load {
            self.message = match poses::view(state, scene, updates, r, &path, structure, &label) {
                Ok(()) => {
                    format!(
                        "Added {label} copies. Fragments may be renumbered. Check bond orders before reuse."
                    )
                }
                Err(e) => e.to_string(),
            };
        }

        if let Some((dialog, index)) = &mut self.results.export {
            dialog.update(ui.ctx());
            if let Some(path) = dialog.take_picked() {
                self.message = match poses::save(scene, r, *index, &stage_name(r, *index), &path) {
                    Ok(()) => format!(
                        "Saved {}. Use File > Open to view the project.",
                        path.display()
                    ),
                    Err(e) => format!("Could not save project. {e}"),
                };
                self.results.export = None;
            } else if !dialog.is_open() {
                self.results.export = None;
            }
        }

        if pin {
            self.reference = self.report.clone();
            self.use_reference = false;
        }

        if reuse {
            let mut settings = r.settings.clone();
            let mut changed_qm = false;
            if !settings.water
                && let Some(i) = state.peptide_for_tools_i()
            {
                self.protein = i;
                let p = &state.peptides[i];
                let ids = super::hetero::indices(p, &settings).collect::<Vec<_>>();
                let list = crate::quantum_chem::pocket::residues(p, &ids, &[]);
                changed_qm = settings.quantum.iter().any(|key| {
                    list.iter().find(|res| &res.key == key).map(|res| &res.name)
                        != r.signature.residue_names.get(key)
                });
            }

            if changed_qm {
                settings.shell = crate::quantum_chem::pocket::Shell::Manual;
                settings.include = r.signature.movable.iter().cloned().collect();
                settings.exclude.clear();
            }

            self.use_scene();
            self.changes = settings.changes.drain(..).map(Into::into).collect();
            self.changes.extend(
                settings
                    .connectivity
                    .drain(..)
                    .map(super::ChangeDraft::from),
            );
            self.settings = settings;
            self.manual_electronic = super::ManualFields {
                reactants: true,
                qm: !changed_qm,
                spin: true,
            };
        }

        request
    }
}

// Keep the mapped graph even when the XYZ reader cannot assign a bond order.
fn connected_molecules(xyz: Xyz, edges: &[[usize; 2]], prefix: &str) -> Vec<MoleculeSmall> {
    let count = xyz.atoms.len();
    let mut groups: Vec<_> = (0..count).collect();
    for &[a, b] in edges {
        let (old, new) = (groups[b], groups[a]);
        for id in &mut groups {
            if *id == old {
                *id = new;
            }
        }
    }

    let mut parts = std::collections::BTreeMap::<usize, Vec<_>>::new();
    let mut local = Vec::new();
    for (&id, mut atom) in groups.iter().zip(xyz.atoms) {
        let part = parts.entry(id).or_default();
        local.push(part.len());
        atom.serial_number = part.len() as u32 + 1;
        part.push(atom);
    }

    let mut products = Vec::new();
    for (id, atoms) in parts {
        let inferred = create_bonds(&atoms);
        let mut bonds = Vec::new();
        for &[i, j] in edges.iter().filter(|e| groups[e[0]] == id) {
            let (a, b) = (local[i], local[j]);
            let (sn_a, sn_b) = (atoms[a].serial_number, atoms[b].serial_number);
            let kind = inferred
                .iter()
                .find(|bond| {
                    let pair = (bond.atom_0_sn, bond.atom_1_sn);

                    pair == (sn_a, sn_b) || pair == (sn_b, sn_a)
                })
                .map_or(BondType::Unknown, |bond| bond.bond_type);
            let mut bond = Bond::new_basic(sn_a, sn_b, kind);
            bond.atom_0 = a;
            bond.atom_1 = b;
            bonds.push(bond);
        }

        let name = format!("{prefix} {} (ORCA)", products.len() + 1);
        let mut product = MoleculeSmall::new(
            name.clone(),
            atoms.iter().map(Into::into).collect(),
            bonds,
            Default::default(),
            None,
        );
        product.common.name = Some(name);
        products.push(product);
    }

    products
}

fn mode(ui: &mut Ui, r: &Report, rotation: &mut f32) {
    let Some([a, b]) = &r.mode else {
        return;
    };

    let start = a.len() - r.signature.ligands.iter().map(Vec::len).sum::<usize>();
    let phase = (ui.input(|i| i.time) * 4.).sin() * 2.;
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 184.), egui::Sense::drag());
    *rotation += response.drag_delta().x * 0.015;
    let (sin, cos) = rotation.sin_cos();
    let center = (a[start].1 + b[start].1) * 0.5;
    let mut bounds = egui::Rect::NOTHING;
    let coords: Vec<_> = (start..a.len())
        .map(|i| {
            let midpoint = (b[i].1 + a[i].1) * 0.5 - center;
            let project = |v: lin_alg::f64::Vec3| {
                egui::vec2(v.x as f32 * cos + v.z as f32 * sin, -v.y as f32)
            };

            let motion = project(b[i].1 - a[i].1);
            let p = project(midpoint);
            bounds.extend_with((p + motion * 2.).to_pos2());
            bounds.extend_with((p - motion * 2.).to_pos2());

            p + motion * phase as f32
        })
        .collect();

    let scale = ((rect.width() - 36.) / bounds.width().max(1.)).min(146. / bounds.height().max(1.));
    let pt = |i: usize| rect.center() + (coords[i] - bounds.center().to_vec2()) * scale;
    let draw = ui.painter_at(rect);
    for &[i, j] in &r.signature.bonds {
        draw.line_segment(
            [pt(i), pt(j)],
            Stroke::new(1.5, ui.visuals().weak_text_color()),
        );
    }

    for &[i, j] in &r.pairs {
        draw.line_segment(
            [pt(i - start), pt(j - start)],
            Stroke::new(2.5, COLOR_AMBER),
        );
    }

    for (i, (el, _)) in a[start..].iter().enumerate() {
        let color = match el {
            Element::Oxygen => Color32::LIGHT_RED,
            Element::Nitrogen => Color32::LIGHT_BLUE,
            _ => ui.visuals().text_color(),
        };
        draw.circle_filled(
            pt(i),
            if *el == Element::Hydrogen { 2.5 } else { 4.5 },
            color,
        );
    }

    ui.weak("Drag to rotate · highlighted pairs · amplified mode");
    ui.ctx().request_repaint_after(Duration::from_millis(33));
}
