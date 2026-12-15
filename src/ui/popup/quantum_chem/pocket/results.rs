use std::{io, path::Path, time::Duration};

use bio_files::{BondType, Xyz, create_bonds};
use egui::{Color32, Grid, Stroke, Ui};
use egui_plot::{Line, Plot, PlotPoints};
use graphics::{EngineUpdates, Scene};
use mol_defs::molecules::{Bond, small::MoleculeSmall};
use na_seq::Element;

use super::{Report, Request, Until, Window};
use crate::{
    external_tools::Tool,
    quantum_chem::{KCAL_PER_HARTREE, orca::qmmm, pocket::STAGES},
    state::State,
    ui::{COLOR_AMBER, util::open_dir},
};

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
        let mut load = None;
        let mut reuse = false;
        let mut pin = false;
        ui.heading(&r.name);
        ui.horizontal_wrapped(|ui| {
            let method = if r.settings.dft {
                "r²SCAN-3c"
            } else {
                "GFN2-xTB"
            };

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
                .button("Folder")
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

        if r.corrected > 0 {
            ui.weak(format!(
                "Used ORCA totals for {} conflicting cached energies. The archive is unchanged.",
                r.corrected
            ));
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
                    r.signature.movable.join(", ")
                ));
                ui.label(format!(
                    "QM side chains   {}",
                    r.signature.quantum.join(", ")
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
        let zero = r
            .ends()
            .map(|(a, _)| a)
            .or(r.points[0].as_ref())
            .map_or(0., |a| a.energy);
        if let Some(barrier) = r.barrier()
            && let Some((a, b)) = r.ends()
        {
            ui.strong(format!(
                "ΔE‡ {barrier:+.2} kcal/mol    ·    ΔE reaction {:+.2} kcal/mol",
                (b.energy - a.energy) * KCAL_PER_HARTREE
            ));
            ui.label("Both downhill endpoints match the selected distance changes. Zero is the recovered reactant.");
            ui.weak("Potential energies for one path. Bond orders, stereochemistry and turnover are unverified.");
            if let Some(base) = &self.reference {
                match r.comparison(base) {
                    Ok(delta) => {
                        ui.label(format!(
                            "Reference ΔE‡ {:+.2}    ·    ΔΔE‡ {delta:+.2} kcal/mol (positive = higher)",
                            base.barrier().unwrap()
                        ));
                        if r.settings.water != base.settings.water {
                            ui.weak(
                                "Check association and protonation in water and in the pocket.",
                            );
                        } else if r.settings.charge != base.settings.charge {
                            ui.colored_label(
                                COLOR_AMBER,
                                "QM charge changed. Review the substitution and protonation.",
                            );
                        }
                    }
                    Err(e) => {
                        ui.colored_label(COLOR_AMBER, e.to_string());
                    }
                }
            }
        } else if r.points[0].is_some() {
            ui.weak(
                "Provisional energies relative to the relaxed complex. No checked barrier yet.",
            );
        }

        ui.horizontal_wrapped(|ui| {
            reuse = ui.button("Reuse reaction on scene").clicked();
            pin = ui
                .add_enabled(r.barrier().is_some(), egui::Button::new("Use as reference"))
                .clicked();
            if !r.archived && r.next < 5 && r.problem.is_none() {
                if ui.button("Continue to end").clicked() {
                    request = Some(Request::Continue {
                        root: r.root.clone(),
                        until: Until::End,
                        retry: None,
                        frame: None,
                    });
                }

                if ui.button("Run next job").clicked() {
                    request = Some(Request::Continue {
                        root: r.root.clone(),
                        until: Until::Next,
                        retry: None,
                        frame: None,
                    });
                }
            }
        });
        if !r.archived
            && r.problem.is_some()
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

        if !r.energies.is_empty() {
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
                    if let Some(ts) = &r.points[2] {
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
                    load = Some((dir.join(format!("input.{:03}.xyz", self.frame)), false));
                }

                if !r.archived
                    && r.scan_dir.is_some()
                    && self.frame > 1
                    && self.frame < r.energies.len()
                    && ui.button("Refine from frame").clicked()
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

        let labels = r
            .settings
            .changes
            .iter()
            .map(|c| {
                let [a, b] = c
                    .pair
                    .map(|site| format!("{}·{}", site.ligand + 1, site.serial));

                format!("{} {a}–{b}", if c.forming { "Form" } else { "Break" })
            })
            .collect::<Vec<_>>();
        ui.label(format!("Distances in Å   {}", labels.join("   /   ")));
        Grid::new("pocket_stations").striped(true).show(ui, |ui| {
            ui.strong("Stage");
            ui.strong("kcal/mol");
            ui.strong("Distances");
            ui.end_row();
            for (i, entry) in r.points.iter().enumerate() {
                let Some(point) = entry else {
                    continue;
                };

                let name = match (i, point.product) {
                    (1, _) => format!("Scan #{}", r.frame.unwrap_or_default()),
                    (_, Some(true)) => "Product side".into(),
                    (_, Some(false)) => "Reactant side".into(),
                    _ => STAGES[i].into(),
                };

                ui.label(name);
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
                if ui
                    .small_button("View")
                    .on_hover_text(
                        "Open copies. Product bonds follow the selected changes. Check inferred orders.",
                    )
                    .clicked()
                {
                    load = Some((point.xyz.clone(), point.product == Some(true)));
                }

                if ui
                    .small_button("ORCA")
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

                if !r.archived
                    && ui
                        .small_button("Rerun")
                        .on_hover_text(
                            "Recompute this job and its dependents. Old directories are retained.",
                        )
                        .clicked()
                {
                    request = Some(Request::Continue {
                        root: r.root.clone(),
                        until: Until::End,
                        retry: Some(i),
                        frame: r.frame,
                    });
                }

                ui.end_row();
            }
        });

        if let Some(f) = r.frequency {
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("Imaginary frequency   {:.2}i cm⁻¹", -f));
                ui.checkbox(&mut self.animate, "Animate ligand mode");
            });
            if self.animate {
                mode(ui, r, &mut self.rotation);
            }
        }

        if let Some((path, product)) = load {
            self.message = match open_pose(state, scene, updates, r, &path, product) {
                Ok(()) => "Opened copies in the scene. Check bond orders before reuse.".into(),
                Err(e) => e.to_string(),
            };
        }

        if pin || reuse {
            self.settings = r.settings.clone();
            self.seed = None;
            self.use_reference = false;
            if pin {
                self.reference = self.report.take();
            }

            self.use_scene();
        }

        request
    }
}

fn open_pose(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    r: &Report,
    path: &Path,
    product: bool,
) -> io::Result<()> {
    let mut sources = qmmm::load_from(
        state,
        path,
        &r.source_dir(),
        qmmm::Templates::Saved(r.signature.ligands.len() + usize::from(!r.settings.water)),
    )?;
    let mut products = Vec::new();
    if product {
        let mut xyz = Xyz::load(path)?;
        let count = r.signature.ligands.iter().map(Vec::len).sum::<usize>();
        let start = xyz
            .atoms
            .len()
            .checked_sub(count)
            .ok_or_else(|| io::Error::other("Missing ligand atoms."))?;
        xyz.atoms.drain(..start);
        let mut edges = r.signature.bonds.clone();
        for (&[a, b], c) in r.pairs.iter().zip(&r.settings.changes) {
            let edge = [a - start, b - start];
            if c.forming {
                edges.push(edge);
            } else {
                edges.retain(|p| *p != edge);
            }
        }

        products = product_molecules(xyz, &edges);
        sources.truncate(usize::from(!r.settings.water));
    }

    for src in sources {
        if let Some(params) = src.parameters {
            state
                .mol_specific_params
                .entry(src.molecule.common().ident.clone())
                .or_insert(params);
        }
        state.load_qc_molecule(src.molecule, scene, updates);
    }

    for mol in products {
        state.load_exact_ligand(mol, scene, updates);
    }

    Ok(())
}

// Keep the mapped graph even when the XYZ reader cannot assign a bond order.
pub(super) fn product_molecules(xyz: Xyz, edges: &[[usize; 2]]) -> Vec<MoleculeSmall> {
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

        let name = format!("Product {} (ORCA)", products.len() + 1);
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
