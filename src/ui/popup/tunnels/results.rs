use std::collections::BTreeSet;

use egui::{Color32, Context, RichText, Ui};
use egui_plot::{Line, Plot, Points, VLine};
use graphics::{EngineUpdates, FWD_VEC, Scene};
use lin_alg::f32::Vec3;
use mol_defs::molecules::{MolType, peptide::MoleculePeptide};

use super::{
    Analysis,
    display::{Style, THROAT, View, color},
};
use crate::{
    annotations::Slab,
    cam,
    caver::{Tunnel, profiles, track::Frame},
    file_io::FileDialog,
    render::set_flashlight,
    selection::{MoleculeAtoms, Selection, expression},
    state::State,
    ui::{COLOR_AMBER, misc::opacity_slider},
    util::RedrawFlags,
};

pub(super) fn residue_label(mol: &MoleculePeptide, i: usize) -> String {
    let Some(res) = mol.residues.get(i) else {
        return "Choose residue".into();
    };

    let chain = res
        .atoms
        .first()
        .and_then(|&j| mol.common.atoms.get(j))
        .and_then(|a| a.chain)
        .and_then(|c| mol.chains.get(c))
        .map_or("?", |c| c.id.as_str());

    format!(
        "{chain} {}{}",
        expression::residue_name(res),
        res.serial_number
    )
}

fn residues(mol: &MoleculePeptide, atoms: &[usize]) -> BTreeSet<usize> {
    atoms
        .iter()
        .filter_map(|&i| mol.common.atoms[i].residue)
        .filter(|&r| r < mol.residues.len())
        .collect()
}

fn contacts(
    ui: &mut Ui,
    state: &mut State,
    redraw: &mut RedrawFlags,
    protein: usize,
    path: &Tunnel,
    view: &View,
) {
    let mol = &state.peptides[protein];
    let lining: BTreeSet<_> = path
        .samples
        .iter()
        .flat_map(|s| residues(mol, &s.contacts))
        .collect();
    let throat = residues(mol, &path.samples[path.throat].contacts);
    let current = view
        .hover
        .or(view.pin)
        .map(|j| residues(mol, &path.samples[j].contacts))
        .unwrap_or_default();
    let mut select = None;
    ui.horizontal_wrapped(|ui| {
        ui.label("Select residues");
        if ui
            .add_enabled(
                !lining.is_empty(),
                egui::Button::new(format!("Lining ({})", lining.len())),
            )
            .on_hover_text("Residues within 1 Å of a profile sphere.")
            .clicked()
        {
            select = Some(lining.clone());
        }
        if ui
            .add_enabled(
                !throat.is_empty(),
                egui::Button::new(
                    RichText::new(format!("Bottleneck ({})", throat.len())).color(THROAT),
                ),
            )
            .clicked()
        {
            select = Some(throat.clone());
        }
        if !current.is_empty() && ui.button("At cursor").clicked() {
            select = Some(current.clone());
        }
    });

    egui::ScrollArea::vertical()
        .id_salt("tunnel_residues")
        .max_height(82.)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for &r in &lining {
                    let mut label = RichText::new(residue_label(mol, r));
                    if throat.contains(&r) {
                        label = label.color(THROAT);
                    }
                    if current.contains(&r) {
                        label = label.underline().strong();
                    }
                    if ui.small_button(label).clicked() {
                        select = Some(BTreeSet::from([r]));
                    }
                }
            });
        });

    if let Some(selected) = select {
        let atoms = selected
            .iter()
            .flat_map(|&i| mol.residues[i].atoms.iter().copied())
            .collect();
        state.ui.selection = Selection::Atoms(vec![MoleculeAtoms {
            mol_type: MolType::Peptide,
            mol_i: protein,
            atoms,
        }]);
        redraw.set_all();
    }
}

fn profile(ui: &mut Ui, path: &Tunnel, view: &mut View, frame: Option<&Frame>) {
    let points: Vec<_> = path
        .samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let ball = frame.map_or(s.ball, |f| f.balls[i]);

            [s.distance as f64, ball.radius as f64]
        })
        .collect();

    Plot::new("tunnel_profile")
        .height(160.)
        .reset()
        .allow_zoom(false)
        .allow_drag(false)
        .allow_scroll(false)
        .include_y(0.)
        .x_axis_label("Distance along tunnel (Å)")
        .y_axis_label("Radius (Å)")
        .show(ui, |plot| {
            plot.line(
                Line::new("Clearance", points.clone())
                    .width(2.)
                    .color(color(view.active)),
            );
            let min = frame.map_or(points[path.throat], |f| {
                [f.distance as f64, f.throat.radius as f64]
            });
            plot.points(
                Points::new("Bottleneck", vec![min])
                    .color(THROAT)
                    .radius(4.),
            );

            if plot.response().hovered()
                && let Some(p) = plot.pointer_coordinate()
            {
                let nearest = points
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| (a[0] - p.x).abs().total_cmp(&(b[0] - p.x).abs()))
                    .map(|(i, _)| i);
                view.hover = nearest;
                if plot.response().clicked() {
                    view.pin = nearest;
                }
            }
            if let Some(i) = view.hover.or(view.pin) {
                plot.vline(VLine::new("Position", points[i][0]).color(Color32::WHITE));
                plot.points(
                    Points::new("Sample", vec![points[i]])
                        .radius(4.)
                        .color(Color32::WHITE),
                );
            }
        });
    ui.horizontal_wrapped(|ui| {
        if let Some(i) = view.hover.or(view.pin) {
            let [d, r] = points[i];
            ui.label(format!("{d:.2} Å along tunnel · radius {r:.2} Å"));
        } else {
            ui.weak("Hover to inspect the tunnel in 3D. Click to pin a position.");
        }
        if view.pin.is_some() && ui.small_button("Unpin").clicked() {
            view.pin = None;
        }
    });
}

fn focus(
    state: &mut State,
    scene: &mut Scene,
    updates: &mut EngineUpdates,
    center: Vec3,
    radius: f32,
) {
    let distance = cam::frame_dist(&scene.camera, radius);
    scene.camera.position = center - scene.camera.orientation.rotate_vec(FWD_VEC) * distance;
    if let Some(pivot) = scene.input_settings.control_scheme.orbit_center_mut() {
        *pivot = center;
    }
    state.volatile.orbit_center = None;
    cam::set_fog(state, &mut scene.camera);
    set_flashlight(scene);
    updates.camera = true;
    updates.lighting = true;
    state.ui.cam_snapshot = None;
}

impl Analysis {
    pub(super) fn poll(&mut self, state: &State, ctx: &Context, error: &mut String) {
        self.export.update(ctx);
        if let Some(path) = self.export.take_picked() {
            let mut bytes = Vec::new();
            if let Err(e) =
                profiles::write(&mut bytes, &self.paths).and_then(|_| std::fs::write(path, bytes))
            {
                *error = e.to_string();
            } else {
                error.clear();
            }
        }

        self.trajectory.poll(state, ctx);
    }

    fn list(&mut self, view: &mut View, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.strong(&self.origin);
            if ui
                .small_button("Save CSV…")
                .on_hover_text("Save all reference profiles in Å.")
                .clicked()
            {
                self.export = FileDialog::new().add_save_extension("CSV", "csv");
                self.export.save_file("tunnel_profiles.csv");
            }
        });
        egui::Grid::new("tunnel_list").striped(true).show(ui, |ui| {
            for label in ["Show", "Path", "Length", "Bottleneck", "At", ""] {
                ui.strong(label);
            }
            ui.end_row();

            for (i, p) in self.paths.iter().enumerate() {
                ui.checkbox(&mut view.visible[i], "");
                let choose = ui
                    .selectable_label(
                        view.active == i,
                        RichText::new(&p.name).color(color(i)).strong(),
                    )
                    .clicked();
                ui.label(format!("{:.1} Å", p.length()));
                ui.label(format!("{:.2} Å", p.bottleneck()));
                ui.label(format!("{:.1} Å", p.samples[p.throat].distance));
                let solo = ui.small_button("Solo").clicked();
                if choose || solo {
                    if solo {
                        view.visible.fill(false);
                    }
                    view.visible[i] = true;
                    view.active = i;
                    view.pin = None;
                    view.hover = None;
                }
                ui.end_row();
            }
        });

        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Show all").clicked() {
                view.visible.fill(true);
            }
            ui.selectable_value(&mut view.style, Style::Surface, "Surface")
                .on_hover_text("Envelope of the profile spheres.");
            ui.selectable_value(&mut view.style, Style::Wall, "Wall")
                .on_hover_text(
                    "Estimate the wall by expanding up to 1.6 Å and clipping at atomic surfaces.",
                );
            ui.selectable_value(&mut view.style, Style::Spheres, "Spheres");
            ui.selectable_value(&mut view.style, Style::Line, "Line");
            if view.style != Style::Line && self.paths.len() > 1 {
                ui.checkbox(&mut view.all_surfaces, "All surfaces")
                    .on_hover_text("Show the other paths as surfaces too.");
            }
        });
        ui.horizontal_wrapped(|ui| {
            if view.style != Style::Line {
                opacity_slider(ui, &mut view.opacity);
                ui.checkbox(&mut view.axis, "Axis");
            }
            ui.checkbox(&mut view.bottleneck, "Bottleneck");
            ui.checkbox(&mut view.lining, "Lining atoms");
        });

        for (i, surface) in self.surfaces.iter().enumerate() {
            if !view.visible[i]
                || (!view.all_surfaces && i != view.active)
                || !matches!(view.style, Style::Surface | Style::Wall)
            {
                continue;
            }
            let message = match surface {
                Err(e) => e.as_str(),
                Ok(pair) if view.style == Style::Wall && pair.wall.is_none() => {
                    "Wall disconnected."
                }
                _ => continue,
            };
            ui.colored_label(
                COLOR_AMBER,
                format!("{message} Showing spheres for {}.", self.paths[i].name),
            );
        }
    }

    pub(super) fn show(
        &mut self,
        view: &mut View,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
        redraw: &mut RedrawFlags,
        ui: &mut Ui,
    ) {
        self.list(view, ui);

        let path = &self.paths[view.active];
        let frame = self.trajectory.current(state, view.active);
        let md = state.volatile.md_local.draw_md_mols;
        let throat = frame.map_or(path.samples[path.throat].ball, |f| f.throat);

        ui.horizontal_wrapped(|ui| {
            ui.strong(&path.name);
            if md && frame.is_none() {
                ui.weak("Reference profile · track this path for an MD overlay");
            } else {
                if ui.button("Frame path").clicked() {
                    let center = frame.map_or(path.samples[0].ball.center, |f| f.balls[0].center);
                    let end = frame.map_or(path.samples.last().unwrap().ball.center, |f| {
                        f.balls.last().unwrap().center
                    });
                    focus(
                        state,
                        scene,
                        updates,
                        (center + end) * 0.5,
                        path.length() * 0.5 + 5.,
                    );
                }
                if ui.button("Focus bottleneck").clicked() {
                    focus(state, scene, updates, throat.center, throat.radius + 5.);
                }

                let slab = &mut state.to_save.inspection.slab;
                if ui
                    .button("Slice")
                    .on_hover_text("Set the camera slab at the pinned point or bottleneck.")
                    .clicked()
                {
                    let ball = view.pin.map_or(throat, |i| {
                        frame.map_or(path.samples[i].ball, |f| f.balls[i])
                    });

                    *slab = Some(Slab {
                        enabled: true,
                        anchor: ball.center.into(),
                        offset: 0.,
                        thickness: 2. * ball.radius + 5.,
                    });
                    state.to_save.save_flag = true;
                }
                if let Some(slab) = slab
                    && slab.enabled
                    && ui.small_button("Clip off").clicked()
                {
                    slab.enabled = false;
                    state.to_save.save_flag = true;
                }
            }
        });
        profile(ui, path, view, frame);
        if !md {
            contacts(ui, state, redraw, self.protein, path, view);
        }

        self.trajectory.show(
            state,
            scene,
            updates,
            ui,
            self.protein,
            self.settings,
            view.active,
            path,
        );
    }
}
