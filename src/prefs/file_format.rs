//! Local settings. Each packet can be discarded independently.

use std::{collections::HashMap, fs::File, io, path::Path};

use graphics::AmbientOcclusion;
use mol_defs::sfc_mesh::MeshColoring;
use serde::{Deserialize, Serialize};

use super::{DepthMode, MdPrefs, ToSave, UiPrefs};
use crate::{
    drawing::representations::Representation,
    external_tools::Tool,
    inspection::Inspection,
    packets::{self, PREFS, Packet, Reader, Tag, Writer},
    selection::{Selection, expression::NamedSelection},
    state::{LABEL_MAX_DIST_MAX, LABEL_MAX_DIST_MIN, LabelSizes},
};

const MAX_BYTES: u64 = 256 << 20;

const PER_MOL: Tag = Tag(0, 1);
const HISTORY: Tag = Tag(1, 1);
const SCHEME: Tag = Tag(2, 1);
const GRAPHICS: Tag = Tag(3, 1);
const CONTROLS: Tag = Tag(4, 1);
const MD: Tag = Tag(5, 1);
const UI: Tag = Tag(6, 1);
const PUBCHEM: Tag = Tag(7, 1);
const LIPID: Tag = Tag(8, 1);
const NUCLEIC: Tag = Tag(9, 1);
const MISC: Tag = Tag(10, 1);
const LAYERS: Tag = Tag(11, 1);
const INSPECTION: Tag = Tag(12, 1);
const MACROS: Tag = Tag(13, 1);
const RECENT_MD: Tag = Tag(14, 1);
const REMOTE: Tag = Tag(15, 1);
const THREADS: Tag = Tag(16, 1);
const EXECUTABLES: Tag = Tag(17, 1);
#[cfg(windows)]
const WSL: Tag = Tag(18, 1);
const MD_CONFIG: Tag = Tag(19, 1);

#[derive(Serialize, Deserialize)]
#[serde(remote = "AmbientOcclusion")]
pub(super) enum Ao {
    None,
    Ssao,
    Gtao,
}

pub(super) fn transient(selection: &Selection) -> bool {
    matches!(
        selection,
        Selection::Atoms(_) | Selection::ResiduesNucleicAcid(_)
    )
}

#[derive(Serialize, Deserialize)]
struct Misc {
    sa_surface_precision: f32,
    ph: f32,
    mesh_coloring: MeshColoring,
    depth_mode: DepthMode,
    manual_depth: (u16, u16),
    reaction_diagram_scale: f32,
    synthesis_show_safety: bool,
    quantum_backend: Option<Tool>,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "Invalid setting")
}

impl ToSave {
    pub fn save(&self, path: &Path) -> io::Result<()> {
        packets::atomic_save(path, |file| {
            let mut out = Writer::new(file, PREFS, MAX_BYTES)?;
            out.write(PER_MOL, &self.per_mol)?;
            out.write(HISTORY, &self.open_history)?;
            out.write(SCHEME, &self.control_scheme)?;
            out.write(GRAPHICS, &self.graphics)?;
            out.write(CONTROLS, &self.control_settings)?;
            out.write(MD, &self.md)?;
            out.write(MD_CONFIG, &self.md.config)?;
            out.write(UI, &self.ui_prefs)?;
            out.write(PUBCHEM, &self.pubchem_properties_map)?;
            out.write(LIPID, &self.lipid)?;
            out.write(NUCLEIC, &self.nucleic_acid)?;
            out.write(
                MISC,
                &Misc {
                    sa_surface_precision: self.sa_surface_precision,
                    ph: self.ph,
                    mesh_coloring: self.mesh_coloring,
                    depth_mode: self.depth_mode,
                    manual_depth: self.manual_depth(),
                    reaction_diagram_scale: self.reaction_diagram_scale,
                    synthesis_show_safety: self.synthesis_show_safety,
                    quantum_backend: self.quantum_backend,
                },
            )?;
            out.write(
                LAYERS,
                &(
                    &self.named_selections,
                    &self.representations,
                    &self.hidden_default_objects,
                ),
            )?;
            out.write(INSPECTION, &self.inspection)?;
            out.write(MACROS, &self.command_macros)?;
            out.write(RECENT_MD, &self.recent_md_runs)?;
            out.write(REMOTE, &(self.compute_target, self.quantum_compute_target))?;
            out.write(THREADS, &self.quantum_threads)?;
            out.write(EXECUTABLES, &self.external_executables)?;
            #[cfg(windows)]
            out.write(WSL, &self.quantum_wsl)?;

            out.finish()
        })
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let mut reader = Reader::new(File::open(path)?, PREFS, MAX_BYTES)?;
        let mut prefs = Self::default();
        loop {
            let packet = match reader.next() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                Err(e) => {
                    eprintln!("Incomplete preferences: {e}");
                    break;
                }
            };

            let tag = packet.tag;
            if let Err(e) = prefs.apply_packet(packet) {
                eprintln!("Skipping preference packet {tag:?}: {e}");
            }
        }

        Ok(prefs)
    }

    fn apply_packet(&mut self, packet: Packet<'_, File>) -> io::Result<()> {
        match packet.tag {
            PER_MOL => self.per_mol = packet.decode()?,
            HISTORY => self.open_history = packet.decode()?,
            SCHEME => self.control_scheme = packet.decode()?,
            GRAPHICS => {
                let g: super::Graphics = packet.decode()?;
                if !g.ssao_radius.is_finite()
                    || !g.floor_shadow_strength.is_finite()
                    || g.edge_cueing.is_some_and(|v| !v.is_finite())
                    || g.depth_aware_halos.is_some_and(|v| !v.is_finite())
                {
                    return Err(invalid());
                }

                self.graphics = g;
            }
            CONTROLS => self.control_settings = packet.decode()?,
            MD => {
                let mut md: MdPrefs = packet.decode()?;
                if !md.dt.is_finite()
                    || md.dt <= 0.
                    || !md.max_traj_auto_load_gb.is_finite()
                    || md.max_traj_auto_load_gb <= 0.
                    || md.quick_traj_target_mb == 0
                {
                    return Err(invalid());
                }

                md.quick_traj_span = md.quick_traj_span.min(100);
                md.config = std::mem::take(&mut self.md.config);
                self.md = md;
            }
            MD_CONFIG => self.md.config = packet.decode()?,
            UI => {
                let mut ui: UiPrefs = packet.decode()?;
                let sizes = &mut ui.label_sizes;
                for size in [
                    &mut sizes.mol,
                    &mut sizes.protein,
                    &mut sizes.chain,
                    &mut sizes.residue,
                    &mut sizes.atom_sn,
                ] {
                    if !size.is_finite() {
                        return Err(invalid());
                    }

                    *size = size.clamp(LabelSizes::MIN, LabelSizes::MAX);
                }

                if !ui.label_max_dist.is_finite() {
                    return Err(invalid());
                }

                ui.label_max_dist = ui
                    .label_max_dist
                    .clamp(LABEL_MAX_DIST_MIN, LABEL_MAX_DIST_MAX);
                ui.floor_grid_spacing = ui.floor_grid_spacing.max(1);
                ui.mol_view = ui.mol_view.non_peptide_or_default();
                for camera in &ui.cam_snapshots {
                    if let Some(scene) = &camera.scene {
                        scene.validate().map_err(io::Error::other)?;
                    }
                }

                self.ui_prefs = ui;
            }
            PUBCHEM => self.pubchem_properties_map = packet.decode()?,
            LIPID => self.lipid = packet.decode()?,
            NUCLEIC => self.nucleic_acid = packet.decode()?,
            MISC => {
                let misc: Misc = packet.decode()?;
                if !misc.sa_surface_precision.is_finite()
                    || misc.sa_surface_precision <= 0.
                    || !misc.ph.is_finite()
                    || !misc.reaction_diagram_scale.is_finite()
                {
                    return Err(invalid());
                }

                self.sa_surface_precision = misc.sa_surface_precision;
                self.ph = misc.ph;
                self.mesh_coloring = misc.mesh_coloring;
                self.depth_mode = misc.depth_mode;
                self.manual_depth_cache = misc.manual_depth;
                self.reaction_diagram_scale = misc.reaction_diagram_scale.clamp(
                    crate::mol_diagrams::DIAGRAM_SCALE_MIN,
                    crate::mol_diagrams::DIAGRAM_SCALE_MAX,
                );
                self.synthesis_show_safety = misc.synthesis_show_safety;
                self.quantum_backend = misc.quantum_backend;
            }
            LAYERS => {
                let (names, layers, hidden): (
                    Vec<NamedSelection>,
                    Vec<Representation>,
                    Vec<String>,
                ) = packet.decode()?;
                if layers.iter().any(|layer| !layer.valid()) {
                    return Err(invalid());
                }

                self.named_selections = names;
                self.representations = layers;
                self.hidden_default_objects = hidden;
            }
            INSPECTION => {
                let inspection: Inspection = packet.decode()?;
                inspection.validate().map_err(io::Error::other)?;
                self.inspection = inspection;
            }
            MACROS => self.command_macros = packet.decode()?,
            RECENT_MD => self.recent_md_runs = packet.decode()?,
            REMOTE => (self.compute_target, self.quantum_compute_target) = packet.decode()?,
            THREADS => {
                let mut threads: HashMap<Tool, u32> = packet.decode()?;
                for n in threads.values_mut() {
                    *n = (*n).max(1);
                }

                self.quantum_threads = threads;
            }
            EXECUTABLES => self.external_executables = packet.decode()?,
            #[cfg(windows)]
            WSL => self.quantum_wsl = packet.decode()?,
            _ => packet.skip()?,
        }

        Ok(())
    }
}
