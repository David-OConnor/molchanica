use std::sync::Arc;

use egui::{Color32, FontId, Galley, Pos2, Rect, Ui, pos2};

pub(super) mod aa_creation;
pub(super) mod aa_selection;
pub(super) mod aa_seq;
pub(super) mod lipid_creation;
pub mod md;
mod md_gromacs;
pub(in crate::ui) mod md_orca;
pub mod md_viewer;
mod md_xtb;
pub mod mol_data;
pub(super) mod na_creation;
mod sequence_input;
pub mod view;
