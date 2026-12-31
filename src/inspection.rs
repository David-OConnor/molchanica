//! Live annotations, scalar colors, and scene appearance.

use std::collections::{BTreeMap, HashMap, HashSet};

use bincode::{Decode, Encode};
use graphics::{ControlScheme, EngineUpdates, Scene};
use lin_alg::f64::Vec3;
use mol_defs::molecules::{
    MolGenericRef, MolType, common::MoleculeCommon, peptide::MoleculePeptide,
};

use crate::{
    drawing::{MoleculeView, representations::Representation},
    md::viewer::{ViewerMolSet, ViewerMolecule},
    prefs::DepthMode,
    selection::{
        Selection, ViewSelLevel,
        expression::{self, NamedSelection},
        pick::{PickRay, PickScore},
    },
    state::{LabelSizes, ResColoring, State, Visibility},
};

#[derive(Clone, Debug, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize)]
pub struct AtomRef {
    pub object: String,
    pub serial: u32,
    pub trajectory: bool,
}

impl AtomRef {
    pub fn position(&self, state: &State) -> Option<Vec3> {
        if self.trajectory {
            let viewer = &state.volatile.md_local.viewer;
            let set = viewer.get_active_mol_set()?;
            let (saved_set, index) = self.object.strip_prefix("trajectory:")?.split_once(':')?;
            if saved_set.parse::<usize>().ok()? != viewer.mol_set_active? {
                return None;
            }
            let index: usize = index.parse().ok()?;
            let mol = &set.mols.get(index)?.mol;
            let index = mol
                .atoms
                .iter()
                .position(|a| a.serial_number == self.serial)?;

            return mol.atom_posits.get(index).copied();
        }

        let objects = expression::objects(state);
        let mut matches = objects
            .iter()
            .filter(|(_, _, m)| expression::object_key(m) == self.object);
        let (_, _, mol) = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        let common = mol.common();
        let index = common
            .atoms
            .iter()
            .position(|a| a.serial_number == self.serial)?;

        common.atom_posits.get(index).copied()
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize,
)]
pub enum MeasureKind {
    #[default]
    Distance,
    Angle,
    Dihedral,
}

impl MeasureKind {
    pub fn count(self) -> usize {
        match self {
            Self::Distance => 2,
            Self::Angle => 3,
            Self::Dihedral => 4,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Distance => "Distance",
            Self::Angle => "Angle",
            Self::Dihedral => "Dihedral",
        }
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Encode, Decode, serde::Serialize, serde::Deserialize,
)]
pub enum AngleUnit {
    #[default]
    Degrees,
    Radians,
    Turns,
}

impl AngleUnit {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Degrees => "Degrees",
            Self::Radians => "Radians",
            Self::Turns => "Turns",
        }
    }

    fn format(self, kind: MeasureKind, value: f64) -> String {
        if kind == MeasureKind::Distance {
            return format!("{value:.2} Å");
        }

        match self {
            Self::Degrees => format!("{value:.2}°"),
            Self::Radians => format!("{:.3} rad", value.to_radians()),
            Self::Turns => {
                let turns = value.rem_euclid(360.) / 360.;

                format!("{:.4} turn", if turns == 0. { 0. } else { turns })
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize)]
pub struct Measurement {
    pub name: String,
    pub kind: MeasureKind,
    pub atoms: Vec<AtomRef>,
    pub visible: bool,
    pub color: [u8; 3],
}

pub fn measure(kind: MeasureKind, points: &[Vec3]) -> Option<f64> {
    if points.len() != kind.count()
        || points
            .iter()
            .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
    {
        return None;
    }
    if kind == MeasureKind::Distance {
        return Some((points[1] - points[0]).magnitude());
    }

    let normalize = |v: Vec3| (v.magnitude_squared() > 1e-18).then(|| v.to_normalized());

    if kind == MeasureKind::Angle {
        let a = normalize(points[0] - points[1])?;
        let b = normalize(points[2] - points[1])?;

        return Some(a.dot(b).clamp(-1., 1.).acos().to_degrees());
    }

    let axis = normalize(points[2] - points[1])?;
    let a = points[0] - points[1];
    let b = points[3] - points[2];
    let v = normalize(a - axis * a.dot(axis))?;
    let w = normalize(b - axis * b.dot(axis))?;

    Some(axis.cross(v).dot(w).atan2(v.dot(w)).to_degrees())
}

impl Measurement {
    pub fn points(&self, state: &State) -> Option<Vec<Vec3>> {
        if self
            .atoms
            .iter()
            .any(|a| a.trajectory != state.volatile.md_local.draw_md_mols)
        {
            return None;
        }

        self.atoms.iter().map(|a| a.position(state)).collect()
    }

    pub fn label(&self, state: &State) -> String {
        self.points(state)
            .and_then(|p| measure(self.kind, &p))
            .map(|v| state.to_save.inspection.angle_unit.format(self.kind, v))
            .unwrap_or_else(|| "Unavailable".into())
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize,
)]
pub enum Palette {
    #[default]
    Viridis,
    BlueWhiteRed,
    Confidence,
}

impl Palette {
    pub fn color(self, value: f32, minimum: f32, maximum: f32) -> (f32, f32, f32) {
        if !value.is_finite() {
            return (0.5, 0.5, 0.5);
        }

        if self == Self::Confidence {
            return if value >= 90. {
                (0.0, 0.32, 0.84)
            } else if value >= 70. {
                (0.4, 0.8, 0.95)
            } else if value >= 50. {
                (1., 0.86, 0.12)
            } else {
                (1., 0.49, 0.08)
            };
        }

        let t = if maximum > minimum {
            ((value - minimum) / (maximum - minimum)).clamp(0., 1.)
        } else {
            0.5
        };
        if self == Self::Viridis {
            return crate::drawing::color_viridis_float(t, 0., 1.);
        }
        let mix = |a: [f32; 3], b: [f32; 3], t: f32| {
            (
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            )
        };

        if t < 0.5 {
            mix([0.15, 0.3, 0.85], [1.; 3], t * 2.)
        } else {
            mix([1.; 3], [0.85, 0.15, 0.15], (t - 0.5) * 2.)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize)]
pub struct ScalarColor {
    pub object: String,
    pub title: String,
    pub values: BTreeMap<u32, f32>,
    pub minimum: f32,
    pub maximum: f32,
    pub palette: Palette,
    pub missing: [f32; 3],
    pub enabled: bool,
}

impl ScalarColor {
    pub fn color(&self, serial: u32) -> (f32, f32, f32) {
        let Some(&value) = self.values.get(&serial) else {
            return self.missing.into();
        };

        self.color_value(value)
    }

    pub fn color_value(&self, value: f32) -> (f32, f32, f32) {
        if !value.is_finite() {
            return self.missing.into();
        }

        self.palette.color(value, self.minimum, self.maximum)
    }
}

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Inspection {
    pub measurements: Vec<Measurement>,
    pub colors: Vec<ScalarColor>,
    pub angle_unit: AngleUnit,
    pub charge_palette: Palette,
    pub labels: Vec<crate::annotations::SelectionLabel>,
    pub slab: Option<crate::annotations::Slab>,
    pub solid_colors: BTreeMap<String, BTreeMap<u32, [f32; 3]>>,
}

impl Encode for Inspection {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> Result<(), bincode::error::EncodeError> {
        u64::MAX.encode(encoder)?;
        3u8.encode(encoder)?;
        self.angle_unit.encode(encoder)?;
        self.measurements.encode(encoder)?;

        self.colors.encode(encoder)?;
        self.labels.encode(encoder)?;
        self.slab.encode(encoder)?;

        self.solid_colors.encode(encoder)?;

        self.charge_palette.encode(encoder)
    }
}

impl<Context> Decode<Context> for Inspection {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let marker = u64::decode(decoder)?;
        if marker == u64::MAX {
            let version = u8::decode(decoder)?;
            if !(1..=3).contains(&version) {
                return Err(bincode::error::DecodeError::Other(
                    "Unsupported inspection version",
                ));
            }

            let mut result = Self {
                angle_unit: AngleUnit::decode(decoder)?,
                measurements: Vec::decode(decoder)?,
                colors: Vec::decode(decoder)?,
                ..Default::default()
            };
            if version >= 2 {
                result.labels = Vec::decode(decoder)?;
                result.slab = Option::decode(decoder)?;
                result.solid_colors = BTreeMap::decode(decoder)?;
            }
            if version >= 3 {
                result.charge_palette = Palette::decode(decoder)?;
            }

            return Ok(result);
        }

        // Legacy inspection data starts with the measurement count.
        let count = usize::try_from(marker)
            .map_err(|_| bincode::error::DecodeError::OutsideUsizeRange(marker))?;
        decoder.claim_container_read::<Measurement>(count)?;
        let mut measurements = Vec::with_capacity(count);
        for _ in 0..count {
            decoder.unclaim_bytes_read(std::mem::size_of::<Measurement>());
            measurements.push(Measurement::decode(decoder)?);
        }

        Ok(Self {
            measurements,
            colors: Vec::decode(decoder)?,
            angle_unit: AngleUnit::Degrees,
            ..Default::default()
        })
    }
}

bincode::impl_borrow_decode!(Inspection);

impl Inspection {
    fn is_default(&self) -> bool {
        self == &Self::default()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self
            .labels
            .iter()
            .any(|l| l.atoms.is_empty() || l.offset.iter().any(|v| !v.is_finite()))
            || self.slab.as_ref().is_some_and(|s| {
                !s.anchor.x.is_finite()
                    || !s.anchor.y.is_finite()
                    || !s.anchor.z.is_finite()
                    || !s.offset.is_finite()
                    || !s.thickness.is_finite()
                    || !(0.1..=10000.).contains(&s.thickness)
            })
            || self
                .solid_colors
                .values()
                .flat_map(|m| m.values())
                .flatten()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err("Invalid labels, slab, or atom colors".into());
        }

        if self
            .measurements
            .iter()
            .any(|m| m.atoms.len() != m.kind.count())
        {
            return Err("Invalid measurement atom count".into());
        }
        if self.colors.iter().any(|c| {
            !c.minimum.is_finite()
                || !c.maximum.is_finite()
                || c.missing
                    .iter()
                    .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
                || c.values.values().any(|v| !v.is_finite())
        }) {
            return Err("Invalid property colors".into());
        }

        Ok(())
    }
}

pub fn color_for<'a>(state: &'a State, mol: &MolGenericRef<'_>) -> Option<&'a ScalarColor> {
    let key = expression::object_key(mol);

    state
        .to_save
        .inspection
        .colors
        .iter()
        .rev()
        .find(|c| c.enabled && c.object == key)
}

pub fn solid_color(state: &State, mol: &MolGenericRef<'_>, serial: u32) -> Option<(f32, f32, f32)> {
    state
        .to_save
        .inspection
        .solid_colors
        .get(&expression::object_key(mol))?
        .get(&serial)
        .copied()
        .map(Into::into)
}

pub fn color_selection(state: &mut State, input: &str, color: [f32; 3]) -> Result<usize, String> {
    let selected = expression::evaluate(state, input)?;
    let mut updates = Vec::new();
    for s in selected {
        let Some(mol) = state.get_mol(s.mol_type, s.mol_i) else {
            continue;
        };
        let ids: Vec<_> = s
            .atoms
            .iter()
            .map(|&i| mol.common().atoms[i].serial_number)
            .collect();
        updates.push((expression::object_key(&mol), ids));
    }
    let count = updates.iter().map(|(_, ids)| ids.len()).sum();
    for (key, ids) in updates {
        let colors = state
            .to_save
            .inspection
            .solid_colors
            .entry(key)
            .or_default();
        colors.extend(ids.into_iter().map(|id| (id, color)));
    }
    state.ui.inspection.solid_colors = state.to_save.inspection.solid_colors.clone();
    state.volatile.flags.update_ss_mesh = true;
    state.volatile.flags.update_sas_coloring = true;
    state.to_save.save_flag = true;

    Ok(count)
}

pub fn residue_colors(state: &State, mol: &MoleculePeptide) -> Vec<Option<(f32, f32, f32)>> {
    let mut result = state.ui.aa_selection.residue_colors(mol);
    if let Some(colors) = color_for(state, &MolGenericRef::Peptide(mol)) {
        result.resize(mol.residues.len(), None);
        for (i, residue) in mol.residues.iter().enumerate() {
            let values: Vec<_> = residue
                .atoms
                .iter()
                .filter_map(|&a| colors.values.get(&mol.common.atoms[a].serial_number))
                .collect();
            let color = if values.is_empty() {
                colors.missing.into()
            } else {
                colors.color_value(values.iter().map(|&&v| v).sum::<f32>() / values.len() as f32)
            };
            if !state.ui.aa_selection.enabled {
                result[i] = Some(color);
            }
        }
    }

    result
}

pub fn ribbon_colors(state: &State, mol: &MoleculePeptide) -> Vec<Option<(f32, f32, f32)>> {
    let mut result = residue_colors(state, mol);
    if let Some(colors) = state
        .to_save
        .inspection
        .solid_colors
        .get(&expression::object_key(&MolGenericRef::Peptide(mol)))
    {
        result.resize(mol.residues.len(), None);
        for (i, residue) in mol.residues.iter().enumerate() {
            if let Some(color) = residue
                .atoms
                .iter()
                .filter_map(|&a| colors.get(&mol.common.atoms[a].serial_number))
                .next()
            {
                result[i] = Some((*color).into());
            }
        }
    }

    result
}

pub fn atom_colors(state: &State, mol: &MolGenericRef<'_>) -> Vec<Option<(f32, f32, f32)>> {
    let scalar = color_for(state, mol);
    if scalar.is_none()
        && !state
            .to_save
            .inspection
            .solid_colors
            .contains_key(&expression::object_key(mol))
    {
        return Vec::new();
    }

    mol.common()
        .atoms
        .iter()
        .map(|a| {
            solid_color(state, mol, a.serial_number)
                .or_else(|| scalar.map(|c| c.color(a.serial_number)))
        })
        .collect()
}

// CIF tokens retain quoted identifiers and semicolon text fields.
pub fn cif_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut field = None::<String>;
    for line in text.lines() {
        if line.starts_with(';') {
            if let Some(value) = field.take() {
                tokens.push(value);
            } else {
                field = Some(line[1..].to_owned());
            }
            continue;
        }
        if let Some(value) = &mut field {
            value.push('\n');
            value.push_str(line);
            continue;
        }
        let chars: Vec<_> = line.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if chars[i].is_whitespace() {
                i += 1;
                continue;
            }
            if chars[i] == '#' {
                break;
            }
            let quote = matches!(chars[i], '\'' | '"').then_some(chars[i]);
            if quote.is_some() {
                i += 1;
            }
            let mut value = String::new();
            while i < chars.len() {
                if quote == Some(chars[i]) && (i + 1 == chars.len() || chars[i + 1].is_whitespace())
                {
                    i += 1;
                    break;
                }
                if quote.is_none() && chars[i].is_whitespace() {
                    break;
                }
                value.push(chars[i]);
                i += 1;
            }
            tokens.push(value);
        }
    }

    tokens
}

pub fn b_factors(text: &str) -> BTreeMap<u32, f32> {
    let tokens = cif_tokens(text);
    let mut values = BTreeMap::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] != "loop_" {
            i += 1;
            continue;
        }
        i += 1;
        let start = i;
        while i < tokens.len() && tokens[i].starts_with('_') {
            i += 1;
        }
        let headers = &tokens[start..i];
        let id = headers
            .iter()
            .position(|s| s.eq_ignore_ascii_case("_atom_site.id"));
        let b = headers
            .iter()
            .position(|s| s.eq_ignore_ascii_case("_atom_site.B_iso_or_equiv"));
        let model = headers
            .iter()
            .position(|s| s.eq_ignore_ascii_case("_atom_site.pdbx_PDB_model_num"));
        let mut first_model = None;
        while !headers.is_empty() && i + headers.len() <= tokens.len() {
            if tokens[i].starts_with('_')
                || tokens[i] == "loop_"
                || tokens[i] == "stop_"
                || tokens[i].starts_with("data_")
            {
                break;
            }
            let row = &tokens[i..i + headers.len()];
            let use_row =
                model.is_none_or(|m| row[m] == *first_model.get_or_insert_with(|| row[m].clone()));
            if use_row
                && let (Some(id), Some(b)) = (id, b)
                && let (Ok(sn), Ok(value)) = (row[id].parse(), row[b].parse::<f32>())
                && value.is_finite()
            {
                values.entry(sn).or_insert(value);
            }
            i += headers.len();
        }
    }

    values
}

pub fn import_values(mol: &MolGenericRef<'_>, text: &str) -> Result<BTreeMap<u32, f32>, String> {
    let mut lines = text
        .lines()
        .filter(|s| !s.trim().is_empty() && !s.trim_start().starts_with('#'));
    let header = lines
        .next()
        .ok_or("Empty values file")?
        .trim_start_matches('\u{feff}');
    let separator = if header.contains('\t') { '\t' } else { ',' };
    let split = |s: &str| {
        s.split(separator)
            .map(|v| v.trim().trim_matches('"').to_ascii_lowercase())
            .collect::<Vec<_>>()
    };
    let headers = split(header);
    if headers.iter().collect::<HashSet<_>>().len() != headers.len() {
        return Err("Duplicate column names".into());
    }
    let value_col = headers
        .iter()
        .position(|v| v == "value")
        .ok_or("Expected a value column")?;
    let atom_col = headers
        .iter()
        .position(|v| matches!(v.as_str(), "atom" | "serial" | "atom_serial"));
    let residue_col = headers
        .iter()
        .position(|v| matches!(v.as_str(), "residue" | "resi"));
    let chain_col = headers.iter().position(|v| v == "chain");
    if atom_col.is_none() && residue_col.is_none() {
        return Err("Expected atom_serial,value or chain,residue,value columns".into());
    }
    let peptide = match mol {
        MolGenericRef::Peptide(p) => Some(*p),
        _ => None,
    };
    let serials: HashSet<_> = mol.common().atoms.iter().map(|a| a.serial_number).collect();
    let mut residue_index = HashMap::<u32, Vec<usize>>::new();
    if let Some(peptide) = peptide {
        for (i, residue) in peptide.residues.iter().enumerate() {
            residue_index
                .entry(residue.serial_number)
                .or_default()
                .push(i);
        }
    }

    let mut result = BTreeMap::new();
    for (line_i, line) in lines.enumerate() {
        let fields: Vec<_> = line
            .split(separator)
            .map(|v| v.trim().trim_matches('"'))
            .collect();
        if fields.len() != headers.len() {
            return Err(format!("Row {} has the wrong column count", line_i + 2));
        }
        let value: f32 = fields[value_col]
            .parse()
            .map_err(|_| format!("Invalid value on row {}", line_i + 2))?;
        if !value.is_finite() {
            return Err(format!("Nonfinite value on row {}", line_i + 2));
        }
        let atoms: Vec<u32> = if let Some(col) = atom_col {
            let sn = fields[col]
                .parse::<u32>()
                .map_err(|_| "Invalid atom serial")?;
            if !serials.contains(&sn) {
                return Err(format!("Unknown atom serial {sn}"));
            }
            vec![sn]
        } else {
            let peptide = peptide.ok_or("Residue imports require a protein")?;
            let number: u32 = fields[residue_col.unwrap()]
                .parse()
                .map_err(|_| "Invalid residue number")?;
            let matches: Vec<_> = residue_index
                .get(&number)
                .into_iter()
                .flatten()
                .map(|&i| &peptide.residues[i])
                .filter(|r| {
                    r.serial_number == number
                        && chain_col.is_none_or(|c| {
                            r.atoms.iter().any(|&a| {
                                peptide.common.atoms[a]
                                    .chain
                                    .and_then(|i| peptide.chains.get(i))
                                    .is_some_and(|ch| ch.id == fields[c])
                            })
                        })
                })
                .collect();
            if matches.len() != 1 {
                return Err(format!(
                    "Residue {number} is missing or ambiguous; include chain"
                ));
            }
            matches[0].atom_sns.clone()
        };
        for sn in atoms {
            if result.insert(sn, value).is_some() {
                return Err(format!("Duplicate value for atom {sn}"));
            }
        }
    }
    if result.is_empty() {
        return Err("No values to import".into());
    }

    Ok(result)
}

pub(crate) fn add_colors(
    state: &mut State,
    title: String,
    values: BTreeMap<u32, f32>,
    confidence: bool,
) -> Result<(), String> {
    let mol = state.active_mol().ok_or("Select a molecule first")?;
    let serials: HashSet<_> = mol.common().atoms.iter().map(|a| a.serial_number).collect();
    let values: BTreeMap<_, _> = values
        .into_iter()
        .filter(|(sn, v)| v.is_finite() && serials.contains(sn))
        .collect();
    if values.is_empty() {
        return Err("No matching values in this molecule".into());
    }
    let object = expression::object_key(&mol);
    let minimum = if confidence {
        0.
    } else {
        values.values().copied().fold(f32::INFINITY, f32::min)
    };
    let maximum = if confidence {
        100.
    } else {
        values.values().copied().fold(f32::NEG_INFINITY, f32::max)
    };
    state
        .to_save
        .inspection
        .colors
        .retain(|c| c.object != object || c.title != title);
    for colors in &mut state.to_save.inspection.colors {
        if colors.object == object {
            colors.enabled = false;
        }
    }
    state.to_save.inspection.colors.push(ScalarColor {
        object,
        title,
        values,
        minimum,
        maximum,
        palette: if confidence {
            Palette::Confidence
        } else {
            Palette::Viridis
        },
        missing: [0.5; 3],
        enabled: true,
    });
    state.to_save.save_flag = true;
    state.ui.aa_selection.enabled = false;
    state.ui.atom_color_by_charge = false;

    Ok(())
}

/// Shown when picked bonds can't be measured; cleared on the next bond pick.
const BOND_CHAIN_ERR: &str = "Picked bonds must form a connected, unbranched chain";

/// Pick radius for bonds, before the ray's pixel tolerance.
const BOND_PICK_RADIUS: f32 = 0.15;

/// Adds a measurement of the picked atoms, and ends picking.
fn add_measurement(state: &mut State, atoms: Vec<AtomRef>) {
    let kind = state.ui.inspection.kind;
    state.to_save.inspection.measurements.push(Measurement {
        name: format!(
            "{} {}",
            kind.name(),
            state.to_save.inspection.measurements.len() + 1
        ),
        kind,
        atoms,
        visible: true,
        color: [255, 220, 80],
    });

    state.ui.inspection.stop_picking();
    state.to_save.save_flag = true;
}

/// Adds an atom to the pending measurement, or removes it if already picked. Doesn't touch the
/// selection.
fn toggle_pick(state: &mut State, reference: AtomRef) {
    if !state.ui.inspection.picking {
        return;
    }

    let pending = &mut state.ui.inspection.pending;
    if let Some(i) = pending.iter().position(|a| *a == reference) {
        pending.remove(i);

        return;
    }

    pending.push(reference);
    if pending.len() == state.ui.inspection.kind.count() {
        let atoms = std::mem::take(pending);
        add_measurement(state, atoms);
    }
}

/// Adds a bond to the pending measurement, or removes it if already picked. Once there are enough,
/// the measurement uses the atoms of their chain, in order.
fn toggle_bond_pick(state: &mut State, bond: [AtomRef; 2]) {
    if !state.ui.inspection.picking {
        return;
    }

    if state.ui.inspection.message == BOND_CHAIN_ERR {
        state.ui.inspection.message.clear();
    }

    let pending = &mut state.ui.inspection.pending_bonds;
    let reversed = [bond[1].clone(), bond[0].clone()];
    if let Some(i) = pending.iter().position(|b| *b == bond || *b == reversed) {
        pending.remove(i);

        return;
    }

    pending.push(bond);
    if pending.len() < state.ui.inspection.kind.count() - 1 {
        return;
    }

    match chain_atoms(pending) {
        Some(atoms) => add_measurement(state, atoms),
        None => {
            pending.pop();
            state.ui.inspection.message = BOND_CHAIN_ERR.into();
        }
    }
}

/// Atoms of bonds forming an unbranched chain, in order; from an end of the first bond if it has
/// one. None if they don't form a single chain.
fn chain_atoms(bonds: &[[AtomRef; 2]]) -> Option<Vec<AtomRef>> {
    let mut degrees: Vec<(&AtomRef, usize)> = Vec::new();
    for atom in bonds.iter().flatten() {
        match degrees.iter_mut().find(|(a, _)| *a == atom) {
            Some((_, n)) => *n += 1,
            None => degrees.push((atom, 1)),
        }
    }

    if degrees.len() != bonds.len() + 1 || degrees.iter().any(|(_, n)| *n > 2) {
        return None;
    }

    let is_end = |atom: &AtomRef| degrees.iter().any(|(a, n)| *a == atom && *n == 1);
    let start = bonds
        .first()?
        .iter()
        .find(|a| is_end(a))
        .or_else(|| degrees.iter().find(|(_, n)| *n == 1).map(|(a, _)| *a))?;

    // Walking from an end reaches every atom only if the bonds form one chain.
    let mut result = vec![start.clone()];
    let mut used = vec![false; bonds.len()];
    while result.len() < degrees.len() {
        let current = result.last()?;
        let (i, bond) = bonds
            .iter()
            .enumerate()
            .find(|(i, b)| !used[*i] && b.contains(current))?;
        used[i] = true;

        let next = if bond[0] == *current {
            &bond[1]
        } else {
            &bond[0]
        };
        result.push(next.clone());
    }

    Some(result)
}

/// Whether measurement picking can hit this molecule, per the visibility settings.
fn mol_pickable(state: &State, kind: MolType, mol: &MolGenericRef) -> bool {
    mol.common().visible()
        && !(kind == MolType::Peptide && state.ui.visibility.hide_protein)
        && !(kind == MolType::Ligand && state.ui.visibility.hide_ligand)
}

/// Whether measurement picking can hit this atom, per the visibility settings.
fn atom_pickable(state: &State, mol: &MolGenericRef, i: usize) -> bool {
    let atom = &mol.common().atoms[i];
    if state.ui.visibility.hide_hydrogen && atom.element == na_seq::Element::Hydrogen {
        return false;
    }

    let MolGenericRef::Peptide(p) = mol else {
        return true;
    };

    let chain_hidden = atom
        .chain
        .and_then(|c| p.chains.get(c))
        .is_some_and(|c| !c.visible);
    let water_hidden =
        state.ui.visibility.hide_water && atom.role == Some(mol_defs::molecules::AtomRole::Water);

    !chain_hidden && !water_hidden && !p.atom_hidden(i)
}

fn trajectory_mol_visible(set: &ViewerMolSet, mol: &ViewerMolecule) -> bool {
    mol.mol.visible()
        && set
            .groups
            .iter()
            .any(|g| g.visible && g.ranges.contains(&mol.range))
}

fn trajectory_key(set_i: usize, mol_i: usize) -> String {
    format!("trajectory:{set_i}:{mol_i}")
}

fn bond_refs(mol: &MoleculeCommon, bond: usize, object: String, trajectory: bool) -> [AtomRef; 2] {
    let bond = &mol.bonds[bond];

    [bond.atom_0, bond.atom_1].map(|a| AtomRef {
        object: object.clone(),
        serial: mol.atoms[a].serial_number,
        trajectory,
    })
}

/// The bond nearest the cursor ray, among those whose atoms are pickable.
fn nearest_bond(
    ray: &PickRay,
    scene: &Scene,
    mol: &MoleculeCommon,
    pickable: impl Fn(usize) -> bool,
) -> Option<(PickScore, usize)> {
    let mut result: Option<(PickScore, usize)> = None;
    for (i, bond) in mol.bonds.iter().enumerate() {
        if !pickable(bond.atom_0) || !pickable(bond.atom_1) {
            continue;
        }

        let (Some(&p0), Some(&p1)) = (
            mol.atom_posits.get(bond.atom_0),
            mol.atom_posits.get(bond.atom_1),
        ) else {
            continue;
        };
        if !scene.camera.in_view(((p0 + p1) / 2.).into()).0 {
            continue;
        }

        let Some(score) = ray.capsule(p0.into(), p1.into(), BOND_PICK_RADIUS) else {
            continue;
        };
        if result.is_none_or(|(best, _)| score < best) {
            result = Some((score, i));
        }
    }

    result
}

/// Picks the atom or bond under the cursor for the pending measurement.
pub fn pick(state: &mut State, scene: &Scene, cursor: (f32, f32)) {
    if state.ui.inspection.pick_bonds {
        pick_bond(state, scene, cursor);
    } else if state.volatile.md_local.draw_md_mols {
        pick_trajectory(state, scene, cursor);
    } else {
        pick_atom(state, scene, cursor);
    }
}

fn pick_bond(state: &mut State, scene: &Scene, cursor: (f32, f32)) {
    let ray = PickRay::new(scene, scene.screen_to_render(cursor));
    let mut hit: Option<(PickScore, [AtomRef; 2])> = None;

    if state.volatile.md_local.draw_md_mols {
        let viewer = &state.volatile.md_local.viewer;
        let (Some(set), Some(set_i)) = (viewer.get_active_mol_set(), viewer.mol_set_active) else {
            return;
        };

        for (i, mol) in set.mols.iter().enumerate() {
            if !trajectory_mol_visible(set, mol) {
                continue;
            }

            let Some((score, bond)) = nearest_bond(&ray, scene, &mol.mol, |_| true) else {
                continue;
            };
            if hit.as_ref().is_none_or(|(best, _)| score < *best) {
                hit = Some((
                    score,
                    bond_refs(&mol.mol, bond, trajectory_key(set_i, i), true),
                ));
            }
        }
    } else {
        for (kind, _, mol) in expression::objects(state) {
            if !mol_pickable(state, kind, &mol) {
                continue;
            }

            let Some((score, bond)) =
                nearest_bond(&ray, scene, mol.common(), |a| atom_pickable(state, &mol, a))
            else {
                continue;
            };
            if hit.as_ref().is_none_or(|(best, _)| score < *best) {
                let object = expression::object_key(&mol);
                hit = Some((score, bond_refs(mol.common(), bond, object, false)));
            }
        }
    }

    if let Some((_, bond)) = hit {
        toggle_bond_pick(state, bond);
    }
}

pub fn pick_trajectory(state: &mut State, scene: &Scene, cursor: (f32, f32)) {
    let (origin, end) = scene.screen_to_render(cursor);
    let origin: Vec3 = origin.into();
    let end: Vec3 = end.into();
    let direction = end - origin;
    let direction = direction.to_normalized();

    let viewer = &state.volatile.md_local.viewer;
    let (Some(set), Some(set_i)) = (viewer.get_active_mol_set(), viewer.mol_set_active) else {
        return;
    };

    let mut hit = None;
    for (i, mol) in set.mols.iter().enumerate() {
        if !trajectory_mol_visible(set, mol) {
            continue;
        }
        for (a, p) in mol.mol.atom_posits.iter().enumerate() {
            let along = (*p - origin).dot(direction);
            let distance = (*p - origin - direction * along).magnitude();
            if along > 0. && distance < 0.65 && hit.as_ref().is_none_or(|(depth, _)| along < *depth)
            {
                hit = Some((
                    along,
                    AtomRef {
                        object: trajectory_key(set_i, i),
                        serial: mol.mol.atoms[a].serial_number,
                        trajectory: true,
                    },
                ));
            }
        }
    }
    if let Some((_, reference)) = hit {
        toggle_pick(state, reference);
    }
}

fn pick_atom(state: &mut State, scene: &Scene, cursor: (f32, f32)) {
    let (origin, end) = scene.screen_to_render(cursor);
    let origin: Vec3 = origin.into();
    let end: Vec3 = end.into();
    let direction = (end - origin).to_normalized();

    let mut hit = None;
    for (kind, index, mol) in expression::objects(state) {
        if !mol_pickable(state, kind, &mol) {
            continue;
        }
        for a in 0..mol.common().atoms.len() {
            if !atom_pickable(state, &mol, a) {
                continue;
            }
            let Some(&p) = mol.common().atom_posits.get(a) else {
                continue;
            };
            let along = (p - origin).dot(direction);
            if along < 0. || !scene.camera.in_view(p.into()).0 {
                continue;
            }
            let distance = (p - origin - direction * along).magnitude();
            if distance < 0.65 && hit.as_ref().is_none_or(|(depth, _, _, _)| along < *depth) {
                hit = Some((along, kind, index, a));
            }
        }
    }
    let Some((_, kind, index, atom)) = hit else {
        return;
    };
    let Some(mol) = state.get_mol(kind, index) else {
        return;
    };

    let reference = AtomRef {
        object: expression::object_key(&mol),
        serial: mol.common().atoms[atom].serial_number,
        trajectory: false,
    };
    toggle_pick(state, reference);
}

// The first two variants match the legacy Option<Vec3> encoding under bincode's standard config.
#[derive(Clone, Copy, Debug, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize)]
enum OrbitState {
    Free,
    Arc(lin_alg::f32::Vec3),
    ArcLocked(lin_alg::f32::Vec3),
}

#[derive(Clone, Debug, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize)]
pub struct SceneState {
    pub graphics: GraphicsState,
    pub aa_selection: crate::state::AaSelection,
    pub atom_mode: bool,
    pub filter: crate::state::DistFilter,
    pub nearby: u16,
    pub color_by_mol: bool,
    pub mesh_color: u8,
    pub active: Option<String>,
    pub orbit_selected: bool,
    pub background: (f32, f32, f32),
    pub ambient: ([f32; 4], f32),
    pub lights: Vec<LightState>,
    pub near: f32,
    pub fov: f32,
    pub depth: Option<(u16, u16)>,
    pub depth_auto: bool,
    orbit: OrbitState,
    pub visibility: Visibility,
    pub label_sizes: LabelSizes,
    pub view: MoleculeView,
    pub peptide_view: MoleculeView,
    pub residue_color: ResColoring,
    pub atom_charge: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<Representation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selections: Vec<NamedSelection>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hidden_defaults: Vec<String>,
    #[serde(default, skip_serializing_if = "Inspection::is_default")]
    pub inspection: Inspection,
    /// (Object key, visibility per `project::vis_to_byte`, chain visibility)
    pub objects: Vec<(String, u8, Vec<bool>)>,
    pub selection: String,
    /// Legacy contour, used when importing old projects.
    pub density_iso: f32,
    pub frame: Option<usize>,
    pub trajectory_set: Option<usize>,
    pub draw_trajectory: bool,
}

impl SceneState {
    pub fn validate(&self) -> Result<(), String> {
        self.inspection.validate()?;
        if !self.near.is_finite()
            || self.near <= 0.
            || !self.fov.is_finite()
            || !(0.01..3.13).contains(&self.fov)
            || !self.density_iso.is_finite()
        {
            return Err("Invalid scene camera or density level".into());
        }
        if self.layers.iter().any(|l| !l.valid()) {
            return Err("Invalid scene representation".into());
        }
        if [
            self.label_sizes.mol,
            self.label_sizes.protein,
            self.label_sizes.chain,
            self.label_sizes.residue,
            self.label_sizes.atom_sn,
        ]
        .iter()
        .any(|v| !v.is_finite() || !(LabelSizes::MIN..=LabelSizes::MAX).contains(v))
        {
            return Err("Invalid scene label sizes".into());
        }

        Ok(())
    }
    pub fn capture(state: &State, scene: &Scene) -> Self {
        Self {
            graphics: GraphicsState::capture(&state.to_save.graphics),
            aa_selection: state.ui.aa_selection.clone(),
            atom_mode: state.ui.view_sel_level == ViewSelLevel::AtomBond,
            filter: state.ui.dist_filter,
            nearby: state.ui.nearby_dist_thresh,
            color_by_mol: state.ui.color_by_mol,
            mesh_color: match state.ui.mesh_coloring {
                mol_defs::sfc_mesh::MeshColoring::Solid => 0,
                mol_defs::sfc_mesh::MeshColoring::Element => 1,
                mol_defs::sfc_mesh::MeshColoring::PartialCharge => 2,
                mol_defs::sfc_mesh::MeshColoring::Lipophilicity => 3,
            },
            active: state.active_mol().map(|m| expression::object_key(&m)),
            orbit_selected: state.ui.orbit_selected_atom,
            background: scene.background_color,
            ambient: (
                scene.lighting.ambient_color,
                scene.lighting.ambient_intensity,
            ),
            lights: scene
                .lighting
                .point_lights
                .iter()
                .map(LightState::capture)
                .collect(),
            near: scene.camera.near,
            fov: scene.camera.fov_y,
            depth: match state.to_save.depth_mode {
                DepthMode::Manual(v) => Some(v),
                _ => None,
            },
            depth_auto: state.to_save.depth_mode == DepthMode::Auto,
            orbit: match scene.input_settings.control_scheme {
                ControlScheme::Arc { center } => OrbitState::Arc(center),
                ControlScheme::ArcLocked { center } => OrbitState::ArcLocked(center),
                _ => OrbitState::Free,
            },
            visibility: state.ui.visibility.clone(),
            label_sizes: state.ui.label_sizes.clone(),
            view: state.ui.mol_view,
            peptide_view: state.ui.mol_view_peptide,
            residue_color: state.ui.res_coloring,
            atom_charge: state.ui.atom_color_by_charge,
            layers: state.to_save.representations.clone(),
            selections: state.to_save.named_selections.clone(),
            hidden_defaults: state.to_save.hidden_default_objects.clone(),
            inspection: state.to_save.inspection.clone(),
            objects: expression::objects(state)
                .iter()
                .map(|(_, _, m)| {
                    (
                        expression::object_key(m),
                        crate::project::vis_to_byte(m.common().visibility),
                        match m {
                            MolGenericRef::Peptide(p) => {
                                p.chains.iter().map(|c| c.visible).collect()
                            }
                            _ => Vec::new(),
                        },
                    )
                })
                .collect(),
            selection: expression::current_expression(state),
            density_iso: crate::reflection::DensityDisplay::default().contour,
            frame: state.volatile.md_local.viewer.current_snapshot,
            trajectory_set: state.volatile.md_local.viewer.mol_set_active,
            draw_trajectory: state.volatile.md_local.draw_md_mols,
        }
    }

    pub fn apply(&self, state: &mut State, scene: &mut Scene, updates: &mut EngineUpdates) {
        state.volatile.active_mol = self.active.as_ref().and_then(|key| {
            expression::objects(state)
                .iter()
                .find(|(_, _, m)| expression::object_key(m) == *key)
                .map(|(kind, index, _)| (*kind, *index))
        });

        let objects: Vec<_> = expression::objects(state)
            .iter()
            .map(|(t, i, m)| (*t, *i, expression::object_key(m)))
            .collect();
        for (kind, index, key) in objects {
            if let Some((_, visible, chains)) = self.objects.iter().find(|(k, _, _)| *k == key)
                && let Some(mut mol) = state.get_mol_mut(kind, index)
            {
                mol.common_mut().visibility = crate::project::vis_from_byte(*visible);
                if let mol_defs::molecules::MolGenericRefMut::Peptide(p) = mol {
                    for (chain, visible) in p.chains.iter_mut().zip(chains) {
                        chain.visible = *visible;
                    }
                }
            }
        }

        self.apply_view(state, scene, updates);
    }

    /// Projects already restore molecule visibility and selection by index.
    pub(crate) fn apply_view(
        &self,
        state: &mut State,
        scene: &mut Scene,
        updates: &mut EngineUpdates,
    ) {
        state.to_save.graphics = self.graphics.restore(&state.to_save.graphics);
        state.graphics_settings = state.to_save.graphics.to_engine();
        updates.graphics_settings = Some(state.graphics_settings.clone());
        state.ui.aa_selection = self.aa_selection.clone();
        state.ui.view_sel_level = if self.atom_mode {
            ViewSelLevel::AtomBond
        } else {
            ViewSelLevel::Residue
        };
        state.ui.dist_filter = self.filter;
        state.ui.nearby_dist_thresh = self.nearby;
        state.ui.color_by_mol = self.color_by_mol;
        state.ui.mesh_coloring = match self.mesh_color {
            1 => mol_defs::sfc_mesh::MeshColoring::Element,
            2 => mol_defs::sfc_mesh::MeshColoring::PartialCharge,
            3 => mol_defs::sfc_mesh::MeshColoring::Lipophilicity,
            _ => mol_defs::sfc_mesh::MeshColoring::Solid,
        };
        state.ui.orbit_selected_atom = self.orbit_selected;
        state.volatile.orbit_center = state.volatile.active_mol;
        if let Some((MolType::Peptide, i)) = state.volatile.active_mol {
            state.volatile.active_peptide = Some(i);
        }
        scene.background_color = self.background;
        scene.lighting.ambient_color = self.ambient.0;
        scene.lighting.ambient_intensity = self.ambient.1;
        scene.lighting.point_lights = self.lights.iter().map(LightState::restore).collect();
        updates.lighting = true;
        state.ui.visibility = self.visibility.clone();
        state.ui.label_sizes = self.label_sizes.clone();
        state.ui.mol_view = self.view;
        state.ui.mol_view_peptide = self.peptide_view;
        state.ui.res_coloring = self.residue_color;
        state.ui.atom_color_by_charge = self.atom_charge;
        state.to_save.representations = self.layers.clone();
        state.to_save.named_selections = self.selections.clone();
        state.to_save.hidden_default_objects = self.hidden_defaults.clone();
        state.to_save.inspection = self.inspection.clone();
        state.ui.inspection.colors = self.inspection.colors.clone();
        state.ui.inspection.charge_palette = self.inspection.charge_palette;
        state.ui.inspection.solid_colors = self.inspection.solid_colors.clone();
        state.to_save.depth_mode = if let Some(v) = self.depth {
            DepthMode::Manual(v)
        } else if self.depth_auto {
            DepthMode::Auto
        } else {
            DepthMode::Disabled
        };
        scene.input_settings.control_scheme = match self.orbit {
            OrbitState::Free => ControlScheme::FreeCamera,
            OrbitState::Arc(center) => ControlScheme::Arc { center },
            OrbitState::ArcLocked(center) => ControlScheme::ArcLocked { center },
        };
        crate::cam::level_horizon(scene);
        state.ui.selection = expression::evaluate(state, &self.selection)
            .map(Selection::Atoms)
            .unwrap_or(Selection::None);
        if let Some(frame) = self.frame
            && self
                .trajectory_set
                .is_some_and(|i| i < state.volatile.md_local.viewer.mol_sets.len())
            && frame < state.volatile.md_local.viewer.snapshots.len()
        {
            let viewer = &mut state.volatile.md_local.viewer;
            viewer.mol_set_active = self.trajectory_set;
            viewer.current_snapshot = Some(frame);
            viewer.slider_posit_ui = frame;
            viewer.playing = false;
            let _ = viewer.change_snapshot(frame);
        }
        state.volatile.md_local.draw_md_mols = self.draw_trajectory
            && state
                .volatile
                .md_local
                .viewer
                .get_active_mol_set()
                .is_some();
        state.volatile.flags.update_ss_mesh = true;
        state.volatile.flags.update_sas_coloring = true;
        state.to_save.save_flag = true;
        scene.camera.fov_y = self.fov;
        scene.camera.near = self.near;
        crate::cam::set_fog(state, &mut scene.camera);
        scene.camera.update_proj_mat();
        updates.camera = true;
    }
}

#[derive(Clone, Debug, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize)]
pub struct GraphicsState {
    msaa: crate::state::MsaaSetting,
    ao: u8,
    radius: f32,
    edges: Option<f32>,
    halos: Option<f32>,
}

impl GraphicsState {
    fn capture(g: &crate::prefs::Graphics) -> Self {
        Self {
            msaa: g.msaa,
            ao: match g.ambient_occlusion {
                graphics::AmbientOcclusion::None => 0,
                graphics::AmbientOcclusion::Ssao => 1,
                graphics::AmbientOcclusion::Gtao => 2,
            },
            radius: g.ssao_radius,
            edges: g.edge_cueing,
            halos: g.depth_aware_halos,
        }
    }

    fn restore(&self, current: &crate::prefs::Graphics) -> crate::prefs::Graphics {
        crate::prefs::Graphics {
            msaa: self.msaa,
            msaa_user_set: true,
            ambient_occlusion: match self.ao {
                1 => graphics::AmbientOcclusion::Ssao,
                2 => graphics::AmbientOcclusion::Gtao,
                _ => graphics::AmbientOcclusion::None,
            },
            ssao_radius: self.radius,
            edge_cueing: self.edges,
            depth_aware_halos: self.halos,
            floor_shadow_strength: current.floor_shadow_strength,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Encode, Decode, serde::Serialize, serde::Deserialize)]
pub struct LightState {
    kind: u8,
    direction: lin_alg::f32::Vec3,
    fov: f32,
    position: lin_alg::f32::Vec3,
    diffuse: [f32; 4],
    specular: [f32; 4],
    diffuse_intensity: f32,
    specular_intensity: f32,
}

impl LightState {
    fn capture(light: &graphics::PointLight) -> Self {
        let (kind, direction, fov) = match light.type_ {
            graphics::LightType::Omnidirectional => (0, lin_alg::f32::Vec3::new_zero(), 0.),
            graphics::LightType::Directional { direction, fov } => (1, direction, fov),
            graphics::LightType::Diffuse => (2, lin_alg::f32::Vec3::new_zero(), 0.),
        };

        Self {
            kind,
            direction,
            fov,
            position: light.position,
            diffuse: light.diffuse_color,
            specular: light.specular_color,
            diffuse_intensity: light.diffuse_intensity,
            specular_intensity: light.specular_intensity,
        }
    }

    fn restore(&self) -> graphics::PointLight {
        graphics::PointLight {
            type_: match self.kind {
                1 => graphics::LightType::Directional {
                    direction: self.direction,
                    fov: self.fov,
                },
                2 => graphics::LightType::Diffuse,
                _ => graphics::LightType::Omnidirectional,
            },
            position: self.position,
            diffuse_color: self.diffuse,
            specular_color: self.specular,
            diffuse_intensity: self.diffuse_intensity,
            specular_intensity: self.specular_intensity,
        }
    }
}
