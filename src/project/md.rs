//! Native MD inputs and trajectory molecule sets.

use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
};

use bincode::Decode;
use dynamics::MdConfig;
use mol_defs::molecules::{MolType, common::MoleculeCommon};
use serde::{Deserialize, Serialize};

use super::{
    MolSet, Molecule, RestoredMols,
    format::{MAX_SIDECAR, legacy_sidecar},
    invalid,
};
use crate::{
    md::viewer::ViewerMolSet,
    packets::{self, MD_INPUTS, MD_SET, Reader, Tag, Writer},
    selection::expression,
    state::State,
};

pub(crate) const MD_MOLECULE_SET_FILE: &str = "molecules.mcmd";
const INPUTS_FILE: &str = "inputs.mcmd";
const LEGACY_INPUTS_FILE: &str = "molchanica-md.bin";

const VIEWER: Tag = Tag(1, 1);
const CONFIG: Tag = Tag(2, 1);
const OPTIONS: Tag = Tag(3, 1);
const PARAMETERS: Tag = Tag(4, 1);
const MOLECULE: Tag = Tag(5, 1);

pub(crate) fn save_md_mol_set(path: &Path, set: &ViewerMolSet) -> io::Result<()> {
    packets::atomic_save(path, |file| {
        let mut out = Writer::new(file, MD_SET, MAX_SIDECAR)?;
        out.write(VIEWER, &MolSet::capture(set))?;

        out.finish()
    })
}

pub(crate) fn load_md_mol_set(path: &Path) -> io::Result<ViewerMolSet> {
    let mut file = File::open(path)?;
    let mut prefix = [0; 5];
    file.read_exact(&mut prefix)?;
    if &prefix == b"MCMS1" {
        return legacy_sidecar::<MolSet>(file)?.restore();
    }

    let mut input = Reader::new(file, MD_SET, MAX_SIDECAR)?;
    let mut viewer: Option<MolSet> = None;
    while let Some(packet) = input.next()? {
        match packet.tag {
            VIEWER => packet.decode_once(&mut viewer)?,
            _ => packet.skip()?,
        }
    }

    viewer
        .ok_or_else(|| invalid("Missing MD molecule set"))?
        .restore()
}

// Field order also matches the tail of the legacy MCMD1 record.
#[derive(Decode, Serialize, Deserialize)]
struct Options {
    peptide_only_near_ligs: bool,
    peptide_static: bool,
    alchemical: Option<f64>,
    gfnff: Option<(Option<f64>, Option<String>)>,
}

#[derive(Decode)]
struct SavedMdInputs {
    config: MdConfig,
    molecules: Vec<Molecule>,
    viewer: MolSet,
    parameters: Vec<(String, String)>,
    options: Options,
}

impl SavedMdInputs {
    fn read(mut file: File) -> io::Result<Self> {
        let mut prefix = [0; 5];
        file.read_exact(&mut prefix)?;
        if &prefix == b"MCMD1" {
            return legacy_sidecar(file);
        }

        let mut input = Reader::new(file, MD_INPUTS, MAX_SIDECAR)?;
        let mut config = None;
        let mut molecules = Vec::new();
        let mut viewer = None;
        let mut parameters = None;
        let mut options: Option<(usize, Options)> = None;
        while let Some(packet) = input.next()? {
            match packet.tag {
                CONFIG => packet.decode_once(&mut config)?,
                MOLECULE => molecules.push(packet.decode()?),
                VIEWER => packet.decode_once(&mut viewer)?,
                PARAMETERS => packet.decode_once(&mut parameters)?,
                OPTIONS => packet.decode_once(&mut options)?,
                _ => packet.skip()?,
            }
        }

        let (count, options) = options.ok_or_else(|| invalid("Missing MD options"))?;
        if count != molecules.len() {
            return Err(invalid("MD molecule count mismatch"));
        }

        Ok(Self {
            config: config.ok_or_else(|| invalid("Missing MD configuration"))?,
            molecules,
            viewer: viewer.ok_or_else(|| invalid("Missing MD viewer data"))?,
            parameters: parameters.ok_or_else(|| invalid("Missing MD parameters"))?,
            options,
        })
    }
}

pub(crate) struct MdInputs {
    pub config: MdConfig,
    pub viewer: ViewerMolSet,
    mols: RestoredMols,
    parameters: HashMap<String, bio_files::md_params::ForceFieldParams>,
    options: Options,
}

pub(crate) fn save_md_inputs(
    state: &State,
    set: &ViewerMolSet,
    config: &MdConfig,
    dir: &Path,
) -> io::Result<()> {
    let gfnff = state.selected_force_field().gfnff();
    if let Some(path) = gfnff.and_then(|set| set.parameter_file.as_ref()) {
        fs::copy(path, dir.join(".param_gfnff.xtb"))?;
    }

    let options = Options {
        peptide_only_near_ligs: state.ui.md.peptide_only_near_ligs,
        peptide_static: state.ui.md.peptide_static,
        alchemical: state
            .ui
            .md
            .alchemical_enabled
            .then_some(state.ui.md.alchemical_lambda),
        gfnff: gfnff.map(|set| (set.total_charge, set.alpb_solvent.clone())),
    };

    packets::atomic_save(&dir.join(INPUTS_FILE), |file| {
        let mut out = Writer::new(file, MD_INPUTS, MAX_SIDECAR)?;
        out.write(CONFIG, config)?;
        out.write(VIEWER, &MolSet::capture(set))?;

        let mut count = 0usize;
        let mut parameters = Vec::new();
        for (_, _, mol) in expression::objects(state) {
            let common = mol.common();
            if common.selected_for_md.is_none() || mol.mol_type() == MolType::Pocket {
                continue;
            }

            if let Some(params) = state.mol_specific_params.get(&common.ident) {
                parameters.push((
                    common.ident.clone(),
                    params.to_dat("Molchanica MD parameters"),
                ));
            }

            out.write(MOLECULE, &Molecule::capture(&mol, false))?;
            count += 1;
        }

        out.write(OPTIONS, &(count, options))?;
        out.write(PARAMETERS, &parameters)?;

        out.finish()
    })
}

impl MdInputs {
    pub(crate) fn file_name(dir: &Path) -> Option<&'static str> {
        [INPUTS_FILE, LEGACY_INPUTS_FILE]
            .into_iter()
            .find(|name| dir.join(name).is_file())
    }

    pub(crate) fn path(dir: &Path) -> Option<PathBuf> {
        Self::file_name(dir).map(|name| dir.join(name))
    }

    pub(crate) fn load(path: &Path) -> io::Result<Self> {
        let saved = SavedMdInputs::read(File::open(path)?)?;

        let mut mols = RestoredMols::default();
        for molecule in saved.molecules {
            molecule.restore(&mut mols, &[])?;
        }

        let parameters = saved
            .parameters
            .into_iter()
            .map(|(name, text)| {
                bio_files::md_params::ForceFieldParams::from_dat(&text).map(|params| (name, params))
            })
            .collect::<io::Result<_>>()?;

        Ok(Self {
            config: saved.config,
            viewer: saved.viewer.restore()?,
            mols,
            parameters,
            options: saved.options,
        })
    }

    pub(crate) fn apply(self, state: &mut State, dir: &Path) {
        fn select<T>(
            current: &mut Vec<T>,
            saved: Vec<T>,
            common: impl Fn(&mut T) -> &mut MoleculeCommon,
        ) {
            for mol in current.iter_mut() {
                common(mol).selected_for_md = None;
            }
            for mut mol in saved {
                let reference = common(&mut mol);
                let existing = current.iter_mut().map(&common).find(|existing| {
                    existing.selected_for_md.is_none()
                        && existing.ident == reference.ident
                        && existing.atom_posits == reference.atom_posits
                        && existing
                            .atoms
                            .iter()
                            .map(|a| a.element)
                            .eq(reference.atoms.iter().map(|a| a.element))
                });
                if let Some(existing) = existing {
                    existing.selected_for_md = reference.selected_for_md;
                } else {
                    current.push(mol);
                }
            }
        }

        select(&mut state.peptides, self.mols.peptides, |mol| {
            &mut mol.common
        });
        select(&mut state.ligands, self.mols.ligands, |mol| &mut mol.common);
        select(&mut state.lipids, self.mols.lipids, |mol| &mut mol.common);
        select(&mut state.nucleic_acids, self.mols.nucleic_acids, |mol| {
            &mut mol.common
        });

        state.mol_specific_params.extend(self.parameters);
        state.ui.md.peptide_only_near_ligs = self.options.peptide_only_near_ligs;
        state.ui.md.peptide_static = self.options.peptide_static;
        state.ui.md.alchemical_enabled = self.options.alchemical.is_some();
        if let Some(lambda) = self.options.alchemical {
            state.ui.md.alchemical_lambda = lambda;
            state.ui.md.alchemical_lambda_input = lambda.to_string();
        }
        if let Some((charge, solvent)) = self.options.gfnff
            && let Some(set) = state
                .force_fields
                .params
                .as_mut()
                .and_then(|p| p.gfnff_mut())
        {
            set.total_charge = charge;
            set.alpb_solvent = solvent;
            let path = dir.join(".param_gfnff.xtb");
            set.parameter_file = path.is_file().then_some(path);
        }

        state.force_fields.invalidate();
        state.refresh_force_fields();
    }
}
