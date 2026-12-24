//! Protein–ligand geometry checks and prepared Boltz-2 affinity requests.
//! Geometry, model confidence, and affinity remain separate results.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, hash_map::DefaultHasher},
    fs,
    hash::{Hash, Hasher},
    io,
    path::Path,
};

use bio_files::ResidueType;
use lin_alg::f64::Vec3;
use mol_defs::{
    mmcif_edit::{CifCategory, CifDoc, CifRow},
    molecules::{common::MoleculeCommon, peptide::MoleculePeptide},
};
use na_seq::{AaIdent, AminoAcid, Element};
use serde::Serialize;
use serde_json::{Value, json};

use crate::external_tools::{
    RunControl, Tool,
    remote::{self, ComputeTarget},
    shared_adapter::{self, AdapterResult},
    tool_form::FormContract,
};

pub const CONTACT_DISTANCE: f64 = 4.;
/// Conservative heavy-atom overlap screen, in Å.
pub const CLASH_OVERLAP: f64 = 0.8;

pub type Chains = BTreeSet<Option<usize>>;

pub struct ReceptorChain {
    pub source: Option<usize>,
    pub id: String,
    pub residues: Vec<usize>,
    pub sequence: String,
}

pub fn chain_id(i: usize) -> String {
    if i < 26 {
        char::from(b'A' + i as u8).to_string()
    } else {
        format!("P{}", i + 1)
    }
}

pub fn chain_label(protein: &MoleculePeptide, chain: Option<usize>) -> &str {
    chain
        .and_then(|i| protein.chains.get(i))
        .map(|c| c.id.as_str())
        .unwrap_or("Unassigned")
}

/// The preview, template and pocket constraints share this numbering.
pub fn receptor_chains(protein: &MoleculePeptide, selected: &Chains) -> Vec<ReceptorChain> {
    let mut chains: BTreeMap<_, _> = selected
        .iter()
        .enumerate()
        .map(|(i, &source)| {
            (
                source,
                ReceptorChain {
                    source,
                    id: chain_id(i),
                    residues: Vec::new(),
                    sequence: String::new(),
                },
            )
        })
        .collect();

    for (r, residue) in protein.residues.iter().enumerate() {
        let ResidueType::AminoAcid(aa) = residue.res_type else {
            continue;
        };
        let Some(atom) = residue
            .atoms
            .first()
            .and_then(|&i| protein.common.atoms.get(i))
        else {
            continue;
        };

        if let Some(chain) = chains.get_mut(&atom.chain) {
            chain.residues.push(r);
            chain.sequence.push_str(&aa.to_str(AaIdent::OneLetter));
        }
    }

    chains.into_values().collect()
}

pub fn residue_label(protein: &MoleculePeptide, residue: usize) -> String {
    let res = &protein.residues[residue];
    let name = match &res.res_type {
        ResidueType::AminoAcid(aa) => aa.ccd_code(),
        other => other.to_string(),
    };
    let chain = res
        .atoms
        .first()
        .and_then(|&i| protein.common.atoms.get(i))
        .and_then(|a| a.chain);

    format!(
        "{} {name} {}",
        chain_label(protein, chain),
        res.serial_number
    )
}

fn validate_coordinates(mol: &MoleculeCommon, selected: Option<&Chains>) -> Result<(), String> {
    if mol.is_2d {
        return Err("Generate or load a 3D conformer before assessing this pose.".into());
    }
    if mol.atoms.is_empty() || mol.atoms.len() != mol.atom_posits.len() {
        return Err("The molecule has missing atom coordinates.".into());
    }

    let included = |i: usize| selected.is_none_or(|chains| chains.contains(&mol.atoms[i].chain));

    if mol
        .atom_posits
        .iter()
        .enumerate()
        .any(|(i, p)| included(i) && (!p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite()))
    {
        return Err("The molecule contains nonfinite atom coordinates.".into());
    }

    let mut alternatives = mol
        .atoms
        .iter()
        .enumerate()
        .filter(|(i, _)| included(*i))
        .filter_map(|(_, a)| a.alt_conformation_id.as_deref())
        .filter(|id| !id.is_empty() && *id != "." && *id != "?")
        .collect::<Vec<_>>();
    alternatives.sort_unstable();
    alternatives.dedup();
    if alternatives.len() > 1 {
        return Err(
            "Choose one alternate conformation before assessing or templating this structure."
                .into(),
        );
    }
    Ok(())
}

/// Track displayed coordinates and chemistry, including edits and rigid transforms.
pub fn fingerprint(protein: &MoleculePeptide, ligand: &MoleculeCommon, chains: &Chains) -> u64 {
    let mut hash = DefaultHasher::new();
    chains.hash(&mut hash);
    for mol in [&protein.common, ligand] {
        mol.ident.hash(&mut hash);
        mol.path.hash(&mut hash);
        mol.is_2d.hash(&mut hash);
        for atom in &mol.atoms {
            atom.serial_number.hash(&mut hash);
            atom.element.hash(&mut hash);
            atom.residue.hash(&mut hash);
            atom.chain.hash(&mut hash);
            atom.alt_conformation_id.hash(&mut hash);
        }
        for position in &mol.atom_posits {
            position.x.to_bits().hash(&mut hash);
            position.y.to_bits().hash(&mut hash);
            position.z.to_bits().hash(&mut hash);
        }
        for bond in &mol.bonds {
            bond.atom_0.hash(&mut hash);
            bond.atom_1.hash(&mut hash);
            std::mem::discriminant(&bond.bond_type).hash(&mut hash);
        }
    }
    for residue in &protein.residues {
        residue.serial_number.hash(&mut hash);
        residue.res_type.to_string().hash(&mut hash);
        residue.atoms.hash(&mut hash);
    }

    hash.finish()
}

#[derive(Clone, Serialize)]
pub struct ResidueContact {
    pub residue: usize,
    pub label: String,
    pub closest_distance_a: f64,
    pub atom_pairs: usize,
}

#[derive(Clone, Serialize)]
pub struct Clash {
    pub protein_atom_sn: u32,
    pub ligand_atom_sn: u32,
    pub distance_a: f64,
    pub overlap_a: f64,
}

#[derive(Clone, Serialize)]
pub struct PoseReport {
    pub protein_identifier: String,
    pub ligand_identifier: String,
    pub chain_indices: Chains,
    pub fingerprint: u64,
    pub contact_distance_a: f64,
    pub clash_overlap_a: f64,
    pub ligand_heavy_atoms: usize,
    pub contacting_ligand_atoms: usize,
    pub contacts: Vec<ResidueContact>,
    pub clash_count: usize,
    /// At most 200 examples; `clash_count` counts every pair.
    pub clashes: Vec<Clash>,
    pub bond_length_outliers: Vec<String>,
}

/// Screen the displayed pose without optimization or affinity calculation.
pub fn assess_pose(
    protein: &MoleculePeptide,
    ligand: &MoleculeCommon,
    chains: &Chains,
) -> Result<PoseReport, String> {
    validate_coordinates(&protein.common, Some(chains))?;
    validate_coordinates(ligand, None)?;
    let receptor = receptor_chains(protein, chains);
    if receptor.is_empty() || receptor.iter().any(|c| c.residues.is_empty()) {
        return Err("Choose protein chains with observed amino-acid residues.".into());
    }

    let mut report = PoseReport {
        protein_identifier: protein.common.ident.clone(),
        ligand_identifier: ligand.ident.clone(),
        chain_indices: chains.clone(),
        fingerprint: fingerprint(protein, ligand, chains),
        contact_distance_a: CONTACT_DISTANCE,
        clash_overlap_a: CLASH_OVERLAP,
        ligand_heavy_atoms: 0,
        contacting_ligand_atoms: 0,
        contacts: Vec::new(),
        clash_count: 0,
        clashes: Vec::new(),
        bond_length_outliers: Vec::new(),
    };
    let cell = |p: Vec3| {
        (
            (p.x / CONTACT_DISTANCE).floor() as i64,
            (p.y / CONTACT_DISTANCE).floor() as i64,
            (p.z / CONTACT_DISTANCE).floor() as i64,
        )
    };

    let mut grid: HashMap<_, Vec<(usize, usize)>> = HashMap::new();
    let mut receptor_radius = 0_f64;
    for r in receptor.into_iter().flat_map(|chain| chain.residues) {
        for &a in &protein.residues[r].atoms {
            let Some(atom) = protein.common.atoms.get(a) else {
                return Err("Protein residue references a missing atom.".into());
            };
            if chains.contains(&atom.chain) && atom.element != Element::Hydrogen {
                receptor_radius = receptor_radius.max(atom.element.vdw_radius() as f64);
                grid.entry(cell(protein.common.atom_posits[a]))
                    .or_default()
                    .push((r, a));
            }
        }
    }

    let mut contacts: BTreeMap<usize, ResidueContact> = BTreeMap::new();
    for (l, atom) in ligand.atoms.iter().enumerate() {
        if atom.element == Element::Hydrogen {
            continue;
        }
        report.ligand_heavy_atoms += 1;
        let position = ligand.atom_posits[l];
        let (x, y, z) = cell(position);
        let mut contacting = false;
        let search_distance = CONTACT_DISTANCE
            .max(receptor_radius + atom.element.vdw_radius() as f64 - CLASH_OVERLAP);
        let reach = (search_distance / CONTACT_DISTANCE).ceil() as i64;
        for dx in -reach..=reach {
            for dy in -reach..=reach {
                for dz in -reach..=reach {
                    let (Some(nx), Some(ny), Some(nz)) =
                        (x.checked_add(dx), y.checked_add(dy), z.checked_add(dz))
                    else {
                        continue;
                    };
                    let Some(neighbors) = grid.get(&(nx, ny, nz)) else {
                        continue;
                    };
                    for &(r, a) in neighbors {
                        let distance = (position - protein.common.atom_posits[a]).magnitude();
                        if distance <= CONTACT_DISTANCE {
                            contacting = true;
                            let contact = contacts.entry(r).or_insert_with(|| ResidueContact {
                                residue: r,
                                label: residue_label(protein, r),
                                closest_distance_a: distance,
                                atom_pairs: 0,
                            });
                            contact.atom_pairs += 1;
                            contact.closest_distance_a = contact.closest_distance_a.min(distance);
                        }
                        let receptor_atom = &protein.common.atoms[a];
                        let overlap = atom.element.vdw_radius() as f64
                            + receptor_atom.element.vdw_radius() as f64
                            - distance;
                        if overlap > CLASH_OVERLAP {
                            report.clash_count += 1;
                            if report.clashes.len() < 200 {
                                report.clashes.push(Clash {
                                    protein_atom_sn: receptor_atom.serial_number,
                                    ligand_atom_sn: atom.serial_number,
                                    distance_a: distance,
                                    overlap_a: overlap,
                                });
                            }
                        }
                    }
                }
            }
        }
        report.contacting_ligand_atoms += usize::from(contacting);
    }
    if report.ligand_heavy_atoms == 0 {
        return Err("The ligand has no heavy atoms.".into());
    }
    report.contacts = contacts.into_values().collect();
    report
        .contacts
        .sort_by(|a, b| a.closest_distance_a.total_cmp(&b.closest_distance_a));
    for bond in &ligand.bonds {
        if bond.bond_type == bio_files::BondType::NotConnected {
            continue;
        }
        let Some(a) = ligand.atoms.get(bond.atom_0) else {
            return Err("A ligand bond references a missing atom.".into());
        };
        let Some(b) = ligand.atoms.get(bond.atom_1) else {
            return Err("A ligand bond references a missing atom.".into());
        };
        if a.element == Element::Hydrogen || b.element == Element::Hydrogen {
            continue;
        }
        let length =
            (ligand.atom_posits[bond.atom_0] - ligand.atom_posits[bond.atom_1]).magnitude();
        if !(0.7..=2.5).contains(&length) {
            report.bond_length_outliers.push(format!(
                "Atoms {}–{}: {length:.2} Å",
                a.serial_number, b.serial_number
            ));
        }
    }

    Ok(report)
}

pub struct PredictionOptions {
    pub job_name: String,
    pub use_template: bool,
    pub use_msa_server: bool,
    pub use_potentials: bool,
    pub structure_samples: u32,
    pub affinity_samples: u32,
    pub affinity_steps: u32,
    pub affinity_mw_correction: bool,
    pub force_pocket: bool,
    pub seed: u32,
    pub pocket_distance: f64,
}

impl Default for PredictionOptions {
    fn default() -> Self {
        Self {
            job_name: "binding".into(),
            use_template: true,
            use_msa_server: false,
            use_potentials: true,
            structure_samples: 1,
            affinity_samples: 5,
            affinity_steps: 200,
            affinity_mw_correction: false,
            force_pocket: false,
            seed: 0,
            pocket_distance: 6.,
        }
    }
}

// Boltz's PDB converter reopens a locked temporary file on Windows.
fn template_cif(protein: &MoleculePeptide, chains: &[ReceptorChain]) -> Result<String, String> {
    fn category(name: &str, fields: &str) -> CifCategory {
        CifCategory::new_loop(name, fields.split_whitespace().map(str::to_owned).collect())
    }

    let mut doc = CifDoc::new("data_receptor\n#\n").map_err(|e| e.to_string())?;
    let mut entities = category("_entity", "id type");
    let mut polymers = category("_entity_poly", "entity_id type");
    let mut sequence = category("_entity_poly_seq", "entity_id num mon_id hetero");
    let mut asym = category("_struct_asym", "id entity_id");
    let mut sites = category(
        "_atom_site",
        "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id \
         label_entity_id label_seq_id Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv \
         auth_seq_id auth_asym_id pdbx_PDB_model_num",
    );
    let mut entity_ids = HashMap::new();

    for chain in chains {
        let new = !entity_ids.contains_key(&chain.sequence);
        let entity = entity_ids
            .entry(&chain.sequence)
            .or_insert_with(|| (entities.len() + 1).to_string());
        if new {
            entities.push_row(CifRow::new(vec![entity.clone(), "polymer".into()]));
            polymers.push_row(CifRow::new(vec![entity.clone(), "polypeptide(L)".into()]));
        }

        asym.push_row(CifRow::new(vec![chain.id.clone(), entity.clone()]));
        for (i, &r) in chain.residues.iter().enumerate() {
            let residue = &protein.residues[r];
            let ResidueType::AminoAcid(aa) = residue.res_type else {
                unreachable!()
            };
            let monomer = aa.ccd_code();
            let number = (i + 1).to_string();
            if new {
                sequence.push_row(CifRow::new(vec![
                    entity.clone(),
                    number.clone(),
                    monomer.clone(),
                    "n".into(),
                ]));
            }

            for &a in &residue.atoms {
                let atom = protein
                    .common
                    .atoms
                    .get(a)
                    .ok_or("Missing template atom.")?;
                if atom.element == Element::Hydrogen || atom.chain != chain.source {
                    continue;
                }

                let p = protein.common.atom_posits[a];
                let name = atom
                    .type_in_res
                    .as_ref()
                    .map(ToString::to_string)
                    .or_else(|| atom.type_in_res_general.clone())
                    .ok_or_else(|| {
                        format!("Missing atom name in {}.", residue_label(protein, r))
                    })?;

                let (group, name) = if aa == AminoAcid::Cit {
                    ("HETATM", bio_files::cir_atom_name(&name, true).to_owned())
                } else {
                    ("ATOM", name)
                };

                sites.push_row(CifRow::new(vec![
                    group.into(),
                    (sites.len() + 1).to_string(),
                    atom.element.to_letter(),
                    name,
                    ".".into(),
                    monomer.clone(),
                    chain.id.clone(),
                    entity.clone(),
                    number.clone(),
                    format!("{:.6}", p.x),
                    format!("{:.6}", p.y),
                    format!("{:.6}", p.z),
                    atom.occupancy.unwrap_or(1.).to_string(),
                    "0".into(),
                    number.clone(),
                    chain.id.clone(),
                    "1".into(),
                ]));
            }
        }
    }

    for category in [entities, polymers, sequence, asym, sites] {
        doc.insert_category(None, category);
    }

    Ok(doc.to_text())
}

/// Boltz regenerates the ligand pose from the submitted chemical identity.
pub struct PredictionRequest {
    pub payload: Value,
    template: Option<(String, Vec<String>)>,
    pub provenance: Value,
}

impl PredictionRequest {
    pub fn new(
        protein: &MoleculePeptide,
        ligand: &MoleculeCommon,
        selected: &Chains,
        ligand_input: &str,
        pocket_residues: &[usize],
        options: &PredictionOptions,
        target: ComputeTarget,
    ) -> Result<Self, String> {
        let ligand_input = ligand_input.trim();
        if ligand_input.is_empty()
            || ligand_input.contains(char::is_whitespace)
            || ligand_input.len() > 100_000
        {
            return Err("Supply one ligand as SMILES or a CCD_ code.".into());
        }

        let ccd = ligand_input
            .get(..4)
            .is_some_and(|s| s.eq_ignore_ascii_case("CCD_"))
            .then(|| ligand_input[4..].to_ascii_uppercase());
        if ccd
            .as_ref()
            .is_some_and(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_alphanumeric()))
        {
            return Err("Enter a component ID after CCD_.".into());
        }

        if !(1..=50).contains(&options.structure_samples)
            || !(1..=50).contains(&options.affinity_samples)
            || !(1..=1000).contains(&options.affinity_steps)
            || !(4.0..=20.).contains(&options.pocket_distance)
        {
            return Err("Invalid prediction sample count, step count or pocket distance.".into());
        }

        let chains = receptor_chains(protein, selected);
        if chains.is_empty() || chains.iter().any(|c| c.residues.is_empty()) {
            return Err("Choose protein chains with observed amino-acid residues.".into());
        }

        let binder = chain_id(chains.len());
        let mut molecules = Vec::new();
        let mut mapping = Vec::new();
        let mut contacts = Vec::new();
        let mut groups: Vec<(&ReceptorChain, Vec<&str>)> = Vec::new();
        for chain in &chains {
            if chain.sequence.len() != chain.residues.len()
                || !chain
                    .sequence
                    .chars()
                    .all(|aa| "ACDEFGHIKLMNPQRSTVWYX".contains(aa))
            {
                return Err(format!(
                    "Chain {} needs modified-residue input in Predict structure.",
                    chain_label(protein, chain.source)
                ));
            }

            if let Some((_, ids)) = groups
                .iter_mut()
                .find(|(c, _)| c.sequence == chain.sequence)
            {
                ids.push(&chain.id);
            } else {
                groups.push((chain, vec![&chain.id]));
            }

            for (i, &r) in chain.residues.iter().enumerate() {
                mapping.push(json!({
                    "boltz_chain": chain.id, "boltz_position": i + 1,
                    "source_residue_index": r, "source_label": residue_label(protein, r)
                }));
                if pocket_residues.contains(&r) {
                    contacts.push(json!([chain.id, i + 1]));
                }
            }
        }

        if contacts.len() != pocket_residues.len() {
            return Err("Check the pocket residues against the selected protein chains.".into());
        }
        if groups.len() > 25 || groups.iter().any(|(_, ids)| ids.len() > 64) {
            return Err(
                "Select up to 25 distinct protein sequences with up to 64 copies each.".into(),
            );
        }

        for (chain, ids) in groups {
            let mut sequence = String::new();
            let mut modifications = Vec::new();
            for (i, &r) in chain.residues.iter().enumerate() {
                if protein.residues[r].res_type == ResidueType::AminoAcid(AminoAcid::Cit) {
                    sequence.push('R');
                    modifications.push(json!({"position": i + 1, "residue": "CIR"}));
                } else {
                    sequence.push(chain.sequence.as_bytes()[i] as char);
                }
            }

            molecules.push(json!({"type": "protein", "id": ids.join(","), "sequence": sequence, "modifications": modifications}));
        }
        molecules.push(json!({"type": "ligand", "id": binder, "ligand": ligand_input}));

        let mut values = FormContract::load("boltz2")?.defaults();
        values.insert("job_name".into(), options.job_name.clone());
        values.insert("sequence_molecules".into(), json!(molecules).to_string());
        values.insert(
            "properties".into(),
            json!([{"affinity": {"binder": binder}}]).to_string(),
        );
        if !contacts.is_empty() {
            values.insert(
                "constraints".into(),
                json!([{"pocket": {
                    "binder": binder, "contacts": contacts,
                    "max_distance": options.pocket_distance, "force": options.force_pocket
                }}])
                .to_string(),
            );
        }

        for (name, value) in [
            ("use_msa_server", options.use_msa_server.to_string()),
            ("use_potentials", options.use_potentials.to_string()),
            ("diffusion_samples", options.structure_samples.to_string()),
            (
                "diffusion_samples_affinity",
                options.affinity_samples.to_string(),
            ),
            (
                "sampling_steps_affinity",
                options.affinity_steps.to_string(),
            ),
            (
                "affinity_mw_correction",
                options.affinity_mw_correction.to_string(),
            ),
            ("seed", options.seed.to_string()),
        ] {
            values.insert(name.into(), value);
        }

        let payload = shared_adapter::payload(Tool::Boltz2, &values, "parameters", &HashMap::new())
            .map_err(|e| e.to_string())?;
        let template = if options.use_template && target == ComputeTarget::Local {
            validate_coordinates(&protein.common, Some(selected))?;
            let ids = chains.iter().map(|c| c.id.clone()).collect();

            Some((template_cif(protein, &chains)?, ids))
        } else {
            None
        };

        let snapshot = |mol: &MoleculeCommon| {
            json!({
                "identifier": mol.ident, "name": mol.name, "path": mol.path,
                "atoms": mol.atoms.iter().enumerate().map(|(i, a)| json!({
                    "serial": a.serial_number, "element": a.element.to_letter(),
                    "residue_index": a.residue, "chain_index": a.chain,
                    "position_a": mol.atom_posits.get(i).map(|p| [p.x, p.y, p.z])
                })).collect::<Vec<_>>(),
                "bonds": mol.bonds.iter().map(|b| json!({
                    "atoms": [b.atom_0, b.atom_1], "type": b.bond_type.to_string()
                })).collect::<Vec<_>>()
            })
        };

        Ok(Self {
            payload,
            provenance: json!({
                "molchanica_version": crate::VERSION,
                "job_name": options.job_name,
                "backend": "boltz2", "coordinates_regenerated": true,
                "protein_chain_indices": selected, "ligand_chain": binder,
                "ligand_smiles": ccd.is_none().then_some(ligand_input), "ligand_ccd": ccd,
                "protein": snapshot(&protein.common), "displayed_ligand": snapshot(ligand),
                "residue_mapping": mapping,
                "pocket_residue_indices": pocket_residues,
                "uses_template": template.is_some(),
                "scope": "Selected protein chains and one small molecule. Waters and cofactors excluded."
            }),
            template,
        })
    }

    fn prepare(mut self, directory: &Path) -> io::Result<Value> {
        fs::write(
            directory.join("binding-input.json"),
            serde_json::to_vec_pretty(&self.provenance)?,
        )?;
        if let Some((template, ids)) = self.template {
            let path = directory.join("receptor.cif");
            fs::write(&path, template)?;
            self.payload["templates"] = Value::String(
                json!([{"cif": std::path::absolute(path)?, "chain_id": ids, "template_id": ids}])
                    .to_string(),
            );
        }

        Ok(self.payload)
    }

    pub fn run(self, control: &RunControl) -> io::Result<AdapterResult> {
        shared_adapter::run_prepared(Tool::Boltz2, control, |directory| self.prepare(directory))
    }

    /// Remote jobs use sequences only.
    pub fn run_remote(
        mut self,
        token: Option<String>,
        control: &RunControl,
    ) -> io::Result<AdapterResult> {
        self.template = None;
        self.provenance["uses_template"] = json!(false);

        remote::run_prepared(Tool::Boltz2, token, control, |directory| {
            self.prepare(directory)
        })
    }
}

/// Read just the mapping and labels, even for large saved coordinate snapshots.
#[derive(serde::Deserialize)]
pub struct SavedBinding {
    pub job_name: String,
    pub ligand_smiles: Option<String>,
    pub ligand_ccd: Option<String>,
    ligand_chain: Option<String>,
    protein: SavedProtein,
    residue_mapping: Vec<MappedResidue>,
}

#[derive(serde::Deserialize)]
struct SavedProtein {
    identifier: String,
    name: Option<String>,
}

#[derive(serde::Deserialize)]
struct MappedResidue {
    boltz_chain: String,
    boltz_position: usize,
    source_residue_index: usize,
    source_label: String,
}

impl SavedBinding {
    pub fn protein_name(&self) -> &str {
        self.protein
            .name
            .as_deref()
            .unwrap_or(&self.protein.identifier)
    }

    /// Geometric contacts in the generated model, labelled in the source numbering.
    pub fn contacts(&self, path: &Path) -> Result<Vec<ResidueContact>, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let doc = CifDoc::new(&text).map_err(|e| e.to_string())?;
        let sites = doc
            .category("_atom_site")
            .ok_or("Missing atom sites in the model.")?;
        let col = |tag| {
            sites
                .col(tag)
                .ok_or_else(|| format!("Missing atom field {tag}."))
        };
        let chain = col("label_asym_id")?;
        let seq = col("label_seq_id")?;
        let element = col("type_symbol")?;
        let (x, y, z) = (col("Cartn_x")?, col("Cartn_y")?, col("Cartn_z")?);
        let position = |row: &CifRow| -> Result<Vec3, String> {
            let coord = |i| {
                row.get(i)
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or("Invalid model coordinates.")
            };

            Ok(Vec3::new(coord(x)?, coord(y)?, coord(z)?))
        };

        let binder = self.ligand_chain.as_deref().unwrap_or("B");
        let heavy = || {
            sites
                .rows()
                .iter()
                .filter(|row| !matches!(row.get(element), "H" | "D"))
        };
        let ligand = heavy()
            .filter(|row| row.get(chain) == binder)
            .map(position)
            .collect::<Result<Vec<_>, _>>()?;
        if ligand.is_empty() {
            return Err("No ligand coordinates in this model.".into());
        }

        let mapping: HashMap<_, _> = self
            .residue_mapping
            .iter()
            .map(|r| ((r.boltz_chain.as_str(), r.boltz_position), r))
            .collect();
        let mut contacts = BTreeMap::new();
        for row in heavy().filter(|row| row.get(chain) != binder) {
            let number = row
                .get(seq)
                .parse::<usize>()
                .map_err(|_| "Missing model residue number.")?;
            let res = mapping
                .get(&(row.get(chain), number))
                .ok_or("The model does not match the saved residue mapping.")?;
            let p = position(row)?;
            for &q in &ligand {
                let distance = (p - q).magnitude();
                if distance > CONTACT_DISTANCE {
                    continue;
                }

                let contact =
                    contacts
                        .entry(res.source_residue_index)
                        .or_insert_with(|| ResidueContact {
                            residue: res.source_residue_index,
                            label: res.source_label.clone(),
                            closest_distance_a: distance,
                            atom_pairs: 0,
                        });
                contact.atom_pairs += 1;
                contact.closest_distance_a = contact.closest_distance_a.min(distance);
            }
        }

        let mut contacts: Vec<_> = contacts.into_values().collect();
        contacts.sort_by(|a, b| a.closest_distance_a.total_cmp(&b.closest_distance_a));

        Ok(contacts)
    }
}

/// Missing or invalid predictions never become zeros.
#[derive(Debug)]
pub struct AffinityPrediction {
    pub log_ic50_um: Option<f64>,
    pub binder_probability: Option<f64>,
}

impl AffinityPrediction {
    pub fn parse(value: &Value) -> Result<Self, String> {
        Self::parse_head(value, "")
    }

    pub fn parse_head(value: &Value, suffix: &str) -> Result<Self, String> {
        let number = |field: &str| -> Result<Option<f64>, String> {
            let key = format!("{field}{suffix}");

            match value.get(&key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .map(Some)
                    .ok_or_else(|| format!("Invalid Boltz output: {key}")),
            }
        };

        let log_ic50_um = number("affinity_pred_value")?;
        let binder_probability = number("affinity_probability_binary")?;
        if binder_probability.is_some_and(|p| !(0.0..=1.).contains(&p)) {
            return Err("Boltz binder probability is outside 0–1.".into());
        }
        if log_ic50_um.is_none() && binder_probability.is_none() {
            return Err("The affinity file contains neither affinity prediction head.".into());
        }

        Ok(Self {
            log_ic50_um,
            binder_probability,
        })
    }
}
