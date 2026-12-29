//! Session cache and background loading for the Rhea viewer, and M-CSA lookups.

use std::{
    collections::{HashMap, HashSet},
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
};

use bio_apis::{
    mcsa, pdbe,
    rhea::{self, Reaction},
};
use mol_defs::molecules::{MolGenericRef, MolIdent, MolIdentType, MolType, peptide::MoleculePeptide};
use na_seq::AminoAcid;

use crate::{
    file_io::download_mols::{DownloadedSmallMol, load_sdf_chebi},
    selection::aa_res_matches,
    state::State,
    threads::start_all_idents_lookup,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Query {
    Chebi(u32),
    UniProt(Vec<String>),
    Pdb(String),
}

impl Query {
    pub fn protein(mol: &MoleculePeptide) -> Self {
        let mut accessions: Vec<_> = mol
            .sifts_mapping
            .iter()
            .flatten()
            .map(|m| m.accession.clone())
            .collect();
        accessions.sort();
        accessions.dedup();

        if accessions.is_empty() {
            Self::Pdb(mol.common.ident.clone())
        } else {
            Self::UniProt(accessions)
        }
    }

    pub fn search_links(&self) -> Vec<(String, String)> {
        match self {
            Self::Chebi(id) => vec![
                (
                    format!("CHEBI:{id}"),
                    format!("https://www.rhea-db.org/rhea?query=CHEBI%3A{id}"),
                ),
                (
                    "Exact ChEBI match".to_owned(),
                    format!("https://www.rhea-db.org/rhea?query=chebi_exact%3A{id}"),
                ),
            ],
            Self::UniProt(accessions) => accessions
                .iter()
                .map(|accession| {
                    (
                        format!("UniProt {accession}"),
                        format!("https://www.rhea-db.org/rhea?query=uniprot%3A{accession}"),
                    )
                })
                .collect(),
            Self::Pdb(_) => Vec::new(),
        }
    }
}

/// Caps M-CSA entries per lookup; common cofactors span hundreds of EC numbers.
const MCSA_MAX_ENTRIES: usize = 100;
/// EC numbers per M-CSA request, keeping URLs short.
const MCSA_EC_CHUNK: usize = 40;

/// How an M-CSA entry matched, strongest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum McsaMatch {
    /// The entry lists one of the protein's UniProt accessions.
    UniProt,
    /// A Rhea reaction cross-references the entry.
    RheaXref,
    /// The entry shares an EC number with a Rhea reaction.
    Ec,
}

impl McsaMatch {
    pub fn label(self) -> &'static str {
        match self {
            Self::UniProt => "This protein:",
            Self::RheaXref => "Linked from Rhea:",
            Self::Ec => "Same EC number:",
        }
    }
}

pub struct McsaHit {
    pub id: u32,
    pub name: String,
    pub url: String,
    pub ecs: Vec<String>,
    pub matched: McsaMatch,
    /// Sorted by chain and residue number.
    pub residues: Vec<mcsa::CatalyticResidue>,
}

pub enum McsaEntry {
    Loading(Receiver<Result<Vec<McsaHit>, String>>),
    /// Hits are sorted strongest match first; `selected` starts at the first.
    Ready {
        hits: Vec<McsaHit>,
        selected: usize,
    },
    Failed(String),
}

pub struct Results {
    pub query: Query,
    pub reactions: Vec<Reaction>,
    pub warnings: Vec<String>,
    pub mappings: Vec<pdbe::SiftsUniprotMapping>,
}

pub enum Entry {
    Loading(Receiver<Result<Results, String>>),
    Ready(Results),
    Failed(String),
}

struct PendingLigand {
    ident: String,
    started: bool,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum ParticipantAction {
    #[default]
    OpenChebiPage,
    Download,
    OpenRheaPage,
}

/// Kept outside MoleculeSmall so cached API responses do not alter saved molecule formats.
/// Queries, including empty results, survive closing the popup and switching molecules.
#[derive(Default)]
pub struct ReactionsState {
    pub chemistry: crate::ui::chemistry::Workspace,
    target: Option<(MolType, usize, String)>,
    pub diagrams: crate::mol_diagrams::DiagramCache,
    pub participant_action: ParticipantAction,
    pub download_message: Option<String>,
    pub download_error: Option<String>,
    pub downloads: HashMap<u32, Receiver<Result<DownloadedSmallMol, String>>>,
    pub title: String,
    pub pubchem_cid: Option<u32>,
    pub selected: Option<Query>,
    pub cache: HashMap<Query, Entry>,
    pub page: usize,
    pub message: Option<String>,
    /// Keyed by the resolved query, i.e. UniProt accessions rather than a PDB ID.
    pub mcsa: HashMap<Query, McsaEntry>,
    /// Chain IDs unchecked beside the M-CSA catalytic residues. Marking the active site from
    /// those skips residues in these chains.
    pub mcsa_chains_excluded: HashSet<String>,
    /// The protein this was opened for, if any. M-CSA catalytic residues map to its residues.
    pub peptide_ident: Option<String>,
    pending_ligand: Option<PendingLigand>,
}

impl ReactionsState {
    pub fn download(&mut self, id: u32) {
        if self.downloads.contains_key(&id) {
            return;
        }

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let result = load_sdf_chebi(id)
                .map_err(|error| format!("Unable to download CHEBI:{id}: {error:?}"));
            let _ = tx.send(result);
        });
        self.downloads.insert(id, rx);
        self.download_error = None;
        self.download_message = None;
    }

    pub fn take_downloads(&mut self) -> Vec<(u32, Result<DownloadedSmallMol, String>)> {
        let mut completed = Vec::new();
        self.downloads.retain(|&id, rx| {
            let result = match rx.try_recv() {
                Ok(result) => result,
                Err(TryRecvError::Disconnected) => Err(format!(
                    "The download of CHEBI:{id} stopped before returning a result."
                )),
                Err(TryRecvError::Empty) => return true,
            };
            completed.push((id, result));
            false
        });
        completed
    }

    pub fn load(&mut self, query: Query) {
        if self.cache.contains_key(&query) {
            return;
        }

        let (tx, rx) = mpsc::channel();
        let requested = query.clone();
        thread::spawn(move || {
            let _ = tx.send(load_reactions(requested));
        });
        self.cache.insert(query, Entry::Loading(rx));
    }

    fn select(&mut self, query: Query) {
        self.load(query.clone());
        self.selected = Some(query);
        self.message = None;
    }

    pub fn show_chebi_participant(&mut self, id: u32, name: String) {
        self.title = name;
        self.pubchem_cid = None;
        self.page = 0;
        self.pending_ligand = None;
        self.peptide_ident = None;
        self.download_message = None;
        self.download_error = None;
        self.select(Query::Chebi(id));
    }

    /// Search M-CSA for the Rhea results cached under `rhea_query`. Repeats the search if it failed.
    pub fn search_mcsa(&mut self, rhea_query: &Query) {
        let Some(Entry::Ready(results)) = self.cache.get(rhea_query) else {
            return;
        };
        let query = results.query.clone();

        if matches!(
            self.mcsa.get(&query),
            Some(McsaEntry::Ready { .. } | McsaEntry::Loading(_))
        ) {
            return;
        }

        let mut xref_ids: Vec<u32> = results
            .reactions
            .iter()
            .flat_map(Reaction::mcsa_ids)
            .collect();
        xref_ids.sort();
        xref_ids.dedup();

        // M-CSA only matches complete EC numbers.
        let mut ecs: Vec<String> = results
            .reactions
            .iter()
            .flat_map(|r| r.ec_numbers.iter())
            .filter(|ec| !ec.contains('-'))
            .cloned()
            .collect();
        ecs.sort();
        ecs.dedup();

        let (tx, rx) = mpsc::channel();
        let requested = query.clone();
        thread::spawn(move || {
            let _ = tx.send(load_mcsa(&requested, &xref_ids, &ecs));
        });

        self.mcsa.insert(query, McsaEntry::Loading(rx));
    }

    pub fn poll(&mut self) -> bool {
        let mut pending = !self.downloads.is_empty();

        for entry in self.mcsa.values_mut() {
            let McsaEntry::Loading(rx) = entry else {
                continue;
            };

            match rx.try_recv() {
                Ok(Ok(hits)) => *entry = McsaEntry::Ready { hits, selected: 0 },
                Ok(Err(error)) => *entry = McsaEntry::Failed(error),
                Err(TryRecvError::Disconnected) => {
                    *entry = McsaEntry::Failed(
                        "The M-CSA lookup stopped before returning a result.".to_owned(),
                    );
                }
                Err(TryRecvError::Empty) => pending = true,
            }
        }

        for entry in self.cache.values_mut() {
            let Entry::Loading(rx) = entry else {
                continue;
            };

            match rx.try_recv() {
                Ok(Ok(results)) => *entry = Entry::Ready(results),
                Ok(Err(error)) => *entry = Entry::Failed(error),
                Err(TryRecvError::Disconnected) => {
                    *entry = Entry::Failed(
                        "The Rhea lookup stopped before returning a result.".to_owned(),
                    );
                }
                Err(TryRecvError::Empty) => pending = true,
            }
        }
        pending
    }
}

fn load_reactions(query: Query) -> Result<Results, String> {
    let mut mappings = Vec::new();
    let query = match query {
        Query::Pdb(ref pdb) => {
            mappings = pdbe::load_uniprot_mappings(pdb)
                .map_err(|e| format!("Unable to load UniProt mappings for {pdb}: {e:?}"))?;
            let mut accessions: Vec<_> = mappings.iter().map(|m| m.accession.clone()).collect();
            accessions.sort();
            accessions.dedup();
            if accessions.is_empty() {
                return Err(format!("No UniProt mappings found for {pdb}."));
            }
            Query::UniProt(accessions)
        }
        other => other,
    };

    let mut results = Results {
        query: query.clone(),
        reactions: Vec::new(),
        warnings: Vec::new(),
        mappings,
    };
    match query {
        Query::Chebi(id) => {
            // Fetch all results; pagination belongs to the viewer, not a six-record API cap.
            results.reactions = rhea::reactions_from_chebi_exact(id, None)
                .map_err(|e| format!("Unable to load reactions for CHEBI:{id}: {e:?}"))?;
        }
        Query::UniProt(accessions) => {
            for accession in accessions {
                match rhea::reactions_from_uniprot(&accession, None) {
                    Ok(reactions) => results.reactions.extend(reactions),
                    Err(e) => results.warnings.push(format!("UniProt {accession}: {e:?}")),
                }
            }
        }
        Query::Pdb(_) => unreachable!(),
    }

    // A multichain protein can have multiple accessions annotating the same reaction.
    results.reactions.sort_by_key(|reaction| reaction.id);
    results.reactions.dedup_by_key(|reaction| reaction.id);
    Ok(results)
}

/// Find M-CSA entries by UniProt accession, Rhea cross-reference, then shared EC number. M-CSA's
/// API can't filter by ChEBI ID, so small molecules rely on their Rhea reactions.
fn load_mcsa(query: &Query, xref_ids: &[u32], ecs: &[String]) -> Result<Vec<McsaHit>, String> {
    fn add(hits: &mut Vec<McsaHit>, entries: Vec<mcsa::Entry>, matched: McsaMatch) {
        for entry in entries {
            if hits.len() >= MCSA_MAX_ENTRIES || hits.iter().any(|h| h.id == entry.mcsa_id) {
                continue;
            }
            hits.push(McsaHit {
                id: entry.mcsa_id,
                url: entry.url(),
                name: entry.enzyme_name,
                ecs: entry.all_ecs,
                matched,
                residues: entry.residues,
            });
        }
    }

    let err = |e: bio_apis::ReqError| format!("Unable to search M-CSA: {e:?}");
    let mut hits = Vec::new();

    if let Query::UniProt(accessions) = query {
        for accession in accessions {
            let entries = mcsa::entries_from_uniprot(accession, Some(MCSA_MAX_ENTRIES as u32))
                .map_err(err)?;
            add(&mut hits, entries, McsaMatch::UniProt);
        }
    }

    add(
        &mut hits,
        mcsa::entries_from_ids(xref_ids).map_err(err)?,
        McsaMatch::RheaXref,
    );

    for chunk in ecs.chunks(MCSA_EC_CHUNK) {
        if hits.len() >= MCSA_MAX_ENTRIES {
            break;
        }
        let entries = mcsa::entries_from_ec(chunk, Some(MCSA_MAX_ENTRIES as u32)).map_err(err)?;
        add(&mut hits, entries, McsaMatch::Ec);
    }

    hits.sort_by_key(|h| (h.matched, h.id));

    // Residues embedded in entries lack annotations; keep them only if this request fails.
    let ids: Vec<u32> = hits.iter().map(|h| h.id).collect();
    match mcsa::residues_from_entries(&ids) {
        Ok(residues) => {
            let mut by_entry: HashMap<u32, Vec<mcsa::CatalyticResidue>> = HashMap::new();
            for residue in residues {
                by_entry.entry(residue.mcsa_id).or_default().push(residue);
            }
            for hit in &mut hits {
                if let Some(residues) = by_entry.remove(&hit.id) {
                    hit.residues = residues;
                }
            }
        }
        Err(e) => eprintln!("Unable to load M-CSA residue annotations: {e:?}"),
    }

    for hit in &mut hits {
        hit.residues.sort_by_cached_key(|r| {
            let chain = r.reference_chain();
            (
                chain.map(|c| c.chain_name.clone()),
                chain.and_then(|c| c.auth_resid.or(c.resid)),
                r.function_location_abv.clone(),
            )
        });
    }

    Ok(hits)
}

#[derive(Default)]
pub struct McsaMapping {
    pub matched: Vec<usize>,
    pub mismatched: Vec<(usize, String)>,
}

/// Map positions first, then check the amino acid in the loaded structure.
pub fn mcsa_residue_matches(
    mol: &MoleculePeptide,
    residue: &mcsa::CatalyticResidue,
    results: &Results,
) -> McsaMapping {
    let mut result = McsaMapping::default();
    let Query::UniProt(accessions) = &results.query else {
        return result;
    };

    let mappings = mol
        .sifts_mapping
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(&results.mappings);

    for seq in &residue.residue_sequences {
        let Some(position) = seq
            .resid
            .and_then(|r| u32::try_from(r).ok())
            .filter(|&n| n > 0)
        else {
            continue;
        };

        if !accessions.contains(&seq.uniprot_id) {
            continue;
        }

        let aa = seq.code.trim().parse::<AminoAcid>().ok();
        let mut check = |i: usize, sn| {
            let Some(res) = mol.residues.get(i).filter(|r| r.serial_number == sn) else {
                return;
            };

            if aa.is_some_and(|aa| aa_res_matches(res, aa, sn)) {
                result.matched.push(i);
            } else {
                result.mismatched.push((i, seq.code.clone()));
            }
        };

        if mappings.is_empty() {
            for i in 0..mol.residues.len() {
                check(i, position);
            }

            continue;
        }

        let segments = mappings
            .iter()
            .filter(|m| m.accession == seq.uniprot_id)
            .flat_map(|m| &m.mappings)
            .filter(|seg| (seg.unp_start..=seg.unp_end).contains(&position));

        for seg in segments {
            // SIFTS residue numbers use mmCIF label_seq_id.
            let sn = i64::from(seg.start.residue_number) + i64::from(position - seg.unp_start);
            let Ok(sn) = u32::try_from(sn) else {
                continue;
            };

            for chain in mol.chains.iter().filter(|c| c.id == seg.struct_asym_id) {
                for &i in &chain.residues {
                    check(i, sn);
                }
            }
        }
    }

    result.matched.sort_unstable();
    result.matched.dedup();
    result.mismatched.sort_unstable();
    result.mismatched.dedup();

    result
}

pub fn open_url(url: &str) {
    if let Err(e) = webbrowser::open(url) {
        eprintln!("Unable to open {url} in the browser: {e}");
    }
}

pub fn showing_active(state: &State) -> bool {
    let Some((kind, i, ident)) = &state.ui.reactions.target else {
        return false;
    };

    state.volatile.active_mol == Some((*kind, *i))
        && state.active_mol().is_some_and(|m| m.common().ident == *ident)
}

pub fn open_for_active(state: &mut State) {
    let Some(mol) = state.active_mol() else {
        return;
    };
    let title = mol.name().into_owned();
    let pubchem_cid = match mol {
        MolGenericRef::Small(mol) => match mol.get_ident(MolIdentType::PubChem) {
            Some(MolIdent::PubChem(cid)) => Some(*cid),
            _ => None,
        },
        _ => None,
    };
    let (query, pending_ligand) = match mol {
        MolGenericRef::Small(mol) => match mol.get_ident(MolIdentType::Chebi) {
            Some(MolIdent::Chebi(id)) => (Some(Query::Chebi(*id)), None),
            _ => (
                None,
                Some(PendingLigand {
                    ident: mol.common.ident.clone(),
                    started: false,
                }),
            ),
        },
        MolGenericRef::Peptide(mol) => (Some(Query::protein(mol)), None),
        _ => return,
    };

    let peptide_ident = match mol {
        MolGenericRef::Peptide(mol) => Some(mol.common.ident.clone()),
        _ => None,
    };

    let target = state
        .volatile
        .active_mol
        .map(|(kind, i)| (kind, i, mol.common().ident.clone()));

    let reactions = &mut state.ui.reactions;
    reactions.target = target;
    reactions.chemistry.request.tool = crate::chemistry::Tool::Rhea;
    reactions.title = title;
    reactions.pubchem_cid = pubchem_cid;
    reactions.peptide_ident = peptide_ident;
    reactions.mcsa_chains_excluded.clear();
    reactions.page = 0;
    reactions.message = None;
    reactions.selected = None;
    reactions.pending_ligand = pending_ligand;
    if let Some(query) = query {
        reactions.select(query);
    }
    state.ui.popup.reactions = true;
}

/// Advance even with the popup closed. Keep the requested molecule's identity instead of using
/// whichever molecule happens to be active when its identifiers arrive.
pub fn poll(state: &mut State) -> bool {
    let loading = state.ui.reactions.poll();
    #[cfg(feature = "synthesis")]
    let loading = state.ui.synthesis_reactions.poll() || loading;

    let Some(mut pending) = state.ui.reactions.pending_ligand.take() else {
        return loading;
    };
    let Some((index, mol)) = state
        .ligands
        .iter()
        .enumerate()
        .find(|(_, mol)| mol.common.ident == pending.ident)
    else {
        state.ui.reactions.message =
            Some("The molecule was removed before its identifiers loaded.".to_owned());
        return loading;
    };

    state.ui.reactions.pubchem_cid = match mol.get_ident(MolIdentType::PubChem) {
        Some(MolIdent::PubChem(cid)) => Some(*cid),
        _ => None,
    };

    if let Some(MolIdent::Chebi(id)) = mol.get_ident(MolIdentType::Chebi) {
        state.ui.reactions.select(Query::Chebi(*id));
        return true;
    }

    if let Some((_, ident, _)) = &state.volatile.thread_receivers.all_idents_avail {
        // Reuse an existing lookup for this molecule, or wait for another molecule's lookup.
        pending.started |= *ident == pending.ident;
    } else if pending.started {
        state.ui.reactions.message = Some(
            "No ChEBI ID could be loaded. Check the molecule identifiers or connection, then click Reactions to retry.".to_owned(),
        );
        return loading;
    } else {
        start_all_idents_lookup(
            &mut state.volatile.thread_receivers,
            index,
            pending.ident.clone(),
            mol.idents.clone(),
        );
        pending.started = true;
    }
    state.ui.reactions.pending_ligand = Some(pending);
    true
}
