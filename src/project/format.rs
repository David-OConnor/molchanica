//! Project packets. Entries of each repeated type keep their relative order.

use std::{
    collections::HashSet,
    fs::File,
    io::{self, Read, Seek, Write},
    path::PathBuf,
};

use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};

use super::{Frame, MAX_BYTES, SavedDensityMap, SavedMeta, SavedProject, experiment, invalid};
use crate::{
    inspection::SceneState,
    packets::{PROJECT, Reader, Tag, Writer},
    reflection::DensityGrid,
    state::TopologyPicker,
    volume::{SavedSurface, SavedVolume},
};

pub(super) const MAX_SIDECAR: u64 = 256 << 20;

const META: Tag = Tag(1, 1);
const MOLECULE: Tag = Tag(2, 1);
const SEQUENCES: Tag = Tag(3, 1);
const PARAMETERS: Tag = Tag(4, 1);
const CAMERA: Tag = Tag(5, 1);
const APPEARANCE: Tag = Tag(6, 1);
const SCENES: Tag = Tag(7, 1);
const LAYERS: Tag = Tag(8, 1);
const INSPECTION: Tag = Tag(9, 1);
const MOL_SETS: Tag = Tag(10, 1);
const FRAME: Tag = Tag(11, 1);
const VOLUME: Tag = Tag(12, 1);
const DENSITY: Tag = Tag(13, 1);
const WAVEFUNCTION: Tag = Tag(14, 1);
const CONFORMERS: Tag = Tag(15, 1);
const SIDEBAR: Tag = Tag(16, 1);
const SURFACES: Tag = Tag(17, 1);
const EXPERIMENT: Tag = Tag(18, 1);
const ORIGINAL: Tag = Tag(19, 1);

type Names = Vec<Option<String>>;

#[derive(Serialize, Deserialize)]
struct Metadata {
    name: String,
    active: Option<(u8, usize)>,
    active_volume: Option<usize>,
    active_map: Option<usize>,
    portable: bool,
    molecules: usize,
    frames: usize,
    volumes: usize,
    maps: usize,
    wavefunctions: usize,
    originals: usize,
}

/// Shared by the live snapshot writer and the legacy importer.
pub(super) struct Data<G = DensityGrid, S = String, Frames = Vec<Frame>> {
    pub project: SavedProject<Frames>,
    pub meta: SavedMeta,
    pub active_sites: Vec<Vec<usize>>,
    pub volumes: Vec<SavedVolume>,
    pub active_volume: Option<usize>,
    pub maps: Vec<SavedDensityMap<G>>,
    pub active_map: Option<usize>,
    pub orbitals: Vec<(PathBuf, S)>,
    pub names: (Names, Names),
    pub sets: Vec<String>,
    pub topology_picker: TopologyPicker,
    pub surfaces: Vec<SavedSurface>,
    pub portable: bool,
    pub experiment: experiment::Experiment,
}

impl<G, S, Frames> Data<G, S, Frames>
where
    G: Serialize,
    S: Serialize,
    Frames: IntoIterator<Item = Frame>,
    Frames::IntoIter: ExactSizeIterator,
{
    pub(super) fn write(self, file: impl Write + Seek) -> io::Result<()> {
        let mut p = self.project;
        if p.molecules.len() != self.active_sites.len() {
            return Err(invalid("Invalid active-site residues"));
        }

        // Live saves capture only one frame at a time.
        let frames = p.frames.into_iter();
        let mut out = Writer::new(file, PROJECT, MAX_BYTES)?;
        out.write(
            META,
            &Metadata {
                name: self.meta.name,
                active: p.active,
                active_volume: self.active_volume,
                active_map: self.active_map,
                portable: self.portable,
                molecules: p.molecules.len(),
                frames: frames.len(),
                volumes: self.volumes.len(),
                maps: self.maps.len(),
                wavefunctions: self.orbitals.len(),
                originals: self.experiment.originals.len(),
            },
        )?;

        for pair in p.molecules.iter().zip(self.active_sites) {
            out.write(MOLECULE, &pair)?;
        }

        out.write(SEQUENCES, &p.sequences)?;
        out.write(PARAMETERS, &p.parameters)?;
        out.write(CAMERA, &p.camera)?;

        let scene = &mut p.appearance;
        out.write(
            LAYERS,
            &(
                std::mem::take(&mut scene.selections),
                std::mem::take(&mut scene.layers),
                std::mem::take(&mut scene.hidden_defaults),
            ),
        )?;
        out.write(INSPECTION, &std::mem::take(&mut scene.inspection))?;
        out.write(APPEARANCE, scene)?;
        out.write(SCENES, &p.scenes)?;
        out.write(MOL_SETS, &p.mol_sets)?;

        for frame in frames {
            out.bytes(FRAME, &frame.encode_frame()?)?;
        }

        let (mut volume_names, mut orbital_names) =
            (self.names.0.into_iter(), self.names.1.into_iter());
        for volume in &self.volumes {
            out.write(VOLUME, &(volume_names.next().flatten(), volume))?;
        }
        for map in &self.maps {
            out.write(DENSITY, map)?;
        }
        for orbital in &self.orbitals {
            out.write(WAVEFUNCTION, &(orbital_names.next().flatten(), orbital))?;
        }

        out.write(CONFORMERS, &self.sets)?;
        out.write(SIDEBAR, &(self.meta.mol_order, self.topology_picker))?;
        out.write(SURFACES, &self.surfaces)?;

        // The JSON archive manifest omits Run::target. Keep it in projects.
        let runs: Vec<_> = self
            .experiment
            .runs
            .iter()
            .map(|r| (r, &r.target))
            .collect();
        out.write(EXPERIMENT, &runs)?;
        for (path, bytes) in &self.experiment.originals {
            out.write(ORIGINAL, &(path, serde_bytes::Bytes::new(bytes)))?;
        }

        out.finish()
    }
}

fn required<T>(value: Option<T>, tag: Tag) -> io::Result<T> {
    value.ok_or_else(|| invalid(format!("Missing project packet {}", tag.0)))
}

pub(super) fn read(mut file: File) -> io::Result<Data> {
    let mut magic = [0; 4];
    file.read_exact(&mut magic)?;
    if magic != PROJECT {
        file.rewind()?;

        return legacy(file);
    }

    let mut input = Reader::new(file, PROJECT, MAX_BYTES)?;
    let mut seen = HashSet::new();
    let mut metadata: Option<Metadata> = None;
    let mut molecules = Vec::new();
    let mut active_sites = Vec::new();
    let mut sequences = None;
    let mut parameters = None;
    let mut camera = None;
    let mut appearance: Option<SceneState> = None;
    let mut scenes = None;
    let mut layers = None;
    let mut inspection = None;
    let mut mol_sets = None;
    let mut frames = Vec::new();
    let mut volumes = Vec::new();
    let mut maps = Vec::new();
    let mut orbitals = Vec::new();
    let mut names = (Names::new(), Names::new());
    let mut sets = None;
    let mut sidebar = None;
    let mut surfaces = None;
    let mut experiment = experiment::Experiment::default();

    while let Some(packet) = input.next()? {
        let tag = packet.tag;
        if matches!(
            tag,
            META | SEQUENCES
                | PARAMETERS
                | CAMERA
                | APPEARANCE
                | SCENES
                | LAYERS
                | INSPECTION
                | MOL_SETS
                | CONFORMERS
                | SIDEBAR
                | SURFACES
                | EXPERIMENT
        ) && !seen.insert(tag.0)
        {
            return Err(invalid(format!("Duplicate project packet {}", tag.0)));
        }

        match tag {
            META => metadata = Some(packet.decode()?),
            MOLECULE => {
                let (molecule, sites) = packet.decode()?;
                molecules.push(molecule);
                active_sites.push(sites);
            }
            SEQUENCES => sequences = Some(packet.decode()?),
            PARAMETERS => parameters = Some(packet.decode()?),
            CAMERA => camera = Some(packet.decode()?),
            APPEARANCE => appearance = Some(packet.decode()?),
            SCENES => scenes = Some(packet.decode()?),
            LAYERS => layers = Some(packet.decode()?),
            INSPECTION => inspection = Some(packet.decode()?),
            MOL_SETS => mol_sets = Some(packet.decode()?),
            FRAME => frames.push(Frame::decode_frame(&packet.bytes()?)?),
            VOLUME => {
                let (name, volume) = packet.decode()?;
                names.0.push(name);
                volumes.push(volume);
            }
            DENSITY => maps.push(packet.decode()?),
            WAVEFUNCTION => {
                let (name, orbital) = packet.decode()?;
                names.1.push(name);
                orbitals.push(orbital);
            }
            CONFORMERS => sets = Some(packet.decode()?),
            SIDEBAR => sidebar = Some(packet.decode()?),
            SURFACES => surfaces = Some(packet.decode()?),
            EXPERIMENT => {
                let runs: Vec<(experiment::Run, Option<String>)> = packet.decode()?;
                for (mut run, target) in runs {
                    run.target = target;
                    experiment.runs.push(run);
                }
            }
            ORIGINAL => {
                let (path, bytes): (PathBuf, serde_bytes::ByteBuf) = packet.decode()?;
                if experiment
                    .originals
                    .insert(path, bytes.into_vec().into())
                    .is_some()
                {
                    return Err(invalid("Duplicate original input"));
                }
            }
            _ => packet.skip()?,
        }
    }

    let info = required(metadata, META)?;
    if info.molecules != molecules.len()
        || info.frames != frames.len()
        || info.volumes != volumes.len()
        || info.maps != maps.len()
        || info.wavefunctions != orbitals.len()
        || info.originals != experiment.originals.len()
        || !seen.contains(&EXPERIMENT.0)
    {
        return Err(invalid("Project packet count mismatch"));
    }

    let (mol_order, topology_picker) = required(sidebar, SIDEBAR)?;
    let mut appearance = required(appearance, APPEARANCE)?;
    (
        appearance.selections,
        appearance.layers,
        appearance.hidden_defaults,
    ) = required(layers, LAYERS)?;
    appearance.inspection = required(inspection, INSPECTION)?;

    Ok(Data {
        project: SavedProject {
            molecules,
            sequences: required(sequences, SEQUENCES)?,
            parameters: required(parameters, PARAMETERS)?,
            camera: required(camera, CAMERA)?,
            appearance,
            scenes: required(scenes, SCENES)?,
            mol_sets: required(mol_sets, MOL_SETS)?,
            frames,
            active: info.active,
        },
        meta: SavedMeta {
            name: info.name,
            mol_order,
        },
        active_sites,
        volumes,
        active_volume: info.active_volume,
        maps,
        active_map: info.active_map,
        orbitals,
        names,
        sets: required(sets, CONFORMERS)?,
        topology_picker,
        surfaces: required(surfaces, SURFACES)?,
        portable: info.portable,
        experiment,
    })
}

pub(super) fn legacy_sidecar<T: bincode::Decode<()>>(reader: impl Read) -> io::Result<T> {
    let mut input = io::BufReader::new(reader).take(MAX_SIDECAR + 1);
    let config = bincode::config::standard().with_limit::<{ MAX_SIDECAR as usize }>();
    let value = bincode::decode_from_std_read(&mut input, config).map_err(invalid)?;
    if input.limit() == 0 || input.read(&mut [0])? != 0 {
        return Err(invalid("Oversized legacy run file or trailing data"));
    }

    Ok(value)
}

/// Versions 1–12 added positional sections to a single gzip stream.
fn legacy(mut file: File) -> io::Result<Data> {
    fn take<T: bincode::Decode<()>>(bytes: &mut &[u8]) -> io::Result<T> {
        let (value, used) = bincode::decode_from_slice(
            bytes,
            bincode::config::standard().with_limit::<{ MAX_BYTES as usize }>(),
        )
        .map_err(invalid)?;
        *bytes = &bytes[used..];

        Ok(value)
    }

    let mut header = [0; 20];
    file.read_exact(&mut header)?;
    let version = header[19];
    if &header[..19] != b"MOLCHANICA-PROJECT\0" || !(1..=12).contains(&version) {
        return Err(invalid("Unsupported Molchanica project version"));
    }

    let mut buffer = Vec::new();
    GzDecoder::new(file)
        .take(MAX_BYTES + 1)
        .read_to_end(&mut buffer)?;
    if buffer.len() as u64 > MAX_BYTES {
        return Err(invalid("Project exceeds 1 GiB"));
    }

    let mut bytes = buffer.as_slice();
    let project: SavedProject = take(&mut bytes)?;
    let (volumes, active_volume): (Vec<SavedVolume>, Option<usize>) = if version >= 3 {
        take(&mut bytes)?
    } else {
        Default::default()
    };
    let (maps, active_map) = if version >= 4 {
        take(&mut bytes)?
    } else {
        Default::default()
    };
    let orbitals = if version >= 5 {
        take(&mut bytes)?
    } else {
        Vec::new()
    };
    let names = if version >= 6 {
        take(&mut bytes)?
    } else {
        Default::default()
    };
    let meta = if version >= 7 {
        take(&mut bytes)?
    } else {
        SavedMeta::default()
    };
    let active_sites = if version >= 8 {
        take(&mut bytes)?
    } else {
        vec![Vec::new(); project.molecules.len()]
    };
    let sets = if version >= 9 {
        take(&mut bytes)?
    } else {
        Vec::new()
    };
    let topology_picker = if version >= 10 {
        take(&mut bytes)?
    } else {
        TopologyPicker::default()
    };
    let surfaces = if version >= 11 {
        take(&mut bytes)?
    } else {
        Vec::new()
    };
    let (portable, experiment) = if version >= 12 {
        take(&mut bytes)?
    } else {
        Default::default()
    };
    if !bytes.is_empty() || (version == 11 && surfaces.len() != volumes.len()) {
        return Err(invalid("Invalid legacy project sections"));
    }

    Ok(Data {
        project,
        meta,
        active_sites,
        volumes,
        active_volume,
        maps,
        active_map,
        orbitals,
        names,
        sets,
        topology_picker,
        surfaces,
        portable,
        experiment,
    })
}

pub(super) mod coordinate {
    use lin_alg::f64::Vec3;
    use serde::{Deserializer, Serializer, de::Error};

    pub fn serialize<S: Serializer>(v: &Vec3, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&v.to_le_bytes())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(decoder: D) -> Result<Vec3, D::Error> {
        let bytes: serde_bytes::ByteBuf = serde::Deserialize::deserialize(decoder)?;
        if bytes.len() != 24 {
            return Err(D::Error::custom("Invalid atom coordinate"));
        }

        Ok(Vec3::from_le_bytes(&bytes))
    }
}

pub(super) mod positions {
    use lin_alg::f64::Vec3;
    use serde::{Deserializer, Serializer, de::Error};

    pub fn serialize<S: Serializer>(values: &[Vec3], serializer: S) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(values.len() * 24);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }

        serializer.serialize_bytes(&bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(decoder: D) -> Result<Vec<Vec3>, D::Error> {
        let bytes: serde_bytes::ByteBuf = serde::Deserialize::deserialize(decoder)?;
        if !bytes.len().is_multiple_of(24) {
            return Err(D::Error::custom("Incomplete atom coordinate"));
        }

        Ok(bytes.chunks_exact(24).map(Vec3::from_le_bytes).collect())
    }
}
