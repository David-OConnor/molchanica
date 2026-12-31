//! Little-endian file header (magic, version, flags, count) and length-delimited packets.

use std::{
    fs::File,
    io::{self, BufReader, Cursor, Read, Seek, SeekFrom, Write},
    path::Path,
};

use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use serde::{Serialize, de::DeserializeOwned};

pub const PREFS: [u8; 4] = *b"MCAP";
pub const PROJECT: [u8; 4] = *b"MCPJ";
pub const MD_SET: [u8; 4] = *b"MCMS";
pub const MD_INPUTS: [u8; 4] = *b"MCMD";
pub const QC: [u8; 4] = *b"MCQC";
pub const FIGURE: [u8; 4] = *b"MCFG";

const VERSION: u16 = 2;
const MAX_PACKETS: u32 = 1_000_000;
const GZIP: u32 = 1;
const REQUIRED: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tag(pub u16, pub u16); // type, schema version

fn invalid(message: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

pub fn atomic_save<T>(path: &Path, save: impl FnOnce(&mut File) -> io::Result<T>) -> io::Result<T> {
    let mut temp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
    let result = save(temp.as_file_mut())?;
    temp.as_file().sync_all()?;
    temp.persist(path).map_err(|e| e.error)?;

    Ok(result)
}

pub struct Writer<W> {
    output: W,
    required: bool,
    compression: Option<Compression>,
    count: u32,
    remaining: u64,
}

impl<W: Write + Seek> Writer<W> {
    pub fn new(mut output: W, magic: [u8; 4], limit: u64) -> io::Result<Self> {
        output.write_all(&magic)?;
        output.write_all(&VERSION.to_le_bytes())?;
        output.write_all(&0u16.to_le_bytes())?;
        output.write_all(&0u32.to_le_bytes())?;

        Ok(Self {
            output,
            required: magic != PREFS,
            compression: match magic {
                PROJECT => Some(Compression::default()),
                MD_SET | MD_INPUTS | QC => Some(Compression::fast()),
                _ => None,
            },
            count: 0,
            remaining: limit,
        })
    }

    pub fn write(&mut self, tag: Tag, value: &(impl Serialize + ?Sized)) -> io::Result<()> {
        let bytes = rmp_serde::to_vec_named(value).map_err(invalid)?;

        self.bytes(tag, &bytes)
    }

    pub fn bytes(&mut self, tag: Tag, payload: &[u8]) -> io::Result<()> {
        if self.count >= MAX_PACKETS {
            return Err(invalid("Too many packets"));
        }

        self.remaining = self
            .remaining
            .checked_sub(payload.len() as u64)
            .ok_or_else(|| invalid("File exceeds uncompressed size limit"))?;

        let mut flags = if self.required { REQUIRED } else { 0 };
        let compressed;
        let stored = if let Some(compression) = self.compression.filter(|_| payload.len() >= 1024) {
            let mut gzip = GzEncoder::new(Vec::new(), compression);
            gzip.write_all(payload)?;
            compressed = gzip.finish()?;

            if compressed.len() < payload.len() {
                flags |= GZIP;
                &compressed[..]
            } else {
                payload
            }
        } else {
            payload
        };

        self.output.write_all(&tag.0.to_le_bytes())?;
        self.output.write_all(&tag.1.to_le_bytes())?;
        self.output.write_all(&flags.to_le_bytes())?;
        self.output
            .write_all(&(stored.len() as u64).to_le_bytes())?;
        self.output.write_all(stored)?;
        self.count += 1;

        Ok(())
    }

    pub fn finish(mut self) -> io::Result<()> {
        let end = self.output.stream_position()?;
        self.output.seek(SeekFrom::Start(8))?;
        self.output.write_all(&self.count.to_le_bytes())?;
        self.output.seek(SeekFrom::Start(end))?;

        self.output.flush()
    }
}

pub struct Reader<R> {
    input: R,
    count: u32,
    next: u64,
    end: u64,
    remaining: u64,
}

pub struct Packet<'a, R> {
    pub tag: Tag,
    flags: u32,
    len: u64,
    reader: &'a mut Reader<R>,
}

impl<R: Read + Seek> Reader<R> {
    pub fn new(mut input: R, magic: [u8; 4], limit: u64) -> io::Result<Self> {
        let end = input.seek(SeekFrom::End(0))?;
        input.rewind()?;
        let mut header = [0; 12];
        input.read_exact(&mut header)?;
        if header[..4] != magic || header[4..6] != VERSION.to_le_bytes() || header[6..8] != [0, 0] {
            return Err(invalid("Unsupported file header or version"));
        }

        let count = u32::from_le_bytes(header[8..].try_into().unwrap());
        if count > MAX_PACKETS {
            return Err(invalid("Too many packets"));
        }

        Ok(Self {
            input,
            count,
            next: 12,
            end,
            remaining: limit,
        })
    }

    // Seek to the recorded boundary even when the previous packet failed or was skipped.
    pub fn next(&mut self) -> io::Result<Option<Packet<'_, R>>> {
        if self.count == 0 {
            if self.next != self.end {
                return Err(invalid("Trailing file data"));
            }

            return Ok(None);
        }

        self.input.seek(SeekFrom::Start(self.next))?;
        let mut header = [0; 16];
        self.input.read_exact(&mut header)?;
        let tag = Tag(
            u16::from_le_bytes([header[0], header[1]]),
            u16::from_le_bytes([header[2], header[3]]),
        );
        let flags = u32::from_le_bytes(header[4..8].try_into().unwrap());
        let len = u64::from_le_bytes(header[8..].try_into().unwrap());
        self.next = self
            .next
            .checked_add(16)
            .and_then(|start| start.checked_add(len))
            .filter(|&end| end <= self.end)
            .ok_or_else(|| invalid("Truncated packet"))?;
        self.count -= 1;

        Ok(Some(Packet {
            tag,
            flags,
            len,
            reader: self,
        }))
    }
}

impl<R: Read> Packet<'_, R> {
    pub fn skip(self) -> io::Result<()> {
        if self.flags & REQUIRED != 0 {
            return Err(invalid(format!(
                "Unsupported required packet {:?}",
                self.tag
            )));
        }

        Ok(())
    }

    pub fn bytes(self) -> io::Result<Vec<u8>> {
        if self.flags & !(GZIP | REQUIRED) != 0 || self.len > self.reader.remaining {
            return Err(invalid("Unsupported packet flags or size"));
        }

        let mut stored = self.reader.input.by_ref().take(self.len);
        if self.flags & GZIP == 0 {
            let mut bytes = Vec::new();
            stored.read_to_end(&mut bytes)?;
            if stored.limit() != 0 {
                return Err(invalid("Truncated packet"));
            }

            self.reader.remaining -= self.len;

            return Ok(bytes);
        }

        let mut decoder = GzDecoder::new(BufReader::new(stored));
        let mut decoded = Vec::new();
        let result = decoder
            .by_ref()
            .take(self.reader.remaining + 1)
            .read_to_end(&mut decoded);
        if decoded.len() as u64 > self.reader.remaining {
            self.reader.remaining = 0;

            return Err(invalid("Decompressed packet exceeds file limit"));
        }

        self.reader.remaining -= decoded.len() as u64;
        result?;
        let tail = decoder.into_inner();
        if !tail.buffer().is_empty() || tail.get_ref().limit() != 0 {
            return Err(invalid("Trailing gzip data"));
        }

        Ok(decoded)
    }

    pub fn decode_once<T: DeserializeOwned>(self, slot: &mut Option<T>) -> io::Result<()> {
        if slot.is_some() {
            return Err(invalid(format!("Duplicate packet {:?}", self.tag)));
        }

        *slot = Some(self.decode()?);

        Ok(())
    }

    pub fn decode<T: DeserializeOwned>(self) -> io::Result<T> {
        let bytes = self.bytes()?;
        let mut decoder = rmp_serde::Deserializer::new(Cursor::new(&bytes));
        decoder.set_max_depth(64);
        let value = T::deserialize(&mut decoder).map_err(invalid)?;
        if decoder.position() != bytes.len() as u64 {
            return Err(invalid("Trailing packet data"));
        }

        Ok(value)
    }
}

/// Dense numerical arrays use packed little-endian components.
pub mod floats {
    use serde::{Deserializer, Serializer, de::Error};

    pub fn serialize<S: Serializer>(values: &[f32], serializer: S) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }

        serializer.serialize_bytes(&bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(decoder: D) -> Result<Vec<f32>, D::Error> {
        let bytes: serde_bytes::ByteBuf = serde::Deserialize::deserialize(decoder)?;
        let (values, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(D::Error::custom("Incomplete grid value"));
        }

        Ok(values.iter().copied().map(f32::from_le_bytes).collect())
    }
}
