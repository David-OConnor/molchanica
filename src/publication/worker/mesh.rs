//! Figure geometry only. Counts, positions, normals, optional RGBA and u32 indices.

use std::io;

use graphics::{Mesh, Vertex};
use lin_alg::f32::Vec3;

use super::invalid;

const VERTEX_BYTES: usize = 12 + 12 + 1 + 4;

pub(super) fn encode(mesh: &Mesh) -> io::Result<Vec<u8>> {
    let count = u32::try_from(mesh.vertices.len()).map_err(|_| invalid("Too many vertices"))?;
    let indices = u32::try_from(mesh.indices.len()).map_err(|_| invalid("Too many indices"))?;
    let mut bytes =
        Vec::with_capacity(8 + mesh.vertices.len() * VERTEX_BYTES + mesh.indices.len() * 4);
    bytes.extend_from_slice(&count.to_le_bytes());
    bytes.extend_from_slice(&indices.to_le_bytes());

    for vertex in &mesh.vertices {
        bytes.extend_from_slice(&Vec3::from(vertex.position).to_le_bytes());
        bytes.extend_from_slice(&vertex.normal.to_le_bytes());
        let (r, g, b, a) = vertex.color.unwrap_or_default();
        bytes.extend_from_slice(&[u8::from(vertex.color.is_some()), r, g, b, a]);
    }

    for &index in &mesh.indices {
        if index >= mesh.vertices.len() {
            return Err(invalid("Invalid mesh index"));
        }

        bytes.extend_from_slice(&(index as u32).to_le_bytes());
    }

    Ok(bytes)
}

pub(super) fn decode(bytes: &[u8]) -> io::Result<Mesh> {
    let Some((header, data)) = bytes.split_first_chunk::<8>() else {
        return Err(invalid("Truncated mesh header"));
    };

    let count = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
    let indices = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
    if count as u64 * VERTEX_BYTES as u64 + indices as u64 * 4 != data.len() as u64 {
        return Err(invalid("Incorrect mesh length"));
    }

    let (points, faces) = data.split_at(count * VERTEX_BYTES);
    let mut mesh = Mesh {
        vertices: Vec::with_capacity(count),
        indices: Vec::with_capacity(indices),
        ..Default::default()
    };
    for v in points.chunks_exact(VERTEX_BYTES) {
        let mut vertex = Vertex::new(
            Vec3::from_le_bytes(&v[..12]).to_arr(),
            Vec3::from_le_bytes(&v[12..24]),
        );
        vertex.color = match v[24] {
            0 => None,
            1 => Some((v[25], v[26], v[27], v[28])),
            _ => return Err(invalid("Invalid vertex color flag")),
        };
        mesh.vertices.push(vertex);
    }

    for &index in faces.as_chunks::<4>().0 {
        let index = u32::from_le_bytes(index) as usize;
        if index >= count {
            return Err(invalid("Invalid mesh index"));
        }

        mesh.indices.push(index);
    }

    Ok(mesh)
}
