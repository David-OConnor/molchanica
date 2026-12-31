//! Trajectory packets. Time, positions, optional velocities and cell, then water O/H/H.

use std::io::{self, Read};

use dynamics::SimBox;
use lin_alg::f32::Vec3;

use super::{Frame, invalid};

fn write_points(bytes: &mut Vec<u8>, points: &[Vec3]) -> io::Result<()> {
    let count = u32::try_from(points.len()).map_err(invalid)?;
    bytes.extend_from_slice(&count.to_le_bytes());
    for point in points {
        bytes.extend_from_slice(&point.to_le_bytes());
    }

    Ok(())
}

fn read_points(bytes: &mut &[u8]) -> io::Result<Vec<Vec3>> {
    let mut count = [0; 4];
    bytes.read_exact(&mut count)?;
    let len = (u32::from_le_bytes(count) as usize)
        .checked_mul(12)
        .ok_or_else(|| invalid("Trajectory size overflow"))?;
    let points = bytes
        .split_off(..len)
        .ok_or_else(|| invalid("Truncated trajectory"))?;

    Ok(points.chunks_exact(12).map(Vec3::from_le_bytes).collect())
}

impl Frame {
    pub(super) fn encode_frame(&self) -> io::Result<Vec<u8>> {
        let mut bytes = self.time.to_le_bytes().to_vec();
        bytes.push(u8::from(self.velocities.is_some()) | (u8::from(self.cell.is_some()) << 1));
        write_points(&mut bytes, &self.positions)?;
        if let Some(v) = &self.velocities {
            write_points(&mut bytes, v)?;
        }
        if let Some(cell) = self.cell {
            bytes.extend_from_slice(&cell.bounds_low.to_le_bytes());
            bytes.extend_from_slice(&cell.bounds_high.to_le_bytes());
        }
        for points in &self.water {
            write_points(&mut bytes, points)?;
        }

        Ok(bytes)
    }

    pub(super) fn decode_frame(mut bytes: &[u8]) -> io::Result<Self> {
        let mut time = [0; 8];
        bytes.read_exact(&mut time)?;
        let flags = *bytes
            .split_off_first()
            .ok_or_else(|| invalid("Missing frame flags"))?;
        if flags & !3 != 0 {
            return Err(invalid("Unknown frame flags"));
        }

        let positions = read_points(&mut bytes)?;
        let velocities = (flags & 1 != 0)
            .then(|| read_points(&mut bytes))
            .transpose()?;
        let cell = if flags & 2 != 0 {
            let mut bounds = [0; 24];
            bytes.read_exact(&mut bounds)?;

            Some(SimBox::new(
                Vec3::from_le_bytes(&bounds[..12]),
                Vec3::from_le_bytes(&bounds[12..]),
            ))
        } else {
            None
        };
        let water = [
            read_points(&mut bytes)?,
            read_points(&mut bytes)?,
            read_points(&mut bytes)?,
        ];
        if !bytes.is_empty() {
            return Err(invalid("Trailing trajectory data"));
        }

        Ok(Self {
            time: f64::from_le_bytes(time),
            positions,
            velocities,
            cell,
            water,
        })
    }
}
