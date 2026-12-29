//! CAVER tunnel_profiles.csv, one snapshot at a time.

use std::{
    fs::File,
    io::{self, BufRead, BufReader, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

use lin_alg::f32::Vec3;

use super::{Ball, MAX_PATHS, Neighbors, Obstacle, Tunnel};

pub fn read(
    path: &Path,
    atoms: &[Obstacle],
    cancel: &AtomicBool,
) -> Result<(String, Vec<Tunnel>), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut lines = BufReader::new(file).lines();
    let header = lines
        .next()
        .ok_or("Empty CSV")?
        .map_err(|e| e.to_string())?;
    let axis = header
        .split(',')
        .position(|s| s.trim().trim_matches('"').eq_ignore_ascii_case("Axis"))
        .filter(|&i| i >= 3)
        .ok_or("Expected a CAVER tunnel_profiles.csv with an Axis column.")?;
    let mut rows: Vec<(String, [Vec<f32>; 4])> = Vec::new();
    let mut snapshot = None;

    for line in lines {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }

        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }

        let fields: Vec<_> = line
            .trim_end_matches([',', ' ', '\t'])
            .split(',')
            .map(|v| v.trim().trim_matches('"'))
            .collect();
        if fields.len() <= axis + 1 {
            return Err("Missing profile values.".into());
        }

        if fields[0] != snapshot.get_or_insert_with(|| fields[0].to_owned()) {
            continue;
        }

        let col = match fields[axis].to_ascii_uppercase().as_str() {
            "X" => 0,
            "Y" => 1,
            "Z" => 2,
            "R" => 3,
            _ => continue,
        };
        let name = format!("{} / {}", fields[1], fields[2]);
        let slot = match rows.iter().position(|r| r.0 == name) {
            Some(i) => i,
            None if rows.len() == MAX_PATHS => continue,
            None => {
                rows.push((name, Default::default()));
                rows.len() - 1
            }
        };
        let dest = &mut rows[slot].1[col];
        if !dest.is_empty() || fields.len() - axis - 1 > 4096 {
            return Err("Repeated axis or over 4096 points in a profile.".into());
        }

        for value in &fields[axis + 1..] {
            dest.push(value.parse::<f32>().map_err(|_| "Invalid profile value.")?);
        }
        if rows.len() == MAX_PATHS && rows.iter().all(|r| r.1.iter().all(|v| !v.is_empty())) {
            break;
        }
    }

    let snapshot = snapshot
        .filter(|_| !rows.is_empty())
        .ok_or("No tunnel profiles found.")?;
    let neighbors = Neighbors::new(atoms);
    let mut paths = Vec::new();
    for (name, [x, y, z, r]) in rows {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }

        if x.len() < 2
            || [y.len(), z.len(), r.len()]
                .iter()
                .any(|&len| len != x.len())
        {
            return Err(format!("Incomplete X/Y/Z/R series in tunnel {name}."));
        }

        let mut balls = Vec::new();
        for i in 0..x.len() {
            let center = Vec3::new(x[i], y[i], z[i]);
            if !super::valid(center) || !(0.0..=20.).contains(&r[i]) {
                return Err("Invalid profile coordinates or radius.".into());
            }

            balls.push(Ball {
                center,
                radius: r[i],
            });
        }
        let tunnel = Tunnel::new(name, balls, &neighbors);
        if tunnel.length() <= 0. || tunnel.length() > 500. {
            return Err("Invalid profile length or tunnel over 500 Å.".into());
        }

        paths.push(tunnel);
    }

    Ok((snapshot, paths))
}

pub fn write(mut out: impl Write, tunnels: &[Tunnel]) -> io::Result<()> {
    writeln!(
        out,
        "Snapshot,Tunnel cluster,Tunnel,Bottleneck radius,Length,Axis,Values..."
    )?;
    for (i, path) in tunnels.iter().enumerate() {
        for axis in ["X", "Y", "Z", "R", "length"] {
            write!(
                out,
                "Molchanica,{0},{0},{1},{2},{axis}",
                i + 1,
                path.bottleneck(),
                path.length()
            )?;
            for s in &path.samples {
                let value = match axis {
                    "X" => s.ball.center.x,
                    "Y" => s.ball.center.y,
                    "Z" => s.ball.center.z,
                    "R" => s.ball.radius,
                    _ => s.distance,
                };
                write!(out, ",{value}")?;
            }
            writeln!(out)?;
        }
    }

    Ok(())
}
