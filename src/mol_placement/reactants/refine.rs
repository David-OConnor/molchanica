//! Local GFN2-xTB relaxation and energy comparison of encounter complexes.

use std::{fmt::Write, fs, io, path::Path};

use bio_files::xtb::qc::{XtbJob, XtbMethod, XtbParams, XtbSolvation, XtbTask};

use super::{Candidate, System};
use crate::{
    external_tools::{RunControl, Tool, find_executable, run_tool_logged},
    mol_placement::RigidFit,
    quantum_chem::{KCAL_PER_HARTREE, input_geometry},
};

impl System {
    pub fn refine(
        &self,
        poses: &[Candidate],
        charge: i32,
        multiplicity: u32,
        threads: u32,
        restrain: bool,
        control: &RunControl,
    ) -> Result<(Vec<Candidate>, String), String> {
        let electrons = self
            .atoms
            .iter()
            .map(|a| i32::from(a.element.atomic_number()))
            .sum::<i32>()
            - charge;
        let unpaired = multiplicity as i32 - 1;
        if unpaired < 0 || electrons < unpaired || (electrons - unpaired) % 2 != 0 {
            return Err("Check the reactants’ total charge and spin multiplicity.".into());
        }

        let exe = find_executable(Tool::Xtb).map_err(|e| e.to_string())?;
        let mut params = XtbParams {
            method: XtbMethod::Gfn2,
            task: XtbTask::Optimize,
            solvation: XtbSolvation::Alpb,
            solvent: "water".into(),
            charge,
            multiplicity,
            threads,
            molden: false,
            detailed_input: if restrain {
                self.restraints()
            } else {
                String::new()
            },
            ..Default::default()
        };
        let mut refined = Vec::new();
        let mut errors = Vec::new();

        for (i, pose) in poses.iter().enumerate() {
            if control.is_abort_requested() {
                return Err("Refinement cancelled.".into());
            }

            control.set_note(format!("GFN2-xTB   {} / {}", i + 1, poses.len()));
            match self.optimize(pose, &exe, &mut params, control) {
                Ok(p) => refined.push(p),
                Err(e) => errors.push(format!("Pose {} · {e}", i + 1)),
            }
        }

        let note = errors.join("\n");
        if refined.is_empty() {
            return Err(note);
        }

        let minimum = refined
            .iter()
            .filter_map(|p| p.energy)
            .fold(f64::INFINITY, f64::min);
        for pose in &mut refined {
            pose.energy = pose.energy.map(|e| (e - minimum) * KCAL_PER_HARTREE);
        }

        // Favor reactive geometry. Cap the influence of hydrogen-bond stabilization.
        let rank = |p: &Candidate| p.penalty + 0.15 * p.energy.unwrap_or_default().min(10.);
        refined.sort_by(|a, b| rank(a).total_cmp(&rank(b)));
        let mut unique: Vec<Candidate> = Vec::new();
        for p in refined {
            if unique.iter().all(|q| self.distinct(&p.xyz, &q.xyz)) {
                unique.push(p);
            }
        }

        Ok((unique, note))
    }

    fn restraints(&self) -> String {
        let mut input = String::from("$constrain\n  force constant=0.02\n");

        for &[a, b] in &self.contacts {
            let _ = writeln!(input, "  distance: {}, {}, auto", a + 1, b + 1);

            for (i, j) in [(a, b), (b, a)] {
                if let Some(o) = self.carbonyl(i) {
                    let _ = writeln!(input, "  angle: {}, {}, {}, auto", o + 1, i + 1, j + 1);
                }
            }
        }

        input.push_str("$end\n");

        input
    }

    fn optimize(
        &self,
        pose: &Candidate,
        exe: &Path,
        params: &mut XtbParams,
        control: &RunControl,
    ) -> io::Result<Candidate> {
        let atoms: Vec<_> = self
            .atoms
            .iter()
            .zip(&pose.xyz)
            .map(|(a, &v)| (a.element, v))
            .collect();
        params.geometry = input_geometry::xyz_rows(&atoms);
        let dir = tempfile::tempdir()?;
        let mut energy = run_xtb(params, exe, dir.path(), control)?;

        if dir.path().join("NOT_CONVERGED").exists()
            || !fs::read_to_string(dir.path().join("xtb.out"))?
                .contains("GEOMETRY OPTIMIZATION CONVERGED")
        {
            return Err(io::Error::other("Geometry optimization did not converge."));
        }
        let text = fs::read_to_string(dir.path().join("xtbopt.xyz"))?;
        let mut lines = text.lines();
        let n = lines.next().and_then(|s| s.trim().parse::<usize>().ok());
        let body = lines.skip(1).collect::<Vec<_>>().join("\n");
        let result = input_geometry::geometry_atoms(&body)
            .filter(|v| {
                n == Some(v.len())
                    && v.len() == atoms.len()
                    && v.iter().zip(&atoms).all(|((el, p), (expected, _))| {
                        el == expected && p.magnitude_squared().is_finite()
                    })
            })
            .ok_or_else(|| io::Error::other("Invalid or reordered xTB geometry."))?;

        let mut xyz: Vec<_> = result.iter().map(|&(_, p)| p).collect();
        let anchor = self.parts[0].clone();
        let fit = RigidFit::new(&xyz[anchor.clone()], &self.original[anchor]);
        for p in &mut xyz {
            *p = fit.apply(*p);
        }

        if !self.intact(&xyz) {
            return Err(io::Error::other(
                "Reactant connectivity or stereochemistry changed.",
            ));
        }
        let cost = self
            .score(&xyz)
            .ok_or_else(|| io::Error::other("Reactants separated or clashed."))?;

        // Re-evaluate without bias at the restrained minimum. Use a fresh
        // directory to keep the optimization's restart and control files out.
        if !params.detailed_input.is_empty() {
            let sp = XtbParams {
                task: XtbTask::SinglePoint,
                detailed_input: String::new(),
                geometry: input_geometry::xyz_rows(&result),
                ..params.clone()
            };
            energy = run_xtb(&sp, exe, &dir.path().join("energy"), control)?;
        }

        Ok(self.candidate(xyz, cost, Some(energy)))
    }
}

fn run_xtb(
    params: &XtbParams,
    exe: &Path,
    directory: &Path,
    control: &RunControl,
) -> io::Result<f64> {
    let job = XtbJob::new(params, "Reactant placement")?;
    let details = job
        .run_with(directory, exe, control.cancel_flag(), |cmd, log| {
            run_tool_logged(
                cmd,
                Tool::Xtb,
                "reactant positioning",
                Some(control),
                Some(log),
            )
        })
        .map_err(|e| {
            io::Error::other(
                e.to_string()
                    .split("\nRun files:")
                    .next()
                    .unwrap_or_default()
                    .to_owned(),
            )
        })?;

    details["energy_hartree"]
        .as_f64()
        .filter(|e| e.is_finite())
        .ok_or_else(|| io::Error::other("Missing final xTB energy."))
}
