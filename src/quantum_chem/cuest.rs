//! Molchanica adapter for native cuEST calculations.

use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    time::Instant,
};

use hartree::core::units::HARTREE_TO_EV;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{
    input_geometry,
    runs::{self, MolTarget},
};
use crate::{
    external_tools::{RunControl, shared_adapter::AdapterResult},
    project::qc,
    quantum_chem_native::{
        self, Iteration, Method, Optimization, OptimizationEvent, Settings, Solvation, System,
    },
};

pub const OUTPUT: &str = "cuest.out";
pub const MOLDEN: &str = "cuest.molden";
pub const GRADIENT: &str = "gradient.csv";
pub const TRAJECTORY: &str = "trajectory.xyz";
pub const OPTIMIZED: &str = "optimized.xyz";
pub const LAST: &str = "last.xyz";

/// Selects a single-point energy, an analytical gradient or a geometry optimization.
#[derive(Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub enum Task {
    #[default]
    SinglePoint,
    Gradient,
    Optimize,
}

impl Task {
    pub fn name(self) -> &'static str {
        match self {
            Self::SinglePoint => "Single point",
            Self::Gradient => "Analytical gradient",
            Self::Optimize => "Geometry optimization",
        }
    }
}

/// Geometry, charge, multiplicity and calculation settings saved with a cuEST run.
#[derive(Clone, Serialize, Deserialize)]
pub struct Params {
    #[serde(default)]
    pub task: Task,
    #[serde(default)]
    pub optimization: Optimization,
    pub geometry: String,
    pub charge: i32,
    pub multiplicity: u32,
    pub settings: Settings,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            task: Task::default(),
            optimization: Optimization::default(),
            geometry: String::new(),
            charge: 0,
            multiplicity: 1,
            settings: Settings::default(),
        }
    }
}

impl Params {
    pub fn system(&self) -> io::Result<System> {
        if self.task == Task::Optimize {
            self.optimization.validate()?;
        }

        if let Some(error) = input_geometry::geometry_error(&self.geometry) {
            return Err(io::Error::other(error));
        }

        let atoms = input_geometry::geometry_atoms(&self.geometry).ok_or_else(|| {
            io::Error::other("Expected element symbols and Cartesian coordinates.")
        })?;
        let atoms: Vec<_> = atoms
            .into_iter()
            .map(|(el, p)| (u32::from(el.atomic_number()), [p.x, p.y, p.z]))
            .collect();

        let system = System::new(&atoms, self.charge, self.multiplicity)?;
        system.validate(&self.settings)?;

        Ok(system)
    }
}

fn frame(
    out: &mut File,
    system: &System,
    elements: &[&str],
    step: u32,
    energy: f64,
) -> io::Result<()> {
    writeln!(
        out,
        "{}\ncuEST step {step}   {energy:.12} Eh",
        elements.len()
    )?;
    for (el, [x, y, z]) in elements.iter().zip(system.positions_angstrom()) {
        writeln!(out, "{el} {x:.12} {y:.12} {z:.12}")?;
    }

    Ok(())
}

fn gradient_norms(g: &[f64]) -> (f64, f64) {
    let max = g.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let rms = (g.iter().map(|v| v * v).sum::<f64>() / g.len() as f64).sqrt();

    (max, rms)
}

pub fn run(
    params: Params,
    title: &str,
    target: Option<MolTarget>,
    inputs: qc::Inputs,
    control: &RunControl,
) -> io::Result<AdapterResult> {
    let check_cancelled = || {
        if control.is_abort_requested() {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "Run cancelled"));
        }

        Ok(())
    };

    check_cancelled()?;
    let system = params.system()?;
    let directory = runs::create_results_dir("cuest")?;
    control.set_directory(&directory);
    runs::save_form(&directory, runs::params_form(&params, title).as_ref());
    qc::save(&directory, "geometry.xyz", &inputs)?;
    let geometry = directory.join("geometry.xyz");
    fs::write(&geometry, input_geometry::xyz_file(&params.geometry, title))?;

    let settings = &params.settings;
    let method = settings.method.name();
    let dft = settings.method != Method::Rhf;
    let solvent = (settings.solvation != Solvation::Vacuum).then(|| {
        let name = hartree::solv::SOLVENTS
            .iter()
            .find(|(_, eps)| *eps == settings.dielectric)
            .map_or("custom", |(name, _)| *name);

        format!(
            "{} · {name} (ε = {})",
            settings.solvation.name(),
            settings.dielectric
        )
    });
    let basis = settings.basis_name();
    let auxiliary = settings.auxiliary_basis();
    let (radial, angular) = settings.grid.points();
    let pruning = if settings.prune_grid {
        "NWChem pruning"
    } else {
        "unpruned"
    };

    let mut log = File::create(directory.join(OUTPUT))?;
    writeln!(
        log,
        "cuEST 0.3   {method}/{basis}   FP64   charge {}   singlet",
        params.charge
    )?;
    match auxiliary {
        Some(name) => writeln!(log, "Density fitting   {name}")?,
        None => writeln!(log, "Direct integrals")?,
    }
    if let Some(correction) = settings.method.correction() {
        writeln!(log, "Corrections   {correction}")?;
    }
    if settings.method.vv10() {
        writeln!(log, "Self-consistent VV10")?;
    }
    if dft {
        writeln!(
            log,
            "RKS   Mura–Knowles × Lebedev {radial} × {angular}   {pruning}   Stratmann partition"
        )?;
    }
    if let Some(label) = &solvent {
        writeln!(log, "{label}   self-consistent electrostatics")?;
        writeln!(
            log,
            "iSWIG   302 Lebedev points per atom   1.2 × modified Bondi (H 1.10 Å)"
        )?;
    }
    writeln!(log, "{}", params.task.name())?;

    control.set_note("Preparing cuEST plans and integrals");
    let start = Instant::now();
    let scf = |log: &mut File, it: Iteration, prefix: &str| -> io::Result<()> {
        check_cancelled()?;

        if it.step == 1 {
            writeln!(log, "Step          Energy (Eh)       ΔE (Eh)     Residual")?;
        }

        let delta = it.delta.map_or_else(|| "—".into(), |d| format!("{d:.3e}"));
        writeln!(
            log,
            "{:4} {:20.12} {delta:>13} {:12.3e}",
            it.step, it.energy, it.residual
        )?;
        control.set_note(format!(
            "{prefix}SCF {}/{}  ·  {:.10} Eh  ·  residual {:.2e}",
            it.step, settings.max_iterations, it.energy, it.residual
        ));

        Ok(())
    };
    let mut optimization = None;
    let result = match params.task {
        Task::SinglePoint => {
            quantum_chem_native::solve(&system, settings, |it| scf(&mut log, it, ""))
                .map(|energy| (energy, None))
        }
        Task::Gradient => {
            quantum_chem_native::gradient(&system, settings, |it| scf(&mut log, it, ""))
                .map(|(energy, g)| (energy, Some(g)))
        }
        Task::Optimize => {
            let mut trajectory = File::create(directory.join(TRAJECTORY))?;
            let options = params.optimization;
            writeln!(
                log,
                "Cartesian L-BFGS   max steps {}   max |g| {:.3e}   RMS {:.3e} Eh/bohr",
                options.max_steps,
                options.max_gradient,
                options.max_gradient * 2.0 / 3.0
            )?;
            quantum_chem_native::optimize(&system, settings, options, |event| {
                check_cancelled()?;

                match event {
                    OptimizationEvent::Scf { step, trial, iteration } => {
                        if iteration.step == 1 {
                            writeln!(log, "\nGeometry {step}   trial {trial}")?;
                        }

                        let prefix = format!("Geometry {step}/{} · ", options.max_steps);

                        scf(&mut log, iteration, &prefix)
                    }
                    OptimizationEvent::Accepted { step, energy, gradient } => {
                        let (max, rms) = gradient_norms(gradient);
                        writeln!(
                            log,
                            "Accepted {step}   {:.12} Eh   max |g| {max:.6e}   RMS {rms:.6e} Eh/bohr",
                            energy.total
                        )?;
                        let p = &energy.properties;

                        frame(&mut trajectory, &p.system, &p.elements, step, energy.total)
                    }
                }
            })
            .map(|minimum| {
                optimization = Some((minimum.steps, minimum.initial_energy, minimum.converged));

                (minimum.energy, Some(minimum.gradient))
            })
        }
    };
    let seconds = start.elapsed().as_secs_f64();
    let (energy, gradient) = match result {
        Ok(result) => result,
        Err(error) => {
            writeln!(log, "{error}")?;

            return Err(io::Error::new(
                error.kind(),
                format!("{error}\nRun files: {}", directory.display()),
            ));
        }
    };

    writeln!(log, "\nNuclear repulsion   {:20.12} Eh", energy.nuclear)?;
    writeln!(log, "One-electron        {:20.12} Eh", energy.one_electron)?;
    writeln!(log, "Coulomb             {:20.12} Eh", energy.coulomb)?;
    writeln!(
        log,
        "Exact exchange      {:20.12} Eh",
        energy.exact_exchange
    )?;
    if dft {
        writeln!(log, "Grid XC             {:20.12} Eh", energy.xc)?;
    }
    if settings.method.vv10() {
        writeln!(log, "Nonlocal VV10       {:20.12} Eh", energy.vv10)?;
    }
    if settings.method.correction().is_some() {
        writeln!(log, "Dispersion          {:20.12} Eh", energy.dispersion)?;
    }
    if settings.method.gcp() {
        writeln!(log, "gCP                 {:20.12} Eh", energy.gcp)?;
    }
    if solvent.is_some() {
        writeln!(log, "PCM dielectric      {:20.12} Eh", energy.pcm)?;
    }
    writeln!(log, "Total energy        {:20.12} Eh", energy.total)?;
    writeln!(
        log,
        "{} basis functions, {} iterations, {seconds:.3} s",
        energy.basis_functions, energy.iterations
    )?;
    writeln!(log, "J/K {:.3} s", energy.jk_seconds)?;
    if dft {
        writeln!(
            log,
            "{} grid points   XC {:.3} s",
            energy.grid_points, energy.xc_seconds
        )?;
    }

    check_cancelled()?;
    control.set_note("Saving orbitals and density coefficients");
    let properties = &energy.properties;
    properties.write_molden(BufWriter::new(File::create(directory.join(MOLDEN))?))?;
    check_cancelled()?;

    let dipole = properties.dipole_magnitude();
    let [x, y, z] = properties.dipole_debye;
    writeln!(
        log,
        "\nSolute dipole (D) at coordinate origin   X {x:.7}   Y {y:.7}   Z {z:.7}   Total {dipole:.7}"
    )?;
    writeln!(log, "\nAtom        Mulliken      Löwdin (e)")?;
    for (i, element) in properties.elements.iter().enumerate() {
        writeln!(
            log,
            "{:4} {element:2} {:12.7} {:12.7}",
            i + 1,
            properties.mulliken[i],
            properties.lowdin[i]
        )?;
    }

    let occupied = properties.occupied;
    let homo = properties.orbital_energies[occupied - 1] * HARTREE_TO_EV;
    let lumo = properties
        .orbital_energies
        .get(occupied)
        .map(|e| e * HARTREE_TO_EV);
    if let Some(lumo) = lumo {
        writeln!(
            log,
            "\nHOMO {homo:.6} eV   LUMO {lumo:.6} eV   Gap {:.6} eV",
            lumo - homo
        )?;
    }
    if settings.method == Method::Wb97x3c {
        writeln!(
            log,
            "Orbitals and density exclude electrons represented by core potentials."
        )?;
    }

    writeln!(log, "\nOrbital   Occupation   Energy (Eh)")?;
    let mut orbitals = Vec::with_capacity(properties.orbital_energies.len());
    for (i, &e) in properties.orbital_energies.iter().enumerate() {
        let occupation = if i < occupied { 2 } else { 0 };
        writeln!(log, "{:7}   {occupation:10}   {e:.12}", i + 1)?;
        orbitals.push(json!({"index": i + 1, "occupation": occupation, "energy_hartree": e}));
    }

    let mut details = json!({
        "summary": {
            "task": params.task.name(), "method": method, "basis": basis,
            "correction": settings.method.correction(), "vv10": settings.method.vv10(),
            "density_fitting": auxiliary.is_some(), "auxiliary_basis": auxiliary,
            "charge": params.charge, "multiplicity": params.multiplicity,
            "solvation": solvent,
        },
        "input_geometry": geometry,
        "energy_hartree": energy.total,
        "orbital_energies": orbitals,
        "homo_ev": homo, "lumo_ev": lumo,
        "dipole_debye": dipole,
        "dipole_xyz_debye": properties.dipole_debye,
        "charges": {
            "Mulliken": { "elements": properties.elements, "values": properties.mulliken },
            "Löwdin": { "elements": properties.elements, "values": properties.lowdin },
        },
        "scf": energy,
        "elapsed_seconds": seconds,
        "grid": dft.then_some((radial, angular)),
        "prune_grid": dft && settings.prune_grid,
    });

    if let Some(g) = gradient {
        let (max, rms) = gradient_norms(&g);
        let rows: Vec<_> = g.chunks_exact(3).collect();
        let mut csv = BufWriter::new(File::create(directory.join(GRADIENT))?);
        writeln!(
            csv,
            "atom,element,x_Eh_per_bohr,y_Eh_per_bohr,z_Eh_per_bohr"
        )?;
        writeln!(
            log,
            "\nCartesian energy gradient (Eh/bohr)\nAtom             X               Y               Z"
        )?;
        for (i, (el, row)) in properties.elements.iter().zip(&rows).enumerate() {
            writeln!(
                csv,
                "{},{el},{:.14e},{:.14e},{:.14e}",
                i + 1,
                row[0],
                row[1],
                row[2]
            )?;
            writeln!(
                log,
                "{:4} {el:2} {:15.10} {:15.10} {:15.10}",
                i + 1,
                row[0],
                row[1],
                row[2]
            )?;
        }
        csv.flush()?;
        writeln!(log, "Max |g| {max:.6e}   RMS {rms:.6e} Eh/bohr")?;
        details["gradient_hartree_per_bohr"] = json!(rows);
        details["max_gradient"] = json!(max);
        details["rms_gradient"] = json!(rms);
    }

    if let Some((steps, initial, converged)) = optimization {
        let path = directory.join(if converged { OPTIMIZED } else { LAST });
        frame(
            &mut File::create(&path)?,
            &properties.system,
            &properties.elements,
            steps,
            energy.total,
        )?;
        details["initial_energy_hartree"] = json!(initial);
        details["optimization_steps"] = json!(steps);
        details["optimization_converged"] = json!(converged);
        if converged {
            writeln!(log, "Geometry converged in {steps} steps.")?;
            details["final_geometry"] = json!(path);
        } else {
            writeln!(
                log,
                "Step limit reached after {steps} steps. Geometry did not converge."
            )?;
        }
    }
    check_cancelled()?;

    runs::save_parameter_result(directory, "cuest", target.as_ref(), details)
}
