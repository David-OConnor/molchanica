//! Molchanica adapter for native cuEST single points.

use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    time::Instant,
};

use hartree::core::units::HARTREE_TO_EV;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{
    orca::{self, MolTarget},
    runs, xtb_qc,
};
use crate::{
    external_tools::{RunControl, shared_adapter::AdapterResult},
    project::qc,
    quantum_chem_native::{self, Method, Settings, Solvation, System},
};

pub const OUTPUT: &str = "cuest.out";
pub const MOLDEN: &str = "cuest.molden";

#[derive(Clone, Serialize, Deserialize)]
pub struct Params {
    pub geometry: String,
    pub charge: i32,
    pub multiplicity: u32,
    pub settings: Settings,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            geometry: String::new(),
            charge: 0,
            multiplicity: 1,
            settings: Settings::default(),
        }
    }
}

impl Params {
    pub fn system(&self) -> io::Result<System> {
        if let Some(error) = xtb_qc::geometry_error(&self.geometry) {
            return Err(io::Error::other(error));
        }

        let atoms = orca::geometry_atoms(&self.geometry).ok_or_else(|| {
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
    let directory = orca::create_results_dir("cuest")?;
    control.set_directory(&directory);
    runs::save_form(&directory, runs::params_form(&params, title).as_ref());
    qc::save(&directory, "geometry.xyz", &inputs)?;
    let geometry = directory.join("geometry.xyz");
    fs::write(&geometry, orca::xyz_file(&params.geometry, title))?;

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
    writeln!(log, "Step          Energy (Eh)       ΔE (Eh)     Residual")?;

    control.set_note("Preparing cuEST plans and integrals");
    let start = Instant::now();
    let result = quantum_chem_native::solve(&system, settings, |it| {
        check_cancelled()?;

        let delta = it.delta.map_or_else(|| "—".into(), |d| format!("{d:.3e}"));
        writeln!(
            log,
            "{:4} {:20.12} {delta:>13} {:12.3e}",
            it.step, it.energy, it.residual
        )?;
        control.set_note(format!(
            "SCF {}/{}  ·  {:.10} Eh  ·  residual {:.2e}",
            it.step, settings.max_iterations, it.energy, it.residual
        ));

        Ok(())
    });
    let seconds = start.elapsed().as_secs_f64();
    let energy = match result {
        Ok(energy) => energy,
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
        orbitals.push(json!({"index": i+1, "occupation": occupation, "energy_hartree": e}));
    }

    let details = json!({
        "summary": {
            "task": "Single point", "method": method, "basis": basis,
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

    runs::save_parameter_result(directory, "cuest", target.as_ref(), details)
}
