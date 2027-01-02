# Molchanica

[![Docs](https://docs.rs/dynamics/badge.svg)](https://www.athanorlab.com/docs)

[Home page](https://www.athanorlab.com/molchanica)
[Documentation](https://www.athanorlab.com/docs)
[Video demos](https://www.youtube.com/@AthanorLab)

### Launch or open a GROMACS run. Inspect it in 3D. Share a view your lab can reopen.

### Design protein backbones, run structure and sequence prediction with an integrated, visual-first pipeline.

Molchanica is a molecule visualization, editing, and computation tool. It combines functionality found in [PyMol](https://www.pymol.org/), [Chimera](https://www.cgl.ucsf.edu/chimera/), [Coot](https://www2.mrc-lmb.cam.ac.uk/personal/pemsley/coot/), [VMD](https://www.ks.uiuc.edu/Research/vmd/), [GROMACS](https://www.gromacs.org/), and [Avogadro](https://avogadro.cc/), and operates with the focus on visualizing molecules over time and space. Any molecule you open or build can move using molecular dynamics. It integrates with machine-learning tools for protein engineering, including RFDiffusion3, OpenFold3, Boltz-2, OpenDDE, ProteinMPNN, and Chai-1. It integrates quantum chemistry tools to compute energy, geometry, electron density, and more.

Molchanica includes Computer Aided Drug Design (CADD) tools. For example, molecule screening and generation based on pharmacophores, machine-learning from empirical binding data and more. It estimates ADME and toxicity parameters using a neural network trained on [Therapeutic data commons (TDC)](https://tdcommons.ai/) data.

It includes high-level workflows for modeling chemical reactions using quantum chemistry packages (e.g. ORCA) and viewing their results. View vibrational modes and PESs, find and view transition states (TS), and step through reactions as bonds break and form.  With and without enzyme catalysts.

To get started, I recommend *playing* with the software; open a molecule of interest, and click things. Supplement with this Readme, and the  [the documentation](https://www.athanorlab.com/docs).


![Structure prediction example](screenshots/molchanica_structure_pred_ex_nov_26.png)

## Installation

[Download from the releases page](https://github.com/David-OConnor/molchanica/releases).

- **Windows**: Run the `*_setup.exe` installer.
- **Linux**: Unzip, and run `setup_molchanica.sh` (Without `sudo`).
- **Mac**: Unzip and run `molchanica`.

The smaller `nocufft` downloads omit cuFFT. Without cuFFT, *Dynamics* computes long-range SPME forces on the CPU.

**GPU quantum chemistry** - To use Molchanica's native cuEST backend or [ORCA 7 GPU acceleration](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/gpu.html), install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) and [NVIDIA cuEST 0.3](https://docs.nvidia.com/cuda/cuest/latest/installation.html) separately. If needed, add the CUDA and cuEST library directories to `LD_LIBRARY_PATH` before starting Molchanica.

![Ribbon view with SIFTS coloring](screenshots/ribbon_sifts_res_color.png)

### Linux distros we don't provide a binary for

Compile from source by [downloading and installing Rust](https://www.rust-lang.org/tools/install), then running `cargo build --release` from a CLI in the project directory.


## Integrations
Allows one-click installation of external tools. Click the **Tools button** in the UI to get started. See [the docs page for details, and a full list of tools](https://www.athanorlab.com/docs/third_party_tools.html)


### Molecular dynamics engines

- GROMACS
- xTB
- Dynamics (native)

### Protein design tools

- **Backbone design** using RFDiffusion3
- **Structure prediction** using OpenFold3, OpenDDE, Boltz-2, Chai-1, Protenix, and EsmFold2
- **Sequence prediction** using ProteinMPNN and LigandMPNN

### Quantum chemistry

- ORCA
- Psi4
- xTB
- cuEST
- PySCF

### Others:

- RDKit
- Gemmi


![External tools window](screenshots/third_party_tools.png)


## Functionality

- View the structure of proteins and small molecules
- Create figures for publication
- Pymol-like selection syntax
- Molecular dynamics, using Amber, OPLS, GFN-FF, or [SURFF](https://www.faccts.de/docs/orca/7.0/manual/contents/modelchemistries/surff.html#sec-modelchemistries-surff) force fields
- Run [GROMACS](https://www.gromacs.org/) MD, and view trajectories using the same GUI as our native MD
- Run [ORCA](https://www.faccts.de/orca/), [Psi4](https://psicode.org/), [cuEST](https://developer.nvidia.com/cuda/cuda-x-libraries/cuest) and [xTB](https://xtb-docs.readthedocs.io/en/latest/) quantum chemistry procedures on molecules, and visualize their output
- Run structure prediction with [OpenFold3](https://github.com/aqlaboratory/openfold-3), [OpenDDE](https://github.com/aurekaresearch/OpenDDE), [Boltz-2](https://github.com/jwohlwend/boltz), and [Chai-1](https://github.com/chaidiscovery/chai-lab)
- Run sequence prediction with [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) and [LigandMPNN](https://github.com/dauparas/LigandMPNN)
- Assess protein-ligand binding (affinity, pose validation, binding spot identification etc)
- Antibody workflows: CDR selection, paratope contacts, and developability triage
- Read a local [PDBbind](https://www.pdbbind-plus.org.cn/) release: look up a complex's measured binding affinity and open its protein, pocket, and ligand files
- Assess pharmacokinetics, screen small molecules for binding to pockets, pharmacophore features, molecule alignment,
  and more
- Visualize electron density from crystallography and Cryo-Em data
- Screen molecules based on binding affinity and desired properties
- Pharmacophore based modeling and screening

![Pocket active site catalysis](screenshots/pocket_catalysis.png)

## File formats
See [Bio Files](https://github.com/David-OConnor/bio_files) for details; we use it as a dependency, and keep it in sync.

- **Proteins**: mmCIF
- **Small molecules**: SDF, Mol2, Mol, GRO, XYZ, and PDBQT
- **Electron density**: 2fo-fc mmCIF, Map, and MTZ
- **Force field parameters**: dat, lib, frcmod, prmtop (Amber), and top (GROMACS)
- **MD**: GRO, MDP, DCD, TRR, XTC


![Orbital visualization (Molden/GBW): HOMO/LUMO](screenshots/orbital_homo.png)


## A note on internet connectivity

Most functionality works without internet connectivity. If you have internet, it includes API integrations. For example:

- Load molecules and sequences automatically from PubChem, UniProt, drugbank, and RCSB PDB.
- Improved structure prediction accuracy using MSA servers
- Reactions from Rhea
- OPLS MD parameterization for small molecules
- Buttons and links to open relevant database pages for molecules operating on
- Finds data on the molecule you're building or editing as you work, if it's on PubChem.


![UI image showing mol properties and a protien](/screenshots/molchanica_ui_apr_2026.png)

## Parallel computing
Use of GPU vs CPU as the computation device depends on which functionality is used. External tools like GROMACS, xTB, RFdiffusion3, ProteinMPNN, and OpenDDE each have their own requirements regarding which GPU vendors (Nvidia, AMD, Apple) are supported. Some programs like Psi4 run primarily on CPU. The Python-based ML programs bundle their own CUDA packages; this takes up lots of disk space, but is mostly out of our hands. We use the term *native* to refer to functionality built in to Molchanica, in contrast with external programs Moclhanica calls.

### Native GPU-accelerated computations.
Molchanica's baseline native GPU functionality only requires an Nvidia runtime driver. The following native functionality uses GPU:

- MD with the *Dynamics* backend
- Quantum chemistry using cuEST (*Pauli effect* library)
- Sampling molden wavefunctions
- Crystallography and Cryo-EM map filtering

### When the Nvidia driver is and isn't enough
This table describes conditions when using the bundled cuFFT in our downloads packages, or full CUDA package are required for native computations to run on GPU:

| Computation                          | Nvidia driver alone | Bundled cuFFT download | Full CUDA package |
|--------------------------------------| --- | --- | --- |
| (Native MD) Short-range interactions | GPU | GPU | GPU |
| (Native MD) Reciprocal-space SPME    | CPU | GPU | GPU |
| Density map filtering near atoms     | GPU | GPU | GPU |
| Molden wavefunction sampling         | GPU | GPU | GPU |
| Native cuEST quantum chem            | CPU | CPU | GPU |

### CPU 
For CPU computations, we split execution across CPU cores using thread pools, and use SIMD instructions. It uses all cores available, and either 512-bit, or 256-bit SIMD instructions, depending on CPU capability. External tools written in C++ tend to use an *MP* library (e.g. *OpenMP*) to perform this thread pooling.


## Molecular dynamics
This application integrates classical molecular dynamics setup and playback into the GUI. For details, see [the documentation](https://www.athanorlab.com/docs/md.html). It can use its [native backend]([Dynamics rust library](https://github.com/david-oconnor/dynamics)), [GROMACS](https://manual.gromacs.org/), or [xTB](https://github.com/grimme-lab/xtb), and can automatically install those backends. It uses AMBER, OPLS, GFN-FF, g-xTB, GFN2, or SURFF force fields, with automatic parameterization. The [Dynamics readme](https://github.com/David-OConnor/dynamics/blob/main/README.md) is a good reference for that backend, and MD in general. Reference the [GROMACS Manual] and [xTB documentation](https://xtb-docs.readthedocs.io/en/latest/) for those backends respectively.

It supports running MD directly on the following molecule types:

- Proteins and peptides
- Small organic molecules
- DNA and RNA
- Lipids
- Carbohydrates

It can also perform quantum molecular dynamics using [ORCA](https://www.faccts.de/orca/). This is much slower. See [this documentation page for details](https://www.athanorlab.com/docs/orca.html).

## MD playback

Molchanica can play back molecular dynamics trajectories run from other programs, including GROMACS, OpenMM, and NAMD. It supports *TRR*, *XTC*, and *DCD* trajectory formats. It uses *GRO* to save molecule sets associated with trajectories. It saves these for runs done in Molchanica, and can load trajectories and molecule sets created elsewhere. It can load and display trajectories for known proteins remotely from [MDposit](https://mdposit.mddbr.eu/).

![MD playback/viewer, minimal example](/screenshots/md_viewer_march_2026.png)


## Editing molecules
We provide an editor for small organic molecules. This is fully-3D, and has integrated dynamics, which can be run continuously while you edit. It ensures the molecules you create are realistic, and take the appropriate shape. See the documentation for details on how the editor works.


## Molecule manipulation
Press the "M" key to move the current molecule, or the "R" key to rotate. (Or use the associated UI buttons). From here, you can drag the molecule around on the plane of the screen, or rotate it. You can also use the syntax "m x 2" to move 2 angstroms on the X axis. You can also click and drag arrows drawn in the molecule to confine movement or rotation to a specific axis, and click plane icons to move it along different planes. Controls here are inspired by both PyMol's and Blender's.


## Measurements
You can measure dihedral angle, 3-atom angle, and distances using the Measurements window. These are labeled,a and you can change their displayed color. These are overlayed on the atoms, and displayed in a list.


## The camera
The camera is set up with 6 degrees of freedom, using either keyboard + mouse, or mouse only. This makes it easy to get any view of the system you want.

There are two camera control schemes, selectable using buttons in the *camera* section of the GUI.


### Free camera

The *free
camera* mode is intended to be used with a keyboard and mouse together. They operate on the perspective of the viewer, vice the molecule. You can move and rotate and move the camera in 6 degrees of freedom, allowing you to easily view the molecule from any perspective.

### Arc camera

Similar to traditional molecular viewing software. The camera arcs (or orbits) around the molecule, when holding the left mouse button and dragging. Other controls, like scroll wheel and middle mouse, operate similar to the free camera.

If *orbit sel* is set in the GUI, the orbit center will be the selected atom or residue, vice the molecule center.

![RFDiffusion3 example window](screenshots/rfd3_example.png)
### Hotkeys

Most of this functionality is also available in the GUI, and you can find hotkeys from the GUI's tooltips. We recommend starting with the GUI, and integrating hotkeys into your workflow as you go, using tooltips. See below for a reference.

### General:

- **F3**: Pulls up a search for UI items; an alternative to clicking around the UI, especially for items you are not sure of the location.


#### Mouse controls:

- Hold the **left mouse button while dragging** to rotate the camera in pitch and yaw.
- Left-drag **Pan** beneath the viewport compass to move the scene with the pointer. In Arc mode the orbit center moves with the camera.
- Hold the **middle mouse button while dragging** to move the camera left, right, up, and down.
- **Scroll** to move the camera forward and backwards.
- **Scroll while holding left mouse button** to roll.
- **Right click** to select the atom or residue under the cursor. This also selects the molecule to manipulate.

#### Camera hotkeys

- **Tab**: Outside the molecule editor, reset to the Front view of the active molecule.
- **W**: Move forward
- **A**: Move right
- **A**: Move left
- **D**: Move back
- **Space**: Move up
- **C**: Move down
- **Q**: Roll counter-clockwise
- **R**: Roll clockwise

- **Shift** (left): Hold to increase camera movement and rotation speed.
- **Scroll whlie holding left mouse**: Roll (Alternative to Q/R)

### Non-camera hotkeys

- **Left arrow**: select previous residue
- **Right arrow**: select next residue

- **Left arrow**: Select previous residue
- **Right arrow**: Select next residue

- **Left backet**: Previous view mode (sticks, surface mesh etc)
- **Right bracket**: Next view mode

- **Semicolon**: View/select level (Atoms, bonds, residues)
- **Right bracket**: Next view/select level

- **M**: Move a molecule with the mouse and scroll wheel
- **R**: Rotate a molecule with the mouse and scroll wheel

- **Enter**: Move the camera to the selected atom or residue.
- **Esc**: Exit move/rotate mode if in one. Otherwise, clear the selection (keeping the molecule active); if nothing is selected, deactivate the active molecule.

- **Ctrl + scroll**: Change the fog distance. (hide distant atoms)
- **Delete**: In the primary mode, close the active molecule. In the molecule editor, this deletes the selected atom or bond.
- **Enter**: Move the camera to the selected atom, bond, or residue.
- **Tab**: In the molecule editor, add an atom.

Note: The molecule editor has a different set of hot keys; see its tooltips for details.


## Reflections and electron density

Supports volumetric and isosurface views for electron density data, e.g. from Cryo-EM and X-Ray crystallography data.

It can download this data from RCSB PDB, or load files directly. To open *2fo-fc* and
*MTZ* files, we use the [Gemmi](https://gemmi.readthedocs.io/en/latest/) program. Install it from the **Tools** window, like other external tools.

It can import Map files directly, and save load density to Map format.


## Pharmacokinetics

Uses neural networks to infer pharmacokinetic properties of arbitrary small molecules,
using [Therapeutic Data Commons](https://tdcommons.ai/) data. See the docs for details

## Protein superposition and comparison

See the docs for details


## PyMol-like Command line interface

Molchanica supports a very limited subset of PyMol's CLI interface. Supported commands:

![Solvent accessible surface mesh](screenshots/surface_mesh_transparent.png)

### General

- `help`: Lists commands
- `pwd`
- `ls`
- `cd`
- `set seq_view`

### File IO

- `fetch`: Loads a protein from the RCSB PDB. e.g. `fetch 1C8K`
- `save`: Save the opened protein or small molecule to disk. e.g. `save molecules/1htm.cif`
- `load`: Load a protein or small molecule from disk. e.g. `load ../1htm.cif`

### View and edit

- `show representation, expression`: Add a representation layer, e.g. `show sticks, ligand`. Without an expression, applies to `all`.
- `show_as`: Set the global default view mode, e.g. `show_as cartoon`. Existing layers remain independent.
- `view`: Save and load scenes. e.g. `view v1`, `view v1 store`, `view v2 recall`
- `hide`: Limited options available, e.g. `resn HOH`, `hydro`, `chain`, `hetatm` etc.
- `remove`: Limited options available, e.g. `resn HOH`, `hydro`, `chain`, `hetatm` etc.

### Selections

- `select expression`: Select atoms across loaded molecules. `sele` also works as the command name.
- `select name, expression`: Save or update a named selection.
- `select %name`: Recall a named selection. Bare names also work.
- `delete name`: Delete an unused named selection. References from other selections or layers must be removed first.

Supports most selection commands from Pymol, e.g.:

```text
select site, byres (protein within 4 of ligand)
show cartoon, protein
show sticks, site and not hydrogen
show spheres, ligand
show surface, protein
```

It also supports building selection commands via the GUI.

### Camera controls

- `turn`
- `move`
- `orient`
- `reset`

![Example of seq prediction with MPNN](screenshots/molchanica_seq_pred_mpnn.png)

### Selection modes

Using a dropdown in the UI, you can change selection mode between *Atom*, (covalent) *Bond*, and *Residue*. These are mostly self-explanatory. When selecting a component using *right click*, or toggling using the UI buttons or arrow keys, this changes what is selected, and the nature of information displayed. For example, in *Bond* mode, you can see bond length, elements of the atoms connected, and the expected oscillation frequency of the bond. In *Atom* mode, you can see dihedral angles, the atom name as part of its residue, the atom's force field name, and its partial charge.


### Adding nucleic acids and lipids

You can add DNA, RNA, and lipids in various configurations without loading files; this program can create them procedurally using the GUI. It can create DNA and RNA from a given nucleic acid or amino acid sequence. It can create lipids arranged freely, as membrances, or as lipid nanoparticles (LNPs).

![MD on DNA, with GFN-FF and xTB](/screenshots/md_on_dna_gfnff.png)
![MD on DNA, with Amber and GROMACS](/screenshots/md_with_dna_gromacs.png)

### The preferences file, and where Molchanica keeps its data

*molchanica_prefs.mca* is a small binary file containing application state. It's what lets the program remember the last file opened, current view settings etc. It will grow with the number of molecules you've opened, as it stores per-molecule settings. Deleting it is harmless, other than resetting these conveniences.

Molchanica keeps its data in one folder: the one its executable is in.


![ELectron density](screenshots/iso_a.png)


## Compiling

This application is written in rust; it compiles normally using `cargo build --release`, which produces a standalone executable.

If you're not compiling on a machine with an Nvidia GPU or without the CUDA toolkit installed, append the `--no-default-features` to the build command. This will disable native-functionality GPU support on the executable produced. (e.g. MD with the *Dynamics* backend; does not effect external tools)

The HMDB and ChEBI molecule databases aren't in the executable. Download them from the molecule databases window; they're saved in Molchanica's data folder.

At any given point, `Cargo.toml` will likely point to path dependency patch overrides, making it difficult to compile. This is due to me updating underlying libraries, in between their publish cycles. My intent is that you use Molchanica by downloading a binary on the releases page, with the source code as a reference. Or, use the underlying libraries (bio_files, bio_tools, na_seq, bio_apis, dynamics etc) as dependencies in your projects.

#### Compiling with GPU support

To compile with GPU support, install the [CUDA Toolkit, v13+](https://developer.nvidia.com/cuda-downloads) and add its `bin` directory to `PATH` so Cargo can find `nvcc`. On Windows, you may also need to add the directory containing `cl.exe` to `PATH`. On Debian or Ubuntu, install `build-essential`.


![Electron densities and small molecules](screenshots/density_example_nov_2025.png)
