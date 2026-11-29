use std::collections::HashMap;

use serde_json::Value;

use super::tool_form::FormContract;

const CUBE_FIELDS: &str = r#"[
    {"name":"cube_density","label":"Electron and spin density","kind":"checkbox","default":false,"group":"Cube files","input_modes":"parameters"},
    {"name":"cube_esp","label":"Electrostatic potential","kind":"checkbox","default":false,"help":"Also writes the matching total electron density cube.","group":"Cube files","input_modes":"parameters"},
    {"name":"cube_frontier","label":"Frontier orbitals","kind":"checkbox","default":false,"help":"Highest occupied and lowest unoccupied orbitals for each distinct spin channel.","group":"Cube files","input_modes":"parameters"},
    {"name":"cube_orbitals","label":"Orbital indices","kind":"text","default":"","help":"1-based indices in energy order within each spin channel. Separate with spaces or commas. Positive for alpha, negative for beta.","group":"Cube files","input_modes":"parameters"}
]"#;

pub(super) const CONVERT: &str = r#"
import ast
import json
import re
from bio_tool_adapters.psi4_input import MOLDEN_MARKER, from_boxes, to_boxes

CUBE_FLAGS = {"cube_density": "DENSITY", "cube_esp": "ESP", "cube_frontier": "FRONTIER_ORBITALS"}
CUBE_MARKER = "\n# Molchanica cube export\n"
CUBE_DRIVER = "_cube_result, cube_wfn = "
CUBE_WFN = "cube_wfn = wfn"
CUBE_OPTIONS = "cube_options = "
CUBE_CALL = """\
cube_tasks = cube_options['cubeprop_tasks']
cube_indices = cube_options.get('cubeprop_orbitals', [])
if any(abs(i) > cube_wfn.nmo() for i in cube_indices):
    raise ValueError('An orbital index exceeds the number of orbitals in this wavefunction.')

density_tasks = [task for task in cube_tasks if task in ('DENSITY', 'ESP')]
if 'ESP' in density_tasks:
    try:
        auxiliary = cube_wfn.get_basisset('DF_BASIS_SCF')
    except RuntimeError:
        auxiliary = None
    if auxiliary is None or auxiliary.name() == psi4.core.BasisSet.zero_ao_basis_set().name():
        orbital_basis = cube_wfn.basisset()
        auxiliary = psi4.core.BasisSet.build(
            cube_wfn.molecule(), 'DF_BASIS_SCF', psi4.core.get_option('SCF', 'DF_BASIS_SCF'),
            'JKFIT', orbital_basis.name(), puream=orbital_basis.has_puream())
        cube_wfn.set_basisset('DF_BASIS_SCF', auxiliary)
if density_tasks:
    psi4.set_options({'cubeprop_tasks': density_tasks})
    psi4.cubeprop(cube_wfn)

frontier = 'FRONTIER_ORBITALS' in cube_tasks
if frontier or cube_indices:
    # Use portable filenames. Some Psi4 symmetry labels contain quotes.
    grid = psi4.core.CubeProperties(cube_wfn)
    spin_channels = [(1, 'alpha', cube_wfn.Ca_subset, cube_wfn.nalpha()),
                     (-1, 'beta', cube_wfn.Cb_subset, cube_wfn.nbeta())]
    paired = cube_wfn.same_a_b_orbs() and cube_wfn.nalpha() == cube_wfn.nbeta()
    for spin, name, coefficients, occupied in spin_channels:
        indices = [abs(i) - 1 for i in cube_indices if i * spin > 0]
        if indices:
            grid.compute_orbitals(coefficients('AO', 'ALL'), indices, ['MO'] * len(indices), name)
        if frontier and (spin > 0 or not paired):
            if occupied:
                grid.compute_orbitals(coefficients('AO', 'OCC'), [occupied - 1], ['HOMO'], name)
            if occupied < cube_wfn.nmo():
                grid.compute_orbitals(coefficients('AO', 'VIR'), [0], ['LUMO'], name)
"""


def write_cubes(document, values):
    tasks = [task for name, task in CUBE_FLAGS.items() if values.get(name) == "true"]
    orbitals = []
    for value in re.split(r"[\s,]+", values.get("cube_orbitals", "").strip()):
        if not value:
            continue
        if not re.fullmatch(r"[+-]?[0-9]+", value) or not 0 < abs(int(value)) <= 2147483647:
            raise ValueError("Enter nonzero orbital indices separated by spaces or commas.")
        orbitals.append(int(value))
    if not tasks and not orbitals:
        return document

    options = {"cubeprop_tasks": tasks}
    if orbitals:
        tasks.append("ORBITALS")
        options["cubeprop_orbitals"] = list(dict.fromkeys(orbitals))

    if MOLDEN_MARKER in document:
        before, driver = document.rstrip(), CUBE_WFN
    else:
        before, _, call = document.rstrip().rpartition("\n")
        driver = CUBE_DRIVER + call[:-1] + ", return_wfn=True)"
    return before + CUBE_MARKER + driver + "\n" + CUBE_OPTIONS + repr(options) + "\n" + CUBE_CALL


def read_cubes(document, values):
    before, marker, suffix = document.rpartition(CUBE_MARKER)
    if not marker:
        return to_boxes(document, values)

    driver, _, rest = suffix.partition("\n")
    options, _, calls = rest.partition("\n")
    molden = "psi4.molden(cube_wfn, 'orbitals.molden')"
    legacy_molden = calls.rstrip().endswith(molden)
    if legacy_molden:
        calls = calls.rstrip()[:-len(molden)]
    if not options.startswith(CUBE_OPTIONS) or calls.rstrip() != CUBE_CALL.rstrip():
        raise ValueError("This cube export cannot be represented in the form.")

    options = ast.literal_eval(options[len(CUBE_OPTIONS):])
    if not isinstance(options, dict) or set(options) - {"cubeprop_tasks", "cubeprop_orbitals"}:
        raise ValueError("This cube export cannot be represented in the form.")
    tasks = options.get("cubeprop_tasks")
    orbitals = options.get("cubeprop_orbitals", [])
    if (not isinstance(tasks, list)
            or any(task not in (*CUBE_FLAGS.values(), "ORBITALS") for task in tasks)
            or not isinstance(orbitals, list) or any(type(index) is not int for index in orbitals)
            or ("ORBITALS" in tasks) != bool(orbitals)):
        raise ValueError("This cube export cannot be represented in the form.")

    if driver != CUBE_WFN:
        if not driver.startswith(CUBE_DRIVER) or not driver.endswith(", return_wfn=True)"):
            raise ValueError("This cube export cannot be represented in the form.")
        before += "\n" + driver[len(CUBE_DRIVER):-len(", return_wfn=True)")] + ")\n"
    boxes = to_boxes(before, values)
    if driver == CUBE_WFN and boxes["save_molden"] != "true":
        raise ValueError("This cube export cannot be represented in the form.")
    if legacy_molden:
        boxes["save_molden"] = "true"
    cube_values = {name: str(task in tasks).lower() for name, task in CUBE_FLAGS.items()}
    cube_values["cube_orbitals"] = ", ".join(map(str, orbitals))
    return boxes | cube_values


request = json.load(sys.stdin)
values = request["values"]
try:
    if request["target"] == "text":
        result = {"psi4_input": write_cubes(from_boxes(values), values)}
    else:
        result = read_cubes(values.get("psi4_input", ""), values)
except (SyntaxError, ValueError) as error:
    print(json.dumps({"error": str(error)}))
else:
    print(json.dumps({"values": result}, ensure_ascii=False))
"#;

pub(crate) fn add_cube_fields(contract: &mut FormContract, pyscf: bool) -> Result<(), String> {
    let fields: Vec<_> = serde_json::from_str(CUBE_FIELDS).map_err(|error| error.to_string())?;
    contract.fields.extend(fields);

    if let Some(field) = contract.fields.iter_mut().find(|f| f.name == "save_molden") {
        field.label = "Save orbital coefficients (Molden)".into();
        field.default = Value::Bool(true);
        field.group = "Local density plots".into();
    }

    if pyscf {
        let spacing = r#"{"name":"cube_spacing","label":"Grid spacing (bohr)","kind":"number","default":0.25,"minimum":0.01,"maximum":10,"step":0.01,"group":"Cube files","input_modes":"parameters"}"#;
        contract
            .fields
            .push(serde_json::from_str(spacing).map_err(|e| e.to_string())?);
    }

    Ok(())
}

pub(crate) fn wants_cubes(values: &HashMap<String, String>) -> bool {
    ["cube_density", "cube_esp", "cube_frontier"]
        .iter()
        .any(|name| values.get(*name).is_some_and(|value| value == "true"))
        || values
            .get("cube_orbitals")
            .is_some_and(|value| !value.trim().is_empty())
}
