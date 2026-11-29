"""Project the desktop PySCF form to/from an editable, standalone Python script."""
import ast
import json
import re
from bio_tool_adapters.pyscf import from_boxes, to_boxes

MARKER = "\n# Molchanica orbital and cube outputs\n"
FIELDS = ("cube_density", "cube_esp", "cube_frontier", "wavefunction")
EXPORT = """
host = mf.to_cpu() if backend == 'gpu' else mf
if wavefunction:
    from pyscf.tools import molden
    molden.from_scf(host, 'orbitals.molden', ignore_h=False)

if cube_density or cube_esp or cube_frontier or orbital_indices:
    import numpy
    from pyscf.tools import cubegen
    dm = host.make_rdm1()
    unrestricted = dm.ndim == 3
    total = dm.sum(axis=0) if unrestricted else dm
    if cube_density or cube_esp:
        cubegen.density(host.mol, 'electron-density.cube', total, resolution=spacing)
    if cube_density and unrestricted:
        cubegen.density(host.mol, 'spin-density.cube', dm[0] - dm[1], resolution=spacing)
    if cube_esp:
        cubegen.mep(host.mol, 'ESP.cube', total, resolution=spacing)
    for channel, name in enumerate(('alpha', 'beta')):
        coeff = host.mo_coeff[channel] if unrestricted else host.mo_coeff
        occ = host.mo_occ[channel] if unrestricted else host.mo_occ
        selected = {abs(i)-1 for i in orbital_indices if (i < 0) == bool(channel)}
        if cube_frontier and (unrestricted or channel == 0):
            occupied = numpy.flatnonzero(occ > 0)
            empty = numpy.flatnonzero(occ == 0)
            if occupied.size:
                selected.add(occupied[-1])
            if empty.size:
                selected.add(empty[0])
        for i in sorted(selected):
            if i >= coeff.shape[1]:
                raise ValueError(f'Orbital {i+1} exceeds the {name} orbital count.')
            cubegen.orbital(host.mol, f'orbital-{name}-{i+1}.cube', coeff[:, i], resolution=spacing)
"""

def project(values):
    document = from_boxes(values)
    flags = tuple(values.get(k) == "true" for k in FIELDS)
    indices = tuple(int(i) for i in re.split(r"[\s,]+", values.get("cube_orbitals", "").strip()) if i)
    if 0 in indices:
        raise ValueError("Use nonzero, one-based orbital indices.")
    if not any(flags) and not indices:
        return document
    spacing = float(values.get("cube_spacing", "0.25"))
    if not 0.01 <= spacing <= 10:
        raise ValueError("Enter a cube spacing between 0.01 and 10 bohr.")
    return document + MARKER + ", ".join((*FIELDS, "orbital_indices", "spacing")) + " = " + repr((*flags, indices, spacing)) + "\n" + EXPORT

def read(document, values):
    original, marker, suffix = document.partition(MARKER)
    result = to_boxes(original, values)
    if marker:
        options = ast.literal_eval(suffix.splitlines()[0].partition(" = ")[2])
        result.update({key: str(flag).lower() for key, flag in zip(FIELDS, options)})
        result["cube_orbitals"] = ", ".join(map(str, options[-2]))
        result["cube_spacing"] = str(options[-1])
        if project(result).strip() != document.strip():
            raise ValueError("The edited export requires Python mode.")
        # Older scripts export Molden inside the cube block.
        if result.pop("wavefunction") == "true":
            result["save_molden"] = "true"
    return result

request = json.load(sys.stdin)
values = request["values"]
try:
    result = ({"pyscf_input": project(values)} if request["target"] == "text"
              else read(values.get("pyscf_input", ""), values))
except (ValueError, TypeError, SyntaxError, IndexError) as error:
    print(json.dumps({"error": str(error)}))
else:
    print(json.dumps({"values": result}))
