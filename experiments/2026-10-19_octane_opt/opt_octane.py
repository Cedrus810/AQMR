"""Optimise octane at B3LYP-D3(BJ)/def2-SVP (AQMR B1 input geometry).

Start: fp32hess.geom.alkane(8) (programmatic, unoptimised).  Output:
  octane_opt.xyz (this dir) always; data/xyz/octane.xyz only if converged.
Restart: geomeTRIC writes the trajectory (*_optim.xyz); restart from its last
frame by pointing START_XYZ at it.
"""
import os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from pyscf import gto, dft
from pyscf.geomopt.geometric_solver import kernel as geo_kernel
from aqmr.systems import load_geometry, read_xyz

start = os.environ.get("START_XYZ")
g = read_xyz(start) if start else load_geometry("octane")
mol = gto.M(atom=list(zip(g.atoms, g.coords_ang.tolist())), basis="def2-svp",
            unit="Angstrom", verbose=4, output=str(HERE / "pyscf.log"))
mf = dft.RKS(mol); mf.xc = "b3lyp"; mf.disp = "d3bj"
mf.conv_tol = 1e-10; mf.conv_tol_grad = 1e-6; mf.grids.level = 3
gr = mf.nuc_grad_method(); gr.grid_response = True
ok, mol_eq = geo_kernel(gr, maxsteps=200, prefix=str(HERE / "octane"),
                       convergence_set="GAU_TIGHT", assert_convergence=False)
xyz = mol_eq.atom_coords(unit="Angstrom")
lines = [str(mol_eq.natm), f"octane B3LYP-D3BJ/def2-SVP grid3 GAU_TIGHT converged={ok}"]
lines += [f"{mol_eq.atom_symbol(i)} {x:.10f} {y:.10f} {z:.10f}" for i, (x, y, z) in enumerate(xyz)]
text = "\n".join(lines) + "\n"
(HERE / "octane_opt.xyz").write_text(text)
if ok:
    (REPO / "data" / "xyz" / "octane.xyz").write_text(text)
print("converged:", ok, flush=True)
