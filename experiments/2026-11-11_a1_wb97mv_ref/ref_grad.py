"""A1 (DESIGN_DRAFT.md section 11 / 4.3 / 5): p_ref gradient of method M = omegaB97M-V/def2-TZVPD, COSX(pjs=True)
as in pyscf_wb97mv (stock PySCF 2.14 + pyscf_wb97mv sgx_patch for the RSH bug), CPU FP64.

p_ref: cold start (default guess), conv_tol 1e-12, conv_tol_grad 1e-8, XC grid_response=True,
sgx_grid_response=False (PySCF 2.14 returns NaN with it on; pyscf_wb97mv STATUS section 10), stock grids.

  python ref_grad.py --frame w1_config:oxocarb_cat_opt_03 [--disp k --h 0.005 --sign +1] --out DIR
Writes OUT/grad_<tag>.json (gradient Eh/bohr, energy, timings, settings).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AQ = HERE.parents[1]
sys.path.insert(0, str(AQ / "src"))
sys.path.insert(0, "/home/ruigengji/pyscf_wb97mv")

from aqmr.orca import BOHR, read_hess  # noqa: E402

INDEX = "/home/ruigengji/CC-MACE/experiments/2026-11-11_gold_hessian_index/gold_index.json"


def p_ref_gradient(atoms, x_bohr, charge, mult, basis="def2-tzvpd"):
    from pyscf import dft, gto, lib
    from pyscf_wb97mv_fast.core.sgx_patch import apply as sgx_apply, revert as sgx_revert
    mol = gto.M(atom=[(s, tuple(r)) for s, r in zip(atoms, np.asarray(x_bohr).reshape(-1, 3))], unit="Bohr",
                basis=basis, charge=charge, spin=mult - 1, verbose=0, max_memory=60000)
    mf = dft.RKS(mol, xc="wb97m-v").COSX(pjs=True)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    sgx_apply()
    try:
        t = time.time()
        e = mf.kernel()
        t_scf = time.time() - t
        if not mf.converged:
            raise RuntimeError("p_ref SCF not converged")
        t = time.time()
        g = mf.nuc_grad_method()
        g.sgx_grid_response = False
        g.grid_response = True
        g.verbose = 0
        grad = np.asarray(g.kernel()).reshape(-1)
        t_grad = time.time() - t
    finally:
        sgx_revert()
    return grad, {"e_tot": float(e), "cycles": int(mf.cycles), "t_scf_s": t_scf, "t_grad_s": t_grad,
                  "nao": int(mol.nao), "threads": lib.num_threads(),
                  "settings": {"conv_tol": 1e-12, "conv_tol_grad": 1e-8, "guess": "default(cold)",
                               "grid_response": True, "sgx_grid_response": False,
                               "grids_level": int(mf.grids.level), "nlcgrids_level": int(mf.nlcgrids.level),
                               "cosx": "pjs=True", "float": "FP64 CPU", "sgx_patch": True}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="w1_config:oxocarb_cat_opt_03")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    idx = json.loads(Path(INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == a.frame)
    rec = read_hess(Path(idx["root"]) / f["hess"])
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    x0 = (rec.geometry.coords_ang / BOHR).reshape(-1)
    t = time.time()
    g, info = p_ref_gradient(atoms, x0, f["charge"], f["mult"])
    info.update(frame=a.frame, tag="x0", wall_s=time.time() - t, grad=g.tolist(), finite=bool(np.isfinite(g).all()))
    (out / "grad_x0.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "grad"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
