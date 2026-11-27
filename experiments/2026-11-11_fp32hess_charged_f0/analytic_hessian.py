"""Analytic omegaB97M-V Hessian (one SCF + CPHF) for one wave1 gold frame, timed, vs gold NumFreq H.

engine gpu4pyscf: gpu4pyscf.dft.rks.RKS(...).Hessian()   (GPU, FP64; meta-GGA + VV10 paths exist in 1.8.1)
engine pyscf    : pyscf.dft.RKS(...).Hessian()            (CPU reference path)
No COSX (exact exchange) -> not the ORCA RIJCOSX protocol; compared on projected frequencies, cm-1.

  python analytic_hessian.py --engine gpu4pyscf --out DIR
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parents[1] / "FP32_Hessian" / "src"))


def log(m, T0=time.time()):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.1f}s] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="w1_config:oxocarb_cat_opt_03")
    ap.add_argument("--engine", default="gpu4pyscf", choices=["gpu4pyscf", "pyscf"])
    ap.add_argument("--basis", default="def2-tzvpd")
    ap.add_argument("--grids", type=int, default=3)
    ap.add_argument("--nlcgrids", type=int, default=1)
    ap.add_argument("--df", action="store_true", help="density fitting (def2-universal-jkfit)")
    ap.add_argument("--conv-tol", type=float, default=1e-10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    from aqmr.orca import BOHR, read_hess
    from prior_gold import INDEX, masses_from_hess
    from fp32hess.metrics import compare
    from pyscf import gto

    idx = json.loads(Path(INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == a.frame)
    root = Path(idx["root"])
    rec = read_hess(root / f["hess"])
    X = rec.geometry.coords_ang / BOHR
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    mol = gto.M(atom=[(s, tuple(r)) for s, r in zip(atoms, X)], unit="Bohr", basis=a.basis,
                charge=f["charge"], spin=f["mult"] - 1, verbose=0, max_memory=40000)
    if a.engine == "gpu4pyscf":
        from gpu4pyscf.dft import rks
        mf = rks.RKS(mol, xc="wb97m-v")
    else:
        from pyscf import dft
        mf = dft.RKS(mol, xc="wb97m-v")
    if a.df:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    if a.grids >= 0:
        mf.grids.level = a.grids
    if a.nlcgrids >= 0:
        mf.nlcgrids.level = a.nlcgrids      # -1 = keep the code default
    mf.conv_tol = a.conv_tol
    log(f"{a.engine} nao={mol.nao} grids={mf.grids.level} nlcgrids={mf.nlcgrids.level} df={a.df}")
    t = time.time()
    e = mf.kernel()
    t_scf = time.time() - t
    log(f"SCF e={e:.10f} converged={mf.converged} {t_scf:.1f}s")
    t = time.time()
    H = mf.Hessian().kernel()
    t_hess = time.time() - t
    H = np.asarray(H.get() if hasattr(H, "get") else H)
    n = 3 * len(atoms)
    H = H.transpose(0, 2, 1, 3).reshape(n, n)            # (N,N,3,3) -> atom-major (3N,3N)
    log(f"Hessian {t_hess:.1f}s  asym max {np.abs(H - H.T).max():.2e}")
    np.save(out / f"H_{a.engine}.npy", H)
    c = compare(rec.h_eh_bohr2, 0.5 * (H + H.T), X, masses_from_hess(root / f["hess"]))
    res = {"frame": a.frame, "engine": a.engine, "nao": int(mol.nao), "grids": a.grids, "nlcgrids": a.nlcgrids,
           "df": a.df, "e_tot": float(e), "t_scf_s": t_scf, "t_hess_s": t_hess, "t_total_s": t_scf + t_hess,
           "vs_gold": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)
                           if isinstance(v, (int, np.integer)) else v) for k, v in c.items()}}
    (out / f"result_{a.engine}{'_df' if a.df else ''}.json").write_text(json.dumps(res, indent=1))
    log(f"RESULT {a.engine} df={a.df}: SCF {t_scf:.1f}s + Hessian {t_hess:.1f}s = {t_scf + t_hess:.1f}s | "
        f"vs gold MAD {c['mad_dnu']:.2f} max {c['max_abs_dnu']:.2f} cm-1 nneg {c['n_neg_ref']}/{c['n_neg_apx']}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
