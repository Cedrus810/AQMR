"""Stock gpu4pyscf Hessian against aqmr.gpu_response (FP64, FP32) on one molecule.

usage: python benchmarks/hessian_gpu.py molecule.xyz [--charge 0] [--xc wb97m-v] [--basis def2-tzvpd]

The first run also compiles GPU kernels, so a small molecule is computed first and not reported.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aqmr.gpu_response import install  # noqa: E402
from gpu4pyscf.dft import rks  # noqa: E402
from pyscf import gto  # noqa: E402

PARTS = {"partial_hess_elec": "explicit", "make_h1": "h1", "solve_mo1": "cpscf"}


def timed(f, name, times):
    def g(*a, **k):
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        r = f(*a, **k)
        cp.cuda.Device().synchronize()
        times[name] = time.perf_counter() - t
        return r
    return g


def run(atom, args, charge):
    mol = gto.M(atom=atom, basis=args.basis, charge=charge, verbose=0)
    mf = rks.RKS(mol, xc=args.xc).density_fit(auxbasis=args.auxbasis)
    mf.grids.level, mf.nlcgrids.level = args.grid, args.nlc_grid
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-10, 1e-8, 100
    mf.kernel()
    if not mf.converged:
        sys.exit("SCF not converged")
    out, ref = {"natm": mol.natm, "nao": int(mol.nao)}, None
    for tag in ("gpu4pyscf", "fp64", "fp32"):
        hess = mf.Hessian()
        hess.grid_response = True
        if tag != "gpu4pyscf" and not install(hess, nlc_fp32=tag == "fp32"):
            sys.exit("not supported by aqmr.gpu_response")
        times = {}
        for method, name in PARTS.items():
            setattr(hess, method, timed(getattr(hess, method), name, times))
        h = timed(hess.kernel, "total", times)()
        h = np.asarray(h.get() if hasattr(h, "get") else h)
        ref = h if ref is None else ref
        out[tag] = {**times, "max_abs_diff": float(abs(h - ref).max())}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xyz")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--xc", default="wb97m-v")
    ap.add_argument("--basis", default="def2-tzvpd")
    ap.add_argument("--auxbasis", default="def2-universal-jkfit")
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--nlc-grid", type=int, default=1)
    ap.add_argument("--json", help="also write the numbers to this file")
    args = ap.parse_args()
    run("O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", args, 0)
    res = run(args.xyz, args, args.charge)
    print(f"{args.xyz}: {res['natm']} atoms, {res['nao']} AOs, {args.xc}/{args.basis}")
    for tag in ("gpu4pyscf", "fp64", "fp32"):
        r = res[tag]
        print(f"  {tag:10s} total {r['total']:8.2f} s  explicit {r['explicit']:7.2f}  h1 {r['h1']:7.2f}"
              f"  cpscf {r['cpscf']:7.2f}  speedup {res['gpu4pyscf']['total'] / r['total']:5.2f}"
              f"  max |dH| {r['max_abs_diff']:.1e} Eh/bohr^2")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
