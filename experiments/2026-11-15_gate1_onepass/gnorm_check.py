"""Where does each SCF stop?  Per-cycle |g| (PySCF envs['norm_gorb']) and |dE| for gate-1 variants.

4 calls on 183, gate1.Gate unchanged except a callback recorder on every SCF object:
  ref (A1 style: staged seed + fixed final), then dir-0 plus point for A0 (staged, warm from ref D0),
  A1 (fixed final, warm from ref D0), Strict (fixed final, cold, 1e-9 / 1e-6).
  python gnorm_check.py --out DIR
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate1 as G  # noqa: E402

HIST = []


def recording_new_mf(mol):
    from pyscf import dft
    mf = dft.RKS(mol, xc="wb97m-v").COSX(pjs=True)
    hist = []
    HIST.append(hist)

    def cb(envs):
        hist.append({"cycle": int(envs.get("cycle", -1)), "norm_gorb": float(envs.get("norm_gorb", np.nan)),
                     "dE": float(abs(envs.get("e_tot", np.nan) - envs.get("last_hf_e", np.nan)))})
    mf.callback = cb
    return mf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    G.Gate.new_mf = staticmethod(recording_new_mf)
    idx = json.loads(Path(G.INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == G.FRAME)
    rec = G.read_hess(Path(idx["root"]) / f["hess"])
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    x0 = (rec.geometry.coords_ang / G.BOHR).reshape(-1)
    v = np.random.default_rng(0).standard_normal(x0.size)
    v /= np.linalg.norm(v)
    gate = G.Gate(atoms, x0, f["charge"], out)
    rows = []

    def run(var, tag, x, dm0):
        n0 = len(HIST)
        g, D, r = gate.call(var, tag, x, dm0)
        scf_hists = [h for h in HIST[n0:] if h]          # SCF objects that actually iterated
        last = scf_hists[-1]
        rows.append({"variant": var, "tag": tag, "cycles": len(last), "final_norm_gorb": last[-1]["norm_gorb"],
                     "final_dE": last[-1]["dE"], "history": last, "t_total": r["t_total"]})
        G.log(f"  -> {var} {tag}: stopped after {len(last)} cycles, final |g| {last[-1]['norm_gorb']:.2e}, "
              f"|dE| {last[-1]['dE']:.2e}")
        return g, D

    _, D0 = run("A1", "ref", x0, None)
    run("A0", "plus0", x0 + G.H * v, D0)
    run("A1", "plus0", x0 + G.H * v, D0)
    run("Strict", "plus0", x0 + G.H * v, None)
    (out / "gnorm.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
