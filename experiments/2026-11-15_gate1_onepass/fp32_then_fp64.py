"""How many FP64 (CPU) cycles remain after the GPU FP32 operators have taken a displaced point as far as they can?

One displaced point (dir 0, +h) of the gate-1 frame, warm from the A2g reference density (computed here):
  direct : FP64-tail operators from D0 to |dE|<1e-7, |g|<1e-6                    (= A2g displaced point)
  fp32   : full GPU FP32 operators (install_gpu semilocal=True, k=True, cache_ao) on the final grids
           (XC 3, NLC 3, SGX 2) from D0, max 20 cycles with unreachable criteria -> record |g| per cycle
  tail   : FP64-tail operators from the fp32 end density, same criteria as direct -> count cycles
Per-cycle |g|, |dE| and wall (GPU synchronized) are written to OUT/fp32_then_fp64.json.
  python fp32_then_fp64.py --out DIR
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
import gate1 as G  # noqa: E402


def scf(gate, mol, dm0, gpu_kw, conv_tol, conv_tol_grad, max_cycle):
    from pyscf_wb97mv_fast.core.sgx_patch import apply as sgx_apply, revert as sgx_revert
    from pyscf_wb97mv_fast.gpu import install
    mf = gate.new_mf(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.conv_check, mf.max_cycle = conv_tol, conv_tol_grad, False, max_cycle
    mf.grids.level, mf.nlcgrids.level = 3, 3
    mf.with_df.grids_level_i = mf.with_df.grids_level_f = 2
    hist, t_last = [], [None]

    def cb(envs):
        G.sync()
        now = time.time()
        hist.append({"cycle": int(envs.get("cycle", -1)), "norm_gorb": float(envs["norm_gorb"]),
                     "dE": float(abs(envs["e_tot"] - envs["last_hf_e"])), "t": now - t_last[0]})
        t_last[0] = now
    mf.callback = cb
    sgx_apply()
    hooks = install.install_gpu(mf, cache_ao=True, k_tile_tol=1e-11, **gpu_kw)
    try:
        G.sync()
        t0 = t_last[0] = time.time()
        mf.kernel(dm0=dm0)
        G.sync()
        wall = time.time() - t0
    finally:
        hooks.restore_all()
        sgx_revert()
    return mf, {"cycles": len(hist), "converged": bool(mf.converged), "wall_s": wall,
                "final_norm_gorb": hist[-1]["norm_gorb"] if hist else None, "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    idx = json.loads(Path(G.INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == G.FRAME)
    rec = G.read_hess(Path(idx["root"]) / f["hess"])
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    x0 = (rec.geometry.coords_ang / G.BOHR).reshape(-1)
    v = np.random.default_rng(0).standard_normal(x0.size)
    v /= np.linalg.norm(v)
    gate = G.Gate(atoms, x0, f["charge"], out)

    # reference density as in A2g: staged seed -> FP64-tail operators to |g|<1e-6
    from pyscf_wb97mv_fast.core.sgx_patch import apply as sgx_apply, revert as sgx_revert
    mol0 = gate.mol(x0)
    mf = gate.new_mf(mol0)
    sgx_apply()
    try:
        gate.staged_scf(mf, None)
    finally:
        sgx_revert()
    _, r0 = scf(gate, mol0, mf.make_rdm1(), {"semilocal": False, "k": False}, 1e-7, 1e-6, 50)
    D0 = _.make_rdm1()
    G.log(f"ref: tail cycles {r0['cycles']} final |g| {r0['final_norm_gorb']:.2e}")

    mol = gate.mol(x0 + G.H * v)
    res = {"ref_tail": r0}
    _, res["direct"] = scf(gate, mol, D0, {"semilocal": False, "k": False}, 1e-7, 1e-6, 50)
    mf32, res["fp32"] = scf(gate, mol, D0, {"semilocal": True, "k": True}, 1e-14, 1e-12, 20)
    _, res["tail"] = scf(gate, mol, mf32.make_rdm1(), {"semilocal": False, "k": False}, 1e-7, 1e-6, 50)
    for k in ("direct", "fp32", "tail"):
        r = res[k]
        G.log(f"{k:6s} cycles {r['cycles']:2d} wall {r['wall_s']:5.2f}s final |g| {r['final_norm_gorb']:.2e} "
              f"per-cycle |g|: " + " ".join(f"{h['norm_gorb']:.1e}" for h in r["history"]))
        G.log(f"       per-cycle s: " + " ".join(f"{h['t']:.2f}" for h in r["history"]))
    (out / "fp32_then_fp64.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
