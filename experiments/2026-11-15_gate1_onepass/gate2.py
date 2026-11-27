"""Gate 2 (RESEARCH.md section 8): full Hessian of w1_config:oxocarb_cat_opt_03, one variant, P workers.

Directions: orthonormal basis of the complement of translations/rotations (3N-6), double-sided h=0.005 bohr;
translations/rotations exact (H t = 0, H (A R) = A g0).  H_raw = Y_all B^-1 (asymmetry reported), H = sym(H_raw).
Variants (gate1.py / a2g.py):
  A2g    reference: staged seed -> fixed final operators (|dE|<1e-7, |g|<1e-6); displaced: fixed final operators
         warm from the reference density, same criteria; gradient from the SCF object
  Strict fixed final operators, cold start everywhere, |dE|<1e-9, |g|<1e-6, max_cycle 100; gradient as A2g
Reference point in the main process; displaced points in P spawned worker processes (threads = cores // P,
GPU memory fraction 0.8/(P+1) each).  Wall = whole process (imports excluded only before T0).
  python gate2.py --variant A2g --workers 1 --cores 40 --out DIR
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "2026-11-11_fp32hess_charged_f0"))

_W = {}


def make_gate(atoms, x0, charge, out, mem_fraction):
    import gate1 as G

    class GateP(G.Gate):
        def final_scf(self, mf, dm0, conv_tol=1e-7, conv_tol_grad=1e-6, max_cycle=50):
            from pyscf_wb97mv_fast.gpu import install
            mf.conv_tol, mf.conv_tol_grad, mf.conv_check, mf.max_cycle = conv_tol, conv_tol_grad, False, max_cycle
            mf.grids.level, mf.nlcgrids.level = 3, 3
            df = mf.with_df
            df.grids_level_i = df.grids_level_f = 2
            kw = {} if mem_fraction is None else {"mem_fraction": mem_fraction}
            hooks = install.install_gpu(mf, semilocal=False, k=False, k_tile_tol=1e-11, cache_ao=True, **kw)
            try:
                mf.kernel(dm0=dm0)
            finally:
                hooks.restore_all()
            return {"cycles": int(mf.cycles)}

    G.CAP_CALLS, G.CAP_WALL = 10 ** 6, 10 ** 9      # gate-2 budget is the call list itself
    return GateP(atoms, x0, charge, out)


def _init(atoms, x0, charge, out, dm0_path, threads, mem_fraction, variant):
    from pyscf import lib
    lib.num_threads(threads)
    wdir = Path(out) / f"worker_{os.getpid()}"
    wdir.mkdir(exist_ok=True)
    _W.update(gate=make_gate(atoms, x0, charge, wdir, mem_fraction), variant=variant,
              dm0=None if dm0_path is None else np.load(dm0_path))


def _work(item):
    k, tag, x = item
    var = _W["variant"]
    g, _, r = _W["gate"].call("Strict" if var == "Strict" else "A2g", tag, x, _W["dm0"])
    return k, g, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A2g", "Strict"], required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cores", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T0 = time.time()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import gate1 as G
    from aqmr.orca import read_hess
    sys.path.insert(0, str(HERE.parents[1] / "experiments" / "2026-11-11_fp32hess_charged_f0"))
    from prior_gold import tr_free

    idx = json.loads(Path(G.INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == G.FRAME)
    rec = read_hess(Path(idx["root"]) / f["hess"])
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    X = rec.geometry.coords_ang / G.BOHR
    x0 = X.reshape(-1)
    n = x0.size
    threads = max(1, a.cores // a.workers)
    mem_fraction = None if a.workers == 1 else 0.8 / (a.workers + 1)

    # reference point (main process; full cores while it runs)
    os.environ.update(OMP_NUM_THREADS=str(a.cores), MKL_NUM_THREADS=str(a.cores))
    gate = make_gate(atoms, x0, f["charge"], out, None)
    g0, D0, r0 = gate.call("Strict" if a.variant == "Strict" else "A2g", "ref", x0, None)
    np.save(out / "dm0.npy", D0)
    t_ref = time.time() - T0
    try:
        import cupy
        cupy.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass

    Ut, Yt = tr_free(X, g0)
    Q, _ = np.linalg.qr(Ut)
    lam, V = np.linalg.eigh(np.eye(n) - Q @ Q.T)
    U = V[:, lam > 0.5]
    items = []
    for j in range(U.shape[1]):
        items.append((2 * j, f"d{j}p", x0 + G.H * U[:, j]))
        items.append((2 * j + 1, f"d{j}m", x0 - G.H * U[:, j]))
    os.environ.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
    t1 = time.time()
    Gd, recs = {}, []
    if a.workers == 1:
        from pyscf import lib
        lib.num_threads(threads)
        dm0 = None if a.variant == "Strict" else D0
        for k, tag, x in items:
            g, _, r = gate.call("Strict" if a.variant == "Strict" else "A2g", tag, x, dm0)
            Gd[k] = g
            recs.append(r)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers, initializer=_init,
                      initargs=(atoms, x0, f["charge"], str(out), None if a.variant == "Strict" else str(out / "dm0.npy"),
                                threads, mem_fraction, a.variant)) as pool:
            for k, g, r in pool.imap_unordered(_work, items):
                Gd[k] = g
                recs.append(r)
    t_disp = time.time() - t1

    Yint = np.array([(Gd[2 * j] - Gd[2 * j + 1]) / (2 * G.H) for j in range(U.shape[1])]).T
    B = np.hstack([U, Ut])
    H_raw = np.hstack([Yint, Yt]) @ np.linalg.inv(B)
    H = 0.5 * (H_raw + H_raw.T)
    np.save(out / "H_raw.npy", H_raw)
    np.save(out / "H.npy", H)
    wall = time.time() - T0
    res = {"variant": a.variant, "workers": a.workers, "threads_per_worker": threads, "mem_fraction": mem_fraction,
           "n_displaced": len(items), "wall_total_s": wall, "wall_ref_s": t_ref, "wall_displaced_s": t_disp,
           "throughput_s_per_grad": t_disp / len(items),
           "latency_median_s": float(np.median([r["t_total"] for r in recs])),
           "cycles_median": float(np.median([r["scf"]["cycles"] for r in recs])),
           "fallbacks": int(sum(r["fallbacks"] for r in recs)) + int(r0["fallbacks"]),
           "asym_raw_maxabs_eh_bohr2": float(np.abs(H_raw - H_raw.T).max()),
           "ref_cycles": r0["scf"]["cycles"]}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    G.log("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
