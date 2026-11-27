"""End-to-end FD Hessian with pyscf_wb97mv gradients, displacements run concurrently on one GPU.

x0: one cold SCF + gradient (cache_ao).  Directions: orthonormal basis of the complement of the
translation/rotation span (3N-6), double-sided, h = 0.005 bohr -> 6N-12 displaced gradients, spread over
P worker processes (spawned; OMP threads = cores // P each), every one warm-started from the x0 density
and with cache_ao=True.  Translations / rotations enter exactly (H t = 0, H (A R) = A g0).  H is solved
from the complete direction set and symmetrized; compared with the frame's gold NumFreq H (projected
frequencies, cm-1).  Wall time is end to end (x0 + all displacements + assembly).

  python parallel_fd_hessian.py --frame w1_config:oxocarb_cat_opt_03 --workers 4 --cores 24 --out DIR
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AQ = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(AQ / "FP32_Hessian" / "src"))

CFG = argparse.Namespace(basis="def2-tzvpd", conv_tol=1e-9, max_memory=20000)
_W = {}


def _init(atoms, q, mult, dm0_path, threads, mem_fraction):
    from pyscf import lib
    lib.num_threads(threads)
    _W.update(atoms=atoms, q=q, mult=mult, dm0=np.load(dm0_path), mem_fraction=mem_fraction)


def _work(item):
    import race_orca_vs_wb97mvfast as R
    k, x = item
    t = time.time()
    g, info = R.fast_grad(_W["atoms"], x, _W["q"], _W["mult"], CFG, f"d{k}", dm0=_W["dm0"], cache_ao=True,
                           gpu_extra={"mem_fraction": _W["mem_fraction"]})
    info.pop("_dm", None)
    return k, g, time.time() - t, info["cycles"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="w1_config:oxocarb_cat_opt_03")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cores", type=int, default=24)
    ap.add_argument("--h", type=float, default=0.005)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import race_orca_vs_wb97mvfast as R
    from prior_gold import masses_from_hess, tr_free
    from fp32hess.metrics import compare

    T0 = time.time()
    idx = json.loads(Path(R.INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == a.frame)
    root = Path(idx["root"])
    rec = R.read_hess(root / f["hess"])
    Hgold = rec.h_eh_bohr2
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    X = rec.geometry.coords_ang / R.BOHR
    x0 = X.reshape(-1)
    n, N = x0.size, len(atoms)
    masses = masses_from_hess(root / f["hess"])

    # x0 (cold, in this process)
    g0, info0 = R.fast_grad(atoms, x0, f["charge"], f["mult"], CFG, "x0", cache_ao=True)
    dm0 = info0.pop("_dm")
    np.save(out / "dm0.npy", dm0)
    import cupy
    cupy.get_default_memory_pool().free_all_blocks()      # leave the GPU to the workers
    t_x0 = time.time() - T0
    R.log(f"x0 done {t_x0:.1f}s cycles {info0['cycles']}")

    Ut, Yt = tr_free(X, g0)
    Q, _ = np.linalg.qr(Ut)
    P = np.eye(n) - Q @ Q.T
    lam, V = np.linalg.eigh(P)
    U = V[:, lam > 0.5]                                   # 3N-6 orthonormal internal directions
    items = []
    for j in range(U.shape[1]):
        items.append((2 * j, x0 + a.h * U[:, j]))
        items.append((2 * j + 1, x0 - a.h * U[:, j]))
    threads = max(1, a.cores // a.workers)
    os.environ.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
    t1 = time.time()
    ctx = mp.get_context("spawn")
    G = {}
    walls, cycles = [], []
    with ctx.Pool(a.workers, initializer=_init,
                  initargs=(atoms, f["charge"], f["mult"], str(out / "dm0.npy"), threads,
                            0.8 / (a.workers + 1))) as pool:
        for k, g, w, c in pool.imap_unordered(_work, items):
            G[k] = g
            walls.append(w)
            cycles.append(c)
            if len(G) % 8 == 0 or len(G) == len(items):
                R.log(f"  {len(G)}/{len(items)} displaced gradients ({time.time() - t1:.0f}s)")
    t_disp = time.time() - t1

    Yint = np.array([(G[2 * j] - G[2 * j + 1]) / (2 * a.h) for j in range(U.shape[1])]).T
    B = np.hstack([U, Ut])
    Yall = np.hstack([Yint, Yt])
    H = Yall @ np.linalg.inv(B)
    H = 0.5 * (H + H.T)
    np.save(out / "H_eh_bohr2.npy", H)
    wall = time.time() - T0
    c = compare(Hgold, H, X, masses)
    res = {"frame": a.frame, "natoms": N, "workers": a.workers, "threads_per_worker": threads,
           "mem_fraction_per_worker": 0.8 / (a.workers + 1),
           "n_displaced_grads": len(items), "numfreq_grads": 6 * N - 6,
           "wall_total_s": wall, "wall_x0_s": t_x0, "wall_displaced_s": t_disp,
           "per_grad_s_median": float(np.median(walls)), "throughput_s_per_grad": t_disp / len(items),
           "cycles_median": float(np.median(cycles)),
           "vs_gold": {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)
                           if isinstance(v, (int, np.integer)) else v) for k, v in c.items()},
           "gold_numfreq_wall_s_note": "118 s (32 ranks, wave1 run; different machine)"}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    R.log(f"RESULT workers={a.workers} grads={len(items)} (NumFreq {6 * N - 6}) wall total {wall:.0f}s "
          f"(x0 {t_x0:.0f}s, displaced {t_disp:.0f}s, {t_disp / len(items):.2f} s/grad throughput, "
          f"per-grad {np.median(walls):.1f}s, cycles {np.median(cycles):.0f}) | vs gold MAD {c['mad_dnu']:.2f} "
          f"max {c['max_abs_dnu']:.2f} cm-1 nneg {c['n_neg_ref']}/{c['n_neg_apx']}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
