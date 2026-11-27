"""Two-lane pipeline for the full Hessian (user 2026-11-15: "fp64 全丢给 cpu 然后 fp32 全丢给gpu ... 同时算俩").

Same directions / assembly as gate2.py (3N-6 internal double-sided + exact translations/rotations).
Reference point: as A2g (staged seed -> FP64-tail operators, |dE|<1e-7, |g|<1e-6), main process.
  GPU lane (1 process): per displaced point, full GPU FP32 operators (install_gpu semilocal=True, k=True,
           cache_ao) on the final grids (XC 3 / NLC 3 / SGX 2) from the reference density, stop at |g| < g32 or
           max32 cycles -> hand the density to the CPU lane, start the next point
  CPU lane (1 process): FP64-tail operators (install_gpu semilocal=False, k=False: CPU FP64 XC/K, GPU FP32 VV10)
           from the handed density to |dE|<1e-7, |g|<1e-6, gradient from the same SCF object
Threads: --gpu-threads for the GPU lane, --cpu-threads for the CPU lane.  Wall = whole process.
  python pipe.py --out DIR [--gpu-threads 8 --cpu-threads 32 --g32 4e-6 --max32 8]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "2026-11-11_fp32hess_charged_f0"))


def _scf(gate, mol, dm0, gpu_kw, conv_tol, conv_tol_grad, max_cycle):
    import gate1 as G
    from pyscf_wb97mv_fast.core.sgx_patch import apply as sgx_apply, revert as sgx_revert
    from pyscf_wb97mv_fast.gpu import install
    mf = gate.new_mf(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.conv_check, mf.max_cycle = conv_tol, conv_tol_grad, False, max_cycle
    mf.grids.level, mf.nlcgrids.level = 3, 3
    mf.with_df.grids_level_i = mf.with_df.grids_level_f = 2
    last = {}
    mf.callback = lambda envs: last.update(g=float(envs["norm_gorb"]))
    sgx_apply()
    hooks = install.install_gpu(mf, cache_ao=True, k_tile_tol=1e-11, **gpu_kw)
    try:
        mf.kernel(dm0=dm0)
    finally:
        hooks.restore_all()
        sgx_revert()
    G.sync()
    return mf, int(mf.cycles), last.get("g")


def gpu_lane(atoms, charge, x0, items, dm0_path, q_out, threads, memfrac, g32, max32):
    from pyscf import lib
    lib.num_threads(threads)
    import gate1 as G
    gate = G.Gate(atoms, x0, charge, Path(dm0_path).parent / "lane_gpu")
    D0 = np.load(dm0_path)
    for k, tag, x in items:
        t = time.time()
        mol = gate.mol(x)
        mf, cyc, g = _scf(gate, mol, D0, {"semilocal": True, "k": True, "mem_fraction": memfrac}, 1e-6, g32, max32)
        q_out.put((k, tag, x, mf.make_rdm1(), {"t_gpu": time.time() - t, "cyc32": cyc, "g32": g,
                                               "t_gpu_end": time.time()}))
    q_out.put(None)


def cpu_lane(atoms, charge, x0, q_in, q_res, threads, memfrac, out):
    from pyscf import lib
    lib.num_threads(threads)
    import gate1 as G
    gate = G.Gate(atoms, x0, charge, Path(out) / "lane_cpu")
    while True:
        item = q_in.get()
        if item is None:
            q_res.put(None)
            return
        k, tag, x, dm, info = item
        t_start = time.time()
        info["wait_in_queue"] = t_start - info["t_gpu_end"]
        mol = gate.mol(x)
        mf, cyc, g = _scf(gate, mol, dm, {"semilocal": False, "k": False, "mem_fraction": memfrac}, 1e-7, 1e-6, 50)
        t = time.time()
        grad, _, _ = gate.grad_reuse(mf)
        info.update(t_cpu_scf=t - t_start, t_grad=time.time() - t, cyc64=cyc, g64=g, converged=bool(mf.converged))
        q_res.put((k, grad, info))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-threads", type=int, default=8)
    ap.add_argument("--cpu-threads", type=int, default=32)
    ap.add_argument("--g32", type=float, default=4e-6)
    ap.add_argument("--max32", type=int, default=8)
    a = ap.parse_args()
    T0 = time.time()
    out = Path(a.out).resolve()
    for d in (out, out / "lane_gpu", out / "lane_cpu"):
        d.mkdir(parents=True, exist_ok=True)
    import gate1 as G
    from gate2 import make_gate
    from prior_gold import tr_free

    idx = json.loads(Path(G.INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == G.FRAME)
    rec = G.read_hess(Path(idx["root"]) / f["hess"])
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    X = rec.geometry.coords_ang / G.BOHR
    x0 = X.reshape(-1)
    n = x0.size

    gate = make_gate(atoms, x0, f["charge"], out, None)              # A2g reference, all 40 cores
    g0, D0, r0 = gate.call("A2g", "ref", x0, None)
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

    ctx = mp.get_context("spawn")
    q_mid, q_res = ctx.Queue(), ctx.Queue()
    t1 = time.time()
    os.environ.update(OMP_NUM_THREADS=str(a.gpu_threads), MKL_NUM_THREADS=str(a.gpu_threads), OPENBLAS_NUM_THREADS="1")
    pg = ctx.Process(target=gpu_lane, args=(atoms, f["charge"], x0, items, str(out / "dm0.npy"), q_mid,
                                            a.gpu_threads, 0.35, a.g32, a.max32))
    pg.start()
    os.environ.update(OMP_NUM_THREADS=str(a.cpu_threads), MKL_NUM_THREADS=str(a.cpu_threads))
    pc = ctx.Process(target=cpu_lane, args=(atoms, f["charge"], x0, q_mid, q_res, a.cpu_threads, 0.35, str(out)))
    pc.start()
    Gd, infos = {}, []
    while True:
        r = q_res.get()
        if r is None:
            break
        k, grad, info = r
        Gd[k] = grad
        infos.append(info)
        if len(Gd) % 6 == 0:
            G.log(f"  {len(Gd)}/{len(items)} ({time.time() - t1:.0f}s)")
    pg.join()
    pc.join()
    t_disp = time.time() - t1

    Yint = np.array([(Gd[2 * j] - Gd[2 * j + 1]) / (2 * G.H) for j in range(U.shape[1])]).T
    B = np.hstack([U, Ut])
    H_raw = np.hstack([Yint, Yt]) @ np.linalg.inv(B)
    np.save(out / "H_raw.npy", H_raw)
    np.save(out / "H.npy", 0.5 * (H_raw + H_raw.T))
    m = lambda key: float(np.median([i[key] for i in infos]))
    res = {"variant": "pipe_1x1", "gpu_threads": a.gpu_threads, "cpu_threads": a.cpu_threads, "g32": a.g32,
           "max32": a.max32, "n_displaced": len(items), "wall_total_s": time.time() - T0, "wall_ref_s": t_ref,
           "wall_displaced_s": t_disp, "throughput_s_per_grad": t_disp / len(items),
           "latency_median_s": m("t_gpu") + m("t_cpu_scf") + m("t_grad"),
           "median": {k: m(k) for k in ("t_gpu", "cyc32", "g32", "wait_in_queue", "t_cpu_scf", "cyc64", "g64", "t_grad")},
           "all_converged": all(i["converged"] for i in infos), "fallbacks": int(r0["fallbacks"]),
           "asym_raw_maxabs_eh_bohr2": float(np.abs(H_raw - H_raw.T).max())}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    G.log("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
