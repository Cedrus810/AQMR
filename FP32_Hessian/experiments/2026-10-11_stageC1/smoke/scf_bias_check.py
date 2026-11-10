"""Is the h-independent FD(Hu) - Hu error of L1 (conv_tol 1e-10) warm-start SCF bias or an error of the analytic ref?
Same direction u0 as c1_real noise stage (rng seed 3); h = 0.0025, 0.01; double-sided.
Configs: (a) conv_tol 1e-10 default conv_tol_grad (=1e-5), warm   [= the noise run]
         (b) conv_tol 1e-12, conv_tol_grad 1e-8, warm
         (c) conv_tol 1e-10 default, cold start (minao)
If (b) and (c) drop well below (a): SCF bias. If all stay at ~2.5e-5..5e-5: the reference Hessian.
"""
import multiprocessing, os, sys, time
sys.path.insert(0, "/home/ruigengji/FP32_Hessian/scripts")
import numpy as np
import c1_real as c
from pyscf import gto, lib

WD = "/home/ruigengji/FP32_Hessian/experiments/2026-10-11_stageC1/alkC8L1"
T0 = time.time()


def log(m):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:7.1f}s] {m}", flush=True)


def task(symbols, x, conv_tol, conv_tol_grad, dm0):
    mol = gto.M(atom=list(zip(symbols, x.reshape(-1, 3))), unit="Bohr", basis="def2-svp", verbose=0, max_memory=8000)
    mf = c.make_mf(mol, "b3lyp", conv_tol)
    if conv_tol_grad is not None:
        mf.conv_tol_grad = conv_tol_grad
    mf.kernel(dm0=dm0)
    return mf.nuc_grad_method().kernel().reshape(-1), mf.cycles


if __name__ == "__main__":
    H, X, m, g, sym = c.load_ref(WD)
    mol = c.load_opt_mol(WD, "def2-svp", 16000)
    x0 = mol.atom_coords().reshape(-1); n = len(x0)
    rng = np.random.default_rng(3)
    U = rng.standard_normal((n, 3)); U /= np.linalg.norm(U, axis=0); u = U[:, 0]
    cfg = {"a_ct1e-10_warm": (1e-10, None, True), "b_ct1e-12_gt1e-8_warm": (1e-12, 1e-8, True),
           "c_ct1e-10_cold": (1e-10, None, False)}
    dms = {}
    for k, (ct, gt, warm) in cfg.items():
        if warm:
            mf = c.make_mf(mol, "b3lyp", ct)
            if gt is not None:
                mf.conv_tol_grad = gt
            mf.kernel(); dms[k] = mf.make_rdm1()
        else:
            dms[k] = None
    log("reference densities done")
    jobs = [(k, h, s) for k in cfg for h in (0.0025, 0.01) for s in (1, -1)]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    with multiprocessing.get_context("spawn").Pool(len(jobs), initializer=c._worker_init) as pool:
        res = pool.starmap(task, [(sym, x0 + s * h * u, cfg[k][0], cfg[k][1], dms[k]) for k, h, s in jobs])
    G = {j: r for j, r in zip(jobs, res)}
    Hu = H @ u
    for k in cfg:
        for h in (0.0025, 0.01):
            y = (G[(k, h, 1)][0] - G[(k, h, -1)][0]) / (2 * h)
            log(f"{k:24s} h={h:.4f} rms|FD-Hu|={np.sqrt(np.mean((y - Hu) ** 2)):.2e} "
                f"SCF cycles +/- {G[(k, h, 1)][1]}/{G[(k, h, -1)][1]}")
