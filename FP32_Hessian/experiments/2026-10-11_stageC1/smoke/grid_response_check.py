"""Is the remaining h-independent L1 floor (3.5e-5, fd2 asymmetry 3e-4) the missing grid-weight response in the gradient?
Two random unit directions u, v (rng seed 3, columns 0 and 1), h = 0.005, double-sided, tight SCF (1e-12 / grad 1e-8), warm.
Without grid response the gradient is not an exact derivative of E, so u.(FD H v) != v.(FD H u).
With grid_response=True the FD Hessian should be symmetric. Also report rms|FD H u - H_ref u| for both.
"""
import multiprocessing, os, sys, time
sys.path.insert(0, "/home/ruigengji/FP32_Hessian/scripts")
import numpy as np
import c1_real as c
from pyscf import gto

WD = "/home/ruigengji/FP32_Hessian/experiments/2026-10-11_stageC1/alkC8L1"
T0 = time.time()
h = 0.005


def log(m):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:7.1f}s] {m}", flush=True)


def task(symbols, x, grid_response, dm0):
    mol = gto.M(atom=list(zip(symbols, x.reshape(-1, 3))), unit="Bohr", basis="def2-svp", verbose=0, max_memory=8000)
    mf = c.make_mf(mol, "b3lyp", 1e-12); mf.conv_tol_grad = 1e-8
    mf.kernel(dm0=dm0)
    gm = mf.nuc_grad_method(); gm.grid_response = grid_response
    return gm.kernel().reshape(-1)


if __name__ == "__main__":
    H, X, m, g, sym = c.load_ref(WD)
    mol = c.load_opt_mol(WD, "def2-svp", 16000)
    x0 = mol.atom_coords().reshape(-1); n = len(x0)
    rng = np.random.default_rng(3)
    U = rng.standard_normal((n, 3)); U /= np.linalg.norm(U, axis=0)
    mf = c.make_mf(mol, "b3lyp", 1e-12); mf.conv_tol_grad = 1e-8; mf.kernel(); dm = mf.make_rdm1()
    jobs = [(gr, j, s) for gr in (False, True) for j in (0, 1) for s in (1, -1)]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    with multiprocessing.get_context("spawn").Pool(len(jobs), initializer=c._worker_init) as pool:
        res = pool.starmap(task, [(sym, x0 + s * h * U[:, j], gr, dm) for gr, j, s in jobs])
    G = dict(zip(jobs, res))
    u, v = U[:, 0], U[:, 1]
    for gr in (False, True):
        Hu = (G[(gr, 0, 1)] - G[(gr, 0, -1)]) / (2 * h)
        Hv = (G[(gr, 1, 1)] - G[(gr, 1, -1)]) / (2 * h)
        asym = abs(v @ Hu - u @ Hv) / abs(u @ H @ v)
        log(f"grid_response={gr!s:5s} |v.Hu - u.Hv|/|u.H_ref.v| = {asym:.2e} (v.Hu={v @ Hu:.8f} u.Hv={u @ Hv:.8f} ref={u @ H @ v:.8f}) "
            f"rms|FD Hu - H_ref u|={np.sqrt(np.mean((Hu - H @ u) ** 2)):.2e} rms|FD Hv - H_ref v|={np.sqrt(np.mean((Hv - H @ v) ** 2)):.2e}")
