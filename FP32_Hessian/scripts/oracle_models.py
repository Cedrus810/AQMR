"""Oracle tests of Hessian representations (no new QM calls).

A) O1NumHess-type model: H ~ H*M(r_c) + best symmetric rank-k of the remainder.
   min_grads = ceil(unknowns / n): an information lower bound for recovering that
   representation from gradients (each gradient gives n numbers).
B) Multi-fidelity: same model applied to Delta = H_target - H_base, approximation
   H_base + Delta_apx.

usage: python scripts/oracle_models.py OUT.csv TARGET.h5 [--base BASE.h5]
"""
import argparse, csv, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import h5py
import numpy as np
from fp32hess.metrics import compare
from fp32hess.vib import vib_analysis

B2A = 0.529177210903
RC = [0.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]
KS = [0, 5, 10, 20, 40]
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


def load(path):
    with h5py.File(path, "r") as f:
        H = f["hessian"][()]
        return 0.5 * (H + H.T), f["coords_bohr"][()], f["masses_amu"][()], dict(f["meta"].attrs)


def lowrank_sym(R, k):
    if k == 0:
        return np.zeros_like(R)
    lam, V = np.linalg.eigh(R)
    idx = np.argsort(-np.abs(lam))[:k]
    return (V[:, idx] * lam[idx]) @ V[:, idx].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("target"); ap.add_argument("--base", default=None)
    a = ap.parse_args()
    H, X, m, meta = load(a.target)
    n, N = H.shape[0], len(m)
    if a.base:
        Hb, Xb, _, metab = load(a.base)
        assert np.abs(Xb - X).max() < 1e-6, "base and target geometries differ"
        base_tag = f"{metab['level']}"
    else:
        Hb, base_tag = np.zeros_like(H), "none"
    ref_vib = vib_analysis(H, X, m)
    D = np.linalg.norm(X[:, None] - X[None], axis=2) * B2A
    Delta = H - Hb
    rows = []
    c0 = compare(H, Hb, X, m, ref_vib=ref_vib) if a.base else None
    if c0:
        log(f"base alone: |Delta|2/|H|2={np.linalg.norm(Delta, 2) / np.linalg.norm(H, 2):.2e} "
            f"max|dnu|={c0['max_abs_dnu']:.1f} MAD={c0['mad_dnu']:.2f}")
    for rc in RC:
        Ma = (D <= rc) | np.eye(N, dtype=bool)
        M = np.kron(Ma, np.ones((3, 3)))
        Dloc = Delta * M
        R = Delta - Dloc
        nnz_upper = (M.sum() + n) / 2
        for k in KS:
            Happ = Hb + Dloc + lowrank_sym(R, k)
            c = compare(H, Happ, X, m, ref_vib=ref_vib)
            unknowns = nnz_upper + k * n - k * (k - 1) / 2
            rows.append(dict(target=os.path.basename(a.target), base=base_tag, formula=meta["formula"],
                             level=meta["level"], natm=N, n=n, r_c=rc, k=k,
                             nbr_mean=(Ma.sum(1) - 1).mean(), unknowns=unknowns,
                             min_grads=math.ceil(unknowns / n), **c))
        log(f"r_c={rc} done")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    log(f"END wrote {a.out}")


if __name__ == "__main__":
    main()
