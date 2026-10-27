"""Stage A: HODLR rank / frequency-error scan over reference Hessians.

usage: python scripts/analyze_rank.py OUT.csv REF1.h5 [REF2.h5 ...] [--leaf 8]
eps is relative to ||H||_2 (tol = eps * ||H||_2). eps values below 10x the
reference's own noise floor (max|H-H^T| / max|H|, DESIGN 1.2) are skipped.
"""
import argparse, csv, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import h5py
import numpy as np
from fp32hess.hodlr import HODLR
from fp32hess.metrics import compare
from fp32hess.vib import vib_analysis

EPS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7]
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("refs", nargs="+"); ap.add_argument("--leaf", type=int, default=8)
    a = ap.parse_args()
    log(f"START {len(a.refs)} refs leaf={a.leaf}")
    rows = []
    for path in a.refs:
        with h5py.File(path, "r") as f:
            H = f["hessian"][()]; X = f["coords_bohr"][()]; m = f["masses_amu"][()]
            meta = dict(f["meta"].attrs)
        noise = np.abs(H - H.T).max() / np.abs(H).max()
        if str(meta["level"]).startswith("L2"):
            # xtb symmetrizes its numerical Hessian, so asymmetry is 0; use the measured
            # step-truncation error of step=0.005, sccacc=1e-4 (DESIGN 1.2b: ~9e-6 relative)
            noise = max(noise, 9e-6)
        Hs = 0.5 * (H + H.T)
        nrm = np.linalg.norm(Hs, 2)
        ref_vib = vib_analysis(Hs, X, m)
        for eps in EPS:
            if eps < 10 * noise:
                continue
            h = HODLR(Hs, X, tol=eps * nrm, leaf_size=a.leaf)
            rk = h.ranks_by_level()
            c = compare(Hs, h.to_dense(), X, m, ref_vib=ref_vib)
            row = dict(series=meta["series"], formula=meta["formula"], level=meta["level"], natm=len(m), n=H.shape[0],
                       leaf=a.leaf, eps=eps, noise_floor=noise, norm2=nrm,
                       max_rank=max(max(v) for v in rk.values()),
                       max_rank_by_level="/".join(str(max(v)) for v in rk.values()),
                       storage_frac=h.storage() / H.size, **c)
            rows.append(row)
        log(f"{meta['formula']} {meta['level']} n={H.shape[0]} noise={noise:.1e} done ({sum(r['formula']==meta['formula'] and r['level']==meta['level'] for r in rows)} eps)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    log(f"END wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
