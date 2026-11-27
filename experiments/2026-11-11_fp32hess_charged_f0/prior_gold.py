"""Same-molecule prior: recover a displaced configuration's H from its stationary point's H + few probes.

Zero QM.  Truth = gold NumFreq H of a displaced wave1 configuration (closed shell); prior H_base = gold
NumFreq H of its parent stationary point (index field `parent` -> nf_<parent>.hess).  Only the difference
Delta = H - H_base is recovered:
  Y = H U (+ simulated FD noise sigma/(sqrt2 h)),  Delta_hat = min-norm symmetric solution of Delta U = Y - H_base U
  (fp32hess.recover with a dense pattern, r_c = 100 A, k = 0; LSQR from zero -> minimum-norm update,
  i.e. a symmetric multi-secant update of H_base).
Probe directions (m of them, cost 2m gradients, double-sided):
  rand : random orthonormal
  eig  : eigenvectors of P H_base P with the smallest eigenvalues (P projects out translations/rotations)
Free directions (tr=1, no gradient cost): 3 translations (H t = 0) and 3 rotations (H (A R) = A g, g = gold
EnGrad of the displaced configuration).
Metric: projected harmonic frequencies vs truth (fp32hess.metrics.compare), cm-1.  Cost reference: NumFreq
6N - 6 gradients.

  python prior_gold.py --nproc 36 --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AQ = HERE.parents[1]
sys.path.insert(0, str(AQ / "src"))
sys.path.insert(0, str(AQ / "FP32_Hessian" / "src"))

from aqmr.orca import BOHR, EH_BOHR2_TO_EV_A2, read_engrad, read_hess  # noqa: E402

INDEX = "/home/ruigengji/CC-MACE/experiments/2026-11-11_gold_hessian_index/gold_index.json"
USES = {"train", "dev", "train_candidate", "test_only"}
A = None


def masses_from_hess(path: Path) -> np.ndarray:
    t = path.read_text().split("\n")
    a = t.index("$atoms")
    return np.array([float(t[a + 2 + j].split()[1]) for j in range(int(t[a + 1].split()[0]))])


def tr_free(X, g):
    """Free probes: 3 translations (y = 0), 3 rotations (y = A g), each normalized."""
    N = len(X)
    U, Y = [], []
    for ax in range(3):
        u = np.zeros((N, 3)); u[:, ax] = 1.0
        n = np.linalg.norm(u)
        U.append(u.ravel() / n); Y.append(np.zeros(3 * N))
    c = X.mean(axis=0)
    G = g.reshape(N, 3)
    for ax in range(3):
        e = np.zeros(3); e[ax] = 1.0
        d = np.cross(e, X - c)
        n = np.linalg.norm(d)
        U.append(d.ravel() / n); Y.append(np.cross(e, G).ravel() / n)
    return np.array(U).T, np.array(Y).T


def tr_projector(X):
    U, _ = tr_free(X, np.zeros(X.size))
    Q, _ = np.linalg.qr(U)
    return np.eye(X.size) - Q @ Q.T


def one(job):
    from fp32hess import recover as rc
    from fp32hess.metrics import compare
    from fp32hess.vib import vib_analysis
    f, par = job
    root = Path(A.root)
    try:
        rec, rb = read_hess(root / f["hess"]), read_hess(root / par)
        if list(rec.geometry.atoms) != list(rb.geometry.atoms):
            return {"frame_id": f["frame_id"], "error": "atom order differs from parent"}
        H, Hb = rec.h_eh_bohr2, rb.h_eh_bohr2
        X = rec.geometry.coords_ang / BOHR
        m_ = masses_from_hess(root / f["hess"])
        g = read_engrad(root / f["engrad"]).gradient
        n, N = H.shape[0], len(X)
        ref_vib = vib_analysis(H, X, m_)
        P = tr_projector(X)
        lam, V = np.linalg.eigh(P @ Hb @ P)
        keep = np.argsort(np.abs(lam))[6:]               # drop the 6 T/R null directions
        Veig = V[:, keep[np.argsort(lam[keep])]]          # ascending eigenvalue
        rng = np.random.default_rng(zlib.crc32(f["frame_id"].encode()))   # reproducible per frame
        Qr, _ = np.linalg.qr(rng.standard_normal((n, n)))
        Ut, Yt = tr_free(X, g)
        disp_rms = float(np.sqrt(((X - rb.geometry.coords_ang / BOHR) ** 2).sum(1).mean()) * BOHR)
        row = {k: f[k] for k in ("frame_id", "system", "charge", "kind", "natoms", "flags")}
        row.update(numfreq_grads=6 * N - 6, disp_rms_A=disp_rms,
                   delta_rel=float(np.linalg.norm(H - Hb) / np.linalg.norm(H)), runs=[])
        noise_rng = np.random.default_rng(7)
        for strat, B in (("rand", Qr), ("eig", Veig)):
            for m0 in A.ms:
                m = B.shape[1] if m0 < 0 else m0       # -1 = all directions of this basis (exactness check)
                if m > B.shape[1]:
                    continue
                for tr in A.trs:
                    for sigma in A.sigmas:
                        U = B[:, :m]
                        Y = H @ U
                        if sigma > 0 and m:
                            Y = Y + noise_rng.standard_normal(Y.shape) * sigma / (np.sqrt(2.0) * A.h)
                        if tr:
                            U, Y = np.hstack([U, Ut]), np.hstack([Y, Yt])
                        if U.shape[1] == 0:
                            Hr = Hb.copy()
                        else:
                            Hr, _ = rc.recover(X, U, Y, 100.0, 0, H_base=Hb)
                        Hr = 0.5 * (Hr + Hr.T)
                        c = compare(H, Hr, X, m_, ref_vib=ref_vib)
                        row["runs"].append({"strat": strat, "m": m0, "m_used": m, "tr": tr, "sigma": sigma, "grads": 2 * m,
                                            "mad": float(c["mad_dnu"]), "max": float(c["max_abs_dnu"]),
                                            "nneg_ok": int(c["n_neg_ref"] == c["n_neg_apx"]), "nf": 6 * N - 6,
                                            "H_mad": float(np.abs(Hr - H).mean() * EH_BOHR2_TO_EV_A2)})
        return row
    except Exception as e:
        return {"frame_id": f["frame_id"], "error": repr(e)}


def init(a):
    global A
    A = a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="0,3,6,9,12,18,24,-1", help="-1 = all directions")
    ap.add_argument("--trs", default="0,1")
    ap.add_argument("--sigmas", default="0,1e-7")
    ap.add_argument("--h", type=float, default=0.005)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--nproc", type=int, default=36)
    ap.add_argument("--out", default=str(HERE / "prior_gold"))
    a = ap.parse_args()
    a.ms = [int(x) for x in a.ms.split(",")]
    a.trs = [int(x) for x in a.trs.split(",")]
    a.sigmas = [float(x) for x in a.sigmas.split(",")]
    idx = json.loads(Path(INDEX).read_text())
    a.root = idx["root"]
    stat = {}
    for f in idx["frames"]:
        if f["kind"].startswith("stationary") and f["mult"] == 1:
            stat.setdefault(Path(f["hess"]).stem, []).append(f["hess"])
    jobs, miss = [], 0
    for f in idx["frames"]:
        if f["kind"] != "displaced" or f["mult"] != 1 or f["use"] not in USES or not f.get("parent"):
            continue
        cands = stat.get("nf_" + f["parent"], [])
        same = [h for h in cands if h.split("/")[0] == f["hess"].split("/")[0]]
        pick = (same or cands or [None])[0]
        if pick is None:
            miss += 1
            continue
        jobs.append((f, pick))
    if a.limit:
        jobs = jobs[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"displaced frames with a stationary parent: {len(jobs)} (no parent found: {miss})", flush=True)
    t0 = time.time()
    with Pool(a.nproc, initializer=init, initargs=(a,)) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    with open(out / "frames.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ok = [r for r in rows if "error" not in r]
    errs = [r for r in rows if "error" in r]
    print(f"ok {len(ok)}  errors {len(errs)} {errs[:3]}  wall {time.time() - t0:.0f}s")
    print(f"|H - H_base| / |H| median {np.median([r['delta_rel'] for r in ok]):.3f}; "
          f"disp rms median {np.median([r['disp_rms_A'] for r in ok]):.3f} A; "
          f"NumFreq grads median {np.median([r['numfreq_grads'] for r in ok]):.0f}")
    summ = []
    keys = sorted({(x["strat"], x["tr"], x["sigma"], x["m"]) for r in ok for x in r["runs"]})
    for key in keys:
        vals = [x for r in ok for x in r["runs"] if (x["strat"], x["tr"], x["sigma"], x["m"]) == key]
        mad = np.array([v["mad"] for v in vals]); mx = np.array([v["max"] for v in vals])
        s = dict(strat=key[0], tr=key[1], sigma=key[2], m=key[3],
                 grads=float(np.median([v["grads"] for v in vals])), n=len(vals),
                 grads_over_numfreq=float(np.median([v["grads"] / v["nf"] for v in vals])),
                 mad_med=float(np.median(mad)), mad_p95=float(np.percentile(mad, 95)),
                 max_med=float(np.median(mx)), max_p95=float(np.percentile(mx, 95)), max_worst=float(mx.max()),
                 nneg_ok=float(np.mean([v["nneg_ok"] for v in vals])))
        summ.append(s)
        print(f"{s['strat']:4s} tr={s['tr']} sigma={s['sigma']:g} m={s['m']:2d} (grads med {s['grads']:.0f}, "
              f"{s['grads_over_numfreq']:.2f}x NumFreq) n={s['n']}: "
              f"MAD med {s['mad_med']:6.2f} p95 {s['mad_p95']:6.2f} | max med {s['max_med']:6.2f} "
              f"p95 {s['max_p95']:6.2f} worst {s['max_worst']:7.1f} cm-1 | nneg ok {s['nneg_ok']:.2f}")
    (out / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
