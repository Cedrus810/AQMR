"""O1NumHess (fewer-gradient Hessian) vs wave1 omegaB97M-V gold NumFreq H, zero QM.

Oracle (FP32_Hessian/scripts/c0_scan.py, unmodified): grad(x) = g0 + H_gold (x - x0) + N(0, sigma^2),
g0 = gold EnGrad at the same geometry.  Driver: c0_scan.run_o1nh (O1NumHess + O1NumHess_QC, third_party,
unmodified; Swart H0; T/R free directions; single-sided except breathing unless --all-double).

Limits (say them with every number):
  * linear oracle => single-sided differences carry NO truncation error here; real single-sided bias
    is not measured (C1: single-sided h=0.005 was not usable on real PySCF gradients).
  * rotation free directions use g0 via H(AR) = Ag; the gold H (NumFreq, symmetrised) satisfies it only
    approximately, so that inconsistency IS measured.

Cost reference: ORCA NumFreq central differences with translational invariance = 6N - 6 gradients.

Usage:
  PYTHONPATH=src python experiments/2026-11-11_fp32hess_charged_f0/o1nh_gold.py --limit 20
  ... --dmax 1.0,2.0 --sigmas 0,1e-6 --nproc 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AQ = HERE.parents[1]
sys.path.insert(0, str(AQ / "src"))
sys.path.insert(0, str(AQ / "FP32_Hessian" / "src"))
sys.path.insert(0, str(AQ / "FP32_Hessian" / "scripts"))
sys.path.insert(0, str(AQ / "FP32_Hessian" / "third_party" / "O1NumHess"))
sys.path.insert(0, str(AQ / "FP32_Hessian" / "third_party" / "O1NumHess_QC"))

from aqmr.orca import EH_BOHR2_TO_EV_A2, read_engrad, read_hess  # noqa: E402

INDEX = "/home/ruigengji/CC-MACE/experiments/2026-11-11_gold_hessian_index/gold_index.json"
USES = {"train", "dev", "train_candidate", "test_only"}
A = None  # argparse namespace, set in main / worker init


def masses_from_hess(path: Path) -> np.ndarray:
    t = path.read_text().split("\n")
    a = t.index("$atoms")
    na = int(t[a + 1].split()[0])
    return np.array([float(t[a + 2 + j].split()[1]) for j in range(na)])


def one(f: dict) -> dict:
    from c0_scan import Oracle, run_o1nh
    from fp32hess.metrics import compare
    from fp32hess.vib import vib_analysis
    from O1NumHess_QC.constants import periodic_table
    root = Path(A.root)
    try:
        hp = root / f["hess"]
        rec = read_hess(hp)
        H = rec.h_eh_bohr2
        X = rec.geometry.coords_ang / 0.529177210903
        Z = np.array([periodic_table.index(s.capitalize()) for s in rec.geometry.atoms])
        m = masses_from_hess(hp)
        g0 = read_engrad(root / f["engrad"]).gradient
        N = len(Z)
        ref_vib = vib_analysis(H, X, m)
        row = {k: f[k] for k in ("frame_id", "system", "family", "charge", "kind", "use", "natoms", "flags")}
        row["numfreq_grads"] = 6 * N - 6
        row["g0_max"] = float(np.abs(g0).max())
        runs = []
        for sigma in A.sigmas:
            for dmax in A.dmax:
                for alld in A.all_double:
                    orc = Oracle(H, X.reshape(-1), g0, sigma, seed=11)
                    Hr, D, _, nimag = run_o1nh(H, X, Z, g0, orc, dmax=dmax, all_double=alld)
                    c = compare(H, Hr, X, m, ref_vib=ref_vib)
                    d = (Hr - H) * EH_BOHR2_TO_EV_A2
                    runs.append({"sigma": sigma, "dmax": dmax, "all_double": alld,
                                 "grads": orc.calls, "ratio": orc.calls / (6 * N - 6),
                                 "n_dir": int(D.shape[1]), "nimag_stage": int(nimag),
                                 "H_mad_eV_A2": float(np.abs(d).mean()), "H_max_eV_A2": float(np.abs(d).max()),
                                 **{k: (float(v) if isinstance(v, (float, np.floating)) else int(v)
                                        if isinstance(v, (int, np.integer)) else v) for k, v in c.items()}})
        row["runs"] = runs
        return row
    except Exception as e:  # keep going
        return {"frame_id": f["frame_id"], "error": repr(e)}


def init(a):
    global A
    A = a
    os.chdir(a.workdir)  # run_o1nh makes TemporaryDirectory(dir=cwd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dmax", default="1.0")
    ap.add_argument("--sigmas", default="0")
    ap.add_argument("--all-double", default="0,1", help="0 = paper default, 1 = double-sided everywhere")
    ap.add_argument("--nproc", type=int, default=32)
    ap.add_argument("--out", default=str(HERE / "o1nh_gold"))
    ap.add_argument("--workdir", default=None, help="local scratch for O1NumHess task files (not NFS)")
    a = ap.parse_args()
    a.dmax = [float(x) for x in a.dmax.split(",")]
    a.sigmas = [float(x) for x in a.sigmas.split(",")]
    a.all_double = [bool(int(x)) for x in a.all_double.split(",")]
    idx = json.loads(Path(a.index).read_text())
    a.root = idx["root"]
    frames = [f for f in idx["frames"] if f["use"] in USES and f["mult"] == 1]
    if a.limit:
        frames = frames[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # O1NumHess writes per-gradient task files under cwd; on NFS with many workers this stalls.
    # They are throwaway -> local disk (--workdir); results still go to --out.
    a.workdir = str(Path(a.workdir or (out / "tmp")).resolve())
    Path(a.workdir).mkdir(parents=True, exist_ok=True)
    print(f"frames={len(frames)} dmax={a.dmax} sigmas={a.sigmas} all_double={a.all_double} nproc={a.nproc}",
          flush=True)
    t0 = time.perf_counter()
    rows = []
    with Pool(a.nproc, initializer=init, initargs=(a,)) as pool:
        for i, r in enumerate(pool.imap(one, frames, chunksize=2)):
            rows.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(frames):
                print(f"  {i + 1}/{len(frames)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    with open(out / "frames.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    ok = [r for r in rows if "error" not in r]
    errs = [r for r in rows if "error" in r]
    summ = {"n_ok": len(ok), "n_err": len(errs), "errors": errs[:5], "configs": []}
    for j, cfg in enumerate(ok[0]["runs"] if ok else []):
        v = lambda k: np.array([r["runs"][j][k] for r in ok], float)
        s = {"sigma": cfg["sigma"], "dmax": cfg["dmax"], "all_double": cfg["all_double"],
             "ratio_median": float(np.median(v("ratio"))), "ratio_min": float(v("ratio").min()),
             "ratio_max": float(v("ratio").max()),
             "mad_dnu_median": float(np.median(v("mad_dnu"))), "mad_dnu_p95": float(np.percentile(v("mad_dnu"), 95)),
             "max_dnu_median": float(np.median(v("max_abs_dnu"))), "max_dnu_worst": float(v("max_abs_dnu").max()),
             "H_mad_median": float(np.median(v("H_mad_eV_A2"))), "H_max_worst": float(v("H_max_eV_A2").max()),
             "nneg_match_frac": float(np.mean(v("n_neg_ref") == v("n_neg_apx")))}
        summ["configs"].append(s)
        print(f"sigma={s['sigma']:g} dmax={s['dmax']:g} all_double={int(s['all_double'])}: "
              f"grads/NumFreq med {s['ratio_median']:.2f} [{s['ratio_min']:.2f},{s['ratio_max']:.2f}] | "
              f"MAD dnu med {s['mad_dnu_median']:.2f} p95 {s['mad_dnu_p95']:.2f} | "
              f"max dnu med {s['max_dnu_median']:.2f} worst {s['max_dnu_worst']:.1f} cm-1 | "
              f"H MAD med {s['H_mad_median']:.2e} eV/A2 | nneg match {s['nneg_match_frac']:.2f}")
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"n_ok={len(ok)} n_err={len(errs)} -> {out}  wall {time.perf_counter() - t0:.0f}s")
    for e in errs[:3]:
        print("  ERR", e)


if __name__ == "__main__":
    main()
