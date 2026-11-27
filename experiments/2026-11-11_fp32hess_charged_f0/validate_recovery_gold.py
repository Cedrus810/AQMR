"""fp32hess recovery vs wave1 omegaB97M-V gold NumFreq Hessians (zero QM).

Same protocol as experiments/2026-11-11_p0_relabel_bridge/validate_recovery_sim.py,
but the truth operator is the ORCA NumFreq gold H (closed-shell only; user
2026-11-11: "暂时不做自由基").  Probes are SIMULATED: Y = H_gold U + noise.
This measures the recovery algorithm (locality truncation at r_c + noise
propagation) on the real charged Hessians; it does NOT measure real probe
(PySCF/ORCA gradient) quality - that is M1 --smoke.

Frame list: CC-MACE gold_index.json, use in {train, dev, train_candidate,
test_only}, mult == 1.

Cost column: recovery gradients = 2 * 3 * colors (+ holdout), NumFreq
central differences = 6N (ORCA uses translational invariance, ~6N-6).

Usage:
  PYTHONPATH=src python experiments/2026-11-11_fp32hess_charged_f0/validate_recovery_gold.py
  ... --r-c 4,6,8 --sigmas 0,1e-8,1e-7,1e-6 --limit 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from aqmr.orca import BOHR, EH_BOHR2_TO_EV_A2, read_hess
from aqmr.systems import load_fp32hess

INDEX = "/home/ruigengji/CC-MACE/experiments/2026-11-11_gold_hessian_index/gold_index.json"
USES = {"train", "dev", "train_candidate", "test_only"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--r-c", default="4,6,8", help="comma-separated, Angstrom")
    ap.add_argument("--sigmas", default="0,1e-8,1e-7,1e-6", help="Eh/bohr")
    ap.add_argument("--h", type=float, default=0.005)
    ap.add_argument("--n-holdout", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "recovery_gold"))
    args = ap.parse_args()
    rcs = [float(x) for x in args.r_c.split(",")]
    sigmas = [float(x) for x in args.sigmas.split(",")]

    load_fp32hess()
    from fp32hess.recover import coloring_probes, recover, simulate

    idx = json.loads(Path(args.index).read_text())
    root = Path(idx["root"]) if "root" in idx else Path(args.index).parents[1]
    frames = [f for f in idx["frames"] if f["use"] in USES and f["mult"] == 1]
    if args.limit:
        frames = frames[:args.limit]
    print(f"frames={len(frames)}  r_c={rcs}  sigmas={sigmas}  root={root}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        try:
            rec = read_hess(root / f["hess"])
            H = rec.h_eh_bohr2
            X = rec.geometry.coords_ang / BOHR
            n = H.shape[0]
            ev_t = np.linalg.eigvalsh(H)
            rng = np.random.default_rng(args.seed + 1)
            Q, _ = np.linalg.qr(rng.standard_normal((n, args.n_holdout)))
            row = {k: f[k] for k in ("frame_id", "system", "family", "charge",
                                      "kind", "use", "natoms", "flags")}
            row["H_absmean_eV_A2"] = float(np.abs(H).mean() * EH_BOHR2_TO_EV_A2)
            for rc in rcs:
                U = coloring_probes(X, rc)
                nc = U.shape[1] // 3
                r = {"n_colors": nc, "grads_recovery": 2 * U.shape[1],
                     "grads_numfreq": 6 * f["natoms"]}
                for s in sigmas:
                    Y = simulate(H, U, s, h=args.h, seed=args.seed)
                    Yh = simulate(H, Q, s, h=args.h, seed=args.seed + 100)
                    Hr, _ = recover(X, U, Y, rc, 0)
                    d = (Hr - H) * EH_BOHR2_TO_EV_A2
                    ev_r = np.linalg.eigvalsh(Hr)
                    r[f"s{s:g}"] = {
                        "mad": float(np.abs(d).mean()),
                        "max": float(np.abs(d).max()),
                        "lam1_err": float(abs(ev_r[0] - ev_t[0]) * EH_BOHR2_TO_EV_A2),
                        "eig_mae": float(np.abs(ev_r - ev_t).mean() * EH_BOHR2_TO_EV_A2),
                        "holdout_max_eh_bohr2": float(np.linalg.norm(Hr @ Q - Yh, axis=0).max()),
                    }
                row[f"rc{rc:g}"] = r
            rows.append(row)
        except Exception as e:
            rows.append({"frame_id": f["frame_id"], "error": repr(e)})
        if (i + 1) % 100 == 0 or i + 1 == len(frames):
            print(f"  {i + 1}/{len(frames)}  ({time.perf_counter() - t0:.0f}s)", flush=True)

    with open(out / "frames.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    ok = [r for r in rows if "error" not in r]
    summ = {"n_frames": len(ok), "n_errors": len(rows) - len(ok),
            "errors": [r for r in rows if "error" in r][:10],
            "args": vars(args),
            "H_absmean_eV_A2_median": float(np.median([r["H_absmean_eV_A2"] for r in ok])),
            "by_rc": {}}
    for rc in rcs:
        k = f"rc{rc:g}"
        ratio = [r[k]["grads_recovery"] / r[k]["grads_numfreq"] for r in ok]
        ent = {"colors_over_N_median": float(np.median([r[k]["n_colors"] / r["natoms"] for r in ok])),
               "grads_ratio_rec_over_numfreq": {"min": float(np.min(ratio)),
                                                "median": float(np.median(ratio)),
                                                "max": float(np.max(ratio))},
               "by_sigma": {}}
        for s in sigmas:
            sk = f"s{s:g}"
            v = lambda q: np.array([r[k][sk][q] for r in ok])
            ent["by_sigma"][sk] = {
                "mad_median": float(np.median(v("mad"))), "mad_p95": float(np.percentile(v("mad"), 95)),
                "max_median": float(np.median(v("max"))), "max_worst": float(v("max").max()),
                "lam1_err_median": float(np.median(v("lam1_err"))),
                "lam1_err_p95": float(np.percentile(v("lam1_err"), 95)),
                "eig_mae_median": float(np.median(v("eig_mae"))),
            }
        summ["by_rc"][k] = ent
    (out / "summary.json").write_text(json.dumps(summ, indent=1))

    print(f"n_ok={len(ok)} n_err={summ['n_errors']}  |H| mean median "
          f"{summ['H_absmean_eV_A2_median']:.3e} eV/A2")
    for k, e in summ["by_rc"].items():
        g = e["grads_ratio_rec_over_numfreq"]
        print(f"[{k}] colors/N med {e['colors_over_N_median']:.2f}  grads rec/NumFreq "
              f"min {g['min']:.2f} med {g['median']:.2f} max {g['max']:.2f}")
        for sk, s in e["by_sigma"].items():
            print(f"   {sk:>7}: MAD med {s['mad_median']:.2e} p95 {s['mad_p95']:.2e} | "
                  f"max med {s['max_median']:.2e} worst {s['max_worst']:.2e} | "
                  f"lam1 med {s['lam1_err_median']:.2e} p95 {s['lam1_err_p95']:.2e} | "
                  f"eigMAE med {s['eig_mae_median']:.2e}")
    print(f"-> {out}/{{frames.jsonl, summary.json}}  wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
