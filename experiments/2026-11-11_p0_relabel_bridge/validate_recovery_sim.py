"""Recovery-vs-analytic validation on the neutral relabel frames (zero QM).

The 171+21 frames carry ANALYTIC wB97X/6-31G(d) Hessians - a noise-free
truth.  This harness treats each analytic H as the ground-truth operator,
generates simulated gradient-probe responses

    Y = H_true @ U + N(0, sigma_g / (sqrt(2) h))     (fp32hess.recover.simulate)

recovers H with the fp32hess pipeline (coloring probes -> local LSQR + low
rank), and scores against H_true.  Sweeping sigma_g spans the noise floors
from tight fp64 PySCF (~1e-9 Eh/bohr, C1 L0) down to the fp32 regime
(~1e-7..1e-6), which is exactly the evidence the fp32-first algorithm
design (route doc §4.6 discussion, 2026-11-11) needs: how much structure +
overdetermination buys back at each noise level.

Also produces the `colors` real numbers per geometry that the route cost
model (§5) currently lacks.

Login-node cost: seconds-to-minutes of pure numpy per --limit frame, no
electronic structure.  Per discipline, run it on your side.

Usage:
  PYTHONPATH=src python experiments/2026-11-11_p0_relabel_bridge/validate_recovery_sim.py --limit 10
  PYTHONPATH=src python ... --r-c 4.0 --sigmas 0,1e-8,1e-7,1e-6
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

from aqmr.orca import EH_BOHR2_TO_EV_A2
from aqmr.relabel_bridge import (
    SOURCE_JSONL, SOURCE_TAIL, check_frame, read_relabel_jsonl, read_tail_diag,
)
from aqmr.systems import load_fp32hess

DEFAULT_JSONL = ("/home/ruigengji/CC-MACE/experiments/2026-10-29_label_audit/"
                 "relabel/horm_pyscf_relabel.jsonl")
DEFAULT_TAIL = "/home/ruigengji/CC-MACE/experiments/2026-11-01_tail_diag/pyscf"


def load_frames(args):
    frames = []
    if args.source in ("jsonl", "both"):
        frames += read_relabel_jsonl(args.jsonl)
    if args.source in ("tail", "both"):
        frames += read_tail_diag(args.tail_dir)
    if args.limit:
        frames = frames[:args.limit]
    for fr in frames:
        check_frame(fr)
    return [f for f in frames if f.checks.get("finite") and f.checks.get("dims_ok")]


def run_frame(fp, fr, args) -> dict:
    from fp32hess.recover import LocalPattern, coloring_probes, recover, simulate

    X = fr.coords_bohr()
    H_true = fr.H_eh_bohr2()
    U = coloring_probes(X, args.r_c)                 # (n, 3*ncolor)
    n_colors = U.shape[1] // 3
    nunk = LocalPattern(X, args.r_c).nunk
    # holdout directions (independent of the fit set)
    rng = np.random.default_rng(args.seed + 1)
    Q, _ = np.linalg.qr(rng.standard_normal((fr.n_dof, args.n_holdout)))

    row = {"frame_id": fr.frame_id, "n_atoms": fr.n_atoms,
           "n_colors": n_colors, "n_probes": U.shape[1], "nunk": nunk,
           "overdet": U.shape[1] * fr.n_dof / nunk,
           "protocol": fr.protocol.get("method")}
    for sigma in args.sigmas:
        t0 = time.perf_counter()
        Y = simulate(H_true, U, sigma, h=args.h, seed=args.seed)
        Yh = simulate(H_true, Q, sigma, h=args.h, seed=args.seed + 100)
        H_rec, info = recover(X, U, Y, args.r_c, args.k)
        d = H_rec - H_true
        ev_t = float(np.linalg.eigvalsh(H_true).min())
        ev_r = float(np.linalg.eigvalsh(H_rec).min())
        hold = float(np.linalg.norm(H_rec @ Q - Yh, axis=0).max())
        row[f"s{sigma:g}"] = {
            "mad_eV_A2": float(np.abs(d).mean() * EH_BOHR2_TO_EV_A2),
            "max_eV_A2": float(np.abs(d).max() * EH_BOHR2_TO_EV_A2),
            "lam1_err_eV_A2": abs(ev_r - ev_t) * EH_BOHR2_TO_EV_A2,
            "n_neg_rec": int((np.linalg.eigvalsh(H_rec) * EH_BOHR2_TO_EV_A2 < -1e-6).sum()),
            # 2026-11-11 Claude: was int((ev_t*... < -1e-6)*1) -> 0/1 flag, not a count
            "n_neg_true": int((np.linalg.eigvalsh(H_true) * EH_BOHR2_TO_EV_A2 < -1e-6).sum()),
            "holdout_max_eh_bohr2": hold,
            "lsqr_iters": info.get("lsqr_iters"),
            "wall_s": time.perf_counter() - t0,
        }
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jsonl", default=DEFAULT_JSONL)
    ap.add_argument("--tail-dir", default=DEFAULT_TAIL)
    ap.add_argument("--source", default="both", choices=["jsonl", "tail", "both"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--r-c", type=float, default=4.0)
    ap.add_argument("--h", type=float, default=0.005)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--n-holdout", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigmas", default="0,1e-9,1e-8,1e-7,1e-6",
                    help="comma-separated gradient-noise levels, Eh/bohr")
    ap.add_argument("--out", default=str(HERE / "recovery_sim"))
    args = ap.parse_args()
    args.sigmas = [float(s) for s in args.sigmas.split(",")]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fp = load_fp32hess()
    frames = load_frames(args)
    print(f"frames={len(frames)}  r_c={args.r_c}  h={args.h}  "
          f"sigmas={args.sigmas}")

    rows = []
    t0 = time.perf_counter()
    for i, fr in enumerate(frames):
        try:
            rows.append(run_frame(fp, fr, args))
        except Exception as e:   # keep going; record the failure
            rows.append({"frame_id": fr.frame_id, "error": repr(e)})
        if (i + 1) % 20 == 0 or i + 1 == len(frames):
            print(f"  {i + 1}/{len(frames)}  ({time.perf_counter() - t0:.0f}s)")

    with open(out / "frames.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    ok = [r for r in rows if "error" not in r]
    summary = {"n_frames": len(ok), "n_errors": len(rows) - len(ok),
               "args": {k: str(v) for k, v in vars(args).items()},
               "colors": {
                   "min": min(r["n_colors"] for r in ok),
                   "median": float(np.median([r["n_colors"] for r in ok])),
                   "max": max(r["n_colors"] for r in ok)},
               "by_sigma": {}}
    for sigma in args.sigmas:
        key = f"s{sigma:g}"
        summary["by_sigma"][key] = {
            "mad_eV_A2_median": float(np.median([r[key]["mad_eV_A2"] for r in ok])),
            "mad_eV_A2_max": float(np.max([r[key]["mad_eV_A2"] for r in ok])),
            "lam1_err_median": float(np.median([r[key]["lam1_err_eV_A2"] for r in ok])),
            "nneg_mismatch_n": sum(1 for r in ok
                                   if r[key]["n_neg_rec"] != r[key]["n_neg_true"]),
            "holdout_max_worst": float(np.max([r[key]["holdout_max_eh_bohr2"] for r in ok])),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["colors"], indent=1))
    for key, s in summary["by_sigma"].items():
        print(f"  {key:>8}: MAD med {s['mad_eV_A2_median']:.3e} max {s['mad_eV_A2_max']:.3e}"
              f"  lam1 med {s['lam1_err_median']:.3e}  nneg mism {s['nneg_mismatch_n']}")
    print(f"-> {out}/{{frames.jsonl, summary.json}}   wall {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
