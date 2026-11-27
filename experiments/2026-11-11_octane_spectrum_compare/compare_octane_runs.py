"""Cross-run spectrum comparison for the 2026-10-19/20 octane runs.

Closes the long-outstanding acceptance item (HANDOVER §8 / route doc §10):
the coloring+fp32hess-recovery runs (BASE, static; B1, adaptive) have never
been compared against the full-Cartesian p_ref reference (REF).  Pure
offline numpy over existing runs/*/report.json - zero QM, zero new
computation beyond sorting and arithmetic.

Pairing is sorted-order (Weyl bound; aqmr.metrics.freq_comparison), bands
are the fp32hess-compatible defaults (-inf,200), (200,1000), (1000,inf).

Usage (any node; seconds):
  PYTHONPATH=src python experiments/2026-11-11_octane_spectrum_compare/compare_octane_runs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from aqmr.metrics import freq_comparison

RUNS = Path(__file__).resolve().parents[2] / "runs"   # AQMR/runs (2026-11-11 Claude: was parents[1] -> experiments/runs)
TAGS = ("BASE", "B1", "REF")
DIRS = {t: RUNS / f"aqmr-{t}-alkane-octane-20261019-0" for t in TAGS}


def load(tag: str) -> dict:
    r = json.loads((DIRS[tag] / "report.json").read_text())
    cost = json.loads((DIRS[tag] / "cost.json").read_text())
    return {"nu": np.asarray(r["wavenumbers"], float),
            "status": r.get("status"),
            "holdout": r.get("holdout") or {},
            "zpe": r.get("zpe_cm1"),
            "n_calls": cost.get("n_calls"),
            "wall_s": cost.get("total_wall_s")}


def main() -> None:
    data = {t: load(t) for t in TAGS}
    print("== octane 2026-10-19/20 runs ==")
    for t in TAGS:
        d = data[t]
        print(f" {t:5s} status={d['status']:16s} modes={len(d['nu'])} "
              f"nu=[{d['nu'].min():.1f}, {d['nu'].max():.1f}] cm-1  "
              f"grads={d['n_calls']} wall={d['wall_s']:.0f}s  "
              f"holdout.max={d['holdout'].get('max'):.3e}" if d['holdout'] else "")

    out = {"runs": {t: {"status": data[t]["status"], "n_calls": data[t]["n_calls"],
                        "wall_s": data[t]["wall_s"],
                        "holdout_max": data[t]["holdout"].get("max"),
                        "zpe_cm1": data[t]["zpe"]} for t in TAGS},
           "pairs": {}}
    ref = data["REF"]["nu"]
    for a, b in (("BASE", "REF"), ("B1", "REF"), ("BASE", "B1")):
        cmp_ = freq_comparison(data[b]["nu"], data[a]["nu"])
        out["pairs"][f"{a}_vs_{b}"] = cmp_
        print(f"\n-- {a} vs {b} (ref={b}) --")
        print(f"  MAD dnu = {cmp_['mad_dnu']:.2f} cm-1   max |dnu| = "
              f"{cmp_['max_abs_dnu']:.2f} cm-1   "
              f"n_neg {cmp_['n_neg_apx']} vs {cmp_['n_neg_ref']}")
        print(f"  low(<200): abs mean {cmp_['low_abs_mean']:.2f} max "
              f"{cmp_['low_abs_max']:.2f} cm-1")
        for k, v in cmp_.items():
            if k.startswith("band_"):
                print(f"  {k:12s} n={v['n']:3d}  MAD={v['mad']:.2f}  max={v['max']:.2f} cm-1")
        dz = (data[a]["zpe"], data[b]["zpe"])
        if dz[0] is not None and dz[1] is not None:
            print(f"  ZPE: {dz[0]:.1f} vs {dz[1]:.1f} cm-1  (d = {dz[0]-dz[1]:+.1f})")

    cost_note = {
        "BASE_vs_REF_cost": {"grads": (data["BASE"]["n_calls"], data["REF"]["n_calls"]),
                             "wall_s": (data["BASE"]["wall_s"], data["REF"]["wall_s"])},
        "B1_note": "B1 ended at max_rounds without freezing (adaptive loop did "
                   "not converge within its round budget); see HANDOVER 2026-10-19",
    }
    out["cost_note"] = cost_note
    dest = HERE / "comparison.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"\n-> {dest}")


if __name__ == "__main__":
    main()
