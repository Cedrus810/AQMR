"""F0 item 4: FD step-size / SCF-criterion / start / stencil matrix on one
wave1 charged config (route doc §4.2, protocol freeze evidence).

For each combo (h, conv_tol, cold/warm, sided), a few coloring directions v
are probed against the wave1 gold NumFreq Hessian taken as reference:

    y_ref = H_gold @ v          (Eh/bohr^2; gold carries its own ~1e-4
                                 relative grid-response inconsistency, C1 L1
                                 lesson 1b - it is the level's floor, not zero)

Error behaviour vs h is diagnosed per (conv_tol, cold, sided) series:

    slope of log rms(err) vs log h   ~ +2  truncation-dominated (fine)
                                     ~ -1  gradient-noise-dominated
                                     ~  0  systematic bias (the C1 warm-start
                                           failure mode; cold start must fix)

Reuses run_m1.py's wave1 config loader and backend builders (same dir).
Warm start = PySCFBackend dm cache within one mode label (first call of a
warm combo is necessarily cold - that is the C1 scenario).

--plan prints the combo table, gradient-call count and wall estimate, then
exits without running.  Default grid costs roughly
  12 combos x 3 dirs x ~3 points x rate(~50-100 s/call) ~ 1.5-3 h on 40 cores.

Usage:
  PYTHONPATH=src python experiments/2026-11-11_fp32hess_charged_f0/step_matrix.py \
      --id acetaldehyde_opt_01 --plan
  PYTHONPATH=src python ... --id acetaldehyde_opt_01
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from run_m1 import build_backend, load_config                    # noqa: E402
from aqmr.backends import PySCFBackend                           # noqa: E402
from aqmr.config import PrecisionMode                            # noqa: E402
from aqmr.directions import coloring_directions                  # noqa: E402
from aqmr.orca import EH_BOHR2_TO_EV_A2                          # noqa: E402
from aqmr.response import ResponseDriver                         # noqa: E402


def build_mode(h: float, ct: float, cold: bool, sided: str, grid_level: int,
               ct_grad: float) -> PrecisionMode:
    return PrecisionMode(
        label=f"sm_h{h:g}_ct{ct:g}_{'cold' if cold else 'warm'}_{sided}",
        conv_tol=ct, conv_tol_grad=ct_grad, cold_start=cold,
        grid_level=grid_level, grid_response=True,
        notes=("F0 step matrix: protocol freeze evidence, route doc §4.2"),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--id", required=True)
    ap.add_argument("--backend", default="pyscf", choices=["pyscf", "gpu4pyscf"])
    ap.add_argument("--hs", default="0.005,0.01,0.02")
    ap.add_argument("--conv-tols", default="1e-12")
    ap.add_argument("--conv-tol-grad", type=float, default=1e-8)
    ap.add_argument("--cold", default="1,0", help="1=cold,0=warm combos")
    ap.add_argument("--sideds", default="double,double4")
    ap.add_argument("--grid-level", type=int, default=4)
    ap.add_argument("--n-dirs", type=int, default=3)
    ap.add_argument("--r-c", type=float, default=4.0)
    ap.add_argument("--plan", action="store_true",
                    help="print combos + call count + wall estimate, exit")
    ap.add_argument("--rate-s", type=float, default=75.0,
                    help="per-gradient wall estimate for --plan")
    ap.add_argument("--wave1-root",
                    default="/home/ruigengji/CC-MACE/experiments/2026-11-10_multistate_labels")
    ap.add_argument("--out-root", default=str(HERE))
    args = ap.parse_args()

    hs = [float(x) for x in args.hs.split(",")]
    cts = [float(x) for x in args.conv_tols.split(",")]
    colds = [bool(int(x)) for x in args.cold.split(",")]
    sideds = args.sideds.split(",")
    points = {"double": 2, "double4": 4}
    combos = [(h, ct, cold, s) for h in hs for ct in cts for cold in colds
              for s in sideds]
    n_calls = args.n_dirs * sum(points[s] for _, _, _, s in combos)

    print(f"combos={len(combos)}  dirs={args.n_dirs}  gradient calls={n_calls}  "
          f"est. wall ~ {n_calls * args.rate_s / 3600:.1f} h at {args.rate_s:.0f} s/call")
    if args.plan:
        for h, ct, cold, s in combos:
            print(f"  h={h:g}  conv_tol={ct:g}  {'cold' if cold else 'warm'}  {s} "
                  f"({points[s]} pts/dir)")
        print("(--plan: nothing executed)")
        return

    cfg = load_config(Path(args.wave1_root), args.id)
    geom, spec = cfg["geometry"], cfg["spec"]
    H_gold = cfg["hess_record"].h_eh_bohr2
    dirs = list(coloring_directions(geom, args.r_c))[:args.n_dirs]
    backend = build_backend(argparse.Namespace(
        backend=args.backend, orca_cmd=None, nprocs=None, maxcore=None,
        moread=False), HERE / f"step_matrix_{args.id}_{args.backend}")
    backend.prepare(spec, geom)
    run_dir = Path(args.out_root) / f"step_matrix_{args.id}_{args.backend}"
    run_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for h, ct, cold, sided in combos:
        mode = build_mode(h, ct, cold, sided, args.grid_level, args.conv_tol_grad)
        driver = ResponseDriver(backend, log_path=run_dir /
                                f"calls_{mode.label}.jsonl")
        errs = []
        t0 = time.perf_counter()
        for d in dirs:
            y = driver.response(d.vec, h, mode, sided, "probe").y
            y_ref = H_gold @ np.asarray(d.vec, float)
            errs.append(y - y_ref)
        wall = time.perf_counter() - t0
        E = np.array(errs)
        rms = float(np.sqrt((E * E).mean()))
        rows.append({
            "h": h, "conv_tol": ct, "cold": cold, "sided": sided,
            "n_dirs": args.n_dirs, "wall_s": wall,
            "rms_eh_bohr2": rms,
            "rms_eV_A2": rms * EH_BOHR2_TO_EV_A2,
            "max_eV_A2": float(np.abs(E).max() * EH_BOHR2_TO_EV_A2),
            "rel_rms": float(np.sqrt((E * E).sum())
                             / sum(np.linalg.norm(H_gold @ np.asarray(d.vec, float))
                                   for d in dirs)),
        })
        print(f"  h={h:g} ct={ct:g} {'cold' if cold else 'warm':4s} {sided:7s} "
              f"rms={rows[-1]['rms_eV_A2']:.3e} eV/A^2  wall={wall:.0f}s")

    # slope diagnostics per (ct, cold, sided) series over h
    series: dict[tuple, list] = {}
    for r in rows:
        series.setdefault((r["conv_tol"], r["cold"], r["sided"]), []).append(r)
    diag = {}
    for key, rs in sorted(series.items()):
        rs.sort(key=lambda r: r["h"])
        if len(rs) < 2:
            continue
        lh = np.log([r["h"] for r in rs])
        le = np.log([max(r["rms_eh_bohr2"], 1e-300) for r in rs])
        slope = float(np.polyfit(lh, le, 1)[0])
        verdict = ("truncation-like (~+2)" if slope > 1.0 else
                   "noise-like (~-1)" if slope < -0.4 else
                   "systematic-bias-like (~0): check cold start / conv_tol")
        diag[str(key)] = {"slope_loglog": slope, "reading": verdict}
        print(f"  slope[{key}] = {slope:+.2f}  -> {verdict}")

    (run_dir / "matrix.json").write_text(json.dumps({
        "config_id": args.id, "backend": args.backend,
        "grid": {"hs": hs, "conv_tols": cts, "cold": colds, "sideds": sideds,
                 "n_dirs": args.n_dirs, "r_c": args.r_c,
                 "grid_level": args.grid_level},
        "rows": rows, "slopes": diag,
        "reference": {"gold_hess": str(cfg["hess_path"]),
                      "note": "gold NumFreq H carries its own ~1e-4 relative "
                              "grid-response inconsistency (C1 L1 1b)"},
        "unverified": ["cold/warm delta on charged systems not yet measured"],
    }, indent=1))
    print(f"-> {run_dir}/matrix.json")


if __name__ == "__main__":
    main()
