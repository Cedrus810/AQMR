"""Count coloring probes on the real wave1 charged geometries (F0 item 1).

Fills the number the route cost model (FP32HESS_CHARGED_LABEL_ROUTE
§5) currently estimates as "colors 5-10, unverified": for wave1 geometries
(stationary points from qm/nf_{opt,ts}_*.hess $atoms + displaced configs
from disp_geoms/<id>.xyz, mapped to systems via manifests/<sys>.json) count

  - fixed-r_c caliber:   fp32hess.recover.coloring_probes(X, r_c)
  - O1NumHess caliber:   per-pair cutoff rvw_i + rvw_j + 1 bohr
                         (Bondi radii; C-C = 1.70+1.70+0.529 = 3.93 A, the
                         value HANDOVER quotes for the 4.0 A candidate)

plus local-pattern unknowns and the overdetermination ratio.  Pure numpy on
saved geometries; zero electronic structure.

Usage:
  PYTHONPATH=src python experiments/2026-11-11_fp32hess_charged_f0/count_colors.py
  PYTHONPATH=src python ... --r-c-list 3.0,4.0,6.0 --per-system 8
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from aqmr.orca import read_hess
from aqmr.systems import Geometry, load_fp32hess, read_xyz

DEFAULT_WAVE1 = "/home/ruigengji/CC-MACE/experiments/2026-11-10_multistate_labels"
BONDI = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52}   # Angstrom


def o1nh_graph(geom: Geometry) -> np.ndarray:
    """Adjacency (incl. self) under the per-atom-pair O1NumHess cutoff."""
    X = geom.coords_bohr
    rvw = np.array([BONDI[a] for a in geom.atoms])
    # 2026-11-11 Claude: was "/ 0.529" and "+ 1.0 / 0.529" (bohr->A inverted, 1 bohr = 0.529 A),
    # which inflated D ~3.6x and made the graph artificially sparse.
    D = np.linalg.norm(X[:, None] - X[None], axis=2) * 0.529177210903  # bohr -> A
    A = D <= (rvw[:, None] + rvw[None, :] + 0.529177210903)
    np.fill_diagonal(A, True)
    return A


def count_for(geom: Geometry, fp, r_c_list) -> dict:
    out = {"n_atoms": len(geom.atoms)}
    for r_c in r_c_list:
        U = fp.recover.coloring_probes(geom.coords_bohr, r_c)
        A = fp.recover.neighbor_graph(geom.coords_bohr, r_c)
        nunk = int(np.triu(np.kron(A, np.ones((3, 3), bool))).sum())
        out[f"fixed_{r_c:g}"] = {"colors": U.shape[1] // 3, "probes": U.shape[1],
                                 "nunk": nunk,
                                 "overdet": U.shape[1] * geom.n_dof / nunk}
    A = o1nh_graph(geom)
    color = fp.recover.distance2_coloring(A)
    out["o1nh"] = {"colors": int(color.max()) + 1, "probes": 3 * (int(color.max()) + 1),
                   "nunk": int(np.triu(np.kron(A, np.ones((3, 3), bool))).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wave1-root", default=DEFAULT_WAVE1)
    ap.add_argument("--r-c-list", default="4.0")
    ap.add_argument("--per-system", type=int, default=4,
                    help="displaced geometries sampled per system (0 = all)")
    ap.add_argument("--out", default=str(HERE / "colors_count.json"))
    args = ap.parse_args()
    r_c_list = [float(x) for x in args.r_c_list.split(",")]
    root = Path(args.wave1_root)
    fp = load_fp32hess()

    # id -> (system, charge, mult) from manifests; the authoritative mapping
    id2sys: dict[str, tuple[str, int, int]] = {}
    for mf in sorted((root / "manifests").glob("*.json")):
        for e in json.loads(mf.read_text()):
            id2sys[e["id"]] = (e["system"], e["charge"], e["mult"])

    geoms: dict[str, list[Geometry]] = defaultdict(list)
    n_stat = 0
    for p in sorted(root.glob("qm/nf_*.hess")):
        name = p.stem  # nf_opt_<sys> / nf_ts_<sys>
        if name.startswith("nf_opt_"):
            sysname = name[len("nf_opt_"):]
        elif name.startswith("nf_ts_"):
            sysname = name[len("nf_ts_"):]
        else:
            continue
        geoms[sysname].append(read_hess(p).geometry)
        n_stat += 1
    n_disp = 0
    per_sys_disp: dict[str, list[Path]] = defaultdict(list)
    for p in sorted((root / "disp_geoms").glob("*.xyz")):
        hit = id2sys.get(p.stem)
        if hit is None:
            continue
        per_sys_disp[hit[0]].append(p)
        n_disp += 1
    for sysname, paths in per_sys_disp.items():
        if args.per_system:
            paths = paths[:args.per_system]
        geoms[sysname].extend(read_xyz(p) for p in paths)

    print(f"systems with geometries={len(geoms)}  stationary={n_stat}  "
          f"displaced={n_disp} (capped at {args.per_system}/system)")

    rows = {}
    for sysname in sorted(geoms):
        per = [count_for(g, fp, r_c_list) for g in geoms[sysname]]
        keys = [k for k in per[0] if k != "n_atoms"]
        agg = {"n_atoms": per[0]["n_atoms"], "n_geoms": len(per)}
        for key in keys:
            vals = [p[key]["probes"] for p in per]
            agg[key] = {"probes_min": min(vals), "probes_med": float(np.median(vals)),
                        "probes_max": max(vals)}
        hit = next(((s, q, m) for (s, q, m) in id2sys.values() if s == sysname), None)
        if hit:
            agg["charge"], agg["mult"] = hit[1], hit[2]
        rows[sysname] = agg
        parts = "  ".join(f"{k}:{v['probes_med']:.0f}" for k, v in agg.items()
                          if isinstance(v, dict))
        print(f"  {sysname:22s} N={agg['n_atoms']:2d} n={agg['n_geoms']:3d}  {parts}")

    first = rows[next(iter(rows))]
    grand = {key: float(np.median([r[key]["probes_med"] for r in rows.values()]))
             for key in first if isinstance(first[key], dict)}
    dest = Path(args.out)
    dest.write_text(json.dumps({"r_c_list": r_c_list, "per_system": rows,
                                "grand_median_probes": grand}, indent=1))
    print(f"-> {dest}")
    print("grand median probes per caliber:", grand)
    print("cost-model translation: gradient calls/config = 2*(probes + n_holdout)")


if __name__ == "__main__":
    main()
