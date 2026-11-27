"""Gate 2 accuracy: each run's H vs Strict H and vs gold NumFreq (projected frequencies, cm-1). Run on 183."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
AQ = HERE.parents[1]
for p in (AQ / "src", AQ / "FP32_Hessian" / "src", AQ / "experiments" / "2026-11-11_fp32hess_charged_f0"):
    sys.path.insert(0, str(p))
from aqmr.orca import read_hess, BOHR, EH_BOHR2_TO_EV_A2
from prior_gold import masses_from_hess
from fp32hess.metrics import compare
gp = Path("/home/ruigengji/CC-MACE/experiments/2026-11-10_multistate_labels/out/nf_oxocarb_cat_opt_03.hess")
gold = read_hess(gp); X = gold.geometry.coords_ang / BOHR; m = masses_from_hess(gp)
S = np.load(HERE / "gate2" / "Strict_P4" / "H.npy")
rows = {}
for d in sorted((HERE / "gate2").iterdir()):
    if not (d / "H.npy").exists():
        continue
    H = np.load(d / "H.npy"); r = json.loads((d / "result.json").read_text())
    cs, cg = compare(S, H, X, m), compare(gold.h_eh_bohr2, H, X, m)
    rows[d.name] = {"wall_total_s": r["wall_total_s"], "throughput_s_per_grad": r["throughput_s_per_grad"],
                    "latency_median_s": r["latency_median_s"], "fallbacks": r["fallbacks"],
                    "asym_raw": r["asym_raw_maxabs_eh_bohr2"],
                    "vs_Strict_MAD": float(cs["mad_dnu"]), "vs_Strict_max": float(cs["max_abs_dnu"]),
                    "vs_Strict_nneg": f"{cs['n_neg_ref']}/{cs['n_neg_apx']}",
                    "vs_Strict_H_maxabs_eV_A2": float(np.abs(H - S).max() * EH_BOHR2_TO_EV_A2),
                    "vs_gold_MAD": float(cg["mad_dnu"]), "vs_gold_max": float(cg["max_abs_dnu"]),
                    "vs_gold_nneg": f"{cg['n_neg_ref']}/{cg['n_neg_apx']}", "nu_min": float(cg["nu_min_apx"])}
(HERE / "gate2" / "compare.json").write_text(json.dumps(rows, indent=1))
for k, v in rows.items():
    print(f"{k:12s} wall {v['wall_total_s']:6.1f}s thr {v['throughput_s_per_grad']:5.2f} lat {v['latency_median_s']:5.1f} fb {v['fallbacks']} | "
          f"vsStrict MAD {v['vs_Strict_MAD']:.3f} max {v['vs_Strict_max']:.3f} nneg {v['vs_Strict_nneg']} | "
          f"vsGold MAD {v['vs_gold_MAD']:.2f} max {v['vs_gold_max']:.2f} nneg {v['vs_gold_nneg']} | asym {v['asym_raw']:.1e}")
