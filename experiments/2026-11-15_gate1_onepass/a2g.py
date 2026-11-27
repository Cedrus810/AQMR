"""Single-variable follow-up of gate 1: A2 with conv_tol_grad 1e-6 (= Strict's) at reference and displaced points.

Everything else as gate1 A2 (fixed final operators, warm from the reference density, gradient from the same
SCF object, |dE| < 1e-7, conv_check off).  Strict responses and A0 latency are read from run1 (same frame,
directions, h, machine).  Records the final |g| of every SCF.
  python a2g.py --out DIR
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate1 as G  # noqa: E402
import gnorm_check as N  # noqa: E402


class GateG(G.Gate):
    def final_scf(self, mf, dm0, conv_tol=1e-7, conv_tol_grad=1e-6, max_cycle=50):
        return super().final_scf(mf, dm0, conv_tol=conv_tol, conv_tol_grad=conv_tol_grad, max_cycle=max_cycle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    G.Gate.new_mf = staticmethod(N.recording_new_mf)
    run1 = {}
    for line in (HERE / "run1" / "calls.jsonl").read_text().splitlines():
        r = json.loads(line)
        run1[(r["variant"], r["tag"])] = r
    a0 = json.loads((HERE / "run1" / "gate1.json").read_text())["per_variant"]["A0"]["disp_total_mean_s"]
    idx = json.loads(Path(G.INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == G.FRAME)
    rec = G.read_hess(Path(idx["root"]) / f["hess"])
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    x0 = (rec.geometry.coords_ang / G.BOHR).reshape(-1)
    rng = np.random.default_rng(0)
    V = []
    for _ in range(3):
        v = rng.standard_normal(x0.size)
        V.append(v / np.linalg.norm(v))
    gate = GateG(atoms, x0, f["charge"], out)
    rows = []

    def run(tag, x, dm0):
        n0 = len(N.HIST)
        g, D, r = gate.call("A2g", tag, x, dm0)
        last = [h for h in N.HIST[n0:] if h][-1]
        rows.append({"tag": tag, "t_total": r["t_total"], "t_scf": r["t_scf"], "cycles": len(last),
                     "final_norm_gorb": last[-1]["norm_gorb"]})
        G.log(f"  -> A2g {tag}: {len(last)} cycles, final |g| {last[-1]['norm_gorb']:.2e}")
        return g, D

    _, D0 = run("ref", x0, None)
    resp = []
    for k, v in enumerate(V):
        gp, _ = run(f"plus{k}", x0 + G.H * v, D0)
        gm, _ = run(f"minus{k}", x0 - G.H * v, D0)
        y = (gp - gm) / (2 * G.H)
        ys = (np.array(run1[("Strict", f"plus{k}")]["grad"]) - np.array(run1[("Strict", f"minus{k}")]["grad"])) / (2 * G.H)
        resp.append(float(np.abs(y - ys).max()))
    disp = [r for r in rows if r["tag"] != "ref"]
    mean_t = float(np.mean([r["t_total"] for r in disp]))
    res = {"A2g_vs_Strict_resp_maxabs": resp, "pass_1e-4": bool(max(resp) <= 1e-4),
           "disp_total_mean_s": mean_t, "disp_scf_mean_s": float(np.mean([r["t_scf"] for r in disp])),
           "disp_cycles_mean": float(np.mean([r["cycles"] for r in disp])),
           "A0_disp_total_mean_s_run1": a0, "latency_reduction_vs_A0": 1 - mean_t / a0, "calls": rows}
    (out / "a2g.json").write_text(json.dumps(res, indent=1))
    G.log("RESULT " + json.dumps({k: v for k, v in res.items() if k != "calls"}))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
