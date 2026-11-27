"""One displaced closed-shell gold frame per system -> analytic_hessian.py (gpu4pyscf + DF), sequentially.

Resumable: a frame whose result json exists is skipped.  One subprocess per frame (isolates GPU memory).
Summary table -> OUT/summary.json and stdout.

  python analytic_batch.py --out experiments/2026-11-11_fp32hess_charged_f0/analytic/panel_df
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX = "/home/ruigengji/CC-MACE/experiments/2026-11-11_gold_hessian_index/gold_index.json"
USES = {"train", "dev", "train_candidate", "test_only"}


def pick_frames():
    fr = json.loads(Path(INDEX).read_text())["frames"]
    by = {}
    for f in fr:
        if f["kind"] != "displaced" or f["mult"] != 1 or f["use"] not in USES or not f.get("parent"):
            continue
        sysname = f["parent"].split("_", 1)[1]
        rank = (bool(f["flags"]), f["batch"] != "w1_config", f["frame_id"])   # unflagged, wave1 first
        if sysname not in by or rank < by[sysname][0]:
            by[sysname] = (rank, f)
    return sorted((f for _, f in by.values()), key=lambda f: (f["natoms"], f["frame_id"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", default="--engine gpu4pyscf --df")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frames = pick_frames()
    print(f"{len(frames)} systems, natoms {frames[0]['natoms']}..{frames[-1]['natoms']}", flush=True)
    rows = []
    for f in frames:
        d = out / f["frame_id"].replace(":", "__")
        res = d / "result_gpu4pyscf_df.json"
        if not res.exists():
            d.mkdir(parents=True, exist_ok=True)
            t = time.time()
            with open(d / "run.log", "w") as fh:
                rc = subprocess.run([sys.executable, "-u", "-B", str(HERE / "analytic_hessian.py"), "--frame",
                                     f["frame_id"], *a.extra.split(), "--out", str(d)],
                                    stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
            print(f"  {f['frame_id']:40s} N={f['natoms']:2d} Q={f['charge']:+d} rc={rc} {time.time() - t:.0f}s", flush=True)
        if res.exists():
            r = json.loads(res.read_text())
            rows.append({"frame": f["frame_id"], "natoms": f["natoms"], "charge": f["charge"], "nao": r["nao"],
                         "t_scf": r["t_scf_s"], "t_hess": r["t_hess_s"], "t_total": r["t_total_s"],
                         "numfreq_grads": 6 * f["natoms"] - 6,
                         "mad": r["vs_gold"]["mad_dnu"], "max": r["vs_gold"]["max_abs_dnu"],
                         "nneg_ok": r["vs_gold"]["n_neg_ref"] == r["vs_gold"]["n_neg_apx"]})
        else:
            rows.append({"frame": f["frame_id"], "natoms": f["natoms"], "error": "no result (see run.log)"})
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"{'frame':40s} {'N':>3s} {'Q':>3s} {'nao':>4s} {'SCF':>6s} {'Hess':>6s} {'total':>6s} {'MAD':>6s} {'max':>6s} nneg")
    for r in rows:
        if "error" in r:
            print(f"{r['frame']:40s} {r['natoms']:3d}  ERROR")
            continue
        print(f"{r['frame']:40s} {r['natoms']:3d} {r['charge']:+3d} {r['nao']:4d} {r['t_scf']:6.1f} {r['t_hess']:6.1f} "
              f"{r['t_total']:6.1f} {r['mad']:6.2f} {r['max']:6.2f} {'ok' if r['nneg_ok'] else 'MISMATCH'}")


if __name__ == "__main__":
    main()
