"""ORCA analytic Freq (gold protocol, `! wB97M-V def2-TZVPD DEFGRID2 TightSCF Freq`) on gold frames: wall time
and projected frequencies vs the frame's gold NumFreq H.  Run on 183 (ORCA 6.1.1 build there).

Resumable: a frame whose <frame>.hess is already in OUT is not recomputed.

  python orca_anfreq.py --frames w1_config:ammonia_opt_01,... --orca DIR --ranks 40 --scratch /tmp/x --out DIR
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parents[1] / "FP32_Hessian" / "src"))

from aqmr.orca import BOHR, grad_input_text, read_hess  # noqa: E402
from aqmr.systems import Geometry  # noqa: E402
from prior_gold import INDEX, masses_from_hess  # noqa: E402


def run_time(text):
    m = re.search(r"TOTAL RUN TIME:\s+(\d+) days (\d+) hours (\d+) minutes (\d+) seconds (\d+) msec", text)
    return int(m[1]) * 86400 + int(m[2]) * 3600 + int(m[3]) * 60 + int(m[4]) + int(m[5]) / 1000 if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--orca", required=True)
    ap.add_argument("--ranks", type=int, default=40)
    ap.add_argument("--maxcore", type=int, default=1700)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--job", default="Freq", help="Freq (analytic) | NumFreq")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from fp32hess.metrics import compare
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    idx = {f["frame_id"]: f for f in json.loads(Path(INDEX).read_text())["frames"]}
    root = Path(json.loads(Path(INDEX).read_text())["root"])
    rows = []
    for fid in a.frames.split(","):
        f = idx[fid]
        tag = fid.replace(":", "__")
        gold = read_hess(root / f["hess"])
        X = gold.geometry.coords_ang / BOHR
        if not (out / f"{tag}.hess").exists():
            d = Path(a.scratch) / tag
            d.mkdir(parents=True, exist_ok=True)
            (d / "a.inp").write_text(grad_input_text(gold.geometry, f["charge"], f["mult"], job=a.job,
                                                     nprocs=a.ranks, maxcore=a.maxcore))
            env = dict(os.environ, LD_LIBRARY_PATH=f"{a.orca}:{os.environ.get('LD_LIBRARY_PATH', '')}",
                       OMP_NUM_THREADS="1", OMPI_MCA_hwloc_base_binding_policy="core")
            t = time.time()
            with open(d / "a.out", "w") as fh:
                rc = subprocess.run([f"{a.orca}/orca", "a.inp"], cwd=d, stdin=subprocess.DEVNULL, stdout=fh,
                                    stderr=subprocess.STDOUT, env=env).returncode
            print(f"[orca] {fid} rc={rc} {time.time() - t:.0f}s", flush=True)
            shutil.copy(d / "a.out", out / f"{tag}.out")
            if (d / "a.hess").exists():
                shutil.copy(d / "a.hess", out / f"{tag}.hess")
            shutil.rmtree(d)
        txt = (out / f"{tag}.out").read_text(errors="ignore")
        if not (out / f"{tag}.hess").exists() or "TERMINATED NORMALLY" not in txt:
            rows.append({"frame": fid, "error": "ORCA failed, see .out"})
            print(f"  {fid}: FAILED", flush=True)
            continue
        H = read_hess(out / f"{tag}.hess").h_eh_bohr2
        c = compare(gold.h_eh_bohr2, H, X, masses_from_hess(root / f["hess"]))
        gold_out = (root / f["hess"]).with_suffix(".out").read_text(errors="ignore")
        p = re.search(r"%pal nprocs (\d+)", gold_out)
        r = {"frame": fid, "natoms": f["natoms"], "anfreq_s": run_time(txt), "anfreq_ranks": a.ranks,
             "numfreq_s": run_time(gold_out), "numfreq_ranks": int(p[1]) if p else None,
             "mad": float(c["mad_dnu"]), "max": float(c["max_abs_dnu"]),
             "nneg": f"{c['n_neg_ref']}/{c['n_neg_apx']}"}
        rows.append(r)
        print(f"  {fid}: N={r['natoms']} AnFreq {r['anfreq_s']:.0f}s ({a.ranks} ranks, 183) | gold NumFreq "
              f"{r['numfreq_s']:.0f}s ({r['numfreq_ranks']} ranks) | AnFreq vs gold NumFreq MAD {r['mad']:.2f} "
              f"max {r['max']:.2f} cm-1 nneg {r['nneg']}", flush=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
