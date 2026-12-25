"""Where do the ~8 s of one pyscf_wb97mv gradient go?  (<gpu-host> 5090, frame of the race)

x0 once (warm-up, not profiled), then cProfile around one displaced gradient, cold and warm start
(race_orca_vs_wb97mvfast.fast_grad, unchanged).  Writes <out>/profile_{cold,warm}.txt (top by cumulative
and by own time) and prints a short summary.

  python profile_fast_grad.py --out DIR
"""
import argparse
import cProfile
import io
import json
import os
import pstats
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import race_orca_vs_wb97mvfast as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="w1_config:oxocarb_cat_opt_03")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=45)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = argparse.Namespace(basis="def2-tzvpd", conv_tol=1e-9, max_memory=60000)

    idx = json.loads(Path(R.INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == a.frame)
    rec = R.read_hess(Path(idx["root"]) / f["hess"])
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    x0 = (rec.geometry.coords_ang / R.BOHR).reshape(-1)
    v = np.random.default_rng(0).standard_normal(x0.size)
    v /= np.linalg.norm(v)
    xp = x0 + 0.005 * v

    g0, info0 = R.fast_grad(atoms, x0, f["charge"], f["mult"], cfg, "x0")
    dm0 = info0.pop("_dm")
    R.log(f"warm-up x0 {info0}")
    for tag, dm in (("cold", None), ("warm", dm0)):
        pr = cProfile.Profile()
        t = time.time()
        pr.enable()
        _, info = R.fast_grad(atoms, xp, f["charge"], f["mult"], cfg, tag, dm0=dm)
        pr.disable()
        info.pop("_dm")
        wall = time.time() - t
        s = io.StringIO()
        st = pstats.Stats(pr, stream=s)
        s.write(f"== {tag}: wall {wall:.2f}s  {json.dumps(info)}\n\n-- by cumulative --\n")
        st.sort_stats("cumulative").print_stats(a.top)
        s.write("\n-- by own time --\n")
        st.sort_stats("tottime").print_stats(a.top)
        (out / f"profile_{tag}.txt").write_text(s.getvalue())
        R.log(f"{tag}: wall {wall:.2f}s {info} -> {out}/profile_{tag}.txt")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
