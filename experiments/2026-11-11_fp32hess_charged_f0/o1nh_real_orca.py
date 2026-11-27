"""O1NumHess on REAL ORCA omegaB97M-V gradients for one wave1 gold frame, vs the gold NumFreq H.

Same protocol as the gold labels (ORCA 6.1.1, wB97M-V/def2-TZVPD DEFGRID2 TightSCF; aqmr.orca.grad_input_text),
same ORCA build as 183 wave1 runs.  Three Hessians are compared with the gold NumFreq H (projected frequencies):
  lin      : O1NumHess on the linear oracle g0_real + H_gold dx  (method error only, no FD truncation)
  real_ss  : O1NumHess on real gradients, paper default (single-sided except breathing)
  real_ds  : O1NumHess on real gradients, double-sided everywhere (reuses the + displacements of real_ss)
real_ss - lin isolates what real single-sided gradients add.

Every ORCA gradient is appended to OUT/calls.jsonl (coords bohr, gradient, energy, wall); rerunning the same
command reuses them (resumable).

  python o1nh_real_orca.py --frame w1_config:oxocarb_cat_opt_03 --orca /path/to/orca_dir --scratch /tmp/x \
      --ranks 10 --conc 4 --out experiments/2026-11-11_fp32hess_charged_f0/o1nh_real/<frame>
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AQ = HERE.parents[1]
for p in (AQ / "src", AQ / "FP32_Hessian" / "src", AQ / "FP32_Hessian" / "scripts",
          AQ / "FP32_Hessian" / "third_party" / "O1NumHess", AQ / "FP32_Hessian" / "third_party" / "O1NumHess_QC"):
    sys.path.insert(0, str(p))

from aqmr.orca import BOHR, grad_input_text, parse_out_summary, read_engrad, read_hess  # noqa: E402
from aqmr.systems import Geometry  # noqa: E402
from o1nh_gold import INDEX, masses_from_hess  # noqa: E402


class OrcaOracle:
    def __init__(self, atoms, charge, mult, x0, a, out: Path):
        self.atoms, self.charge, self.mult, self.x0, self.a, self.out = atoms, charge, mult, x0, a, out
        self.lock = threading.Lock()
        self.cache: dict[tuple, np.ndarray] = {}
        self.seq = 0
        self.calls = 0      # gradients requested by the current O1NumHess run
        self.new = 0        # ORCA jobs actually run in this process
        self.log = out / "calls.jsonl"
        if self.log.exists():
            for line in self.log.read_text().splitlines():
                r = json.loads(line)
                self.cache[self.key(np.array(r["x_bohr"]))] = np.array(r["grad"])
                self.seq = max(self.seq, r["seq"])
        print(f"[oracle] cached gradients: {len(self.cache)}", flush=True)

    @staticmethod
    def key(x):
        return tuple(np.round(np.asarray(x, float), 9))

    def grad(self, x):
        x = np.asarray(x, float)
        k = self.key(x)
        with self.lock:
            self.calls += 1
            if k in self.cache:
                return self.cache[k].copy()
            self.seq += 1
            seq = self.seq
        cdir = Path(self.a.scratch) / f"g{seq:04d}"
        cdir.mkdir(parents=True, exist_ok=True)
        geom = Geometry(tuple(self.atoms), x.reshape(-1, 3) * BOHR)
        (cdir / "g.inp").write_text(grad_input_text(geom, self.charge, self.mult, job="EnGrad",
                                                    nprocs=self.a.ranks, maxcore=self.a.maxcore))
        t0 = time.time()
        env = dict(os.environ, LD_LIBRARY_PATH=f"{self.a.orca}:{os.environ.get('LD_LIBRARY_PATH', '')}",
                   OMP_NUM_THREADS="1", OMPI_MCA_hwloc_base_binding_policy="none")
        with open(cdir / "g.out", "w") as fh:
            rc = subprocess.run([f"{self.a.orca}/orca", "g.inp"], cwd=cdir, stdin=subprocess.DEVNULL,
                                stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        wall = time.time() - t0
        summ = parse_out_summary((cdir / "g.out").read_text())
        if rc != 0 or not summ["terminated_normally"]:
            raise RuntimeError(f"ORCA failed rc={rc} in {cdir}")
        g = read_engrad(cdir / "g.engrad").gradient
        keep = self.out / "calls"
        keep.mkdir(exist_ok=True)
        (keep / f"g{seq:04d}.out").write_text((cdir / "g.out").read_text())
        with self.lock:
            self.cache[k] = g
            self.new += 1
            with open(self.log, "a") as fh:
                fh.write(json.dumps({"seq": seq, "x_bohr": x.tolist(), "grad": g.tolist(),
                                     "E_eh": summ["final_energy_eh"], "wall_s": wall}) + "\n")
        print(f"[grad] g{seq:04d} {wall:.0f}s", flush=True)
        for f in cdir.iterdir():
            f.unlink()
        cdir.rmdir()
        return g.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--orca", required=True)
    ap.add_argument("--scratch", required=True, help="local disk")
    ap.add_argument("--ranks", type=int, default=10)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--maxcore", type=int, default=1600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.out, a.scratch = str(Path(a.out).resolve()), str(Path(a.scratch).resolve())  # run_o1nh chdirs
    from c0_scan import Oracle, run_o1nh
    from fp32hess.metrics import compare
    from fp32hess.vib import vib_analysis
    from O1NumHess_QC.constants import periodic_table

    idx = json.loads(Path(INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == a.frame)
    root = Path(idx["root"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Path(a.scratch).mkdir(parents=True, exist_ok=True)
    rec = read_hess(root / f["hess"])
    H = rec.h_eh_bohr2
    X = rec.geometry.coords_ang / BOHR
    atoms = list(rec.geometry.atoms)
    Z = np.array([periodic_table.index(s.capitalize()) for s in atoms])
    m = masses_from_hess(root / f["hess"])
    N = len(Z)
    x0 = X.reshape(-1)
    ref_vib = vib_analysis(H, X, m)
    g_gold = read_engrad(root / f["engrad"]).gradient

    orc = OrcaOracle(atoms, f["charge"], f["mult"], x0, a, out)
    t0 = time.time()
    g0 = orc.grad(x0)
    res = {"frame": f, "numfreq_grads": 6 * N - 6, "ranks": a.ranks, "conc": a.conc,
           "g0_vs_gold_engrad_maxabs": float(np.abs(g0 - g_gold).max()), "runs": {}}
    print(f"[g0] |g0 - gold EnGrad|max = {res['g0_vs_gold_engrad_maxabs']:.2e} Eh/bohr", flush=True)

    os.chdir(a.scratch)  # run_o1nh's TemporaryDirectory lives in cwd
    lin = Oracle(H, x0, g0, 0.0, seed=11)
    Hl, D, _, ni = run_o1nh(H, X, Z, g0, lin)
    runs = [("lin", Hl, lin.calls, D.shape[1], ni)]
    for tag, alld in (("real_ss", False), ("real_ds", True)):
        orc.calls = 0
        Hr, D, _, ni = run_o1nh(H, X, Z, g0, orc, total_cores=a.conc, all_double=alld)
        runs.append((tag, Hr, orc.calls, D.shape[1], ni))
    for tag, Hx, calls, ndir, ni in runs:
        c = compare(H, Hx, X, m, ref_vib=ref_vib)
        res["runs"][tag] = {"grads": calls, "ratio": calls / (6 * N - 6), "n_dir": int(ndir), "nimag_stage": int(ni),
                            **{k: (float(v) if isinstance(v, (float, np.floating)) else int(v)
                                   if isinstance(v, (int, np.integer)) else v) for k, v in c.items()}}
        print(f"{tag:8s} grads {calls:3d} ({calls / (6 * N - 6):.2f} x NumFreq)  MAD dnu {c['mad_dnu']:.2f}  "
              f"max {c['max_abs_dnu']:.2f} cm-1  (<200 {c.get('max_abs_dnu_lt_200', float('nan')):.2f})  "
              f"nneg {c['n_neg_ref']}/{c['n_neg_apx']}", flush=True)
    walls = [json.loads(l)["wall_s"] for l in (out / "calls.jsonl").read_text().splitlines()]
    res["orca_new_jobs"] = orc.new
    res["orca_wall_per_grad_s"] = {"median": float(np.median(walls)), "n": len(walls)}
    res["wall_s"] = time.time() - t0
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(f"ORCA jobs {len(walls)} (new {orc.new}), median {np.median(walls):.0f}s/grad at {a.ranks} ranks; "
          f"wall {res['wall_s']:.0f}s -> {out}/result.json", flush=True)


if __name__ == "__main__":
    main()
