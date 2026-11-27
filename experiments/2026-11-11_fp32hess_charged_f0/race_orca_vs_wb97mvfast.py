"""Same-lane race: ORCA EnGrad vs pyscf_wb97mv_fast (GPU-staged SCF + stock sgx.grad), one wave1 gold frame.

Same machine, same geometry, same displacement direction v and step h, same CPU core count, engines run one
after the other (never concurrently).  Per engine: g(x0), g(x0 + h v), g(x0 - h v).

Quantities (all vs the gold labels of the frame, ORCA wB97M-V/def2-TZVPD DEFGRID2 TightSCF RIJCOSX):
  g0 error        max |g0 - gold EnGrad|                     Eh/bohr
  Hv error        |y - H_gold v| / |H_gold v|, y = [g(+) - g(-)] / 2h   (relative, one direction)
  wall            per gradient, s (fast engine: SCF and gradient separately)
Protocol caveat: PySCF grids / COSX grids are not ORCA DEFGRID2 -> the fast engine is a different protocol.
On 183 the GPU is a 2080 Ti (pyscf_wb97mv: functional checks only) -> its timing is 183-specific.

  python race_orca_vs_wb97mvfast.py --frame w1_config:oxocarb_cat_opt_03 --orca DIR --cores 40 --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AQ = HERE.parents[1]
WB = Path("/home/ruigengji/pyscf_wb97mv")
sys.path.insert(0, str(AQ / "src"))
sys.path.insert(0, str(WB))
sys.path.insert(0, str(WB / "benchmarks" / "xc"))

from aqmr.orca import BOHR, grad_input_text, parse_out_summary, read_engrad, read_hess  # noqa: E402
from aqmr.systems import Geometry  # noqa: E402

INDEX = "/home/ruigengji/CC-MACE/experiments/2026-11-11_gold_hessian_index/gold_index.json"
T0 = time.time()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {m}", flush=True)


def orca_grad(atoms, x, q, mult, a, tag):
    d = Path(a.scratch) / f"orca_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "g.inp").write_text(grad_input_text(Geometry(tuple(atoms), x.reshape(-1, 3) * BOHR), q, mult,
                                             job="EnGrad", nprocs=a.cores, maxcore=a.maxcore))
    env = dict(os.environ, LD_LIBRARY_PATH=f"{a.orca}:{os.environ.get('LD_LIBRARY_PATH', '')}",
               OMP_NUM_THREADS="1", OMPI_MCA_hwloc_base_binding_policy="core")
    t = time.time()
    with open(d / "g.out", "w") as fh:
        rc = subprocess.run([f"{a.orca}/orca", "g.inp"], cwd=d, stdin=subprocess.DEVNULL, stdout=fh,
                            stderr=subprocess.STDOUT, env=env).returncode
    wall = time.time() - t
    out = (d / "g.out").read_text()
    if rc or not parse_out_summary(out)["terminated_normally"]:
        raise RuntimeError(f"ORCA failed in {d}")
    (Path(a.out) / f"orca_{tag}.out").write_text(out)
    return read_engrad(d / "g.engrad").gradient, {"wall_s": wall}


def fast_grad(atoms, x, q, mult, a, tag, dm0=None, cache_ao=False, gpu_extra=None):
    """dm0: SCF initial guess (warm start from the x0 density); None = PySCF default guess (cold)."""
    from pyscf import gto
    from dm_grad_common import observables, stock_mf
    from pyscf_wb97mv_fast.core.sgx_patch import apply as sgx_apply, revert as sgx_revert
    from pyscf_wb97mv_fast.staging.schedule import StagedSCF
    mol = gto.M(atom=[(s, tuple(r)) for s, r in zip(atoms, x.reshape(-1, 3))], unit="Bohr",
                basis=a.basis, charge=q, spin=mult - 1, verbose=0, max_memory=a.max_memory)
    mf = stock_mf(mol)
    mf.conv_tol = a.conv_tol
    t = time.time()
    sgx_apply()
    try:
        staged = StagedSCF(mf, gpu_stages=(0, 1, 2), fp64_final=True,
                           gpu_kwargs={"k": True, "k_tile_tol": 1e-11, **({"cache_ao": True} if cache_ao else {}), **(gpu_extra or {})},
                           fp64_conv_tol=1e-7)
        with staged:
            mf.kernel(dm0=dm0)
            staged.add_nonscf_vv10()
    finally:
        sgx_revert()
    t_scf = time.time() - t
    if not mf.converged:
        raise RuntimeError(f"fast SCF not converged ({tag})")
    obs = observables(mol, mf.mo_coeff, mf.mo_occ, mf.mo_energy, float(mf.e_tot))
    info = {"wall_s": time.time() - t, "scf_s": t_scf, "grad_s": obs["t_grad"], "cycles": int(mf.cycles),
            "e_tot": float(mf.e_tot), "nao": int(mol.nao), "warm": dm0 is not None, "cache_ao": cache_ao}
    info["_dm"] = obs["dm"]
    return np.asarray(obs["grad"]).reshape(-1), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="w1_config:oxocarb_cat_opt_03")
    ap.add_argument("--orca", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--cores", type=int, default=40)
    ap.add_argument("--maxcore", type=int, default=1600)
    ap.add_argument("--basis", default="def2-tzvpd")
    ap.add_argument("--conv-tol", type=float, default=1e-9)
    ap.add_argument("--max-memory", type=int, default=60000)
    ap.add_argument("--h", type=float, default=0.005, help="bohr")
    ap.add_argument("--engines", default="orca,fast",
                    help="orca | fast (cold SCF guess at every geometry) | fast_warm (displaced SCFs start from the x0 density); suffix _cache = pyscf_wb97mv install_gpu(cache_ao=True)")
    ap.add_argument("--ndir", type=int, default=1, help="random directions (dir 0 = the original race direction)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.out, a.scratch = str(Path(a.out).resolve()), str(Path(a.scratch).resolve())
    Path(a.out).mkdir(parents=True, exist_ok=True)

    idx = json.loads(Path(INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == a.frame)
    root = Path(idx["root"])
    rec = read_hess(root / f["hess"])
    H = rec.h_eh_bohr2
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    x0 = (rec.geometry.coords_ang / BOHR).reshape(-1)
    g_gold = read_engrad(root / f["engrad"]).gradient
    rng = np.random.default_rng(0)
    V = []
    for _ in range(a.ndir):
        v = rng.standard_normal(x0.size)
        V.append(v / np.linalg.norm(v))
    log(f"frame {a.frame} N={len(atoms)} Q={f['charge']} M={f['mult']} cores={a.cores} h={a.h} ndir={a.ndir}")

    res = {"frame": a.frame, "cores": a.cores, "h_bohr": a.h, "basis_fast": a.basis, "ndir": a.ndir, "engines": {}}
    G, Y = {}, {}
    for eng in a.engines.split(","):
        fn = orca_grad if eng == "orca" else fast_grad
        r = {"calls": {}, "dirs": []}

        def call(tag, x, dm0=None):
            kw = {"dm0": dm0, "cache_ao": "_cache" in eng} if eng != "orca" else {}
            g, info = fn(atoms, x, f["charge"], f["mult"], a, tag, **kw)
            dm = info.pop("_dm", None)
            r["calls"][tag] = info
            log(f"{eng:9s} {tag:8s} wall {info['wall_s']:.1f}s  {json.dumps({k: v_ for k, v_ in info.items() if k != 'wall_s'})}")
            return g, dm

        g0, dm_x0 = call("x0", x0)
        G[(eng, "x0")] = g0
        dm0 = dm_x0 if eng.startswith("fast_warm") else None
        for k, v in enumerate(V):
            gp, _ = call(f"plus{k}", x0 + a.h * v, dm0)
            gm, _ = call(f"minus{k}", x0 - a.h * v, dm0)
            y = (gp - gm) / (2 * a.h)
            Y[(eng, k)] = y
            Hv = H @ v
            r["dirs"].append({"Hv_relerr_vs_gold": float(np.linalg.norm(y - Hv) / np.linalg.norm(Hv)),
                              "Hv_maxabs_err": float(np.abs(y - Hv).max())})
        r["g0_vs_gold_maxabs"] = float(np.abs(g0 - g_gold).max())
        r["Hv_relerr_vs_gold"] = [d["Hv_relerr_vs_gold"] for d in r["dirs"]]
        disp = [c for t, c in r["calls"].items() if t != "x0"]
        r["wall_per_displaced_grad_s"] = float(np.mean([c["wall_s"] for c in disp]))
        if disp and "cycles" in disp[0]:
            r["cycles_displaced_mean"] = float(np.mean([c["cycles"] for c in disp]))
        res["engines"][eng] = r
        res["engines"][eng]["G"] = {"x0": g0.tolist()}
        log(f"{eng:9s} RESULT g0-gold max {r['g0_vs_gold_maxabs']:.2e} Eh/bohr | Hv rel err per dir "
            f"{', '.join(f'{e:.2e}' for e in r['Hv_relerr_vs_gold'])} | mean wall/displaced grad "
            f"{r['wall_per_displaced_grad_s']:.1f}s | cycles {r.get('cycles_displaced_mean', float('nan')):.1f}")
    engs = list(res["engines"])
    res["pairwise_Hv_reldiff"] = {}
    for i, e1 in enumerate(engs):
        for e2 in engs[i + 1:]:
            d = [float(np.linalg.norm(Y[(e1, k)] - Y[(e2, k)]) / np.linalg.norm(Y[(e2, k)])) for k in range(a.ndir)]
            res["pairwise_Hv_reldiff"][f"{e1}_vs_{e2}"] = d
            log(f"|y_{e1} - y_{e2}| / |y_{e2}| per dir: {', '.join(f'{x:.2e}' for x in d)}")
    (Path(a.out) / "race.json").write_text(json.dumps(res, indent=1))
    log(f"-> {a.out}/race.json")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # 2026-11-11: on fulda the process hung in GPU teardown after race.json was written
