"""Gate 1 (experiments/2026-11-12_hessian_algorithm_study/RESEARCH.md section 8; HANDOFF_2026-11-15_hessian_onepass.md C1/C2).

Frame w1_config:oxocarb_cat_opt_03, h = 0.005 bohr, the 3 random directions of race_orca_vs_wb97mvfast (rng(0)).
Variants, run sequentially on one machine (one process):
  A0     current: StagedSCF (GPU stages 0-2, FP64 tail, GPU K, cache_ao, fp64_conv_tol 1e-7) every point,
         displaced points warm from the reference density; gradient on a fresh stock mf (dm_grad_common style)
  A1     fixed final operators every point (XC grids 3, NLC grids 3, SGX level 2, VV10 on,
         install_gpu(semilocal=False, k=False, cache_ao=True) = the staged FP64 tail; |dE|<1e-7, |g|<sqrt(1e-9),
         conv_check off); reference = staged then fixed-final from its density; displaced from the
         reference density; gradient on a fresh stock mf
  A2     as A1, gradient from the same SCF object (hooks + sgx_patch removed first); on every A2 call the
         fresh-mf gradient of the SAME orbitals is also computed (untimed) -> pure object-reuse difference
  Strict fixed final operators, cold start every point, conv_tol 1e-11, conv_tol_grad 1e-7; gradient as A2
Extras for the candidate (A2): repeat the dir-0 +- pair; dir-0 +- pair at h/2.
Caps: 32 gradient calls, 20 min wall; whichever first -> stop and write what exists.
Checks (RESEARCH section 8): A2 vs A1-path gradient on same orbitals max <= 1e-7 Eh/bohr;
each variant's FD response vs Strict max <= 1e-4 Eh/bohr^2; displaced latency vs A0.

  python gate1.py --out DIR
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AQ = HERE.parents[1]
sys.path.insert(0, str(AQ / "src"))
sys.path.insert(0, "/home/ruigengji/pyscf_wb97mv")

from aqmr.orca import BOHR, read_hess  # noqa: E402

INDEX = "/home/ruigengji/CC-MACE/experiments/2026-11-11_gold_hessian_index/gold_index.json"
FRAME = "w1_config:oxocarb_cat_opt_03"
H = 0.005
CAP_CALLS, CAP_WALL = 32, 20 * 60
T0 = time.time()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {m}", flush=True)


def sync():
    try:
        import cupy
        cupy.cuda.runtime.deviceSynchronize()
    except Exception:
        pass


def gpu_peak():
    try:
        import cupy
        return int(cupy.get_default_memory_pool().total_bytes())
    except Exception:
        return None


class Budget(Exception):
    pass


class Gate:
    def __init__(self, atoms, x0, charge, out):
        self.atoms, self.x0, self.charge, self.out = atoms, x0, charge, out
        self.done = {}
        if (out / "calls.jsonl").exists():
            for line in (out / "calls.jsonl").read_text().splitlines():
                r = json.loads(line)
                self.done[(r["variant"], r["tag"])] = r
        self.n_calls = len(self.done)
        self.log = open(out / "calls.jsonl", "a")

    # ---------------------------------------------------------------- pieces
    def mol(self, x):
        from pyscf import gto
        return gto.M(atom=[(s, tuple(r)) for s, r in zip(self.atoms, np.asarray(x).reshape(-1, 3))],
                     unit="Bohr", basis="def2-tzvpd", charge=self.charge, spin=0, verbose=0,
                     max_memory=60000)

    @staticmethod
    def new_mf(mol):
        from pyscf import dft
        return dft.RKS(mol, xc="wb97m-v").COSX(pjs=True)

    def staged_scf(self, mf, dm0):
        from pyscf_wb97mv_fast.staging.schedule import StagedSCF
        mf.conv_tol = 1e-9
        st = StagedSCF(mf, gpu_stages=(0, 1, 2), fp64_final=True,
                       gpu_kwargs={"k": True, "k_tile_tol": 1e-11, "cache_ao": True}, fp64_conv_tol=1e-7)
        with st:
            mf.kernel(dm0=dm0)
            st.add_nonscf_vv10()
        return {"stages": [s.get("to") for s in st.switches], "cycles": int(mf.cycles)}

    def final_scf(self, mf, dm0, conv_tol=1e-7, conv_tol_grad=1e-9 ** 0.5, max_cycle=50):
        """Fixed final operators = the staged FP64 tail, applied from the first cycle."""
        from pyscf_wb97mv_fast.gpu import install
        mf.conv_tol, mf.conv_tol_grad, mf.conv_check, mf.max_cycle = conv_tol, conv_tol_grad, False, max_cycle
        mf.grids.level, mf.nlcgrids.level = 3, 3
        df = mf.with_df
        df.grids_level_i = df.grids_level_f = 2
        hooks = install.install_gpu(mf, semilocal=False, k=False, k_tile_tol=1e-11, cache_ao=True)
        try:
            mf.kernel(dm0=dm0)
        finally:
            hooks.restore_all()
        return {"cycles": int(mf.cycles), "grids": mf.grids.level, "nlcgrids": mf.nlcgrids.level,
                "sgx_level": df.grids_level_f, "conv_tol": conv_tol, "conv_tol_grad": conv_tol_grad,
                "max_cycle": max_cycle}

    def grad_fresh(self, mol, mf):
        """Current production gradient (pyscf_wb97mv benchmarks/xc/dm_grad_common.observables)."""
        t = time.time()
        gmf = self.new_mf(mol)
        gmf.build()
        gmf.mo_coeff, gmf.mo_occ, gmf.mo_energy = mf.mo_coeff, mf.mo_occ, mf.mo_energy
        gmf.e_tot, gmf.converged = mf.e_tot, True
        gmf.with_df.build(level=gmf.with_df.grids_level_f)
        gmf.get_veff(mol, gmf.make_rdm1())
        sync()
        t_prep = time.time() - t
        t = time.time()
        g = gmf.nuc_grad_method()
        g.sgx_grid_response = False
        g.verbose = 0
        grad = np.asarray(g.kernel(), float).ravel()
        sync()
        return grad, t_prep, time.time() - t

    @staticmethod
    def grad_reuse(mf):
        t = time.time()
        g = mf.nuc_grad_method()
        g.sgx_grid_response = False
        g.verbose = 0
        grad = np.asarray(g.kernel(), float).ravel()
        sync()
        return grad, 0.0, time.time() - t

    # ---------------------------------------------------------------- one call
    def call(self, variant, tag, x, dm0, need_dm=False):
        if (variant, tag) in self.done and not need_dm:
            r = dict(self.done[(variant, tag)])
            log(f"{variant:6s} {tag:9s} (from calls.jsonl)")
            return np.array(r.pop("grad")), None, r
        if self.n_calls >= CAP_CALLS or time.time() - T0 > CAP_WALL:
            raise Budget(f"cap reached before {variant}/{tag} (calls {self.n_calls}, wall {time.time() - T0:.0f}s)")
        from pyscf_wb97mv_fast.core.sgx_patch import apply as sgx_apply, revert as sgx_revert
        self.n_calls += 1
        rec = {"variant": variant, "tag": tag}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sync()
            t0 = time.time()
            mol = self.mol(x)
            mf = self.new_mf(mol)
            rec["t_mol"] = time.time() - t0
            t = time.time()
            sgx_apply()
            try:
                if variant == "A0":
                    rec["scf"] = self.staged_scf(mf, dm0)
                elif variant == "Strict":
                    rec["scf"] = self.final_scf(mf, None, conv_tol=1e-9, conv_tol_grad=1e-6, max_cycle=100)
                else:   # A1 / A2
                    if tag == "ref":
                        rec["scf_staged_seed"] = self.staged_scf(mf, None)
                        dm_seed = mf.make_rdm1()
                        mf = self.new_mf(mol)
                        rec["scf"] = self.final_scf(mf, dm_seed)
                    else:
                        rec["scf"] = self.final_scf(mf, dm0)
            finally:
                sgx_revert()
            sync()
            rec["t_scf"] = time.time() - t
            if not mf.converged:
                raise RuntimeError(f"{variant}/{tag}: SCF not converged")
            if variant in ("A0", "A1"):
                g, rec["t_gprep"], rec["t_gkernel"] = self.grad_fresh(mol, mf)
            else:
                g, rec["t_gprep"], rec["t_gkernel"] = self.grad_reuse(mf)
            rec["t_total"] = time.time() - t0
            if variant == "A2":                   # untimed: same orbitals through the A0/A1 gradient path
                g_fresh, _, _ = self.grad_fresh(mol, mf)
                rec["reuse_vs_fresh_maxabs"] = float(np.abs(g - g_fresh).max())
            rec["fallbacks"] = sum("falling back" in str(x.message) for x in w)
        rec.update(e_tot=float(mf.e_tot), gpu_pool_bytes=gpu_peak(), finite=bool(np.isfinite(g).all()),
                   call_index=self.n_calls, wall_since_start=time.time() - T0)
        self.log.write(json.dumps({**rec, "grad": g.tolist()}) + "\n")
        self.log.flush()
        log(f"{variant:6s} {tag:9s} total {rec['t_total']:6.2f}s (scf {rec['t_scf']:5.2f}, gprep {rec['t_gprep']:4.2f}, "
            f"gkern {rec['t_gkernel']:4.2f}) cycles {rec['scf']['cycles']}"
            + (f" reuse-fresh {rec['reuse_vs_fresh_maxabs']:.1e}" if "reuse_vs_fresh_maxabs" in rec else "")
            + (f" FALLBACKS {rec['fallbacks']}" if rec["fallbacks"] else ""))
        return g, mf.make_rdm1(), rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    idx = json.loads(Path(INDEX).read_text())
    f = next(x for x in idx["frames"] if x["frame_id"] == FRAME)
    rec = read_hess(Path(idx["root"]) / f["hess"])
    atoms = [s.capitalize() for s in rec.geometry.atoms]
    x0 = (rec.geometry.coords_ang / BOHR).reshape(-1)
    rng = np.random.default_rng(0)
    V = []
    for _ in range(3):
        v = rng.standard_normal(x0.size)
        V.append(v / np.linalg.norm(v))
    gate = Gate(atoms, x0, f["charge"], out)
    log(f"gate1 {FRAME} N={len(atoms)} h={H} caps {CAP_CALLS} calls / {CAP_WALL}s; "
        f"OMP={os.environ.get('OMP_NUM_THREADS')}")
    Y, recs, stop = {}, [], None
    try:
        for var in ("A0", "A1", "A2", "Strict"):
            _, D0, r = gate.call(var, "ref", x0, None)
            recs.append(r)
            dm0 = None if var == "Strict" else D0
            for k, v in enumerate(V):
                gp, _, rp = gate.call(var, f"plus{k}", x0 + H * v, dm0)
                gm, _, rm = gate.call(var, f"minus{k}", x0 - H * v, dm0)
                recs += [rp, rm]
                Y[(var, k, H)] = (gp - gm) / (2 * H)
        _, D0_A2, r = gate.call("A2", "ref2", x0, None, need_dm=True)
        recs.append(r)
        for tag, hh in (("half", H / 2),):
            gp, _, rp = gate.call("A2", f"plus0_{tag}", x0 + hh * V[0], D0_A2)
            gm, _, rm = gate.call("A2", f"minus0_{tag}", x0 - hh * V[0], D0_A2)
            recs += [rp, rm]
            Y[("A2", 0, f"{tag}")] = (gp - gm) / (2 * hh)
    except Budget as e:
        stop = str(e)
        log(f"STOP: {stop}")

    res = {"frame": FRAME, "h": H, "stopped": stop, "n_calls": gate.n_calls, "wall_s": time.time() - T0,
           "per_variant": {}, "checks": {}}
    for var in ("A0", "A1", "A2", "Strict"):
        rr = [r for r in recs if r["variant"] == var]
        disp = [r for r in rr if not r["tag"].startswith("ref") and not r["tag"].endswith(("_rep", "_half"))]
        if not disp:
            continue
        res["per_variant"][var] = {
            "ref_total_s": next((r["t_total"] for r in rr if r["tag"] == "ref"), None),
            "disp_total_mean_s": float(np.mean([r["t_total"] for r in disp])),
            "disp_scf_mean_s": float(np.mean([r["t_scf"] for r in disp])),
            "disp_gprep_mean_s": float(np.mean([r["t_gprep"] for r in disp])),
            "disp_gkernel_mean_s": float(np.mean([r["t_gkernel"] for r in disp])),
            "disp_cycles_mean": float(np.mean([r["scf"]["cycles"] for r in disp])),
            "fallbacks": int(sum(r["fallbacks"] for r in rr)),
        }
    c = res["checks"]
    a2 = [r["reuse_vs_fresh_maxabs"] for r in recs if r["variant"] == "A2" and "reuse_vs_fresh_maxabs" in r]
    if a2:
        c["A2_reuse_vs_fresh_grad_maxabs"] = float(max(a2))
        c["A2_reuse_vs_fresh_pass_1e-7"] = bool(max(a2) <= 1e-7)
    for var in ("A0", "A1", "A2"):
        if all((var, k, H) in Y and ("Strict", k, H) in Y for k in range(3)):
            d = [float(np.abs(Y[(var, k, H)] - Y[("Strict", k, H)]).max()) for k in range(3)]
            c[f"{var}_vs_Strict_resp_maxabs"] = d
            c[f"{var}_vs_Strict_pass_1e-4"] = bool(max(d) <= 1e-4)
    if ("A2", 0, "rep") in Y:
        c["A2_repeat_pair_resp_maxabs"] = float(np.abs(Y[("A2", 0, "rep")] - Y[("A2", 0, H)]).max())
    if ("A2", 0, "half") in Y:
        c["A2_h_vs_h2_resp_maxabs"] = float(np.abs(Y[("A2", 0, "half")] - Y[("A2", 0, H)]).max())
    pv = res["per_variant"]
    if "A0" in pv:
        for var in ("A1", "A2"):
            if var in pv:
                c[f"{var}_disp_latency_reduction_vs_A0"] = 1 - pv[var]["disp_total_mean_s"] / pv["A0"]["disp_total_mean_s"]
    (out / "gate1.json").write_text(json.dumps(res, indent=1))
    log("per-variant displaced means: " + json.dumps({k: {kk: round(vv, 3) if isinstance(vv, float) else vv
                                                           for kk, vv in v.items()} for k, v in pv.items()}))
    log("checks: " + json.dumps(c))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
