"""Stage B (DESIGN 4): spectrum-solver benchmark on the HODLR Hessian.

Solvers: lobpcg (deflated matrix-free; numpy or jax backend, fp64/fp32 factors),
dense64 (the vib_analysis path being challenged), dense32 (Dint cast to float32,
isolating solver-side FP32 from construction-side). Reference for every row:
FP64 dense spectrum of the TRUE H.

usage: python scripts/b_spec.py OUT.csv REF.h5 [REF2.h5 ...] [--eps 1e-4,1e-5] [--k 10]
       [--block 16] [--solvers lobpcg,dense32,dense64] [--dtypes fp64,fp32]
       [--backends numpy,jax] [--leaf 8] [--tol 1e-10] [--jax-tol 1e-9] [--maxiter 500]
"""
import argparse, csv, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import h5py
import numpy as np
from fp32hess import spec
from fp32hess.hodlr import HODLR
from fp32hess.vib import mass_weight, vib_analysis

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path + ".part", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    os.replace(path + ".part", path)


def load(path):
    with h5py.File(path, "r") as f:
        H = f["hessian"][()]
        meta = dict(f["meta"].attrs)
        return 0.5 * (H + H.T), f["coords_bohr"][()], f["masses_amu"][()], meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("refs", nargs="+")
    ap.add_argument("--eps", default="1e-4,1e-5")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--block", type=int, default=0, help="LOBPCG block size (0 -> max(k,6))")
    ap.add_argument("--solvers", default="lobpcg,dense32,dense64")
    ap.add_argument("--dtypes", default="fp64,fp32", help="factor dtypes for lobpcg")
    ap.add_argument("--backends", default="numpy", help="numpy and/or jax for lobpcg")
    ap.add_argument("--leaf", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--jax-tol", type=float, default=1e-9)
    ap.add_argument("--maxiter", type=int, default=500)
    a = ap.parse_args()
    S = set(a.solvers.split(","))
    rows = []
    for path in a.refs:
        H, X, m, meta = load(path)
        noise = np.abs(H - H.T).max() / np.abs(H).max()
        if str(meta["level"]).startswith("L2"):
            noise = max(noise, 9e-6)
        nrm = np.linalg.norm(H, 2)
        t = time.perf_counter(); ref_vib = vib_analysis(H, X, m); t_ref = time.perf_counter() - t
        B = ref_vib[2]
        t = time.perf_counter(); Dint = B.T @ mass_weight(H, m) @ B; t_dint = time.perf_counter() - t
        log(f"{meta['formula']} {meta['level']} n={H.shape[0]} noise={noise:.1e} ref t={t_ref:.2f}s "
            f"(B+SVD+Dint {t_dint:.2f}s) nu_min={ref_vib[0][0]:.2f}")
        base = dict(series=meta["series"], formula=meta["formula"], level=meta["level"], natm=len(m),
                    n=H.shape[0], leaf=a.leaf, noise_floor=noise, block=a.block or max(a.k, 6))
        if "dense64" in S:
            t = time.perf_counter(); lam64 = np.linalg.eigvalsh(Dint); ts = time.perf_counter() - t
            c = spec.freq_compare(lam64, ref_vib[0], a.k)
            rows.append(dict(**base, solver="dense64", dtype="fp64", backend="numpy", t_build=np.nan,
                             t_prep=t_ref + t_dint, t_solve=ts, n_matvec=0, n_iter=0, resid_max=0.0,
                             storage_frac=1.0, max_rank=H.shape[0], **c))
            log(f"  dense64 t_solve={ts:.2f}s max|dnu|={c['max_abs_dnu']:.2e} (sanity, vs same path)")
        if "dense32" in S:
            t = time.perf_counter(); lam32 = np.linalg.eigvalsh(Dint.astype(np.float32)); ts = time.perf_counter() - t
            c = spec.freq_compare(lam32, ref_vib[0], a.k)
            rows.append(dict(**base, solver="dense32", dtype="fp32", backend="numpy", t_build=np.nan,
                             t_prep=t_ref + t_dint, t_solve=ts, n_matvec=0, n_iter=0, resid_max=0.0,
                             storage_frac=1.0, max_rank=H.shape[0], **c))
            log(f"  dense32 t_solve={ts:.2f}s max|dnu|={c['max_abs_dnu']:.3f} MAD={c['mad_dnu']:.3f}")
        if "lobpcg" in S:
            for eps in [float(s) for s in a.eps.split(",")]:
                if eps < 10 * noise:
                    log(f"  eps={eps:.0e} below noise floor x10, skip"); continue
                t = time.perf_counter(); h = HODLR(H, X, eps * nrm, a.leaf); t_build = time.perf_counter() - t
                rk = h.ranks_by_level()
                store = h.storage() / H.size
                for backend in a.backends.split(","):
                    for dt in a.dtypes.split(","):
                        npdt = {"fp64": np.float64, "fp32": np.float32}[dt]
                        t = time.perf_counter()
                        if backend == "numpy":
                            op = spec.from_hodlr(h.cast(npdt) if npdt == np.float32 else h, X, m)
                            lam, C, st = spec.solve_low(op, a.k, a.block, tol=a.tol, maxiter=a.maxiter)
                        else:
                            from fp32hess import jaxspec
                            jd = jaxspec.jnp.float64 if dt == "fp64" else jaxspec.jnp.float32
                            jaxspec.enable_x64(dt == "fp64")
                            A, d, Q, n_ = jaxspec.from_hodlr(h, X, m, jd)
                            lam, C, st = jaxspec.solve_low(A, d, Q, n_, a.k, m=a.block, dtype=jd,
                                                           maxiter=a.maxiter, tol=max(a.jax_tol, 50 * np.finfo(jd.dtype).eps))
                        ts = time.perf_counter() - t
                        c = spec.freq_compare(lam, ref_vib[0], a.k)
                        rows.append(dict(**base, eps=eps, solver="lobpcg", dtype=dt, backend=backend,
                                         t_build=t_build, t_prep=0.0, t_solve=ts, n_matvec=st.get("n_matvec", st.get("n_cols")),
                                         n_iter=st["n_iter"], resid_max=st["resid_max"], storage_frac=store,
                                         max_rank=max(max(v) for v in rk.values()), **c))
                        log(f"  lobpcg {backend} {dt} eps={eps:.0e} t={ts:.2f}s matvec={st.get('n_matvec', st.get('n_cols'))} "
                            f"iter={st['n_iter']} max|dnu|={c['max_abs_dnu']:.3f} MAD={c['mad_dnu']:.3f} resid={st['resid_max']:.1e}")
        write_csv(a.out, rows)
    log(f"END wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
