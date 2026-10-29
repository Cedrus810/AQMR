"""Stage D (DESIGN 5): certify an approximate Hessian against the true one, selectively refine.

Approximation source (exactly one): --eps (HODLR of the true H), --npz FILE:KEY
(recovered Hessian, e.g. experiments/..._stageC1/hessians.npz), --h5 FILE
(multi-fidelity base; must share the geometry). Eigenpairs of the approximation
come from a dense eigh (recovery outputs are dense); the true operator only ever
enters as a matvec, so in production it is replaced by directional gradient
differences with the same call count.

usage: python scripts/d_adapt.py OUT.csv REF.h5 (--eps 1e-4 | --npz F:key | --h5 F)
       [--k 0] [--rounds 1] [--tol-dnu 1.0] [--tol-gap 0.05] [--tol-zero 0] [--ndir 8]
"""
import argparse, csv, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import h5py
import numpy as np
from fp32hess import refine, spec
from fp32hess.hodlr import HODLR
from fp32hess.vib import HARTREE2CM, vib_analysis

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


def load(path):
    with h5py.File(path, "r") as f:
        H = f["hessian"][()]
        meta = dict(f["meta"].attrs)
        return 0.5 * (H + H.T), f["coords_bohr"][()], f["masses_amu"][()], meta


def lam_of_nu(nu):
    return np.sign(nu) * (np.asarray(nu, float) / HARTREE2CM) ** 2


def rel_gap(lam):
    a = np.abs(lam)
    g = np.diff(lam) / np.maximum(np.minimum(a[:-1], a[1:]), 1e-300)
    return np.append(g, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("ref")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--eps", type=float); g.add_argument("--npz"); g.add_argument("--h5")
    ap.add_argument("--k", type=int, default=0, help="only the lowest k modes (0 -> all)")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--tol-dnu", type=float, default=1.0, help="flag when the residual bound on |dnu| exceeds this (cm-1)")
    ap.add_argument("--tol-gap", type=float, default=0.05)
    ap.add_argument("--tol-zero", type=float, default=0.0, help="flag |lam| below this (sign unreliable); 0 -> off")
    ap.add_argument("--ndir", type=int, default=8)
    a = ap.parse_args()
    H, X, m, meta = load(a.ref)
    n = H.shape[0]
    if a.eps is not None:
        happ = HODLR(H, X, a.eps * np.linalg.norm(H, 2))
        Hapx, apx_tag = happ.to_dense(), f"hodlr_eps{a.eps:.0e}"
    elif a.npz is not None:
        f, key = a.npz.rsplit(":", 1)
        with np.load(f) as z:
            Hapx = 0.5 * (z[key] + z[key].T)
        apx_tag = os.path.basename(f) + ":" + key
    else:
        Hb, Xb, _, mb = load(a.h5)
        assert np.abs(Xb - X).max() < 1e-6, "approx h5 geometry differs from the reference"
        Hapx, apx_tag = Hb, os.path.basename(a.h5)
    nu_a, C_a, _ = vib_analysis(Hapx, X, m)
    lam, C = lam_of_nu(nu_a), C_a
    if a.k:
        lam, C = lam[:a.k], C[:, :a.k]
    nu_ref = vib_analysis(H, X, m)[0]
    true_op = spec.ProjectedOp(lambda x: H @ x, n, X, m, diagonal=np.diag(H))
    apx_op = spec.ProjectedOp(lambda x: Hapx @ x, n, X, m, diagonal=np.diag(Hapx))
    log(f"{meta['formula']} {meta['level']} n={n} apx={apx_tag} modes={len(lam)} "
        f"rel_err_2={np.linalg.norm(H - Hapx, 2) / np.linalg.norm(H, 2):.2e}")

    rc = refine.random_check(true_op.apply, apx_op.apply, n, a.ndir)
    log(f"random eps(v): mean={rc['mean']:.2e} max={rc['max']:.2e} (vs ||H-H~||2/||H||2 "
        f"{np.linalg.norm(H - Hapx, 2) / np.linalg.norm(H, 2):.2e})")
    rows, extra = [], 0

    def certify_row(lam, C, flagged, rnd):
        ct = refine.certify(true_op.apply, lam, C, nu_ref)
        nd = len(ct.get("dnu", []))
        for i in range(len(lam)):
            rows.append(dict(kind="mode", round=rnd, mode=i, flagged=bool(flagged[i]),
                             nu=ct["nu"][i], nu_ref=ct["nu_ref"][i] if i < len(ct["nu_ref"]) else np.nan,
                             dnu=ct["dnu"][i] if i < nd else np.nan, resid=ct["resid"][i],
                             dnu_bound=ct["dnu_bound"][i], gap_rel=rel_gap(lam)[i], lam=lam[i]))
        return ct

    resid = refine.true_residuals(true_op.apply, lam, C)[0]
    bound = resid * refine.nu_sensitivity(lam)  # flag on the cm-1 bound, not raw lambda-units residual
    flagged = refine.flag_modes(lam, resid, tol_resid=None, tol_zero=a.tol_zero or None, tol_gap=a.tol_gap or None)
    flagged = flagged | (bound > a.tol_dnu)
    ct = certify_row(lam, C, flagged, 0)
    fin = np.isfinite(bound) & (np.arange(len(bound)) < len(ct["dnu"]))
    nd = len(ct["dnu"])
    ok = fin[:nd]
    covered = float(np.mean(np.abs(ct["dnu"][ok]) <= 1.2 * bound[:nd][ok]))
    log(f"round 0: flagged {flagged.sum()}/{len(lam)}  max|dnu|={np.nanmax(np.abs(ct['dnu'])):.3f} "
        f"cm-1, bound covers {covered:.2f} of comparable modes")
    for rnd in range(1, a.rounds + 1):
        lam, C, st = refine.subspace_refine(true_op.apply, lam, C, flagged, n_rounds=1)
        extra += st["extra_hvp"]
        resid = refine.true_residuals(true_op.apply, lam, C)[0]
        flagged = refine.flag_modes(lam, resid * refine.nu_sensitivity(lam) > a.tol_dnu,
                                    tol_zero=a.tol_zero or None, tol_gap=a.tol_gap or None)
        ct = certify_row(lam, C, flagged, rnd)
        log(f"round {rnd}: extra true-HVP {st['extra_hvp']} (total {extra}) flagged {flagged.sum()} "
            f"max|dnu|={np.nanmax(np.abs(ct['dnu'])):.3f}")
    rows.append(dict(kind="summary", round=a.rounds, extra_hvp=extra, eps_rand_mean=rc["mean"],
                     eps_rand_max=rc["max"], rel_err_2=np.linalg.norm(H - Hapx, 2) / np.linalg.norm(H, 2),
                     apx=apx_tag, **{f"meta_{k2}": v for k2, v in meta.items() if isinstance(v, str)}))
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".part", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    os.replace(a.out + ".part", a.out)
    log(f"END wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
