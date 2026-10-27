"""Stage D (DESIGN 5): certify an approximate spectrum against the TRUE operator and
selectively refine the flagged modes.

The true operator enters ONLY as a matvec (production: double-sided gradient
differences along a direction; here: the reference Hessian). Certificates follow
QM_Hessian_FP32.md 6.3: for symmetric D, dist(lam_tilde, spec(D)) <= ||r_i|| with
r_i = D q_i - lam_tilde q_i; random directions v give eps(v) = ||Dv - D~v|| / max(||Dv||, eps0).
No thresholds gate anything in code; they are report columns only (DESIGN 1.7 stance).
"""
import numpy as np

from .vib import HARTREE2CM, wavenumbers


def nu_sensitivity(lam):
    """|dnu/dlam| at eigenvalue lam (Hartree, mass-weighted); inf at lam -> 0 (honest)."""
    a = np.abs(np.asarray(lam, float))
    return np.where(a > 0, HARTREE2CM / (2.0 * np.sqrt(np.maximum(a, 1e-300))), np.inf)


def true_residuals(D_true_matvec, lam, C):
    """(||r_i||, R): r_i = D q_i - lam_i q_i, computed against the true operator."""
    R = np.asarray(D_true_matvec(C), float) - C * np.asarray(lam, float)[None, :]
    return np.linalg.norm(R, axis=0), R


def random_check(D_true_matvec, D_apx_matvec, n, n_dir=8, seed=0, eps0=1e-30):
    """eps(v) = ||Dv - D~v|| / max(||Dv||, eps0) on random unit directions."""
    V = np.random.default_rng(seed).standard_normal((n, n_dir))
    V /= np.linalg.norm(V, axis=0)
    num = np.linalg.norm(np.asarray(D_true_matvec(V), float) - np.asarray(D_apx_matvec(V), float), axis=0)
    den = np.maximum(np.linalg.norm(np.asarray(D_true_matvec(V), float), axis=0), eps0)
    e = num / den
    return dict(mean=float(e.mean()), max=float(e.max()), min=float(e.min()), n_dir=n_dir)


def flag_modes(lam, resid, tol_resid=None, tol_zero=None, tol_gap=None):
    """Boolean flags: residual too large, |lam| near zero (sign unreliable), near-degenerate
    cluster (relative gap; flags the whole cluster, one bond on each side)."""
    lam = np.asarray(lam, float)
    f = np.zeros(len(lam), bool)
    if tol_resid is not None:
        f |= resid > tol_resid
    if tol_zero is not None:
        f |= np.abs(lam) < tol_zero
    if tol_gap is not None:
        a = np.abs(lam)
        denom = np.maximum(np.minimum(a[:-1], a[1:]), 1e-300)
        tight = np.diff(lam) < tol_gap * denom
        i = 0
        while i < len(tight):
            if tight[i]:
                j = i
                while j + 1 < len(tight) and tight[j + 1]:
                    j += 1
                f[i:j + 2] = True  # the cluster
                i = j + 2
            else:
                i += 1
    return f


def subspace_refine(D_true_matvec, lam, C, flagged, n_rounds=1):
    """Rayleigh-Ritz of the TRUE operator on [C_flag, R_flag]; replace the flagged pairs.

    Extra true-HVP count = columns passed to the oracle. New pairs are matched to the
    old flagged values by nearest theta (ascending order makes this the front block for
    the usual lowest-mode case).
    """
    lam = np.asarray(lam, float).copy()
    C = C.copy()
    cols = 0

    def D_(X):
        nonlocal cols
        cols += X.shape[1]
        return np.asarray(D_true_matvec(X), float)

    for _ in range(n_rounds):
        idx = np.where(flagged)[0]
        if len(idx) == 0:
            break
        Cf = C[:, idx]
        DCf = D_(Cf)
        R = DCf - Cf * lam[idx][None, :]
        Rw = R - Cf @ (Cf.T @ R)  # orthogonalize against Cf: D(Cf) is then reusable, no extra oracle calls
        U, sv, _ = np.linalg.svd(Rw, full_matrices=False)
        # truncate to the numerical rank: stacking a rank-deficient residual block would make
        # S (n, >n) -- not orthonormal, and the small eigh degenerates into garbage pairs
        keep = int((sv > 1e-10 * sv.max()).sum()) if sv.size and sv.max() > 0 else 0
        if keep == 0:
            break  # residuals live inside span(Cf): nothing more this round can move
        Rw = U[:, :keep]
        S = np.hstack([Cf, Rw])
        AS = np.hstack([DCf, D_(Rw)])
        Hh = S.T @ AS
        theta, W = np.linalg.eigh(0.5 * (Hh + Hh.T))
        Y = S @ W
        for t, i in enumerate(idx):  # nearest-theta match per flagged mode
            j = np.argmin(np.abs(theta - lam[i]))
            lam[i], C[:, i] = theta[j], Y[:, j]
            theta = np.delete(theta, j)
            Y = np.delete(Y, j, axis=1)
    order = np.argsort(lam)
    return lam[order], C[:, order], dict(extra_hvp=cols)


def certify(D_true_matvec, lam, C, ref_nu=None):
    """Per-mode table (dict of arrays) for one certification pass."""
    resid, _ = true_residuals(D_true_matvec, lam, C)
    out = dict(lam=lam, nu=wavenumbers(lam), resid=resid,
               dnu_bound=resid * nu_sensitivity(lam))
    if ref_nu is not None:
        r = np.sort(np.asarray(ref_nu, float))
        k = min(len(lam), len(r))
        out["nu_ref"] = r[:k]
        out["dnu"] = wavenumbers(lam[:k]) - r[:k]
    return out
