"""Stage B (DESIGN 4): matrix-free partial spectrum of the mass-weighted Hessian.

Full 3N space, no internal_basis (its SVD is O(n^3) and would eat the savings):
the analytic mass-weighted translation/rotation basis Q (vib.tr_basis) is deflated
by projection instead. The operator is P D P with D = M^-1/2 H M^-1/2,
P = I - Q Q^T; its spectrum equals the internal spectrum vib_analysis reports
(same projection, different basis), so frequencies compare 1:1 by sorted order.
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, lobpcg

from .hodlr import HODLR
from .vib import AMU2ME, HARTREE2CM, tr_basis, wavenumbers


class ProjectedOp:
    """P (M^-1/2 H M^-1/2) P as a counting LinearOperator over any Hessian matvec.

    matvec_fn: y = H @ x for the (possibly approximate) Hessian, original ordering,
    any dtype. diagonal: exact diag of the same Hessian for the preconditioner
    (None -> identity preconditioner). n_calls counts apply() calls with count=True.
    """

    def __init__(self, matvec_fn, n, X, masses, diagonal=None):
        self._mv = matvec_fn
        self.n = n
        self.diagonal = diagonal
        self.w = 1.0 / np.sqrt(np.repeat(np.asarray(masses, float) * AMU2ME, 3))
        if diagonal is not None:
            self.w = self.w.astype(diagonal.dtype, copy=False)
        self.Q = tr_basis(X, masses).astype(self.dtype)
        self.n_calls = 0

    @property
    def dtype(self):
        return self.diagonal.dtype if self.diagonal is not None else np.float64

    def apply(self, x, count=True):
        if count:
            self.n_calls += 1
        x = np.asarray(x)
        w = self.w[:, None] if x.ndim > 1 else self.w
        x = x - self.Q @ (self.Q.T @ x)  # P D P (symmetric; keeps iterates deflated under roundoff)
        y = w * self._mv(w * x)
        return y - self.Q @ (self.Q.T @ y)

    def as_operator(self):
        return LinearOperator((self.n, self.n), matvec=self.apply, matmat=self.apply, dtype=self.dtype)

    def preconditioner(self):
        """(I - QQ^T) diag(w^2 d)^-1 applied to deflated residuals."""
        if self.diagonal is None:
            return None
        d = np.maximum(self.w**2 * self.diagonal, 1e-300)

        def pre(r):
            r = np.asarray(r)
            dcol = d[:, None] if r.ndim > 1 else d
            y = r / dcol
            return y - self.Q @ (self.Q.T @ y)

        return LinearOperator((self.n, self.n), matvec=pre, matmat=pre, dtype=self.dtype)


def from_hodlr(h, X, masses):
    return ProjectedOp(h.matvec, h.n, X, masses, diagonal=h.diagonal())


def solve_low(op, k, block=None, seed=0, tol=1e-10, maxiter=500):
    """Lowest-k eigenpairs of a ProjectedOp by scipy LOBPCG (algebraically smallest first).

    Returns (lam ascending, C (n,k) eigvecs, dict) with residuals recomputed from the
    operator, not taken from the solver. Convergence flags are advisory only.
    """
    m = max(k, block or 0, 6)
    assert m <= op.n - op.Q.shape[1], "block too large for the deflated space"
    rng = np.random.default_rng(seed)
    X0 = rng.standard_normal((op.n, m)).astype(op.dtype)  # keep the operator's dtype (fp32 stays fp32)
    X0 -= op.Q @ (op.Q.T @ X0)
    X0, _ = np.linalg.qr(X0)
    c0 = op.n_calls
    lam, C, hist = lobpcg(op.as_operator(), X0, M=op.preconditioner(), largest=False,
                          tol=tol, maxiter=maxiter, retResidualNormsHistory=True)
    out = dict(n_matvec=op.n_calls - c0, n_iter=max(0, len(hist) - 1),
               conv_flag=(hist[-1] <= np.sqrt(np.finfo(op.dtype).eps) * np.abs(lam)).all())
    lam, C = lam[:k], C[:, :k]
    R = op.apply(C, count=False) - C * lam[None, :]
    out["resid_max"] = np.linalg.norm(R, axis=0).max()
    return lam, C, out


def freq_compare(lam, ref_nu, k=None):
    """Errors of the lowest-k wavenumbers vs the reference (vib_analysis, ascending)."""
    nu = np.sort(wavenumbers(lam))
    r = np.sort(np.asarray(ref_nu))
    k = min(k or len(nu), len(nu), len(r))
    d = nu[:k] - r[:k]
    return dict(k=k, max_abs_dnu=np.abs(d).max(), mad_dnu=np.abs(d).mean(),
                sign_mismatch=int((np.sign(nu[:k]) != np.sign(r[:k])).sum()),
                n_neg=int((nu[:k] < 0).sum()), n_neg_ref=int((r[:k] < 0).sum()))
