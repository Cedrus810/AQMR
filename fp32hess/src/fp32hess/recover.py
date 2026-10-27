"""Stage C0: recover a Hessian from (simulated) Hessian-vector products y = H u.

Representation (O1NumHess Eq. 20): H ~ H_loc + L, where H_loc is nonzero only on
atom pairs within r_c and L is symmetric with rank <= k.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, lsqr

B2A = 0.529177210903


def neighbor_graph(X_bohr, r_c):
    """Atom adjacency (bool, includes self) for pairs within r_c Angstrom."""
    D = np.linalg.norm(X_bohr[:, None] - X_bohr[None], axis=2) * B2A
    return D <= r_c


def distance2_coloring(A):
    """Greedy coloring of the square graph: atoms of one color share no common neighbour."""
    A2 = (A.astype(np.int32) @ A.astype(np.int32)) > 0
    N = len(A)
    order = np.argsort(-A2.sum(1), kind="stable")
    color = -np.ones(N, int)
    for i in order:
        used = set(color[A2[i]].tolist())
        c = 0
        while c in used:
            c += 1
        color[i] = c
    return color


def coloring_probes(X_bohr, r_c):
    """CPR-type probes: one unit vector per (color, Cartesian component). Returns U (n, 3*ncolor)."""
    color = distance2_coloring(neighbor_graph(X_bohr, r_c))
    N = len(color)
    cols = []
    for c in range(color.max() + 1):
        atoms = np.where(color == c)[0]
        for a in range(3):
            u = np.zeros(3 * N)
            u[3 * atoms + a] = 1.0
            cols.append(u / np.linalg.norm(u))
    return np.array(cols).T


def random_probes(n, m, seed=0):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, m)))
    return Q


def simulate(H, U, sigma_g, h=0.005, seed=1):
    """y = H u + noise of double-sided finite differences with gradient noise sigma_g (Eh/bohr)."""
    Y = H @ U
    if sigma_g > 0:
        Y = Y + np.random.default_rng(seed).standard_normal(Y.shape) * sigma_g / (np.sqrt(2.0) * h)
    return Y


class LocalPattern:
    """Unknowns = upper-triangle coordinate entries of atom pairs within r_c."""

    def __init__(self, X_bohr, r_c):
        A = neighbor_graph(X_bohr, r_c)
        N = len(A)
        n = 3 * N
        Mc = np.kron(A, np.ones((3, 3), bool))
        r, c = np.nonzero(np.triu(Mc))
        self.n, self.r, self.c = n, r, c
        self.offdiag = r != c
        self.nunk = len(r)

    def to_sparse(self, h):
        H = sp.coo_matrix((h, (self.r, self.c)), shape=(self.n, self.n))
        Ho = sp.coo_matrix((h[self.offdiag], (self.c[self.offdiag], self.r[self.offdiag])), shape=(self.n, self.n))
        return (H + Ho).tocsr()

    def from_dense_grad(self, G):
        """Adjoint of to_sparse: d/dh of <G, H(h)>."""
        g = G[self.r, self.c].copy()
        g[self.offdiag] += G[self.c[self.offdiag], self.r[self.offdiag]]
        return g


def fit_local(pattern, U, Y, damp=0.0, iter_lim=2000, tol=1e-12):
    """min_h || H(h) U - Y ||_F by matrix-free LSQR."""
    n, m = U.shape

    def mv(h):
        return np.asarray(pattern.to_sparse(h) @ U).ravel()

    def rmv(r):
        return pattern.from_dense_grad(r.reshape(n, m) @ U.T)

    op = LinearOperator((n * m, pattern.nunk), matvec=mv, rmatvec=rmv, dtype=float)
    sol = lsqr(op, Y.ravel(), damp=damp, atol=tol, btol=tol, iter_lim=iter_lim)
    return pattern.to_sparse(sol[0]).toarray(), sol[2]


def lowrank_correction(H0, U, Y, k, n_iter=20):
    """O1NumHess-style: H <- sym(H + (Y - H U) U^+), truncated to H0 + rank-k (symmetric)."""
    if k == 0:
        return H0
    Upinv = np.linalg.pinv(U)
    L = np.zeros_like(H0)
    for _ in range(n_iter):
        Hc = H0 + L
        L = L + (Y - Hc @ U) @ Upinv
        L = 0.5 * (L + L.T)
        lam, V = np.linalg.eigh(L)
        idx = np.argsort(-np.abs(lam))[:k]
        L = (V[:, idx] * lam[idx]) @ V[:, idx].T
    return H0 + L


def recover(X_bohr, U, Y, r_c, k=0, H_base=None):
    """Full pipeline. If H_base is given, recover Delta = H - H_base and add it back."""
    Yd = Y if H_base is None else Y - H_base @ U
    pat = LocalPattern(X_bohr, r_c)
    Hloc, iters = fit_local(pat, U, Yd)
    Hd = lowrank_correction(Hloc, U, Yd, k)
    return (Hd if H_base is None else H_base + Hd), dict(nunk=pat.nunk, lsqr_iters=iters)
