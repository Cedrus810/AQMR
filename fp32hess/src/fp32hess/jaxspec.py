"""Stage B, jax backend (DESIGN 4.2): same deflated block LOBPCG on device.

Plain-python iteration loop (one A-application per step on GPU, XLA-batched GEMMs
inside the HODLR matvec) -- the per-iteration launch overhead it exposes is itself
one of the stage-B benchmark questions, not a defect to hide here.
FP64 needs jax_enable_x64; set via enable_x64() before building arrays.
"""
import numpy as np
import jax
import jax.numpy as jnp

from .vib import AMU2ME, tr_basis


def enable_x64(on=True):
    jax.config.update("jax_enable_x64", on)


class JaxHODLR:
    """Device-side copy of a numpy HODLR (factors cast to dtype on the device)."""

    def __init__(self, h, dtype):
        self.n = h.n
        self.leaves = [(lf.dofs(), jnp.asarray(h.leaf_blocks[id(lf)], dtype)) for lf in h._leaves]
        self.nodes = [(nd.left.dofs(), nd.right.dofs(), jnp.asarray(h.factors[id(nd)][0], dtype),
                       jnp.asarray(h.factors[id(nd)][1], dtype)) for nd in h._nodes]
        self.p = jnp.asarray(h.p)

    def matvec(self, x):
        xp = x[self.p]
        yp = jnp.zeros_like(xp)
        for s, b in self.leaves:
            yp = yp.at[s].add(b @ xp[s])
        for a, b, US, V in self.nodes:
            yp = yp.at[a].add(US @ (V.T @ xp[b]))
            yp = yp.at[b].add(V @ (US.T @ xp[a]))
        y = jnp.zeros_like(yp)
        return y.at[self.p].set(yp)


def from_hodlr(h, X, masses, dtype):
    """(A_fn, d, Q, n) for the projected mass-weighted operator P D P, all in dtype."""
    jh = JaxHODLR(h, dtype)
    w = jnp.asarray(1.0 / np.sqrt(np.repeat(np.asarray(masses, float) * AMU2ME, 3)), dtype)
    Q = jnp.asarray(tr_basis(X, masses), dtype)

    def A(x):
        wc = w[:, None] if x.ndim > 1 else w  # jax does not rank-promote (n,) against (n,m)
        y = wc * jh.matvec(wc * x)
        return y - Q @ (Q.T @ y)

    d = np.maximum((np.asarray(w) ** 2) * h.diagonal(), 1e-300)
    return A, jnp.asarray(d, dtype), Q, jh.n


def _defl_qr(X, Q):
    X = X - Q @ (Q.T @ X)
    Qr, _ = jnp.linalg.qr(X)
    return Qr


def solve_low(A, d, Q, n, k, m=None, dtype=jnp.float32, seed=0, maxiter=300, tol=1e-6):
    """Lowest-k eigenpairs of the deflated operator by block LOBPCG ([X, R, P] + Rayleigh-Ritz).

    tol is on the residual norm relative to the block's max |Rayleigh value| (the
    achievable floor scales with eps*||D||_2, not with the tiny low eigenvalues).
    Rank-deficient [X, R, P] stacks are not column-pruned (m is small); QR noise
    columns only cost a few extra dimensions in the RR solve.
    """
    m = max(m or 0, k)
    rng = np.random.default_rng(seed)
    X = _defl_qr(jnp.asarray(rng.standard_normal((n, m)), dtype), Q)
    P = jnp.zeros((n, m), dtype)
    state = {"cols": 0}

    def A_(x):
        state["cols"] += x.shape[1]
        return A(x)

    lam, scale = None, None
    for it in range(maxiter):
        AX = A_(X)
        G = (X.T @ AX + (X.T @ AX).T) / 2
        lam = jnp.diag(G)
        R = AX - X * lam[None, :]
        rn = jnp.linalg.norm(R, axis=0)
        # threshold on the operator scale (running max |Ritz value|), not on the tiny low eigenvalues:
        # eps*||D||_2 is the floor any precision can reach
        if scale is not None and bool((rn <= tol * scale).all()):
            break
        Z = R / d[:, None] if d is not None else R  # d is per-dof (jax does not rank-promote (n,) vs (n,m))
        Z = Z - Q @ (Q.T @ Z)
        S = _defl_qr(jnp.concatenate([X, Z, P], axis=1), Q)
        AS = A_(S)
        Hh = (S.T @ AS + (S.T @ AS).T) / 2
        theta, W = jnp.linalg.eigh(Hh)
        scale = jnp.maximum(jnp.abs(theta).max(), 1e-300)
        Y = S @ W
        X, P = Y[:, :m], Y[:, m:2 * m]
    AX = A_(X)
    lam = jnp.diag((X.T @ AX + (X.T @ AX).T) / 2)
    R = AX - X * lam[None, :]
    resid = jnp.linalg.norm(R, axis=0)
    order = jnp.argsort(lam)
    lam, X = lam[order][:k], X[:, order][:, :k]
    return (np.asarray(lam), np.asarray(X),
            dict(n_iter=it + 1, n_cols=state["cols"], resid_max=float(np.asarray(resid).max())))
