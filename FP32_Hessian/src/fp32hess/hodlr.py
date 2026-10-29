"""Symmetric HODLR compression of a dense Hessian (oracle compression, Stage A).

Each internal tree node stores its off-diagonal block H[left, right] ~= U V^T,
truncated at sigma > tol (absolute). The lower block is the transpose, so the
reconstruction is exactly symmetric. Leaves keep dense diagonal blocks.
Truncation error: at one tree level the dropped parts are disjoint block pairs,
so their 2-norm is <= tol; over L levels ||H - H_hodlr||_2 <= L * tol.
"""
import numpy as np

from .tree import bisect, dof_perm, internal_nodes, leaves


class HODLR:
    def __init__(self, H, X, tol, leaf_size=8):
        """H: (3N,3N) in original atom-xyz order; X: (N,3) coordinates; tol: absolute SVD cutoff."""
        H = 0.5 * (H + H.T)
        self.n = H.shape[0]
        self.perm_atoms, self.root = bisect(X, leaf_size)
        self.p = dof_perm(self.perm_atoms)
        Hp = H[np.ix_(self.p, self.p)]
        self.tol = tol
        self.leaf_blocks = {}
        for lf in leaves(self.root):
            s = lf.dofs()
            self.leaf_blocks[id(lf)] = Hp[s, s].copy()
        self.factors = {}  # id(node) -> (U*sigma, V, rank, sigma_all)
        for nd in internal_nodes(self.root):
            B = Hp[nd.left.dofs(), nd.right.dofs()]
            U, s, Vt = np.linalg.svd(B, full_matrices=False)
            r = int((s > tol).sum())
            self.factors[id(nd)] = (U[:, :r] * s[:r], Vt[:r].T.copy(), r, s)
        self._nodes = internal_nodes(self.root)
        self._leaves = leaves(self.root)

    def ranks_by_level(self):
        out = {}
        for nd in self._nodes:
            out.setdefault(nd.level, []).append(self.factors[id(nd)][2])
        return dict(sorted(out.items()))

    def diagonal(self):
        """Exact diagonal of the reconstruction: off-diagonal node blocks never touch it."""
        dp = np.zeros(self.n)
        for lf in self._leaves:
            s = lf.dofs()
            dp[s] = np.diag(self.leaf_blocks[id(lf)])
        d = np.empty_like(dp)
        d[self.p] = dp
        return d

    def cast(self, dtype):
        """Shallow copy with leaf blocks and factors cast to dtype (e.g. float32 for stage B)."""
        h = object.__new__(HODLR)
        h.n, h.tol, h.p, h.perm_atoms, h.root = self.n, self.tol, self.p, self.perm_atoms, self.root
        h.leaf_blocks = {k: b.astype(dtype) for k, b in self.leaf_blocks.items()}
        h.factors = {k: (us.astype(dtype), v.astype(dtype), r, s) for k, (us, v, r, s) in self.factors.items()}
        h._nodes, h._leaves = self._nodes, self._leaves
        return h

    def storage(self):
        """Number of stored floats (leaf blocks + U,V factors)."""
        s = sum(b.size for b in self.leaf_blocks.values())
        s += sum(US.size + V.size for US, V, _, _ in self.factors.values())
        return s

    def to_dense(self):
        """Reconstruct in the ORIGINAL ordering."""
        Hp = np.zeros((self.n, self.n))
        for lf in self._leaves:
            s = lf.dofs()
            Hp[s, s] = self.leaf_blocks[id(lf)]
        for nd in self._nodes:
            US, V, _, _ = self.factors[id(nd)]
            a, b = nd.left.dofs(), nd.right.dofs()
            Hp[a, b] = US @ V.T
            Hp[b, a] = Hp[a, b].T
        H = np.empty_like(Hp)
        H[np.ix_(self.p, self.p)] = Hp
        return H

    def matvec(self, x):
        """y = H_hodlr x, x in the original ordering; x may be (n,) or (n,k)."""
        xp = x[self.p]
        yp = np.zeros_like(xp, dtype=np.result_type(xp, float))
        for lf in self._leaves:
            s = lf.dofs()
            yp[s] += self.leaf_blocks[id(lf)] @ xp[s]
        for nd in self._nodes:
            US, V, _, _ = self.factors[id(nd)]
            a, b = nd.left.dofs(), nd.right.dofs()
            yp[a] += US @ (V.T @ xp[b])
            yp[b] += V @ (US.T @ xp[a])
        y = np.empty_like(yp)
        y[self.p] = yp
        return y
