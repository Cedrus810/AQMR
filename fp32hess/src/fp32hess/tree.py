"""Atom-wise recursive coordinate bisection (cluster tree for HODLR).

Atoms are split at the median of their projection on the principal axis of the
node's point cloud, until a node holds <= leaf_size atoms. The 3 Cartesian
components of an atom are never separated.
"""
import numpy as np


class Node:
    __slots__ = ("start", "stop", "level", "left", "right")

    def __init__(self, start, stop, level):
        self.start, self.stop, self.level = start, stop, level
        self.left = self.right = None

    @property
    def is_leaf(self):
        return self.left is None

    def dofs(self):
        """Coordinate (3 per atom) slice in the permuted ordering."""
        return slice(3 * self.start, 3 * self.stop)


def bisect(X, leaf_size=8):
    """Return (perm, root). perm[k] = original atom index at permuted position k."""
    X = np.asarray(X, float)
    perm = np.arange(len(X))

    def split(start, stop, level):
        node = Node(start, stop, level)
        if stop - start <= leaf_size:
            return node
        idx = perm[start:stop]
        P = X[idx] - X[idx].mean(0)
        axis = np.linalg.svd(P, full_matrices=False)[2][0]
        order = np.argsort(P @ axis, kind="stable")
        perm[start:stop] = idx[order]
        mid = start + (stop - start) // 2
        node.left = split(start, mid, level + 1)
        node.right = split(mid, stop, level + 1)
        return node

    root = split(0, len(X), 0)
    return perm, root


def internal_nodes(root):
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        if not n.is_leaf:
            out.append(n)
            stack += [n.right, n.left]
    return out


def leaves(root):
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        if n.is_leaf:
            out.append(n)
        else:
            stack += [n.right, n.left]
    return out


def dof_perm(perm):
    """Atom permutation -> coordinate permutation (atom-major xyz ordering)."""
    return (3 * np.asarray(perm)[:, None] + np.arange(3)).ravel()
