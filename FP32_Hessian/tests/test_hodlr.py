"""HODLR primitives used by stage B: exact diagonal, matvec, fp32 cast."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import h5py
import numpy as np
from fp32hess.hodlr import HODLR

REF = os.path.join(os.path.dirname(__file__), "..", "data", "ref")


def _load(name):
    with h5py.File(os.path.join(REF, name), "r") as f:
        H = f["hessian"][()]
        return 0.5 * (H + H.T), f["coords_bohr"][()], f["masses_amu"][()]


def test_diagonal_and_matvec():
    H, X, m = _load("alkane_C8H18_L0.h5")
    h = HODLR(H, X, 1e-4 * np.linalg.norm(H, 2))
    assert np.allclose(h.diagonal(), np.diag(h.to_dense()), atol=1e-12)
    R = np.random.default_rng(0).standard_normal((h.n, 3))
    assert np.allclose(h.matvec(R), h.to_dense() @ R, atol=1e-10)


def test_cast_fp32():
    H, X, m = _load("alkane_C8H18_L0.h5")
    h = HODLR(H, X, 1e-4 * np.linalg.norm(H, 2))
    h32 = h.cast(np.float32)
    assert h32.leaf_blocks and all(b.dtype == np.float32 for b in h32.leaf_blocks.values())
    v = np.random.default_rng(1).standard_normal(h.n).astype(np.float32)
    err = np.linalg.norm(h32.matvec(v).astype(np.float64) - h.to_dense() @ v.astype(np.float64))
    assert err / np.linalg.norm(h.to_dense() @ v.astype(np.float64)) < 1e-4
