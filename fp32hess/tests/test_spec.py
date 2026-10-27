"""Stage B correctness (DESIGN 4.3): ProjectedOp vs dense PDP, LOBPCG vs eigh, jax vs numpy."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import h5py
import numpy as np
from fp32hess import spec
from fp32hess.hodlr import HODLR
from fp32hess.vib import mass_weight, tr_basis, vib_analysis

REF = os.path.join(os.path.dirname(__file__), "..", "data", "ref")


def _load(name):
    with h5py.File(os.path.join(REF, name), "r") as f:
        H = f["hessian"][()]
        return 0.5 * (H + H.T), f["coords_bohr"][()], f["masses_amu"][()]


def _dense_pdp(H, X, m):
    D = mass_weight(H, m)
    Q = tr_basis(X, m)
    P = np.eye(H.shape[0]) - Q @ Q.T
    return P @ D @ P


def test_projected_op_matches_dense():
    H, X, m = _load("alkane_C8H18_L0.h5")
    h = HODLR(H, X, 1e-4 * np.linalg.norm(H, 2))
    op = spec.from_hodlr(h, X, m)
    A = _dense_pdp(h.to_dense(), X, m)
    V = np.random.default_rng(2).standard_normal((op.n, 4))
    assert np.allclose(op.apply(V, count=False), A @ V, atol=1e-10)


def test_lobpcg_low_spectrum():
    H, X, m = _load("alkane_C8H18_L0.h5")
    h = HODLR(H, X, 1e-5 * np.linalg.norm(H, 2))
    lam, C, st = spec.solve_low(spec.from_hodlr(h, X, m), 8, maxiter=400)
    c = spec.freq_compare(lam, vib_analysis(H, X, m)[0], 8)
    assert c["max_abs_dnu"] < 0.5, (c, st)  # full HODLR at 1e-5 gives 0.14 cm-1 (stage A table)
    assert c["sign_mismatch"] == 0


def test_lobpcg_fp32():
    H, X, m = _load("alkane_C8H18_L0.h5")
    h = HODLR(H, X, 1e-5 * np.linalg.norm(H, 2))
    op = spec.from_hodlr(h.cast(np.float32), X, m)
    lam, C, st = spec.solve_low(op, 8, maxiter=400)
    c = spec.freq_compare(lam.astype(np.float64), vib_analysis(H, X, m)[0], 8)
    assert c["max_abs_dnu"] < 1.0, (c, st)  # solver-side fp32 alone is far below cm-1 level here


def test_jax_matches_numpy():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")  # gateway has no GPU; jax's CUDA plugin raises if probed
    from fp32hess import jaxspec
    jaxspec.enable_x64()
    rng = np.random.default_rng(3)
    A = rng.standard_normal((60, 60))
    A = (A + A.T) / 2 + np.diag(np.linspace(0.1, 5.0, 60))  # SPD-ish, distinct spectrum
    import jax.numpy as jnp
    Aj, dj = jnp.asarray(A), jnp.ones(60)
    Q0 = jnp.zeros((60, 0))
    lam, C, st = jaxspec.solve_low(lambda x: Aj @ x, dj, Q0, 60, 5, m=8, dtype=jnp.float64, maxiter=200)
    ref = np.linalg.eigvalsh(A)[:5]
    assert np.allclose(lam, ref, atol=1e-8), (lam, ref)
