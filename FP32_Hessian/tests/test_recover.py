"""Stage C0 correctness (DESIGN 2.5): exact recovery of a strictly local Hessian from coloring probes."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import h5py
import numpy as np
from fp32hess import recover as rc
from fp32hess.vib import vib_analysis

REF = os.path.join(os.path.dirname(__file__), "..", "data", "ref")


def _load(name):
    with h5py.File(os.path.join(REF, name), "r") as f:
        H = f["hessian"][()]
        return 0.5 * (H + H.T), f["coords_bohr"][()], f["masses_amu"][()]


def test_adjoint_dot():
    _, X, _ = _load("alkane_C8H18_L0.h5")
    pat = rc.LocalPattern(X, 4.0)
    rng = np.random.default_rng(0)
    h = rng.standard_normal(pat.nunk); G = rng.standard_normal((pat.n, pat.n))
    lhs = np.sum(pat.to_sparse(h).toarray() * G)
    assert abs(lhs - h @ pat.from_dense_grad(G)) < 1e-9 * abs(lhs)


def test_exact_recovery_of_masked_hessian():
    for name, r_c in [("alkane_C16H34_L0.h5", 5.0), ("polyene_C16H18_L0.h5", 4.0)]:
        H, X, m = _load(name)
        A = rc.neighbor_graph(X, r_c)
        Hm = H * np.kron(A, np.ones((3, 3)))
        U = rc.coloring_probes(X, r_c)
        Hr, info = rc.recover(X, U, rc.simulate(Hm, U, 0.0), r_c)
        err = np.abs(Hr - Hm).max() / np.abs(Hm).max()
        nu_r = vib_analysis(Hm, X, m)[0]; nu_a = vib_analysis(Hr, X, m)[0]
        print(name, "m =", U.shape[1], "n =", U.shape[0], "rel err", err, "max dnu", np.abs(nu_a - nu_r).max())
        assert err < 1e-8
        assert np.abs(nu_a - nu_r).max() < 1e-4
