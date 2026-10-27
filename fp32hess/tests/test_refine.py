"""Stage D correctness (DESIGN 5.3): certificate bounds, random check, subspace refinement."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import h5py
import numpy as np
from fp32hess import refine, spec
from fp32hess.hodlr import HODLR
from fp32hess.vib import HARTREE2CM, vib_analysis

REF = os.path.join(os.path.dirname(__file__), "..", "data", "ref")


def _load(name):
    with h5py.File(os.path.join(REF, name), "r") as f:
        H = f["hessian"][()]
        return 0.5 * (H + H.T), f["coords_bohr"][()], f["masses_amu"][()]


def _lam_of_nu(nu):
    return np.sign(nu) * (np.asarray(nu, float) / HARTREE2CM) ** 2


def _setup(name="alkane_C16H34_L0.h5", eps=1e-4):
    H, X, m = _load(name)
    Hapx = HODLR(H, X, eps * np.linalg.norm(H, 2)).to_dense()
    nu_a, C, _ = vib_analysis(Hapx, X, m)
    lam, true_op = _lam_of_nu(nu_a), spec.ProjectedOp(lambda x: H @ x, H.shape[0], X, m, diagonal=np.diag(H))
    apx_op = spec.ProjectedOp(lambda x: Hapx @ x, H.shape[0], X, m, diagonal=np.diag(Hapx))
    return H, Hapx, X, m, lam, C, true_op, apx_op


def test_residual_bound_covers_actual_errors():
    H, Hapx, X, m, lam, C, true_op, apx_op = _setup()
    nu_ref = vib_analysis(H, X, m)[0]
    ct = refine.certify(true_op.apply, lam, C, nu_ref)
    ok = np.isfinite(ct["dnu_bound"])
    # Kato: dist(lam, spec(D)) <= ||r||; matched-by-order dnu can only exceed it on crossed pairs
    assert np.mean(np.abs(ct["dnu"][ok]) <= 1.2 * ct["dnu_bound"][ok]) > 0.85


def test_random_check_matches_rel_err():
    H, Hapx, X, m, lam, C, true_op, apx_op = _setup()
    rc = refine.random_check(true_op.apply, apx_op.apply, H.shape[0], n_dir=8, seed=4)
    rel = np.linalg.norm(H - Hapx, 2) / np.linalg.norm(H, 2)
    assert 0.2 * rel < rc["mean"] < 5 * rel, (rc, rel)


def test_subspace_refine_reduces_flagged_errors():
    H, Hapx, X, m, lam, C, true_op, apx_op = _setup()
    nu_ref = vib_analysis(H, X, m)[0]
    ct = refine.certify(true_op.apply, lam, C, nu_ref)
    dnu0 = np.abs(ct["dnu"][:8]).max()
    flagged = np.zeros(len(lam), bool)
    flagged[:8] = True  # the lowest block, where stage A shows the largest errors
    lam2, C2, st = refine.subspace_refine(true_op.apply, lam, C, flagged)
    ct2 = refine.certify(true_op.apply, lam2, C2, nu_ref)
    dnu1 = np.abs(ct2["dnu"][:8]).max()
    assert dnu1 < 0.2 * dnu0, (dnu0, dnu1)
    assert st["extra_hvp"] == 16  # 8 eigvecs + 8 residual directions
