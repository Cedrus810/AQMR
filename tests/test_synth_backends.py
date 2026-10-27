"""B0: synthetic injection catalogue — the estimator validation ground."""

import numpy as np
import pytest

from aqmr.backends import SyntheticBackend, call_key
from aqmr.config import P_FAST, P_REF
from aqmr.synth import (InjectionSpec, QuadraticModel, QuarticModel,
                        SyntheticGroundTruth, chain_hessian,
                        delocalized_hessian, random_hessian)


def _truth(model, inj=None, n_dof=18):
    return SyntheticGroundTruth(model, InjectionSpec(by_mode=inj or {}))


def _backend(model, inj=None, n_dof=18):
    return SyntheticBackend(_truth(model, inj), n_dof)


def _unit(n, i, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n)
    return v / np.linalg.norm(v)


def test_hessian_models_symmetric_psd():
    for H in (chain_hessian(8), delocalized_hessian(8), random_hessian(8)):
        assert np.allclose(H, H.T)
        assert np.linalg.eigvalsh(H).min() >= -1e-12


def test_quadratic_model_responses_exact():
    H = chain_hessian(6)
    b = _backend(QuadraticModel(H))
    v = _unit(18, 1)
    for h in (1e-2, 1e-3, 1e-4):
        gp = b.gradient(v, h, +1, P_FAST).gradient
        gm = b.gradient(v, h, -1, P_FAST).gradient
        y = (gp - gm) / (2 * h)
        assert np.allclose(y, H @ v, atol=1e-10)


def test_quartic_truncation_scales_h_squared():
    H = chain_hessian(6)
    k4 = 50.0
    b = _backend(QuarticModel(H, quartic=k4))
    v = _unit(18, 2)
    errs = []
    for h in (1e-2, 5e-3, 2.5e-3):
        gp = b.gradient(v, h, +1, P_FAST).gradient
        gm = b.gradient(v, h, -1, P_FAST).gradient
        errs.append(np.linalg.norm((gp - gm) / (2 * h) - H @ v))
    ratios = errs[0] / errs[1], errs[1] / errs[2]
    assert all(r == pytest.approx(4.0, rel=0.01) for r in ratios)
    # exact analytic value k4 h^2 |v^3|
    assert errs[0] == pytest.approx(k4 * 1e-4 * np.linalg.norm(v ** 3),
                                    rel=1e-10)


def test_equal_bias_invisible_in_double_sided():
    H = chain_hessian(6)
    bias = np.full(18, 0.01)
    b = _backend(QuadraticModel(H), {"p_fast": {"equal_bias": bias}})
    v = _unit(18, 3)
    h = 1e-3
    gp = b.gradient(v, h, +1, P_FAST).gradient
    gm = b.gradient(v, h, -1, P_FAST).gradient
    assert np.linalg.norm((gp - gm) / (2 * h) - H @ v) < 1e-12


def test_opposite_bias_grows_like_1_over_h():
    H = chain_hessian(6)
    bvec = np.full(18, 1e-6)
    b = _backend(QuadraticModel(H), {"p_fast": {"opposite_bias": bvec}})
    v = _unit(18, 4)
    e1 = e2 = None
    for h, slot in ((1e-3, "a"), (5e-4, "b")):
        gp = b.gradient(v, h, +1, P_FAST).gradient
        gm = b.gradient(v, h, -1, P_FAST).gradient
        err = np.linalg.norm((gp - gm) / (2 * h) - H @ v)
        if slot == "a":
            e1 = err
        else:
            e2 = err
    assert e1 == pytest.approx(np.linalg.norm(bvec) / 1e-3, rel=1e-9)
    # 1/h growth: halving h doubles the error
    assert e2 / e1 == pytest.approx(2.0, rel=1e-9)


def test_grid_like_bias_is_h_independent():
    H = chain_hessian(6)
    s = np.full(18, 1e-4)
    b = _backend(QuadraticModel(H), {"p_fast": {"grid_like": s}})
    v = _unit(18, 5)
    errs = []
    for h in (1e-2, 1e-3, 1e-4):
        gp = b.gradient(v, h, +1, P_FAST).gradient
        gm = b.gradient(v, h, -1, P_FAST).gradient
        errs.append(np.linalg.norm((gp - gm) / (2 * h) - H @ v))
    # constant shift, exactly |s| (independent of h) — the C1 signature
    for e in errs:
        assert e == pytest.approx(np.linalg.norm(s), rel=1e-9)
    assert errs[0] == pytest.approx(errs[2], rel=1e-9)


def test_reference_mode_stays_exact():
    H = chain_hessian(6)
    s = np.full(18, 1e-4)
    b = _backend(QuadraticModel(H), {"p_fast": {"grid_like": s}})
    v = _unit(18, 6)
    h = 1e-3
    gp = b.gradient(v, h, +1, P_REF).gradient
    gm = b.gradient(v, h, -1, P_REF).gradient
    assert np.allclose((gp - gm) / (2 * h), H @ v, atol=1e-12)


def test_occ_flip_only_on_plus_side():
    H = chain_hessian(6)
    b = _backend(QuadraticModel(H), {"p_fast": {"occ_flip": True}})
    v = _unit(18, 7)
    sp = b.gradient(v, 1e-3, +1, P_FAST).state.occupations
    sm = b.gradient(v, 1e-3, -1, P_FAST).state.occupations
    assert sp != sm


def test_deterministic_replay():
    H = random_hessian(6, seed=11)
    b1 = _backend(QuadraticModel(H), {"p_fast": {"sigma_grad": 1e-7}})
    b2 = _backend(QuadraticModel(H), {"p_fast": {"sigma_grad": 1e-7}})
    v = _unit(18, 8)
    g1 = b1.gradient(v, 1e-3, +1, P_FAST).gradient
    g2 = b2.gradient(v, 1e-3, +1, P_FAST).gradient
    assert np.array_equal(g1, g2)
    # different counters -> different noise draws
    g3 = b1.gradient(v, 1e-3, +1, P_FAST).gradient  # new counter
    g4 = b2.gradient(v, 1e-3, +1, P_FAST).gradient
    assert np.array_equal(g3, g4)


def test_call_key_stability():
    v = _unit(9, 0)
    k1 = call_key(v, 1e-3, +1, "p_fast")
    # the same direction re-normalised (what the driver does) keeps its key;
    # rounding is a quantisation, not a tolerance, so only bit-level noise
    # is expected to be absorbed
    k2 = call_key(v / np.linalg.norm(v), 1e-3, +1, "p_fast")
    k3 = call_key(v, 1e-3, -1, "p_fast")
    assert k1 == k2
    assert k1 != k3
