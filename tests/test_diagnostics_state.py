"""B0: estimators and classification against the injection catalogue."""

import numpy as np
import pytest

from aqmr.config import P_FAST, P_REF, DiagnosticsThresholds
from aqmr.backends import StateSnapshot, SyntheticBackend
from aqmr.diagnostics import (attach_config_diff, build_diagnostics,
                              classify, classify_slope,
                              config_difference, slope_fit,
                              truncation_estimate, symmetry_value)
from aqmr.response import ResponseDriver
from aqmr.state import (lightweight_check, occupation_pattern,
                        occ_occ_overlap, same_branch_full)
from aqmr.synth import (InjectionSpec, QuadraticModel, QuarticModel,
                        SyntheticGroundTruth, chain_hessian)

THR = DiagnosticsThresholds()


def _driver(model, inj=None, n_dof=18, **kw):
    truth = SyntheticGroundTruth(model, InjectionSpec(by_mode=inj or {}))
    return ResponseDriver(SyntheticBackend(truth, n_dof), **kw)


def _unit(n, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n)
    return v / np.linalg.norm(v)


def _scan(driver, v, mode, hs):
    return [driver.response(v, h, mode, phase="diagnostic") for h in hs]


# ----------------------------------------------------------------- slope math


@pytest.mark.parametrize("power,regime", [(2.0, "truncate"), (1.0, "unknown"),
                                          (-1.0, "random"), (0.0, "systematic")])
def test_slope_classification(power, regime):
    hs = [1e-2, 5e-3, 1e-3, 5e-4]
    errs = [h ** power * 3e-2 for h in hs]
    slope, reg = slope_fit(hs, errs)
    assert slope == pytest.approx(power, abs=0.05)
    assert reg == regime


def test_truncation_estimator_recovers_leading_term():
    hs = (1e-2, 5e-3)
    H = chain_hessian(6)
    d = _driver(QuarticModel(H, quartic=50.0))
    v = _unit(18, 1)
    scan = _scan(d, v, P_REF, hs)
    t = truncation_estimate(scan[0].y, scan[1].y)
    exact_c_h2 = 50.0 * (1e-2 ** 2 - 5e-3 ** 2) * np.linalg.norm(v ** 3)
    assert t == pytest.approx(4.0 / 3.0 * exact_c_h2, rel=1e-6)


# ---------------------------------------------------- classify on injections


def test_classify_truncate():
    # both modes exact: pure O(h^2) truncation dominates
    H = chain_hessian(6)
    d = _driver(QuarticModel(H, quartic=50.0))
    v = _unit(18, 2)
    dd = build_diagnostics(v, "p_fast",
                           _scan(d, v, P_FAST, (1e-2, 5e-3, 2.5e-3)),
                           ref_response=H @ v)
    dd.config_diff = config_difference(
        d.response(v, 1e-2, P_REF).y, dd.h_scan[0].y)
    classify(dd, THR, in_target_subspace=True)
    assert dd.label == "TRUNCATE"
    assert dd.regime == "truncate"


def test_classify_config_systematic():
    # grid-like bias at p_fast only: h-independent response shift
    H = chain_hessian(6)
    d = _driver(QuadraticModel(H),
                {"p_fast": {"grid_like": np.full(18, 1e-3)}})
    v = _unit(18, 3)
    dd = build_diagnostics(v, "p_fast",
                           _scan(d, v, P_FAST, (1e-2, 5e-3, 1e-3)),
                           ref_response=d.response(v, 1e-2, P_REF).y)
    attach_config_diff(dd, dd.h_scan[0].y)
    classify(dd, THR, in_target_subspace=True)
    assert dd.label == "CONFIG"
    assert dd.regime == "systematic"


def test_classify_stable():
    H = chain_hessian(6)
    d = _driver(QuadraticModel(H))
    v = _unit(18, 4)
    dd = build_diagnostics(v, "p_fast", _scan(d, v, P_FAST, (1e-2, 5e-3)),
                           ref_response=d.response(v, 1e-2, P_REF).y)
    attach_config_diff(dd, dd.h_scan[0].y)
    classify(dd, THR, in_target_subspace=True)
    assert dd.label == "STABLE"


def test_classify_branch_suspect_wins():
    H = chain_hessian(6)
    d = _driver(QuadraticModel(H), {"p_fast": {"grid_like": np.full(18, 1e-3)}})
    v = _unit(18, 5)
    dd = build_diagnostics(v, "p_fast", _scan(d, v, P_FAST, (1e-2, 5e-3)),
                           ref_response=d.response(v, 1e-2, P_REF).y,
                           state_ok=False)
    classify(dd, THR, in_target_subspace=True)
    assert dd.label == "BRANCH_SUSPECT"


def test_lightweight_state_check_catches_occ_flip():
    H = chain_hessian(6)
    d = _driver(QuadraticModel(H), {"p_fast": {"occ_flip": True}})
    r = d.response(_unit(18, 6), 1e-3, P_FAST)
    ok, ev = lightweight_check([p.state for p in r.points.values()], THR)
    assert ok is False and ev["pattern_consistent"] is False


def test_symmetry_signatures():
    H = chain_hessian(6)
    # grid-like (+-b*h, odd in the sign) cancels in g+ + g-: invisible
    d = _driver(QuadraticModel(H),
                {"p_fast": {"grid_like": np.full(18, 5e-3)}})
    v = _unit(18, 7)
    for h in (1e-2, 1e-3):
        r = d.response(v, h, P_FAST)
        g0 = np.zeros(18)   # exact at the reference geometry
        assert symmetry_value(r.points[+1].gradient, r.points[-1].gradient,
                              g0, h) == pytest.approx(0.0, abs=1e-9)
    # plus-bias: s(h) = |b|/h^2, so s(1e-2)/s(1e-3) = 1e-2
    d2 = _driver(QuadraticModel(H),
                 {"p_fast": {"plus_bias": np.full(18, 1e-6)}})
    vals = []
    for h in (1e-2, 1e-3):
        r = d2.response(v, h, P_FAST)
        vals.append(symmetry_value(r.points[+1].gradient,
                                   r.points[-1].gradient, np.zeros(18), h))
    assert vals[0] / vals[1] == pytest.approx(0.01, rel=0.01)


# --------------------------------------------------------------------- state


def test_occupation_pattern():
    assert occupation_pattern((2.0, 2.0, 2.0)) == (3, 0)
    assert occupation_pattern((2.0, 2.0, 1.0)) == (2, 1)
    assert occupation_pattern((1.0, 1.0)) == (0, 2)


def test_occ_occ_overlap_identity_and_perturbation():
    rng = np.random.default_rng(0)
    n, k = 12, 4
    S = np.eye(n)
    Q, _ = np.linalg.qr(rng.standard_normal((n, k)))
    assert occ_occ_overlap(Q, Q, S).min() == pytest.approx(1.0)
    Q2, _ = np.linalg.qr(np.column_stack([Q[:, :3],
                                          rng.standard_normal(n)]))
    assert occ_occ_overlap(Q, Q2, S).min() < 0.999


def test_same_branch_full():
    a = StateSnapshot(energy=-76.0, converged=True, occupations=(2.0,) * 5)
    b = StateSnapshot(energy=-76.0 + 1e-9, converged=True, occupations=(2.0,) * 5)
    ok, ev = same_branch_full(a, b, THR)
    assert ok and ev["d_energy"] < THR.energy_pair_tol
    c = StateSnapshot(energy=-76.0 + 1e-3, converged=True, occupations=(2.0,) * 5)
    ok, _ = same_branch_full(c, b, THR)
    assert not ok
