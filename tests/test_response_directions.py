"""Response driver: differencing schemes, caching, JSONL logging, replay."""

import json

import numpy as np
import pytest

from aqmr.backends import ReplayBackend, SyntheticBackend
from aqmr.config import P_FAST, P_REF
from aqmr.metrics import CostLedger
from aqmr.response import ResponseDriver
from aqmr.synth import (InjectionSpec, QuadraticModel, QuarticModel,
                        SyntheticGroundTruth, chain_hessian)
from aqmr.directions import (Direction, DirectionSet, breathing,
                             cartesian_directions, random_directions,
                             rigid_directions, subspace_directions)
from aqmr.systems import synthetic_geometry


def _driver(model, inj=None, log=None, ledger=None, n_dof=18):
    truth = SyntheticGroundTruth(model, InjectionSpec(by_mode=inj or {}))
    return ResponseDriver(SyntheticBackend(truth, n_dof), log, ledger)


def _unit(n, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n)
    return v / np.linalg.norm(v)


# ------------------------------------------------------------------ responses


def test_double_sided_exact_for_quadratic():
    H = chain_hessian(6)
    d = _driver(QuadraticModel(H))
    v = _unit(18, 1)
    r = d.response(v, 1e-3, P_FAST)
    assert np.allclose(r.y, H @ v, atol=1e-10)
    assert set(r.points) == {+1, -1}


class _CubicModel(QuadraticModel):
    """E = 0.5 x^T H x + c/3 sum x^3 -> g = H x + c x^2 (even term): the
    single-sided error is exactly c h v^2, the double-sided one vanishes."""

    def __init__(self, H, c):
        super().__init__(H)
        self.c = c

    def energy(self, x):
        return super().energy(x) + self.c / 3.0 * float(np.sum(x ** 3))

    def gradient(self, x):
        return super().gradient(x) + self.c * x ** 2


class _CubicTruth(SyntheticGroundTruth):
    def _model_gradient(self, H_eff, x):
        return self.model.gradient(x)


def test_single_sided_is_first_order():
    H = chain_hessian(6)
    c, h = 5.0, 1e-3
    truth = _CubicTruth(_CubicModel(H, c), InjectionSpec())
    d = ResponseDriver(SyntheticBackend(truth, 18))
    v = _unit(18, 2)
    e_single = np.linalg.norm(d.response(v, h, P_FAST, sided="single").y
                              - H @ v)
    e_double = np.linalg.norm(d.response(v, h, P_FAST, sided="double").y
                              - H @ v)
    assert e_single == pytest.approx(c * h * np.linalg.norm(v ** 2), rel=1e-6)
    assert e_double < 1e-9


def test_single_sided_shares_g0():
    led = CostLedger()
    d = _driver(QuadraticModel(chain_hessian(6)), ledger=led)
    for s in (1, 2, 3):
        d.response(_unit(18, s), 1e-3, P_FAST, sided="single")
    assert led.n_calls == 3 + 1      # one displaced point each + shared g(0)


def test_double4_kills_cubic_term():
    # the 4-point rule is exact for a cubic gradient (quartic energy)
    H = chain_hessian(6)
    d = _driver(QuarticModel(H, quartic=50.0))
    v = _unit(18, 3)
    r = d.response(v, 1e-3, P_FAST, sided="double4")
    assert set(r.points) == {-2, -1, +1, +2}
    assert np.allclose(r.y, H @ v, atol=1e-9)


def test_cache_dedup_and_ledger(tmp_path):
    H = chain_hessian(6)
    led = CostLedger()
    d = _driver(QuadraticModel(H), log=tmp_path / "calls.jsonl", ledger=led)
    v = _unit(18, 4)
    r1 = d.response(v, 1e-3, P_FAST)
    r2 = d.response(v, 1e-3, P_FAST)
    assert r1.cached is False and r2.cached is True
    assert np.allclose(r1.y, r2.y)
    assert led.n_calls == 2          # only the two points of the first call
    # a different mode is a different computation
    d.response(v, 1e-3, P_REF)
    assert led.n_calls == 4


def test_jsonl_log_records(tmp_path):
    H = chain_hessian(6)
    log = tmp_path / "calls.jsonl"
    d = _driver(QuadraticModel(H), log=log)
    d.response(_unit(18, 5), 1e-3, P_FAST)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(lines) == 2
    for rec in lines:
        for key in ("key", "mode_label", "vec", "h", "sign", "gradient",
                    "wall_s", "state"):
            assert key in rec
        assert rec["state"]["converged"] is True


def test_replay_backend_roundtrip(tmp_path):
    from aqmr.synth import random_hessian
    H = random_hessian(6, seed=7)
    log = tmp_path / "calls.jsonl"
    d = _driver(QuadraticModel(H), log=log)
    v = _unit(18, 6)
    r = d.response(v, 1e-3, P_FAST, sided="double4")
    d2 = ResponseDriver(ReplayBackend(log))
    r2 = d2.response(v, 1e-3, P_FAST, sided="double4")
    assert np.allclose(r2.y, r.y, atol=1e-9)
    with pytest.raises(KeyError):
        d2.response(_unit(18, 99), 1e-3, P_FAST)


def test_g0_cached_once_per_mode(tmp_path):
    H = chain_hessian(6)
    led = CostLedger()
    d = _driver(QuadraticModel(H), ledger=led, log=tmp_path / "c.jsonl")
    g1 = d.g0(P_FAST)
    g2 = d.g0(P_FAST)
    assert np.array_equal(g1.gradient, g2.gradient)
    assert led.by_mode()["p_fast"]["n"] == 1
    d.g0(P_REF)
    assert led.by_mode()["p_ref"]["n"] == 1
    lines = [json.loads(x) for x in
             (tmp_path / "c.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and all(rec["h"] == 0.0 for rec in lines)


def test_pair_recheck_fields():
    H = chain_hessian(6)
    d = _driver(QuadraticModel(H))
    out = d.pair_recheck(_unit(18, 10), 1e-3, P_FAST, P_REF)
    assert out["d_response"] == pytest.approx(0.0, abs=1e-10)
    assert out["d_energy"] == pytest.approx(0.0, abs=1e-12)
    assert out["occ_lo"] == out["occ_hi"]


# ----------------------------------------------------------------- directions


def test_rigid_directions_nonlinear():
    g = synthetic_geometry(6, seed=0)
    ds = rigid_directions(g)
    assert len(ds) == 6
    U = ds.matrix()
    assert np.allclose(U.T @ U, np.eye(6), atol=1e-10)


def test_rigid_directions_linear():
    from aqmr.systems import Geometry
    g = Geometry(("C", "O", "C"),
                 np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [2.3, 0.0, 0.0]]))
    assert len(rigid_directions(g)) == 5


def test_breathing_is_radial_unit():
    g = synthetic_geometry(5, seed=1)
    d = breathing(g)
    assert np.linalg.norm(d.vec) == pytest.approx(1.0)


def test_random_directions_orthonormal_reproducible():
    ds = random_directions(18, 5, seed=42)
    U = ds.matrix()
    assert np.allclose(U.T @ U, np.eye(5), atol=1e-10)
    ds2 = random_directions(18, 5, seed=42)
    assert np.array_equal(ds.matrix(), ds2.matrix())


def test_subspace_directions_lowest_modes():
    from aqmr.synth import chain_hessian as ch
    g = synthetic_geometry(6, seed=2)
    Hc = ch(6)  # same atom count -> same dof
    ds = subspace_directions(Hc, g, k_low=4)
    assert len(ds) == 4
    for d in ds:
        assert d.kind == "subspace"
        assert np.linalg.norm(d.vec) == pytest.approx(1.0)
    # eigenvalue provenance is ascending
    ranks = [d.provenance["rank"] for d in ds]
    assert ranks == sorted(ranks)


def test_directionset_computable_excludes_rigid():
    g = synthetic_geometry(4, seed=3)
    ds = rigid_directions(g)
    ds.add(breathing(g))
    for d in random_directions(12, 2, seed=0):
        ds.add(d)
    comp = ds.computable
    assert all(d.kind != "rigid" for d in comp)
    assert len(comp) == 3
