"""P0 offline regression: exact identity, cache isolation and publication."""
import numpy as np
import pytest

from aqmr.batch_budget import Budget, BudgetExceeded, BatchLedger
from aqmr.batch_schema import Frame, PointRequest, Protocol, Reference
from aqmr.batch_store import BatchStore, StoreError


def protocol(**updates):
    values = {"engine": "synthetic", "engine_version": "0", "method": "spring",
              "basis": "none", "spin_form": "RKS", "grid": 3}
    values.update(updates)
    return Protocol(values)


def frame(x=0.0):
    return Frame((1, 1), np.array([[0., 0., 0.], [x, 0., 0.]]), 0, 1,
                 source={"frame_id": "a", "split": "train"})


def point(ref, x=0.0, policy=None):
    return PointRequest(ref.identity, np.array([[0., 0., 0.], [x, 0., 0.]]),
                        policy or {"kind": "gradient", "conv_tol": 1e-8},
                        "plus")


def result(req):
    from aqmr.batch_schema import PointResult
    return PointResult(req.identity, -1.0, np.arange(6, dtype=float),
                       {"converged": True}, {"wall_s": 0.1}, {"engine": "synthetic"})


def test_frame_protocol_reference_point_identity_is_exact():
    p = protocol()
    a = frame()
    assert a.identity == frame(-0.0).identity
    assert a.identity != frame(1e-15).identity
    assert p.identity != protocol(grid=4).identity
    ref = Reference(a.identity, p.identity, {"e": -1.0}, "d.npy", "abc")
    assert ref.identity != Reference(a.identity, p.identity, {"e": -1.0},
                                     "d.npy", "def").identity
    assert point(ref).identity == point(ref, policy={"conv_tol": 1e-8,
                                                     "kind": "gradient"}).identity
    assert point(ref).identity != point(ref, policy={"kind": "gradient",
                                                     "conv_tol": 1e-9}).identity


def test_frame_validates_electron_count_and_multiplicity():
    with pytest.raises(ValueError, match="incompatible electron count/multiplicity"):
        Frame((1, 1, 1), np.zeros((3, 3)), 0, 1)
    water = Frame((8, 1, 1), np.zeros((3, 3)), 0, 1)
    assert water.multiplicity == 1
    iron = Frame((26,), np.zeros((1, 3)), 2, 5)
    assert iron.multiplicity == 5
    with pytest.raises(ValueError, match="removes more electrons"):
        Frame((1,), np.zeros((1, 3)), 2, 1)


def test_point_commit_is_idempotent_and_resumable(tmp_path):
    store = BatchStore(tmp_path)
    req = point(Reference(frame().identity, protocol().identity, {}, "d", "x"))
    res = result(req)
    attempt = store.start_attempt("point", req.identity, payload={"role": req.role})
    assert store.commit_point(req, res, attempt)
    assert not store.commit_point(req, res, attempt)
    store.finish_attempt(attempt, "succeeded")
    reopened = BatchStore(tmp_path)
    cached = reopened.get_point(req)
    assert cached is not None and np.array_equal(cached.gradient, res.gradient)


def test_label_conflict_rejected_and_sources_deduplicated(tmp_path):
    from aqmr.batch_schema import HessianRecord
    store = BatchStore(tmp_path)
    req = point(Reference(frame().identity, protocol().identity, {}, "d", "x"))
    store.commit_point(req, result(req))
    h = HessianRecord(frame().identity, protocol().identity, "fd", {"h": 0.005},
                      -1.0, np.zeros(6), np.eye(6), {"status": "checked"},
                      {"gradient": 2}, [req.identity])
    assert store.commit_hessian(h)
    key = store.label_key("v1", frame().identity, protocol().identity, "q1")
    row = {"frame_id": "a", "split": "train"}
    assert store.commit_label(key, "v1", frame().identity, h.identity, "q1",
                              source_rows=[row])
    assert not store.commit_label(key, "v1", frame().identity, h.identity, "q1",
                                  source_rows=[row, {"frame_id": "a", "split": "val"}])
    h2 = HessianRecord(frame().identity, protocol().identity, "native", {},
                       -1.0, np.zeros(6), 2 * np.eye(6), {}, {}, [])
    store.commit_hessian(h2)
    with pytest.raises(StoreError, match="conflicting label"):
        store.commit_label(key, "v1", frame().identity, h2.identity, "q1")


def test_budget_reserves_whole_group_and_records_cache(tmp_path):
    ledger = BatchLedger(tmp_path / "ledger.json", Budget(max_gradient_calls=3))
    ledger.reserve("gradient", 2, "f")
    ledger.record("gradient", "f", "p+", cached=False, ok=True, wall_s=0.2)
    ledger.record("gradient", "f", "p-", cached=False, ok=True, wall_s=0.3)
    with pytest.raises(BudgetExceeded):
        ledger.reserve("gradient", 2, "f")
    ledger.record("gradient", "f", "hit", cached=True, ok=True, wall_s=0.0)
    assert ledger.summary()["frames"]["f"]["cache_hits"] == 1
    assert ledger.summary()["reserved"]["gradient"] == 2


def test_recover_marks_only_running_attempts(tmp_path):
    store = BatchStore(tmp_path)
    a = store.start_attempt("point", "abc")
    b = store.start_attempt("point", "def")
    store.finish_attempt(b, "failed")
    assert store.recover()["interrupted_attempts"] == [a]
    assert store.recover()["interrupted_attempts"] == []
