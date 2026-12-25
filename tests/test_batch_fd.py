"""P2 offline regression with an exact quadratic model (no QM/GPU)."""
import json

import numpy as np
import pytest

from aqmr.batch_budget import BatchLedger, Budget, Resources
from aqmr.batch_executor import BatchExecutor
from aqmr.batch_native import NativeResult
from aqmr.batch_planner import (IncompleteHessian, assemble_fd, plan_fd_frame,
                                rigid_system)
from aqmr.batch_runner import run_batch
from aqmr.batch_schema import Frame, Protocol, Reference, array_digest
from aqmr.batch_store import BatchStore


def _triangle():
    r = np.array([[0., 0., 0.], [1.2, 0.1, 0.], [0.2, 1.1, 0.05]])
    h = np.zeros((9, 9))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        u = r[j] - r[i]
        u /= np.linalg.norm(u)
        block = 2.0 * np.outer(u, u)
        h[3*i:3*i+3, 3*i:3*i+3] += block
        h[3*j:3*j+3, 3*j:3*j+3] += block
        h[3*i:3*i+3, 3*j:3*j+3] -= block
        h[3*j:3*j+3, 3*i:3*i+3] -= block
    return Frame((8, 1, 1), r, 0, 1, source={"frame_id": "h2o", "split": "train"}), h


def _protocol():
    return Protocol({"engine": "synthetic", "engine_version": "0", "method": "spring",
                     "basis": "none", "spin_form": "RKS", "path": "a2g"})


class QuadraticSolver:
    def __init__(self, H, R0, fail_coords=None):
        self.H, self.R0, self.fail_coords = H, R0, fail_coords

    def solve(self, coords, density, reference: bool = False):
        coords = np.asarray(coords, float)
        if self.fail_coords is not None and np.array_equal(coords, self.fail_coords):
            raise RuntimeError("injected point failure")
        dx = coords.ravel() - self.R0.ravel()
        g = self.H @ dx
        return {"energy_eh": float(0.5 * dx @ g), "gradient": g,
                "_density": np.array([0.0]),
                "state": {"converged": True, "scf_cycles": 1},
                "cost": {"total_s": 0.01}, "provenance": {"engine": "synthetic"}}


def _plan(frame, H, n_holdout=2):
    protocol = _protocol()
    density = np.array([0.0])
    ref = Reference(frame.identity, protocol.identity, {"energy_eh": 0.0},
                    "unused", array_digest(density))
    return plan_fd_frame(frame, protocol, ref, 0.0, np.zeros(frame.n_dof),
                         h=0.005, holdout_h=0.0025, n_holdout=n_holdout,
                         seed=3)


def test_rigid_response_matches_nonstationary_identity():
    frame, H = _triangle()
    r0 = frame.R_bohr.copy()
    shifted = Frame(frame.Z, r0 + 0.03, 0, 1)
    g = H @ (shifted.R_bohr - r0).ravel()
    basis, response, rank = rigid_system(shifted, g)
    assert rank == 6
    assert np.allclose(response, H @ basis, atol=1e-12)


def test_fd_plan_assembles_exact_hessian_and_resumes(tmp_path):
    frame, H = _triangle()
    plan = _plan(frame, H)
    store = BatchStore(tmp_path / "store")
    ledger = BatchLedger(tmp_path / "ledger.json", Budget())
    solver = QuadraticSolver(H, frame.R_bohr)
    out = BatchExecutor(store, ledger, Resources(), solver=solver).execute_plan(plan)
    assert out["status"] == "complete"
    assembled = assemble_fd(plan, store.get_point)
    assert np.allclose(assembled["H_raw"], H, atol=1e-10)
    assert np.allclose(assembled["H_sym"], H, atol=1e-10)

    reopened = BatchStore(tmp_path / "store")
    ledger2 = BatchLedger(tmp_path / "ledger.json", Budget())
    out2 = BatchExecutor(reopened, ledger2, Resources(), solver=solver).execute_plan(plan)
    assert out2["status"] == "complete"
    assert out2["cached"] == len(plan.all_tasks)
    assert ledger2.summary()["frames"]["h2o"]["cache_hits"] == len(plan.all_tasks)


def test_template_requests_share_four_point_stencil(tmp_path):
    frame, H = _triangle()
    protocol = _protocol()
    ref = Reference(frame.identity, protocol.identity, {}, "d", array_digest(np.array([0.])))
    double = plan_fd_frame(frame, protocol, ref, 0., np.zeros(9), h=.005,
                           sided="double", n_holdout=0)
    four = plan_fd_frame(frame, protocol, ref, 0., np.zeros(9), h=.005,
                         sided="double4", n_holdout=0)
    a = {t.request.identity for t in double.tasks}
    b = {t.request.identity for t in four.tasks}
    assert len(a & b) == 2 * double.directions.shape[1]
    assert len(b - a) == 2 * double.directions.shape[1]


def test_budget_never_dispatches_half_a_pair(tmp_path):
    frame, H = _triangle()
    plan = _plan(frame, H, n_holdout=0)
    store = BatchStore(tmp_path / "store")
    ledger = BatchLedger(tmp_path / "ledger.json", Budget(max_gradient_calls=5))
    solver = QuadraticSolver(H, frame.R_bohr)
    out = BatchExecutor(store, ledger, Resources(), solver=solver).execute_plan(plan)
    assert out["status"] == "budget_exhausted"
    assert len(store.index["points"]) == 4
    for group in plan.groups:
        present = sum(store.get_point(t.request) is not None for t in group)
        assert present in (0, 2)
    with pytest.raises(IncompleteHessian):
        assemble_fd(plan, store.get_point)


def test_failed_point_isolated_and_retry_reuses_completed_point(tmp_path):
    frame, H = _triangle()
    plan = _plan(frame, H, n_holdout=0)
    store = BatchStore(tmp_path / "store")
    ledger = BatchLedger(tmp_path / "ledger.json", Budget())
    bad = QuadraticSolver(H, frame.R_bohr, fail_coords=plan.tasks[0].request.coords_bohr)
    out = BatchExecutor(store, ledger, Resources(), solver=bad).execute_plan(plan)
    assert out["status"] == "partial"
    assert len(store.index["points"]) == len(plan.tasks) - 1
    good = QuadraticSolver(H, frame.R_bohr)
    out2 = BatchExecutor(store, ledger, Resources(), solver=good).execute_plan(plan)
    assert out2["status"] == "complete"
    assert np.allclose(assemble_fd(plan, store.get_point)["H_raw"], H, atol=1e-10)


def test_resource_envelope_limits_threads_and_gpu_assignment():
    resources = Resources(total_cores=8, gpu_ids=(2, 3), max_workers=2)
    env = resources.worker_env(1)
    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["OPENBLAS_NUM_THREADS"] == "1"


class FakeNative:
    def __init__(self, frame, H):
        self.frame, self.H, self.calls = frame, H, 0

    def compute(self, frame):
        self.calls += 1
        return NativeResult(-1.0, np.zeros(frame.n_dof), self.H,
                            {"converged": True}, {"total_s": 0.1},
                            {"engine": "fake", "path": "native"})


def _config(tmp_path, frame, kind="native"):
    frames = tmp_path / "frames.jsonl"
    frames.write_text(json.dumps({"frame_id": "h2o", "split": "train", "Z": list(frame.Z),
                                  "R_A": (frame.R_bohr * 0.529177210903).tolist(),
                                  "Q": 0, "mult": 1}) + "\n")
    config = tmp_path / "batch.toml"
    config.write_text(f'''
[input]
frames_jsonl = "{frames}"
[protocol]
engine = "pyscf"
engine_version = "test"
method = "spring"
basis = "none"
spin_form = "RKS"
[path]
kind = "{kind}"
n_holdout = 0
[resources]
total_cores = 1
max_workers = 1
[output]
root = "{tmp_path / 'out'}"
dataset_version = "test-v1"
quality_rules_version = "q1"
''')
    return config


def test_native_batch_commits_training_arrays_and_is_idempotent(tmp_path):
    frame, H = _triangle()
    cfg = _config(tmp_path, frame)
    fake = FakeNative(frame, H)
    first = run_batch(cfg, native_backend=fake)
    assert first["frames"][0]["status"] == "committed"
    label_id = first["frames"][0]["label_id"]
    with np.load(tmp_path / "out" / "store" / "labels" / label_id / "label.npz") as z:
        assert np.array_equal(z["Z"], frame.Z)
        assert np.allclose(z["R_bohr"], frame.R_bohr)
        assert np.allclose(z["H_raw"], H)
        assert np.allclose(z["F_eh_bohr"], 0.0)
    second = run_batch(cfg, native_backend=fake)
    assert second["frames"][0]["status"] == "cached_committed"
    assert fake.calls == 1


def test_batch_dry_run_performs_no_backend_call(tmp_path):
    frame, _ = _triangle()
    cfg = _config(tmp_path, frame)
    report = run_batch(cfg, dry_run=True)
    assert report["status"] == "planned"
    assert report["frames"][0]["planned_point_calls"] == 0


def test_fd_batch_runner_commits_and_reuses_reference_and_points(tmp_path):
    frame, H = _triangle()
    cfg = _config(tmp_path, frame, kind="fd")
    solver = QuadraticSolver(H, frame.R_bohr)
    first = run_batch(cfg, point_solver=solver, reference_solver=solver)
    assert first["frames"][0]["status"] == "committed", first["frames"][0]
    assert first["store"]["points"] == 6  # 3 internal directions, no holdout
    second = run_batch(cfg, point_solver=solver, reference_solver=solver)
    assert second["frames"][0]["status"] == "cached_committed"
    assert second["store"]["points"] == 6
