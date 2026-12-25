"""P2 coordinator/worker execution for resumable finite-difference batches."""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .batch_budget import BudgetExceeded
from .batch_fd import compute_fd_reference, make_point_solver
from .batch_native import NativeHessianBackend, NativeResult
from .batch_planner import FDPlan
from .batch_schema import PointResult, atomic_write_json, read_json

_WORKER: dict = {}


def _worker_init(protocol: dict, Z: list[int], R: np.ndarray, density_path: str | None,
                 resources: dict, counter) -> None:
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    for key, value in resources.items():
        if key in ("total_cores", "max_workers", "gpu_ids", "threads_per_worker"):
            continue
    from .batch_budget import Resources
    res = Resources(total_cores=resources["total_cores"],
                    gpu_ids=tuple(resources["gpu_ids"]),
                    max_workers=resources["max_workers"],
                    max_memory_mb=resources.get("max_memory_mb"))
    os.environ.update(res.worker_env(index))
    _WORKER.update(protocol=protocol, Z=tuple(Z), R=np.asarray(R, float),
                   density=None if density_path is None else np.load(density_path),
                   solver=None)


def _worker_compute(payload: dict) -> dict:
    """Runs in a spawned process; writes only its private attempt directory."""
    attempt_dir = Path(payload["attempt_dir"])
    attempt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        if _WORKER["solver"] is None:
            from .batch_schema import Frame, Protocol
            frame = Frame(_WORKER["Z"], _WORKER["R"], payload["charge"],
                          payload["multiplicity"], payload.get("target_state", "ground"))
            _WORKER["solver"] = make_point_solver(Protocol(_WORKER["protocol"]), frame,
                                                  _WORKER["density"])
            t0 = time.monotonic()  # exclude solver construction
        out = _WORKER["solver"].solve(np.asarray(payload["coords_bohr"], float),
                                      _WORKER["density"])
        density = out.pop("_density", None)
        result = PointResult(payload["point_id"], out["energy_eh"],
                             np.asarray(out["gradient"], float), out["state"],
                             out["cost"], out["provenance"])
        with (attempt_dir / "result.npz").open("wb") as fh:
            np.savez(fh, point_id=result.point_id, energy_eh=result.energy_eh,
                     gradient=result.gradient)
        atomic_write_json(attempt_dir / "result.json", result.payload())
        return {"point_id": payload["point_id"], "attempt_id": payload["attempt_id"],
                "attempt_dir": str(attempt_dir), "ok": True,
                "wall_s": time.monotonic() - t0}
    except Exception as exc:
        atomic_write_json(attempt_dir / "error.json",
                          {"point_id": payload["point_id"], "error": repr(exc)})
        return {"point_id": payload["point_id"], "attempt_id": payload["attempt_id"],
                "attempt_dir": str(attempt_dir), "ok": False, "error": repr(exc),
                "wall_s": time.monotonic() - t0}


def _native_init(protocol: dict, warm_start: bool, resources: dict, counter) -> None:
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    from .batch_budget import Resources
    from .batch_schema import Protocol
    res = Resources(total_cores=resources["total_cores"], gpu_ids=tuple(resources["gpu_ids"]),
                    max_workers=resources["max_workers"],
                    max_memory_mb=resources.get("max_memory_mb"))
    os.environ.update(res.worker_env(index))  # pins the GPU; CUDA is not imported yet
    _WORKER["native"] = NativeHessianBackend(Protocol(protocol), warm_start=warm_start)


def _native_compute(frame) -> NativeResult:
    return _WORKER["native"].compute(frame)


class NativePool:
    """Native Hessians on several GPUs: one spawned process per worker.

    Workers only compute.  The coordinator keeps sole ownership of store and
    ledger, so files are written exactly as in the serial path.
    """

    def __init__(self, protocol, resources, warm_start: bool = False):
        ctx = mp.get_context("spawn")
        self._pool = ProcessPoolExecutor(
            max_workers=resources.max_workers, mp_context=ctx, initializer=_native_init,
            initargs=(protocol.values, warm_start, resources.to_dict(), ctx.Value("i", 0)))
        self._done: dict = {}

    def schedule(self, frames, is_cached, limit: int | None = None):
        """Yield cached frames, then the others as they finish (largest first).

        The sort is stable, so frames of one series stay consecutive for the warm
        start.  Frames beyond ``limit`` (native budget) are yielded uncomputed; the
        ledger rejects them before ``compute`` is reached.
        """
        todo = {}
        for frame in frames:
            if is_cached(frame):
                yield frame
            else:
                todo.setdefault(frame.identity, frame)
        order = sorted(todo.values(), key=lambda f: -f.n_atoms)
        limit = len(order) if limit is None else limit
        futures = {self._pool.submit(_native_compute, f): f for f in order[:limit]}
        for future in as_completed(list(futures)):
            frame = futures.pop(future)
            self._done[frame.identity] = future
            yield frame
        yield from order[limit:]

    def compute(self, frame) -> NativeResult:
        return self._done.pop(frame.identity).result()

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)


class _SerialSolver:
    def __init__(self, solver):
        self.solver = solver

    def solve(self, coords, density):
        return self.solver.solve(coords, density)


class BatchExecutor:
    def __init__(self, store, ledger, resources, solver=None, native_backend=None,
                 reference_solver=None):
        self.store, self.ledger, self.resources = store, ledger, resources
        self.solver, self.native_backend = solver, native_backend
        self.reference_solver = reference_solver

    def _task_payload(self, plan: FDPlan, task, attempt_id: str) -> dict:
        return {"point_id": task.request.identity, "attempt_id": attempt_id,
                "attempt_dir": str(self.store.path("attempts", attempt_id)),
                "coords_bohr": task.request.coords_bohr.tolist(),
                "charge": plan.frame.charge, "multiplicity": plan.frame.multiplicity,
                "target_state": plan.frame.target_state}

    def execute_plan(self, plan: FDPlan) -> dict:
        self.store.recover()
        pending: list[tuple[object, str]] = []
        cached = 0
        budget_error = None
        scheduled_ids: set[str] = set()
        for task in plan.all_tasks:
            hit = self.store.get_point(task.request)
            if hit is not None:
                cached += 1
                self.ledger.record("gradient", plan.frame.source.get("frame_id", plan.frame.identity),
                                   task.request.identity, cached=True, ok=True, wall_s=0.0,
                                   detail={"role": task.role})
        for group in plan.groups:
            missing = [t for t in group if self.store.get_point(t.request) is None]
            if not missing:
                continue
            new_missing = [t for t in missing if t.request.identity not in scheduled_ids]
            if not new_missing and missing:
                scheduled_ids.update(t.request.identity for t in missing)
                continue
            try:
                self.ledger.reserve("gradient", len(new_missing),
                                    plan.frame.source.get("frame_id", plan.frame.identity))
            except BudgetExceeded as exc:
                budget_error = str(exc)
                break
            scheduled_ids.update(t.request.identity for t in missing)
            for task in new_missing:
                attempt_id = self.store.start_attempt("point", task.request.identity,
                                                      payload={"group_id": task.group_id})
                pending.append((task, attempt_id))
        # Holdout requests are optional diagnostics; reserve them only after all
        # fit groups have been funded, and never let them consume fit budget.
        holdout_pending = []
        holdout_groups: dict[str, list] = {}
        for task in plan.holdout_tasks:
            holdout_groups.setdefault(task.group_id, []).append(task)
        for group in holdout_groups.values():
            missing = [t for t in group if self.store.get_point(t.request) is None]
            if not missing:
                continue
            new_missing = [t for t in missing if t.request.identity not in scheduled_ids]
            if not new_missing and missing:
                scheduled_ids.update(t.request.identity for t in missing)
                continue
            try:
                self.ledger.reserve("gradient", len(new_missing),
                                    plan.frame.source.get("frame_id", plan.frame.identity))
            except BudgetExceeded:
                break
            scheduled_ids.update(t.request.identity for t in missing)
            for task in new_missing:
                attempt_id = self.store.start_attempt("point", task.request.identity,
                                                      payload={"group_id": task.group_id})
                holdout_pending.append((task, attempt_id))
        pending.extend(holdout_pending)
        if not pending:
            missing = [g[0].group_id for g in plan.groups
                       if any(self.store.get_point(t.request) is None for t in g)]
            status = "budget_exhausted" if missing and budget_error else ("partial" if missing else "complete")
            return {"status": status, "reason": budget_error, "cached": cached,
                    "failed_groups": [], "missing_groups": missing}

        payloads = [self._task_payload(plan, task, attempt_id) for task, attempt_id in pending]
        if self.resources.max_workers == 1 or self.solver is not None:
            density_path = self.store.index.get("references", {}).get(
                plan.reference.identity, {}).get("density_path")
            density = None if density_path is None else np.load(density_path)
            if self.solver is None:
                solver = make_point_solver(plan.protocol, plan.frame, density)
            else:
                solver = self.solver
            _WORKER.update(solver=solver, density=density)
            outcomes = [_worker_compute(payload) for payload in payloads]
        else:
            ctx = mp.get_context("spawn")
            counter = ctx.Value("i", 0)
            density_path = self.store.index.get("references", {}).get(
                plan.reference.identity, {}).get("density_path")
            with ProcessPoolExecutor(max_workers=self.resources.max_workers,
                                     mp_context=ctx, initializer=_worker_init,
                                     initargs=(plan.protocol.values, list(plan.frame.Z),
                                               plan.frame.R_bohr, density_path,
                                               self.resources.to_dict(), counter)) as pool:
                futures = {pool.submit(_worker_compute, p): p for p in payloads}
                outcomes = [f.result() for f in as_completed(futures)]

        task_by_id = {t.request.identity: t for t in plan.all_tasks}
        failed_groups = set()
        for outcome in outcomes:
            task = task_by_id[outcome["point_id"]]
            frame_id = plan.frame.source.get("frame_id", plan.frame.identity)
            if not outcome["ok"]:
                self.store.finish_attempt(outcome["attempt_id"], "failed", outcome.get("error"))
                self.ledger.record("gradient", frame_id, outcome["point_id"],
                                   cached=False, ok=False, wall_s=outcome["wall_s"],
                                   detail={"role": task.role, "error": outcome.get("error")})
                failed_groups.add(task.group_id)
                continue
            payload = read_json(Path(outcome["attempt_dir"]) / "result.json")
            with np.load(Path(outcome["attempt_dir"]) / "result.npz", allow_pickle=False) as z:
                gradient = np.asarray(z["gradient"], float)
                energy = float(z["energy_eh"])
                result_point_id = str(z["point_id"])
            if result_point_id != task.request.identity or payload["point_id"] != task.request.identity:
                raise RuntimeError("worker returned a result for the wrong point")
            result = PointResult(task.request.identity, energy, gradient,
                                 payload["state"], payload["cost"], payload["provenance"])
            self.store.commit_point(task.request, result, outcome["attempt_id"])
            self.store.finish_attempt(outcome["attempt_id"], "succeeded")
            self.ledger.record("gradient", frame_id, task.request.identity,
                               cached=False, ok=True, wall_s=outcome["wall_s"],
                               cost=result.cost, detail={"role": task.role})
        missing = [g[0].group_id for g in plan.groups
                   if any(self.store.get_point(t.request) is None for t in g)]
        status = ("budget_exhausted" if missing and budget_error
                  else ("partial" if missing else "complete"))
        return {"status": status, "reason": budget_error, "cached": cached,
                "failed_groups": sorted(failed_groups), "missing_groups": missing}

    def execute_native(self, frame, protocol, reference_H=None, quality_rules=None) -> NativeResult:
        self.store.recover()
        frame_id = frame.source.get("frame_id", frame.identity)
        self.ledger.reserve("native", 1, frame_id)
        attempt_id = self.store.start_attempt("native", protocol.identity)
        backend = self.native_backend or NativeHessianBackend(protocol)
        t0 = time.monotonic()
        try:
            result = backend.compute(frame)
        except Exception as exc:
            self.store.finish_attempt(attempt_id, "failed", repr(exc))
            self.ledger.record("native", frame_id, protocol.identity, cached=False,
                               ok=False, wall_s=time.monotonic() - t0, detail={"error": repr(exc)})
            raise
        wall_s = (result.cost["total_s"] if isinstance(backend, NativePool)
                  else time.monotonic() - t0)
        self.store.finish_attempt(attempt_id, "succeeded")
        self.ledger.record("native", frame_id, protocol.identity, cached=False,
                           ok=True, wall_s=wall_s, cost=result.cost)
        return result

    def prepare_fd_reference(self, frame, protocol, workdir: str | Path) -> dict:
        frame_id = frame.source.get("frame_id", frame.identity)
        self.ledger.reserve("gradient", 1, frame_id)
        attempt_id = self.store.start_attempt("reference", protocol.identity)
        t0 = time.monotonic()
        try:
            result = compute_fd_reference(protocol, frame, workdir,
                                          solver=self.reference_solver)
        except Exception as exc:
            self.store.finish_attempt(attempt_id, "failed", repr(exc))
            self.ledger.record("gradient", frame_id, protocol.identity, cached=False,
                               ok=False, wall_s=time.monotonic() - t0, detail={"error": repr(exc)})
            raise
        self.store.finish_attempt(attempt_id, "succeeded")
        self.ledger.record("gradient", frame_id, protocol.identity, cached=False,
                           ok=True, wall_s=time.monotonic() - t0, cost=result["cost"])
        return result
