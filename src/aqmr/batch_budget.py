"""Resource envelopes and an append-only batch cost/budget ledger."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .batch_schema import atomic_write_json, read_json


@dataclass
class Resources:
    total_cores: int = 1
    gpu_ids: tuple[int, ...] = ()
    max_workers: int = 1
    max_memory_mb: int | None = None

    def __post_init__(self) -> None:
        if self.total_cores < 1 or self.max_workers < 1:
            raise ValueError("cores and workers must be positive")
        if any(int(g) < 0 for g in self.gpu_ids):
            raise ValueError("GPU ids must be non-negative")

    @property
    def threads_per_worker(self) -> int:
        return max(1, self.total_cores // self.max_workers)

    def worker_env(self, worker_index: int) -> dict[str, str]:
        # Set before importing PySCF/CUDA in a spawned worker.  OpenBLAS stays
        # single-threaded because process-level parallelism owns the cores.
        env = {"OMP_NUM_THREADS": str(self.threads_per_worker),
               "MKL_NUM_THREADS": str(self.threads_per_worker),
               "OPENBLAS_NUM_THREADS": "1"}
        if self.gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_ids[worker_index % len(self.gpu_ids)])
        return env

    def to_dict(self) -> dict:
        return {**asdict(self), "gpu_ids": list(self.gpu_ids),
                "threads_per_worker": self.threads_per_worker}


@dataclass
class Budget:
    max_gradient_calls: int | None = None
    max_native_calls: int | None = None
    max_wallclock_s: float | None = None
    per_frame_calls: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("max_gradient_calls", "max_native_calls"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative")


class BudgetExceeded(RuntimeError):
    pass


class BatchLedger:
    """Coordinator-owned accounting; cache hits and failures are explicit."""

    def __init__(self, path: str | Path, budget: Budget):
        self.path = Path(path)
        self.budget = budget
        self.started = time.monotonic()
        self.events: list[dict] = []
        self.reserved_gradients = 0
        self.reserved_native = 0
        self._by_frame: dict[str, dict] = {}
        self._reserved_by_frame: dict[str, dict] = {}
        if self.path.exists():
            self.events = read_json(self.path)
            has_reservations = any(e.get("kind") == "reservation" for e in self.events)
            for event in self.events:
                if event.get("kind") == "reservation":
                    key = "gradient" if event["resource"] == "gradient" else "native"
                    n = int(event["n"])
                    if key == "gradient":
                        self.reserved_gradients += n
                    else:
                        self.reserved_native += n
                    frame = self._reserved_by_frame.setdefault(event.get("frame_id", "-"),
                                                               {"gradient": 0, "native": 0})
                    frame[key] += n
                elif event.get("counted", True):
                    key = "gradient" if event["kind"] in ("gradient", "reference") else "native"
                    frame = self._by_frame.setdefault(event.get("frame_id", "-"),
                                                      {"gradient": 0, "native": 0})
                    frame[key] += 1
                    if not has_reservations:
                        # Backward compatibility for ledgers written before
                        # reservations were persisted as explicit events.
                        if key == "gradient":
                            self.reserved_gradients += 1
                        else:
                            self.reserved_native += 1

    def _save(self) -> None:
        atomic_write_json(self.path, self.events)

    def wall_s(self) -> float:
        return time.monotonic() - self.started

    def reserve(self, kind: str, n: int, frame_id: str) -> None:
        if n < 0:
            raise ValueError("negative reservation")
        if self.budget.max_wallclock_s is not None and self.wall_s() >= self.budget.max_wallclock_s:
            raise BudgetExceeded("wallclock budget exhausted")
        if kind == "gradient":
            cap = self.budget.max_gradient_calls
            if cap is not None and self.reserved_gradients + n > cap:
                raise BudgetExceeded(f"gradient budget: {self.reserved_gradients}+{n}>{cap}")
            per_frame = self._reserved_by_frame.get(frame_id, {}).get("gradient", 0)
            frame_cap = self.budget.per_frame_calls.get(frame_id)
            if frame_cap is not None and per_frame + n > frame_cap:
                raise BudgetExceeded(f"frame {frame_id} gradient budget exhausted")
            self.reserved_gradients += n
            reserved_frame = self._reserved_by_frame.setdefault(frame_id, {"gradient": 0, "native": 0})
            reserved_frame["gradient"] += n
        elif kind == "native":
            cap = self.budget.max_native_calls
            if cap is not None and self.reserved_native + n > cap:
                raise BudgetExceeded(f"native budget: {self.reserved_native}+{n}>{cap}")
            self.reserved_native += n
            reserved_frame = self._reserved_by_frame.setdefault(frame_id, {"gradient": 0, "native": 0})
            reserved_frame["native"] += n
        else:
            raise ValueError(f"unknown reservation kind {kind}")
        self.events.append({"kind": "reservation", "resource": kind, "n": n,
                            "frame_id": frame_id, "counted": False})
        self._save()

    def record(self, kind: str, frame_id: str, identity: str, *, cached: bool,
               ok: bool, wall_s: float, cost: dict | None = None,
               detail: dict | None = None) -> None:
        if kind not in ("gradient", "native"):
            raise ValueError(f"unknown ledger kind {kind}")
        event = {"kind": kind, "frame_id": frame_id, "identity": identity,
                 "counted": not cached, "cached": cached, "ok": ok,
                 "wall_s": float(wall_s), "cost": cost or {}, "detail": detail or {}}
        self.events.append(event)
        frame = self._by_frame.setdefault(frame_id, {"gradient": 0, "native": 0})
        if not cached:
            frame[kind] += 1
        self._save()

    def summary(self) -> dict:
        frames = {}
        for frame_id, counts in self._by_frame.items():
            rows = [e for e in self.events if e.get("frame_id") == frame_id
                    and e.get("kind") in ("gradient", "native", "reference")]
            frames[frame_id] = {**counts,
                                "reserved": self._reserved_by_frame.get(frame_id, {}),
                                "wall_s": sum(e["wall_s"] for e in rows),
                                "failures": sum(not e["ok"] for e in rows),
                                "cache_hits": sum(e["cached"] for e in rows)}
        return {"budget": asdict(self.budget), "reserved": {
                    "gradient": self.reserved_gradients, "native": self.reserved_native},
                "wall_s": self.wall_s(), "frames": frames}
