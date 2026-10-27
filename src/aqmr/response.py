"""Direction responses y(v; h, p) with per-call JSONL logging and dedup.

Definitions (design doc v0.2 section 4):
  double  : y = [g(+hv) - g(-hv)] / (2h)                     error O(h^2)
  single  : y = [g(+hv) - g(0)] / h                          error O(h)
  double4 : y = [8(g(+hv)-g(-hv)) - (g(+2hv)-g(-2hv))] / (12h)  error O(h^4)

All vectors are unit Cartesian directions; h is in bohr; y is Hartree/bohr^2.
Every gradient call is appended to calls.jsonl and charged to the CostLedger.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .backends import GradientBackend, GradientResult, call_key
from .config import PrecisionMode, get_mode

SIDES = ("double", "single", "double4")


@dataclass
class DirectionResponse:
    vec: np.ndarray
    h: float
    sided: str
    mode_label: str
    y: np.ndarray
    points: dict = field(default_factory=dict)   # sign -> GradientResult
    wall_s: float = 0.0
    cached: bool = False


def _finite_difference(gr: dict[str, GradientResult], h: float,
                       sided: str) -> np.ndarray:
    if sided == "double":
        return (gr[+1].gradient - gr[-1].gradient) / (2.0 * h)
    if sided == "single":
        return (gr[+1].gradient - gr[0].gradient) / h
    if sided == "double4":
        return (8.0 * (gr[+1].gradient - gr[-1].gradient)
                - (gr[+2].gradient - gr[-2].gradient)) / (12.0 * h)
    raise ValueError(f"unknown sided={sided!r}; expected one of {SIDES}")


def _needed_signs(sided: str) -> tuple[int, ...]:
    return {"double": (+1, -1), "single": (0, +1),
            "double4": (-2, -1, +1, +2)}[sided]


class ResponseDriver:
    """Computes, caches, logs direction responses."""

    def __init__(self, backend: GradientBackend, log_path: str | Path | None = None,
                 ledger=None):
        self.backend = backend
        self.log_path = Path(log_path) if log_path is not None else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("")  # fresh run dir -> fresh log
        self.ledger = ledger
        self._cache: dict[str, DirectionResponse] = {}
        self._cache_g0: dict[str, GradientResult] = {}

    # -- raw gradient call with logging -------------------------------------

    def _grad(self, vec, h, sign, mode, phase: str) -> GradientResult:
        res = self.backend.gradient(vec, h, sign, mode)
        if self.ledger is not None:
            self.ledger.charge(mode_label=res.mode_label, wall_s=res.wall_s,
                               scf_iters=res.state.scf_iters or 0,
                               phase=phase)
        if self.log_path is not None:
            rec = {
                "key": res.key,
                "mode_label": res.mode_label,
                "vec": np.asarray(vec).round(12).tolist(),
                "h": float(h), "sign": int(np.sign(sign)),
                "ok": res.ok,
                "gradient": np.asarray(res.gradient).round(12).tolist(),
                "wall_s": res.wall_s,
                "state": {
                    "energy": res.state.energy,
                    "converged": res.state.converged,
                    "scf_iters": res.state.scf_iters,
                    "occupations": list(res.state.occupations),
                    "s2": res.state.s2,
                    "term_reason": res.state.term_reason,
                },
                "meta": {k: v for k, v in res.meta.items()},
            }
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return res

    # -- responses ------------------------------------------------------------

    def response(self, vec, h: float, mode, sided: str = "double",
                 phase: str = "probe") -> DirectionResponse:
        mode = get_mode(mode)
        if sided not in SIDES:
            raise ValueError(f"unknown sided={sided!r}; expected one of {SIDES}")
        v = np.asarray(vec, float)
        v = v / np.linalg.norm(v)
        key = self._response_key(v, h, mode.label, sided)
        if key in self._cache:
            hit = self._cache[key]
            return DirectionResponse(vec=v, h=h, sided=sided,
                                     mode_label=mode.label, y=hit.y.copy(),
                                     points=hit.points, cached=True)
        t0 = time.perf_counter()
        pts: dict[int, GradientResult] = {}
        for sign in _needed_signs(sided):
            if sign == 0:
                # undisplaced point: shared across directions (one call per
                # mode), as in O1NumHess single-sided differencing
                pts[0] = self.g0(mode, phase=phase)
                continue
            # backends displace by sign*h with sign in {-1, +1}; the +-2h
            # points of double4 are passed as (2h, +-1)
            pts[sign] = self._grad(v, h * abs(sign), int(np.sign(sign)),
                                   mode, phase)
        y = _finite_difference(pts, h, sided)
        dr = DirectionResponse(vec=v, h=h, sided=sided, mode_label=mode.label,
                               y=y, points=pts, wall_s=time.perf_counter() - t0)
        self._cache[key] = dr
        return dr

    @staticmethod
    def _response_key(v, h, mode_label, sided) -> str:
        return call_key(v, h, 99, f"{mode_label}|{sided}")

    def is_cached(self, vec, h: float, mode, sided: str = "double") -> bool:
        v = np.asarray(vec, float)
        v = v / np.linalg.norm(v)
        return self._response_key(v, h, get_mode(mode).label, sided) in self._cache

    # -- state snapshots for consistency checks --------------------------------

    def g0(self, mode, phase: str = "diagnostic") -> GradientResult:
        """Gradient at the undistorted geometry R, cached per mode label.

        One extra call per mode per run; enables the energy-gradient
        consistency estimator for double-sided probes."""
        mode = get_mode(mode)
        key = f"g0|{mode.label}"
        if key not in self._cache_g0:
            self._cache_g0[key] = self._grad(
                np.zeros(self.backend._n_dof), 0.0, 0, mode, phase)
        return self._cache_g0[key]

    def pair_recheck(self, vec, h: float, mode_lo, mode_hi) -> dict:
        """Same-geometry two-config comparison for state-consistency checks."""
        lo = self.response(vec, h, mode_lo, sided="single", phase="statecheck")
        hi = self.response(vec, h, mode_hi, sided="single", phase="statecheck")
        e_lo = lo.points[+1].state.energy
        e_hi = hi.points[+1].state.energy
        return {
            "d_energy": (None if (e_lo is None or e_hi is None)
                         else e_hi - e_lo),
            "d_response": float(np.linalg.norm(lo.y - hi.y)),
            "occ_lo": lo.points[+1].state.occupations,
            "occ_hi": hi.points[+1].state.occupations,
            "snap_lo": lo.points[+1].state,
            "snap_hi": hi.points[+1].state,
        }
