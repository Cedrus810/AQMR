"""Hessian recovery from direction responses (design doc v0.2 §7.3/★D4).

Built-ins (self-contained, exact linear algebra):
  FullCartesianRecovery  all 3N Cartesian axes -> exact assembly
  PriorLSRecovery        ridge-style closed form
                            H = (lam H0 + sum y_i v_i^T) (lam I + sum v_i v_i^T)^-1
                         symmetrised; exact when H0 is the truth (any lam) and,
                         as lam -> 0, with the full Cartesian set.  Without a
                         prior (H0 = 0) and m << 3N probes the unprobed block
                         is zero and the spectrum is not meaningful.

Production baseline (★D4 recommendation): FP32HessRecovery, a thin adapter to
fp32hess.recover (ODLR local pattern + low-rank correction).  r_c and k are
run-spec parameters; r_c defaults are an A0 calibration item, not measured.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .systems import Geometry


@dataclass
class Recovered:
    H: np.ndarray
    info: dict = field(default_factory=dict)


class RecoveryMethod(ABC):
    name = "abstract"

    @abstractmethod
    def fit(self, probes: list[tuple[np.ndarray, np.ndarray]],
            geometry: Geometry) -> Recovered:
        """probes: [(unit direction v, response y = H v + error)]."""
        ...


class FullCartesianRecovery(RecoveryMethod):
    """Exact assembly from responses along all 3N canonical axes.  Uses the
    most responses; the traditional baseline."""

    name = "full_cartesian"

    def fit(self, probes, geometry):
        n = geometry.n_dof
        seen = {}
        for v, y in probes:
            w = np.asarray(v, float)
            nz = np.flatnonzero(np.abs(w) > 1e-9)
            if len(nz) != 1 or abs(abs(w[nz[0]]) - 1.0) > 1e-9:
                raise ValueError(
                    "FullCartesianRecovery got a non-canonical direction; "
                    "use cartesian_directions()"
                )
            seen[int(nz[0])] = np.asarray(y, float)
        missing = set(range(n)) - set(seen)
        if missing:
            raise ValueError(f"missing canonical axes: {sorted(missing)[:8]}...")
        H = np.zeros((n, n))
        for j in range(n):
            H[:, j] = seen[j]
        return Recovered(0.5 * (H + H.T), {"n_probes": len(probes)})


class PriorLSRecovery(RecoveryMethod):
    """Symmetric least squares with a model-Hessian prior, closed form."""

    name = "prior_ls"

    def __init__(self, H0: np.ndarray | None = None, lam: float = 1e-6):
        self.H0 = None if H0 is None else np.asarray(H0, float)
        self.lam = lam

    def fit(self, probes, geometry):
        n = geometry.n_dof
        if self.H0 is not None and self.H0.shape != (n, n):
            raise ValueError("H0 has wrong shape")
        H0 = np.zeros((n, n)) if self.H0 is None else self.H0
        # algebraically identical to (lam H0 + A)(lam I + B)^-1 with
        # A = sum y v^T, B = sum v v^T, written as a correction to H0:
        #   H = H0 + R (lam I + B)^-1,  R = sum (y - H0 v) v^T.
        # R is built from per-probe residuals and applied in the eigenbasis
        # of B, so its row space stays inside the probed span numerically and
        # round-off is not amplified by 1/lam (an exact prior stays exact)
        R = np.zeros((n, n))
        B = np.zeros((n, n))
        for v, y in probes:
            v = np.asarray(v, float)
            y = np.asarray(y, float)
            R += np.outer(y - H0 @ v, v)
            B += np.outer(v, v)
        s, Q = np.linalg.eigh(B)
        H = H0 + ((R @ Q) / (self.lam + s)) @ Q.T
        H = 0.5 * (H + H.T)
        return Recovered(H, {"n_probes": len(probes), "lam": self.lam})


class FP32HessRecovery(RecoveryMethod):
    """Adapter to fp32hess.recover (production baseline, ★D4).  r_c is in
    Angstrom (fp32hess convention); k = low-rank correction rank."""

    name = "fp32hess"

    def __init__(self, r_c_ang: float | None = None, k: int = 0):
        self.r_c_ang = r_c_ang
        self.k = k

    def fit(self, probes, geometry):
        from .systems import load_fp32hess
        fp = load_fp32hess()
        if self.r_c_ang is None:
            raise ValueError(
                "FP32HessRecovery needs r_c_ang; candidate values come from "
                "the A0 calibration (O1NumHess uses r_vdW_i + r_vdW_j + 1 bohr)"
            )
        U = np.array([np.asarray(v, float) for v, _ in probes]).T
        Y = np.array([np.asarray(y, float) for _, y in probes]).T
        # fp32hess/__init__.py is empty: fp.recover is the submodule
        H, info = fp.recover.recover(geometry.coords_bohr, U, Y,
                                     self.r_c_ang, self.k)
        return Recovered(np.asarray(H, float), {"fp32hess": info,
                                                "r_c_ang": self.r_c_ang,
                                                "k": self.k})


def holdout_validation(H: np.ndarray,
                       probes: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Residuals of a recovered Hessian on responses that did not take part
    in the fit (design doc H3/F4): the online signal for ADD_PROBE."""
    res = [float(np.linalg.norm(H @ np.asarray(v, float) - np.asarray(y, float)))
           for v, y in probes]
    return {
        "n": len(res),
        "residuals": res,
        "max": max(res) if res else None,
        "mean": float(np.mean(res)) if res else None,
    }
