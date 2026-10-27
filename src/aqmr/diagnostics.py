"""Direction-level error estimators and classification (design doc v0.2 §7.3).

Estimators (all norms are 2-norms of response vectors, Hartree/bohr^2):

  truncation       T-hat(h) = 4/3 |y(h) - y(h/2)|   (valid only when it
                   exceeds the config difference, else drowned by systematics);
                   for a second step h2 = h/r the factor is 1/(1 - r^-2)
  config diff      E-hat    = |y(h, p_fast) - y(h, p_ref)|
                   ('configuration difference'; never called noise)
  energy-gradient  second energy difference [E+ - 2E0 + E-]/h^2 vs v.y
  symmetry         s(h) = |g+ + g- - 2 g0| / h^2
                     smooth gradient  -> s(h) ~ const (third derivative)
                     equal bias b     -> invisible (cancels everywhere; that
                                        is the point of double differencing)
                     opposite const   -> invisible in s; y error ~ 1/h
                     one-sided const  -> s(h) ~ 1/h^2; y error ~ 1/h
                     grid-like (+-b*h, odd in the sign) -> invisible in s
                                        (cancels in g+ + g-); y error ~ h^0
  slope test       fit log|y(h) - y_ref| vs log h:
                   +2 truncation, -1 random, 0 systematic

Classification labels: TRUNCATE / CONFIG / STABLE / BRANCH_SUSPECT /
INSUFFICIENT, consumed by the controller's decision table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DiagnosticsThresholds
from .response import DirectionResponse


@dataclass
class HScanPoint:
    h: float
    y: np.ndarray


@dataclass
class DirectionDiagnostics:
    vec: np.ndarray
    mode_label: str
    h_scan: list[HScanPoint] = field(default_factory=list)
    y_ref: np.ndarray | None = None            # best reference response
    trunc_est: float | None = None             # T-hat at the working h
    config_diff: float | None = None           # E-hat
    energy_grad_resid: float | None = None
    symmetry: dict[str, float] = field(default_factory=dict)  # h -> s(h)
    slope: float | None = None
    regime: str | None = None                  # truncate | random | systematic | unknown
    state_ok: bool | None = None
    label: str = "INSUFFICIENT"
    evidence: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# estimators


def truncation_estimate(y_h: np.ndarray, y_h2: np.ndarray,
                        ratio: float = 2.0) -> float:
    """Leading Richardson term of the O(h^2) error at h, from responses at h
    and h/ratio:  c h^2 = |y(h) - y(h/ratio)| / (1 - ratio^-2)
    (= 4/3 |y(h) - y(h/2)| for ratio 2)."""
    return float(np.linalg.norm(np.asarray(y_h) - np.asarray(y_h2))
                 / (1.0 - ratio ** -2))


def config_difference(y_fast: np.ndarray, y_ref: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(y_fast) - np.asarray(y_ref)))


def energy_gradient_consistency(resp: DirectionResponse,
                                e_plus: float, e_zero: float,
                                e_minus: float) -> float:
    """|[E+ - 2E0 + E-]/h^2 - v.y|; detects gradient/energy mismatch (wrong
    operator or inconsistent approximation)."""
    h = resp.h
    c_energy = (e_plus - 2.0 * e_zero + e_minus) / (h * h)
    return float(abs(c_energy - float(np.asarray(resp.vec) @ resp.y)))


def symmetry_value(g_plus: np.ndarray, g_minus: np.ndarray,
                   g_zero: np.ndarray, h: float) -> float:
    return float(np.linalg.norm(
        np.asarray(g_plus) + np.asarray(g_minus) - 2.0 * np.asarray(g_zero)
    ) / (h * h))


def slope_fit(hs: list[float], errs: list[float]) -> tuple[float, str | None]:
    """Fit slope of log|y(h)-y_ref| vs log h; classify the regime."""
    if len(hs) < 3:
        return float("nan"), None
    x = np.log(np.asarray(hs, float))
    y = np.log(np.maximum(np.asarray(errs, float), 1e-300))
    slope = float(np.polyfit(x, y, 1)[0])
    return slope, classify_slope(slope)


def classify_slope(slope: float,
                   thr: DiagnosticsThresholds | None = None) -> str:
    thr = thr or DiagnosticsThresholds()
    lo, hi = thr.slope_truncate
    if lo <= slope <= hi:
        return "truncate"
    lo, hi = thr.slope_random
    if lo <= slope <= hi:
        return "random"
    lo, hi = thr.slope_systematic
    if lo <= slope <= hi:
        return "systematic"
    return "unknown"


# ---------------------------------------------------------------------------
# h-scan assembly and classification


def build_diagnostics(vec: np.ndarray, mode_label: str,
                      scan: list[DirectionResponse],
                      ref_response: np.ndarray | None = None,
                      state_ok: bool | None = None) -> DirectionDiagnostics:
    """Assemble a DirectionDiagnostics from responses of one direction at a
    grid of h (same mode) plus an optional reference response y_ref."""
    dd = DirectionDiagnostics(vec=np.asarray(vec, float), mode_label=mode_label,
                              y_ref=None if ref_response is None
                              else np.asarray(ref_response, float),
                              state_ok=state_ok)
    for r in sorted(scan, key=lambda r: -r.h):
        dd.h_scan.append(HScanPoint(r.h, r.y))
    if ref_response is not None and len(dd.h_scan) >= 2:
        errs = [float(np.linalg.norm(p.y - dd.y_ref)) for p in dd.h_scan]
        dd.slope, dd.regime = slope_fit([p.h for p in dd.h_scan], errs)
    if len(dd.h_scan) >= 2:
        p0, p1 = dd.h_scan[0], dd.h_scan[1]
        dd.trunc_est = truncation_estimate(p0.y, p1.y, ratio=p0.h / p1.h)
    return dd


def attach_config_diff(dd: DirectionDiagnostics, y_other: np.ndarray) -> None:
    if dd.y_ref is None:
        dd.config_diff = None
        return
    dd.config_diff = config_difference(y_other, dd.y_ref)


def classify(dd: DirectionDiagnostics, thr: DiagnosticsThresholds,
             in_target_subspace: bool = False) -> DirectionDiagnostics:
    """Direction-level label, decision-table input (design doc §7.4)."""
    ev = {
        "trunc_est": dd.trunc_est, "config_diff": dd.config_diff,
        "regime": dd.regime, "slope": dd.slope,
        "energy_grad_resid": dd.energy_grad_resid,
        "in_target_subspace": in_target_subspace,
    }
    if dd.state_ok is False:
        dd.label = "BRANCH_SUSPECT"
        dd.evidence = ev
        return dd
    t, c = dd.trunc_est, dd.config_diff
    if t is None or c is None:
        dd.label = "INSUFFICIENT"
    elif t > thr.trunc_config_ratio * max(c, thr.config_floor) \
            and t > thr.trunc_floor:
        dd.label = "TRUNCATE"
    elif c > thr.config_floor:
        dd.label = "CONFIG"
    else:
        dd.label = "STABLE"
    dd.evidence = ev
    return dd
