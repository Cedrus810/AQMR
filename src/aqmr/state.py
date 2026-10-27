"""Electronic-state consistency (design doc v0.2 section 6).

Closed-shell stage A-C uses the lightweight check (converged + occupations).
The full criterion (occupation pattern, occ-occ orbital-subspace overlap,
<S^2> drift, high-precision energy pairing) is implemented here for stage D
but its thresholds stay candidates until then.
"""

from __future__ import annotations

import numpy as np

from .backends import StateSnapshot
from .config import DiagnosticsThresholds


def occupation_pattern(occ) -> tuple:
    """Collapse an occupation vector to a comparable pattern.

    Doubly-occupied count and singly-occupied count: robust to orbital
    ordering and to tiny numerical noise in occupations.
    """
    a = np.asarray(occ, float)
    n_pair = int(np.sum(np.isclose(a, 2.0, atol=1e-6)))
    n_single = int(np.sum(np.isclose(a, 1.0, atol=1e-6)))
    return (n_pair, n_single)


def occ_occ_overlap(mo_a: np.ndarray, mo_b: np.ndarray,
                    S: np.ndarray) -> np.ndarray:
    """Singular values of C_a^T S C_b over the occupied columns (1 iff the two
    occupied subspaces coincide).  Occupied columns only, please."""
    M = np.asarray(mo_a).T @ S @ np.asarray(mo_b)
    return np.linalg.svd(M, compute_uv=False)


def lightweight_check(states: list[StateSnapshot],
                      thr: DiagnosticsThresholds) -> tuple[bool, dict]:
    """Closed-shell consistency across one direction's displacement points."""
    ev = {
        "all_converged": all(s.converged is not False for s in states),
        "patterns": [occupation_pattern(s.occupations) for s in states],
    }
    ev["pattern_consistent"] = len(set(ev["patterns"])) == 1
    ok = ev["all_converged"] and (ev["pattern_consistent"]
                                  or not thr.occ_must_match)
    return ok, ev


def same_branch_full(snap_lo: StateSnapshot, snap_hi: StateSnapshot,
                     thr: DiagnosticsThresholds) -> tuple[bool, dict]:
    """Full same-branch criterion (stage D): occupation pattern, occupied-
    subspace overlap, <S^2> drift and same-geometry high-precision energy
    pairing.  Any failure quarantines the direction."""
    ev: dict = {}
    checks: list[bool] = []
    p_lo, p_hi = occupation_pattern(snap_lo.occupations), \
        occupation_pattern(snap_hi.occupations)
    ev["occ_pattern"] = (p_lo, p_hi)
    checks.append(p_lo == p_hi)
    if (snap_lo.mo_coeff is not None and snap_hi.mo_coeff is not None
            and snap_lo.ao_overlap is not None):
        sv = occ_occ_overlap(snap_lo.mo_coeff, snap_hi.mo_coeff,
                             snap_lo.ao_overlap)
        ev["occ_overlap_min"] = float(sv.min())
        checks.append(ev["occ_overlap_min"] >= thr.occ_overlap_min)
    if snap_lo.s2 is not None and snap_hi.s2 is not None and thr.s2_tol:
        ev["ds2"] = abs(snap_lo.s2 - snap_hi.s2)
        checks.append(ev["ds2"] <= thr.s2_tol)
    if snap_lo.energy is not None and snap_hi.energy is not None:
        ev["d_energy"] = abs(snap_lo.energy - snap_hi.energy)
        checks.append(ev["d_energy"] <= thr.energy_pair_tol)
    ev["checks"] = checks
    return all(checks), ev


def near_degenerate_flag(snapshots: list[StateSnapshot],
                         homo_lumo_gaps: list[float] | None = None,
                         gap_tol: float = 1e-3) -> bool | None:
    """'Branch-fragile' marker near orbital degeneracy.  With no gap data
    (current backends do not yet export it) returns None = unknown."""
    if homo_lumo_gaps is None:
        return None
    return min(homo_lumo_gaps) < gap_tol
