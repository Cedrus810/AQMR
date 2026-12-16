"""Unified E/F/H quality report shared by native and finite-difference paths."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class QualityRules:
    require_finite: bool = True
    require_converged: bool = True
    require_spin_evidence: bool = False
    max_asym: float | None = None
    max_translation_residual: float | None = None
    max_rotation_residual: float | None = None
    max_direction_error: float | None = None
    max_energy_gradient_residual: float | None = None
    max_holdout_residual: float | None = None
    geometry_atol_bohr: float = 1e-7
    frequency_mad_max: float | None = None
    frequency_max_error: float | None = None
    require_negative_mode_match: bool = False


def rotation_generators(coords_bohr: np.ndarray) -> list[np.ndarray]:
    r = np.asarray(coords_bohr, float)
    generators = []
    for k in range(3):
        w = np.zeros((3, 3))
        w[(k + 1) % 3, (k + 2) % 3] = 1.0
        w[(k + 2) % 3, (k + 1) % 3] = -1.0
        generators.append((r @ w.T).ravel())
    return generators


def translation_generators(n_atoms: int) -> list[np.ndarray]:
    return [np.tile(np.eye(3)[k], n_atoms) for k in range(3)]


def _limit(name: str, value: float, limit: float | None) -> list[str]:
    if limit is not None and not np.isfinite(value):
        return [f"{name}: non-finite residual"]
    if limit is not None and value > limit:
        return [f"{name}: {value:.6g} > {limit:.6g}"]
    return []


def quality_report(frame, energy_eh: float, gradient: np.ndarray,
                   H_raw: np.ndarray, rules: QualityRules,
                   state: dict | None = None,
                   directions: list[dict] | None = None,
                   reference: dict | None = None) -> dict[str, Any]:
    """Check raw arrays without repairing them.

    ``directions`` entries may contain ``v``, ``y`` and optional ``Hv_ref``,
    ``e_plus/e0/e_minus`` and ``h``.  Translation checks are per axis and per
    output component; unlike row sums they cannot cancel an axis permutation.
    """
    g = np.asarray(gradient, float).ravel()
    h = np.asarray(H_raw, float)
    r = np.asarray(frame.R_bohr, float)
    n = frame.n_dof
    failures: list[str] = []
    checks: dict[str, Any] = {}
    finite = bool(np.isfinite(energy_eh) and np.isfinite(g).all() and np.isfinite(h).all())
    checks["finite"] = finite
    checks["dims_ok"] = bool(g.shape == (n,) and h.shape == (n, n) and r.shape == (frame.n_atoms, 3))
    if rules.require_finite and not finite:
        failures.append("non-finite E/g/H")
    if not checks["dims_ok"]:
        return {"status": "quarantined", "passed": False, "failures": failures + ["bad dimensions"], "checks": checks}
    state = state or {}
    converged = bool(state.get("converged", True))
    checks["converged"] = converged
    if rules.require_converged and not converged:
        failures.append("SCF/reference not converged")
    if rules.require_spin_evidence and frame.multiplicity > 1:
        if not state.get("occupations") or state.get("s2") is None:
            failures.append("UKS spin evidence is incomplete")

    asym = float(np.max(np.abs(h - h.T)))
    checks["asym_max"] = asym
    failures += _limit("asym", asym, rules.max_asym)

    trans = translation_generators(frame.n_atoms)
    hv_trans = np.column_stack([h @ v for v in trans])
    checks["translation_max_by_axis"] = np.max(np.abs(hv_trans), axis=0).tolist()
    checks["translation_max"] = float(np.max(np.abs(hv_trans)))
    failures += _limit("translation", checks["translation_max"], rules.max_translation_residual)

    rot = rotation_generators(r)
    # H(Omega R) = Omega g = -Omega F, including at non-stationary frames.
    hv_rot = np.column_stack([h @ v for v in rot])
    expected = []
    for k in range(3):
        w = np.zeros((3, 3))
        w[(k + 1) % 3, (k + 2) % 3] = 1.0
        w[(k + 2) % 3, (k + 1) % 3] = -1.0
        expected.append((g.reshape(-1, 3) @ w.T).ravel())
    rot_res = hv_rot - np.column_stack(expected)
    checks["rotation_max_by_axis"] = np.max(np.abs(rot_res), axis=0).tolist()
    checks["rotation_max"] = float(np.max(np.abs(rot_res)))
    failures += _limit("rotation", checks["rotation_max"], rules.max_rotation_residual)

    direction_errors = []
    eg_residuals = []
    for i, rec in enumerate(directions or []):
        v = np.asarray(rec["v"], float).ravel()
        y = np.asarray(rec["y"], float).ravel()
        if "Hv_ref" in rec:
            err = float(np.max(np.abs(y - np.asarray(rec["Hv_ref"], float).ravel())))
            direction_errors.append(err)
            failures += _limit(f"direction[{i}]", err, rules.max_direction_error)
        if "residual" in rec:
            failures += _limit(f"holdout[{i}]", float(rec["residual"]),
                               rules.max_holdout_residual)
        keys = ("e_plus", "e0", "e_minus", "h")
        if all(k in rec and rec[k] is not None for k in keys):
            hh = float(rec["h"])
            if hh == 0:
                failures.append(f"direction[{i}]: zero finite-difference step")
                continue
            energy_curvature = (rec["e_plus"] - 2 * rec["e0"] + rec["e_minus"]) / hh**2
            residual = abs(float(energy_curvature - v @ y))
            eg_residuals.append(residual)
            failures += _limit(f"energy_gradient[{i}]", residual,
                               rules.max_energy_gradient_residual)
    checks["direction_error_max"] = max(direction_errors, default=None)
    checks["energy_gradient_residual_max"] = max(eg_residuals, default=None)

    comparison = None
    if reference is not None:
        comparison = compare_to_reference(h, reference, rules)
        checks["reference"] = comparison
        failures += comparison.get("failures", [])
    return {"status": "checked" if not failures else "quarantined",
            "passed": not failures, "failures": failures, "checks": checks,
            "rules": rules.__dict__, "reference": comparison}


def compare_to_reference(H: np.ndarray, reference: dict, rules: QualityRules) -> dict:
    """Compare raw Cartesian H; optionally compare projected frequencies."""
    ref = np.asarray(reference["H"], float)
    h = np.asarray(H, float)
    if h.shape != ref.shape:
        return {"passed": False, "failures": ["reference H shape mismatch"]}
    delta = h - ref
    out = {"h_mae": float(np.mean(np.abs(delta))),
           "h_maxabs": float(np.max(np.abs(delta))), "failures": []}
    if reference.get("wavenumbers") is not None and reference.get("wavenumbers_candidate") is not None:
        a = np.asarray(reference["wavenumbers"], float)
        b = np.asarray(reference["wavenumbers_candidate"], float)
        if a.shape == b.shape:
            d = np.abs(b - a)
            out["frequency_mad"] = float(np.mean(d))
            out["frequency_max_error"] = float(np.max(d))
            out["negative_modes_ref"] = int(np.sum(a < 0))
            out["negative_modes_candidate"] = int(np.sum(b < 0))
            if rules.frequency_mad_max is not None and out["frequency_mad"] > rules.frequency_mad_max:
                out["failures"].append("frequency MAD exceeds rule")
            if rules.frequency_max_error is not None and out["frequency_max_error"] > rules.frequency_max_error:
                out["failures"].append("frequency max error exceeds rule")
            if rules.require_negative_mode_match and out["negative_modes_ref"] != out["negative_modes_candidate"]:
                out["failures"].append("negative mode count mismatch")
        else:
            out["failures"].append("frequency array shape mismatch")
    elif (rules.frequency_mad_max is not None or rules.frequency_max_error is not None
          or rules.require_negative_mode_match):
        out["failures"].append("frequency comparison unavailable")
    return out
