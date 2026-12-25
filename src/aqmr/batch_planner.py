"""P2 frame planner and Cartesian Hessian assembly.

The planner expands one frame into point requests only after the reference
identity is known.  Positive/negative points share a group so the executor can
reserve and dispatch them atomically with respect to the call budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .batch_quality import rotation_generators, translation_generators
from .batch_schema import Frame, PointRequest, Protocol, Reference


class IncompleteHessian(RuntimeError):
    pass


@dataclass(frozen=True)
class FDTask:
    request: PointRequest
    group_id: str
    direction_index: int
    sign: int
    magnitude: int
    role: str


@dataclass
class FDPlan:
    frame: Frame
    protocol: Protocol
    reference: Reference
    reference_energy: float
    reference_gradient: np.ndarray
    directions: np.ndarray
    rigid_basis: np.ndarray
    rigid_response: np.ndarray
    tasks: list[FDTask]
    groups: list[list[FDTask]]
    holdout_tasks: list[FDTask]
    generation: dict

    @property
    def all_tasks(self) -> list[FDTask]:
        return self.tasks + self.holdout_tasks


def rigid_system(frame: Frame, gradient: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    generators = translation_generators(frame.n_atoms) + rotation_generators(frame.R_bohr)
    gmat = np.column_stack(generators)
    u, singular, _ = np.linalg.svd(gmat, full_matrices=False)
    tol = max(gmat.shape) * np.finfo(float).eps * (singular[0] if singular.size else 1.0)
    rank = int(np.sum(singular > tol))
    basis = u[:, :rank]
    # Transform the original generator responses into the orthonormal basis.
    coeff = np.linalg.lstsq(basis, gmat, rcond=None)[0]
    original_y = np.zeros((frame.n_dof, len(generators)))
    for k in range(3):
        w = np.zeros((3, 3))
        w[(k + 1) % 3, (k + 2) % 3] = 1.0
        w[(k + 2) % 3, (k + 1) % 3] = -1.0
        original_y[:, 3 + k] = (np.asarray(gradient).reshape(-1, 3) @ w.T).ravel()
    response = original_y @ coeff.T @ np.linalg.inv(coeff @ coeff.T)
    return basis, response, rank


def _point_policy(protocol: Protocol) -> dict:
    p = protocol.values
    return {"kind": "gradient", "path": p.get("path", "fd"),
            "engine": p["engine"], "conv_tol": p.get("conv_tol", 1e-10),
            "orbital_grad_tol": p.get("orbital_grad_tol", p.get("conv_tol_grad")),
            "grid_level": p.get("grid_level"), "cold_start": p.get("cold_start", False)}


def _tasks_for_direction(frame: Frame, protocol: Protocol, reference: Reference,
                         vec: np.ndarray, h: float, sided: str, index: int,
                         role: str, seed: int) -> tuple[list[FDTask], str]:
    signs = {"double": ((1, 1), (-1, 1)),
             "single": ((1, 1),),
             "double4": ((1, 1), (-1, 1), (2, 1), (-2, 1))}[sided]
    group_id = f"{role}-{index:06d}-{sided}"
    tasks = []
    policy = _point_policy(protocol)
    for sign, magnitude in signs:
        coords = frame.R_bohr + sign * magnitude * h * vec.reshape(-1, 3)
        req = PointRequest(reference.identity, coords, policy, role)
        tasks.append(FDTask(req, group_id, index, sign, magnitude, role))
    return tasks, group_id


def plan_fd_frame(frame: Frame, protocol: Protocol, reference: Reference,
                  reference_energy: float, reference_gradient: np.ndarray,
                  h: float = 0.005, holdout_h: float = 0.001,
                  n_holdout: int = 4, seed: int = 0,
                  sided: str = "double") -> FDPlan:
    if h <= 0 or holdout_h <= 0:
        raise ValueError("finite-difference steps must be positive")
    rigid, yrigid, rank = rigid_system(frame, reference_gradient)
    # Complement of the rigid subspace in Cartesian coordinates.
    _, _, vt = np.linalg.svd(rigid.T, full_matrices=True)
    internal = vt[rank:].T
    generation = {"path": "fd", "sided": sided, "h_bohr": float(h),
                  "holdout_h_bohr": float(holdout_h), "rigid_rank": rank,
                  "n_internal": internal.shape[1], "seed": int(seed),
                  "assembly": "H_raw=Y B^-1; H_sym=(H_raw+H_raw.T)/2"}
    tasks, groups = [], []
    for j in range(internal.shape[1]):
        group, gid = _tasks_for_direction(frame, protocol, reference,
                                          internal[:, j], h, sided, j, "fit", seed)
        tasks.extend(group)
        groups.append(group)
    holdout = []
    rng = np.random.default_rng(seed + 10_000)
    for j in range(int(n_holdout)):
        v = rng.standard_normal(frame.n_dof)
        v /= np.linalg.norm(v)
        group, _ = _tasks_for_direction(frame, protocol, reference, v,
                                        holdout_h, "double", j, "holdout", seed)
        holdout.extend(group)
    return FDPlan(frame, protocol, reference, float(reference_energy),
                  np.asarray(reference_gradient, float), internal, rigid, yrigid,
                  tasks, groups, holdout, generation)


def _response_from_points(plan: FDPlan, task: FDTask, lookup) -> tuple[np.ndarray, dict]:
    points = []
    rec = {"v": None, "h": plan.generation["h_bohr"], "e0": plan.reference_energy}
    # The direction vector is recoverable from the requested point and R.
    if task.sign in (-2, 2):
        v = (task.request.coords_bohr - plan.frame.R_bohr).ravel() / (task.sign * task.magnitude * rec["h"])
    elif task.sign in (-1, 1):
        v = (task.request.coords_bohr - plan.frame.R_bohr).ravel() / (task.sign * rec["h"])
    else:
        raise ValueError("zero-sign tasks are represented by the cached reference")
    rec["v"] = v
    needed = {"double": (1, -1), "double4": (1, -1, 2, -2), "single": (1,)}[plan.generation["sided"]]
    group = next(g for g in plan.groups if g[0].group_id == task.group_id)
    by_sign = {t.sign: t for t in group}
    for sign in needed:
        if sign == 1:
            result = lookup(by_sign[sign].request)
            if result is None:
                raise IncompleteHessian(f"missing point {by_sign[sign].request.identity}")
            points.append((sign, result))
            rec["e_plus"] = result.energy_eh
        elif sign == -1:
            result = lookup(by_sign[sign].request)
            if result is None:
                raise IncompleteHessian(f"missing point {by_sign[sign].request.identity}")
            points.append((sign, result))
            rec["e_minus"] = result.energy_eh
        else:
            result = lookup(by_sign[sign].request)
            if result is None:
                raise IncompleteHessian(f"missing point {by_sign[sign].request.identity}")
            points.append((sign, result))
    d = {sign: result.gradient for sign, result in points}
    h = rec["h"]
    if plan.generation["sided"] == "double":
        y = (d[1] - d[-1]) / (2 * h)
    elif plan.generation["sided"] == "single":
        y = (d[1] - plan.reference_gradient) / h
    else:
        y = (8 * (d[1] - d[-1]) - (d[2] - d[-2])) / (12 * h)
    return y, rec


def assemble_fd(plan: FDPlan, lookup, reference_H: np.ndarray | None = None) -> dict:
    missing = [g[0].group_id for g in plan.groups
               if any(lookup(t.request) is None for t in g)]
    if missing:
        raise IncompleteHessian(f"{len(missing)} fit groups incomplete: {missing[:3]}")
    ycols, direction_records = [], []
    for group in plan.groups:
        y, rec = _response_from_points(plan, group[0], lookup)
        rec["y"] = y
        ycols.append(y)
        direction_records.append(rec)
    Yint = np.column_stack(ycols)
    basis = np.column_stack([plan.directions, plan.rigid_basis])
    Y = np.column_stack([Yint, plan.rigid_response])
    try:
        H_raw = np.linalg.solve(basis.T, Y.T).T
    except np.linalg.LinAlgError as exc:
        raise IncompleteHessian("singular Cartesian assembly basis") from exc
    H_sym = 0.5 * (H_raw + H_raw.T)
    holdout = []
    for task in plan.holdout_tasks:
        if task.sign != 1:
            continue
        # Holdout uses a double stencil irrespective of the fit stencil.
        minus = next((t for t in plan.holdout_tasks
                      if t.direction_index == task.direction_index and t.sign == -1), None)
        if minus is None:
            continue
        plus_result, minus_result = lookup(task.request), lookup(minus.request)
        if plus_result is None or minus_result is None:
            continue
        v = (task.request.coords_bohr - plan.frame.R_bohr).ravel() / plan.generation["holdout_h_bohr"]
        y = (plus_result.gradient - minus_result.gradient) / (2 * plan.generation["holdout_h_bohr"])
        rec = {"v": v, "y": y, "h": plan.generation["holdout_h_bohr"],
               "e0": plan.reference_energy, "e_plus": plus_result.energy_eh,
               "e_minus": minus_result.energy_eh,
               "residual": float(np.linalg.norm(H_sym @ v - y))}
        if reference_H is not None:
            rec["Hv_ref"] = np.asarray(reference_H) @ v
        holdout.append(rec)
    return {"H_raw": H_raw, "H_sym": H_sym,
            "directions": direction_records, "holdout": holdout,
            "generation": plan.generation,
            "n_fit_groups": len(plan.groups), "n_fit_points": len(plan.tasks)}
