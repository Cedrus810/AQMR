"""Synthetic ground truth and error injection (stage B0 deliverable).

Purpose: validate every estimator and the controller against *known* error
sources before any real electronic-structure call.  The injection catalogue
maps one-to-one onto the error model of design-doc v0.2 section 4.1:

  truncation        exact: double-sided response error = k * h^2 (quartic model)
  random            gradient noise sigma per call -> response error ~ sigma/h
  equal bias        delta added to every gradient at one config; cancels in
                    double-sided responses (that is WHY double-sided is default)
  opposite bias     +b at +h, -b at -h, h-independent: response error ~ b/h
                    (deterministic, mimics random by its 1/h signature)
  grid-like bias    +b proportional to h, opposite signs: response error ~ h^0
                    (slope 0 signature).  Odd in the sign, so it is invisible
                    to the symmetry estimator g+ + g- - 2 g0; whether this
                    models C1's grid-weight asymmetry is unverified.
  branch flip       a fraction of calls is evaluated on a second Hessian

Signatures in the y(h) error slope: truncation +2, random -1, grid-like 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Hessian models (Cartesian 3N x 3N, Hartree/bohr^2 units by convention)


def chain_hessian(n_atoms: int, k11: float = 0.5, k12: float = 0.05,
                  k13: float = 0.01) -> np.ndarray:
    """Banded Hessian coupling atom blocks up to second neighbours (local,
    alkane-like topology).  Symmetric positive semi-definite by construction."""
    n = 3 * n_atoms
    H = np.zeros((n, n))
    for i in range(n_atoms):
        H[3 * i:3 * i + 3, 3 * i:3 * i + 3] += k11 * np.eye(3)
    for i in range(n_atoms - 1):
        H[3 * i:3 * i + 3, 3 * (i + 1):3 * (i + 1) + 3] += k12 * np.eye(3)
        H[3 * (i + 1):3 * (i + 1) + 3, 3 * i:3 * i + 3] += k12 * np.eye(3)
    for i in range(n_atoms - 2):
        H[3 * i:3 * i + 3, 3 * (i + 2):3 * (i + 2) + 3] += k13 * np.eye(3)
        H[3 * (i + 2):3 * (i + 2) + 3, 3 * i:3 * i + 3] += k13 * np.eye(3)
    return 0.5 * (H + H.T)


def delocalized_hessian(n_atoms: int, decay: float = 0.5) -> np.ndarray:
    """Long-range couplings decaying as d^-decay in atom-index distance
    (conjugated-chain stand-in).  Diagonal lifted for Gershgorin SPD."""
    n = 3 * n_atoms
    A = np.arange(n_atoms)
    D = np.abs(A[:, None] - A[None]) + np.eye(n_atoms)
    C = D.astype(float) ** (-decay)
    np.fill_diagonal(C, 0.0)
    H = np.kron(C, np.full((3, 3), 0.02))
    diag = np.repeat(0.5 + 3 * 0.02 * C.sum(1), 3)
    H += np.diag(diag)
    return 0.5 * (H + H.T)


def random_hessian(n_atoms: int, seed: int = 0, scale: float = 0.3) -> np.ndarray:
    n = 3 * n_atoms
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    H = 0.5 * (A + A.T)
    H -= np.diag(np.diag(H))
    H += np.diag(np.full(n, scale + np.abs(H).sum(1).max()))
    return 0.5 * (H + H.T)


# ---------------------------------------------------------------------------
# gradient-field models (exact gradients, truncation comes from quartic term)


class QuadraticModel:
    """E(x) = 0.5 x^T H x, g(x) = H x.  Finite differences are exact."""

    def __init__(self, H: np.ndarray):
        self.H = 0.5 * (H + H.T)

    def energy(self, x: np.ndarray) -> float:
        return 0.5 * float(x @ self.H @ x)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return self.H @ x

    def true_response(self, v: np.ndarray) -> np.ndarray:
        return self.H @ v


class QuarticModel(QuadraticModel):
    """Adds k/4 * sum_i x_i^4, so g_i += k x_i^3 and the double-sided response
    error is exactly k * h^2 * v^3 (component-wise), i.e. pure O(h^2)."""

    def __init__(self, H: np.ndarray, quartic: float = 50.0):
        super().__init__(H)
        self.k4 = quartic

    def energy(self, x: np.ndarray) -> float:
        return super().energy(x) + 0.25 * self.k4 * float(np.sum(x ** 4))

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return super().gradient(x) + self.k4 * x ** 3

    def true_response(self, v: np.ndarray) -> np.ndarray:
        return super().true_response(v)  # response limit h -> 0


# ---------------------------------------------------------------------------
# error injection


@dataclass
class InjectionSpec:
    """Per-PrecisionMode error spec.  Modes not listed are computed exactly.

    Keys: sigma_grad, equal_bias, plus_bias, opposite_bias, grid_like,
    branch_to (+branch_prob), occ_flip.  Bias values are vectors (or scalars
    broadcast to the gradient shape).
    """

    by_mode: dict = field(default_factory=dict)
    seed: int = 0

    def for_mode(self, label: str) -> dict:
        return self.by_mode.get(label, {})


def _check_keys(spec: dict) -> None:
    allowed = {"sigma_grad", "equal_bias", "plus_bias", "opposite_bias",
               "grid_like", "branch_to", "branch_prob", "occ_flip"}
    bad = set(spec) - allowed
    if bad:
        raise KeyError(f"unknown injection keys {sorted(bad)}; allowed {sorted(allowed)}")


class SyntheticGroundTruth:
    """Applies InjectionSpec to a model; used by SyntheticBackend.

    Deterministic: the random stream depends on (seed, call_counter), so a
    recorded run replays exactly.
    """

    def __init__(self, model: QuadraticModel, injection: InjectionSpec | None = None,
                 reference_mode: str = "p_ref"):
        self.model = model
        self.injection = injection or InjectionSpec()
        self.reference_mode = reference_mode
        self._counter = 0

    # exact-plus-error gradient at x, evaluated "at mode" (used by backend)
    def gradient(self, x: np.ndarray, v_unit: np.ndarray, h: float, sign: int,
                 mode_label: str) -> tuple[np.ndarray, dict]:
        self._counter += 1
        spec = self.injection.for_mode(mode_label)
        _check_keys(spec)
        rng = np.random.default_rng(
            [self.injection.seed, self._counter]
        )
        H_eff = self.model.H
        if "branch_to" in spec and rng.random() < spec.get("branch_prob", 0.0):
            H_eff = spec["branch_to"]
            branch = True
        else:
            branch = False
        # a different branch changes the local curvature; emulate by evaluating
        # the model of the other branch at x when flipped
        g = self._model_gradient(H_eff, x)
        meta = {"branch_flip": branch}
        if "sigma_grad" in spec and spec["sigma_grad"] > 0:
            noise = rng.standard_normal(g.shape) * spec["sigma_grad"]
            g = g + noise
        if "equal_bias" in spec:
            g = g + np.asarray(spec["equal_bias"], float)
        if "plus_bias" in spec and sign > 0:
            # one-sided constant bias: the only injection visible to the
            # symmetry estimator (s(h) ~ 1/h^2)
            g = g + np.asarray(spec["plus_bias"], float)
        if "opposite_bias" in spec:
            g = g + sign * np.asarray(spec["opposite_bias"], float)
        if "grid_like" in spec:
            # response shift ~ h^0: gradient bias must scale with h
            g = g + sign * h * np.asarray(spec["grid_like"], float)
        if spec.get("occ_flip") and sign > 0:
            # occupation pattern differs between the +/- points -> the
            # lightweight state check must flag this direction
            meta["occ_flip"] = True
        return g, meta

    def _model_gradient(self, H_eff: np.ndarray, x: np.ndarray) -> np.ndarray:
        # non-quadratic quartic term only applies to the base model
        base = H_eff @ x
        if isinstance(self.model, QuarticModel) and H_eff is self.model.H:
            base = base + self.model.k4 * x ** 3
        return base

    def energy(self, x: np.ndarray) -> float:
        return self.model.energy(x)

    def true_response(self, v: np.ndarray) -> np.ndarray:
        return self.model.H @ v
