"""Probe direction generation (design doc v0.2 section 7.2).

Kinds:
  rigid      translation/rotation generators; gradients along these are known
             analytically (zero force/torque) and are NEVER computed
  breathing  normalised radial (COM) direction, O1NumHess-style 7th direction
  random     seeded orthonormal set (QR), seeds recorded for replay
  subspace   eigenvectors of a supplied cheap Hessian (e.g. xTB), lowest first
             (target-subspace candidates)
  coloring   fp32hess CPR probes (distance-2 colouring of the r_c neighbour
             graph): the local pattern of fp32hess.recover is exactly
             determined by them
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .systems import Geometry
from .vib import internal_basis, mass_weight, mw_vector_to_cartesian


@dataclass
class Direction:
    vec: np.ndarray
    kind: str
    provenance: dict = field(default_factory=dict)


class DirectionSet:
    def __init__(self, directions: list[Direction] | None = None):
        self.directions: list[Direction] = list(directions or [])

    def add(self, d: Direction) -> None:
        v = np.asarray(d.vec, float)
        self.directions.append(Direction(v / np.linalg.norm(v), d.kind,
                                         d.provenance))

    def by_kind(self, *kinds: str) -> "DirectionSet":
        return DirectionSet([d for d in self.directions if d.kind in kinds])

    @property
    def computable(self) -> "DirectionSet":
        return self.by_kind("random", "subspace", "breathing", "cartesian",
                            "coloring")

    def matrix(self) -> np.ndarray:
        """U with normalised columns (n_dof, m)."""
        if not self.directions:
            raise ValueError("empty direction set")
        U = np.array([d.vec for d in self.directions]).T
        return U / np.linalg.norm(U, axis=0, keepdims=True)

    def __len__(self):
        return len(self.directions)

    def __iter__(self):
        return iter(self.directions)


def rigid_directions(geometry: Geometry) -> DirectionSet:
    """6 (or 5 if linear) Cartesian rigid motions (uniform translations and
    rotations about the COM), orthonormalised; these span the null space of
    the Cartesian Hessian at a stationary point.  kind='rigid', never sent
    to a backend."""
    X = geometry.coords_bohr
    m = geometry.masses
    com = (m[:, None] * X).sum(0) / m.sum()
    R = X - com
    gens = []
    for k in range(3):
        t = np.zeros((len(m), 3))
        t[:, k] = 1.0
        gens.append(t.ravel())
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        gens.append(np.cross(np.broadcast_to(e, R.shape), R).ravel())
    A = np.array(gens).T
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    keep = s > 1e-6 * s[0]
    ds = DirectionSet()
    for j in range(keep.sum()):
        ds.add(Direction(U[:, j], "rigid", {"index": j}))
    return ds


def breathing(geometry: Geometry) -> Direction:
    X = geometry.coords_bohr
    m = geometry.masses
    com = (m[:, None] * X).sum(0) / m.sum()
    v = (X - com).ravel()
    return Direction(v / np.linalg.norm(v), "breathing", {})


def cartesian_directions(n_dof: int) -> DirectionSet:
    """All 3N canonical Cartesian axes (kind='cartesian'); the full-recovery
    basis.  Includes rigid components; used by FullCartesianRecovery."""
    ds = DirectionSet()
    for j in range(n_dof):
        e = np.zeros(n_dof)
        e[j] = 1.0
        ds.add(Direction(e, "cartesian", {"axis": j}))
    return ds


def coloring_directions(geometry: Geometry, r_c_ang: float) -> DirectionSet:
    """fp32hess.recover.coloring_probes: one probe per (colour, Cartesian
    component); probes of one colour share no common neighbour within r_c
    (Angstrom), so their responses separate exactly on the local pattern."""
    from .systems import load_fp32hess
    fp = load_fp32hess()
    U = fp.recover.coloring_probes(geometry.coords_bohr, r_c_ang)
    ds = DirectionSet()
    for j in range(U.shape[1]):
        ds.add(Direction(U[:, j], "coloring",
                         {"r_c_ang": r_c_ang, "color": j // 3, "axis": j % 3}))
    return ds


def random_directions(n_dof: int, m: int, seed: int) -> DirectionSet:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n_dof, m)))
    ds = DirectionSet()
    for j in range(m):
        ds.add(Direction(Q[:, j], "random", {"seed": seed, "index": j}))
    return ds


def subspace_directions(H_cheap: np.ndarray, geometry: Geometry,
                        k_low: int = 6) -> DirectionSet:
    """Lowest-k vibrational modes of a supplied cheap Hessian (same units as
    the production Hessian: Hartree/bohr^2, Cartesian), mapped from
    mass-weighted to Cartesian displacements (x = M^-1/2 u) and normalised.
    These are the target-subspace candidates."""
    n = H_cheap.shape[0]
    B = internal_basis(geometry.coords_bohr, geometry.masses)
    D = mass_weight(H_cheap, geometry.masses)
    Dint = B.T @ D @ B
    lam, C = np.linalg.eigh(0.5 * (Dint + Dint.T))
    order = np.argsort(lam)
    ds = DirectionSet()
    for j in order[:k_low]:
        w = mw_vector_to_cartesian(B @ C[:, j], geometry.masses)
        ds.add(Direction(w, "subspace", {"eigenvalue": float(lam[j]),
                                         "rank": int(j)}))
    return ds
