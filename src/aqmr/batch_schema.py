"""Canonical identities and immutable records for the Hessian label pipeline.

Physical cache keys never use sample names, source paths or rounded geometry.
The source/split mapping is kept separately so duplicates can be detected and
reported without making different physical requests miss each other.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0"


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def array_digest(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array, dtype="<f8")
    if a.ndim == 0:
        a = a.reshape(1)
    if not np.isfinite(a).all():
        raise ValueError("cannot hash a non-finite array")
    a = a.copy()
    a[a == 0] = 0.0  # canonicalise negative zero
    h = hashlib.sha256()
    h.update(str(a.shape).encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    """Replace one file atomically on the same filesystem (single writer)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{id(payload):x}.tmp")
    with tmp.open("wb") as fh:
        fh.write(payload)
        fh.flush()
        import os
        os.fsync(fh.fileno())
    tmp.replace(path)


def atomic_write_json(path: str | Path, value: Any) -> None:
    atomic_write_bytes(path, canonical_json(value) + b"\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


@dataclass(frozen=True)
class Protocol:
    values: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.values, dict) or not self.values:
            raise ValueError("protocol must be a non-empty object")
        canonical_json(self.values)  # rejects NaN and non-JSON values
        required = ("engine", "engine_version", "method", "basis", "spin_form")
        missing = [k for k in required if k not in self.values]
        if missing:
            raise ValueError(f"protocol missing required fields: {missing}")

    @property
    def identity(self) -> str:
        return digest({"schema": SCHEMA_VERSION, "protocol": self.values})

    def to_dict(self) -> dict:
        return dict(self.values)

    def with_values(self, **updates: Any) -> "Protocol":
        return Protocol({**self.values, **updates})


@dataclass(frozen=True)
class Frame:
    Z: tuple[int, ...]
    R_bohr: np.ndarray
    charge: int
    multiplicity: int
    target_state: str = "ground"
    constraints: tuple[str, ...] = ()
    source: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        z = np.asarray(self.Z)
        r = np.asarray(self.R_bohr, dtype=np.float64)
        if z.ndim != 1 or z.size == 0 or not np.issubdtype(z.dtype, np.integer):
            raise ValueError("Z must be a non-empty integer vector")
        if (z <= 0).any():
            raise ValueError("atomic numbers must be positive")
        if r.shape != (len(z), 3) or r.dtype.byteorder not in ("=", "<"):
            if r.shape != (len(z), 3):
                raise ValueError("R_bohr must have shape (N, 3)")
        if not np.isfinite(r).all():
            raise ValueError("non-finite coordinates")
        charge = int(self.charge)
        multiplicity = int(self.multiplicity)
        if charge != self.charge or multiplicity != self.multiplicity:
            raise ValueError("charge and multiplicity must be integers")
        n_electrons = int(z.sum()) - charge
        if n_electrons < 0:
            raise ValueError("charge removes more electrons than the frame contains")
        unpaired = multiplicity - 1
        if multiplicity < 1 or unpaired > n_electrons or (n_electrons - unpaired) % 2:
            raise ValueError(
                f"incompatible electron count/multiplicity: n_e={n_electrons}, "
                f"mult={multiplicity}")
        object.__setattr__(self, "Z", tuple(int(x) for x in z))
        # + 0.0 canonicalises negative zero before the coordinates are hashed.
        object.__setattr__(self, "R_bohr", np.ascontiguousarray(r + 0.0, dtype="<f8"))
        object.__setattr__(self, "charge", charge)
        object.__setattr__(self, "multiplicity", multiplicity)

    @property
    def n_atoms(self) -> int:
        return len(self.Z)

    @property
    def n_dof(self) -> int:
        return 3 * self.n_atoms

    @property
    def identity_payload(self) -> dict:
        return {"Z": list(self.Z), "R_bohr": self.R_bohr.tolist(),
                "charge": self.charge, "multiplicity": self.multiplicity,
                "target_state": self.target_state,
                "constraints": list(self.constraints)}

    @property
    def identity(self) -> str:
        return digest({"schema": SCHEMA_VERSION, "frame": self.identity_payload})

    @classmethod
    def from_mapping(cls, row: dict, angstrom: bool = False) -> "Frame":
        from .orca import BOHR
        r = np.asarray(row["R_A"] if angstrom else row["R_bohr"], dtype=np.float64)
        if angstrom:
            r = r / BOHR
        source = {k: row[k] for k in ("frame_id", "split", "idx", "source_file")
                  if k in row}
        return cls(tuple(row["Z"]), r, row.get("charge", row.get("Q", 0)),
                   row.get("multiplicity", row.get("mult", 1)),
                   row.get("target_state", "ground"),
                   tuple(row.get("constraints", ())), source)


@dataclass(frozen=True)
class Reference:
    frame_id: str
    protocol_id: str
    summary: dict
    density_path: str | None = None
    density_sha256: str | None = None
    replicate_id: str = "main"

    def __post_init__(self) -> None:
        if self.density_path is not None and not self.density_sha256:
            raise ValueError("reference density requires a checksum")
        canonical_json(self.summary)

    @property
    def identity_payload(self) -> dict:
        return {"frame_id": self.frame_id, "protocol_id": self.protocol_id,
                "summary": self.summary, "density_sha256": self.density_sha256,
                "replicate_id": self.replicate_id}

    @property
    def identity(self) -> str:
        return digest({"schema": SCHEMA_VERSION, "reference": self.identity_payload})


@dataclass(frozen=True)
class PointRequest:
    reference_id: str
    coords_bohr: np.ndarray
    policy: dict
    role: str
    replicate_id: str = "main"

    def __post_init__(self) -> None:
        r = np.asarray(self.coords_bohr, dtype=np.float64)
        if r.ndim != 2 or r.shape[1] != 3 or not np.isfinite(r).all():
            raise ValueError("point coordinates must be finite (N, 3)")
        canonical_json(self.policy)
        object.__setattr__(self, "coords_bohr", np.ascontiguousarray(r + 0.0, dtype="<f8"))

    @property
    def identity_payload(self) -> dict:
        return {"reference_id": self.reference_id,
                "coords_bohr": self.coords_bohr.tolist(), "policy": self.policy,
                "replicate_id": self.replicate_id}

    @property
    def identity(self) -> str:
        return digest({"schema": SCHEMA_VERSION, "point": self.identity_payload})


@dataclass
class PointResult:
    point_id: str
    energy_eh: float
    gradient: np.ndarray
    state: dict
    cost: dict
    provenance: dict

    def payload(self) -> dict:
        return {"schema": SCHEMA_VERSION, "point_id": self.point_id,
                "energy_eh": self.energy_eh, "gradient": self.gradient.tolist(),
                "state": self.state, "cost": self.cost,
                "provenance": self.provenance}


@dataclass
class HessianRecord:
    frame_id: str
    protocol_id: str
    path: str
    generation: dict
    energy_eh: float
    gradient: np.ndarray
    H_raw: np.ndarray
    quality: dict
    cost: dict
    parents: list[str]

    @property
    def identity_payload(self) -> dict:
        return {"frame_id": self.frame_id, "protocol_id": self.protocol_id,
                "path": self.path, "generation": self.generation,
                "energy_eh": self.energy_eh, "gradient_sha256": array_digest(self.gradient),
                "H_raw_sha256": array_digest(self.H_raw), "parents": self.parents}

    @property
    def identity(self) -> str:
        return digest({"schema": SCHEMA_VERSION, "hessian": self.identity_payload})


STATUSES = {"received", "planned", "running", "assembled", "checked",
            "committed", "failed", "quarantined", "budget_exhausted"}
