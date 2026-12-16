"""P4 electronic-state evidence and RKS/UKS consistency checks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .batch_schema import array_digest


@dataclass(frozen=True)
class StateRules:
    compare_energy: bool = False
    require_occupation_match: bool = True
    energy_tol: float = 1e-6
    s2_tol: float | None = 0.05
    min_orbital_overlap: float | None = None
    require_orbital_overlap: bool = False
    max_density_rmsd: float | None = None


@dataclass
class ElectronicStateEvidence:
    energy_eh: float | None
    converged: bool
    occupations: tuple
    s2: float | None = None
    mo_coeff_occ: np.ndarray | None = None
    ao_overlap: np.ndarray | None = None
    density: np.ndarray | None = None
    geometry_id: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self, include_arrays: bool = False) -> dict:
        out = {"energy_eh": self.energy_eh, "converged": bool(self.converged),
               "occupations": _jsonable(self.occupations), "s2": self.s2,
               "geometry_id": self.geometry_id, "metadata": self.metadata,
               "occupied_sha256": None if self.mo_coeff_occ is None else array_digest(self.mo_coeff_occ),
               "density_sha256": None if self.density is None else array_digest(self.density)}
        if include_arrays:
            out["mo_coeff_occ"] = None if self.mo_coeff_occ is None else self.mo_coeff_occ.tolist()
            out["ao_overlap"] = None if self.ao_overlap is None else self.ao_overlap.tolist()
            out["density"] = None if self.density is None else self.density.tolist()
        return out

    @classmethod
    def from_dict(cls, row: dict) -> "ElectronicStateEvidence":
        def arr(key):
            value = row.get(key)
            return None if value is None else np.asarray(value, float)
        return cls(row.get("energy_eh"), bool(row.get("converged", False)),
                   _tupleize(row.get("occupations", ())), row.get("s2"),
                   arr("mo_coeff_occ"), arr("ao_overlap"), arr("density"),
                   row.get("geometry_id"), row.get("metadata", {}))


def _jsonable(value):
    if isinstance(value, (tuple, list)):
        return [_jsonable(x) for x in value]
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return value


def _tupleize(value):
    if isinstance(value, (tuple, list, np.ndarray)):
        return tuple(_tupleize(x) for x in value)
    return value


def occupation_pattern(occupations) -> tuple:
    values = np.asarray(occupations)
    if values.ndim == 1:
        return tuple((values > 0).astype(int).tolist())
    if values.ndim == 2:
        return tuple(tuple((row > 0).astype(int).tolist()) for row in values)
    raise ValueError("occupations must be a vector or alpha/beta matrix")


def _numpy(x):
    return np.asarray(x.get() if hasattr(x, "get") else x)


def evidence_from_mf(mf, *, geometry_id: str | None = None,
                     include_arrays: bool = False) -> ElectronicStateEvidence:
    occ = _numpy(mf.mo_occ)
    coeff = _numpy(mf.mo_coeff)
    if occ.ndim == 1:
        occupied = coeff[:, occ > 0]
    else:
        occupied = np.hstack([coeff[0][:, occ[0] > 0], coeff[1][:, occ[1] > 0]])
    overlap = _numpy(mf.mol.intor_symmetric("int1e_ovlp"))
    density = _numpy(mf.make_rdm1())
    s2 = None
    if occ.ndim == 2:
        s2 = float(mf.spin_square()[0])
    evidence = ElectronicStateEvidence(float(mf.e_tot), bool(mf.converged),
                                       _tupleize(occ.tolist()), s2, occupied,
                                       overlap, density, geometry_id,
                                       {"cycles": int(mf.cycles),
                                        "precision": getattr(mf, "r2scan_info", {}).get("precision")})
    return evidence


def compare_states(reference: ElectronicStateEvidence,
                   candidate: ElectronicStateEvidence,
                   rules: StateRules | None = None) -> dict:
    rules = rules or StateRules()
    failures, warnings, metrics = [], [], {}
    if not candidate.converged:
        failures.append("candidate state is not converged")
    if rules.require_occupation_match:
        same = occupation_pattern(reference.occupations) == occupation_pattern(candidate.occupations)
        metrics["occupation_match"] = same
        if not same:
            failures.append("occupation pattern changed")
    if rules.compare_energy and reference.energy_eh is not None and candidate.energy_eh is not None:
        de = abs(float(candidate.energy_eh - reference.energy_eh))
        metrics["energy_abs"] = de
        if de > rules.energy_tol:
            failures.append(f"energy change {de:.3g} exceeds {rules.energy_tol:.3g}")
    if rules.s2_tol is not None and reference.s2 is not None and candidate.s2 is not None:
        ds2 = abs(float(candidate.s2 - reference.s2))
        metrics["s2_abs"] = ds2
        if ds2 > rules.s2_tol:
            failures.append(f"S2 change {ds2:.3g} exceeds {rules.s2_tol:.3g}")
    if reference.density is not None and candidate.density is not None:
        if reference.density.shape == candidate.density.shape:
            rmsd = float(np.sqrt(np.mean((reference.density - candidate.density) ** 2)))
            metrics["density_rmsd"] = rmsd
            if rules.max_density_rmsd is not None and rmsd > rules.max_density_rmsd:
                failures.append(f"density RMSD {rmsd:.3g} exceeds {rules.max_density_rmsd:.3g}")
        else:
            warnings.append("density shapes differ; RMSD not computed")
    overlap_value = None
    if (reference.mo_coeff_occ is not None and candidate.mo_coeff_occ is not None
            and reference.ao_overlap is not None and reference.geometry_id == candidate.geometry_id):
        a = reference.mo_coeff_occ
        b = candidate.mo_coeff_occ
        if a.shape == b.shape:
            singular = np.linalg.svd(a.T @ reference.ao_overlap @ b, compute_uv=False)
            overlap_value = float(np.min(singular))
            metrics["orbital_overlap_min"] = overlap_value
    if rules.require_orbital_overlap or rules.min_orbital_overlap is not None:
        if overlap_value is None:
            warnings.append("orbital overlap not verifiable across these records/geometries")
            if rules.require_orbital_overlap:
                failures.append("required orbital overlap is unavailable")
        elif rules.min_orbital_overlap is not None and overlap_value < rules.min_orbital_overlap:
            failures.append(f"orbital overlap {overlap_value:.3g} below {rules.min_orbital_overlap:.3g}")
    return {"passed": not failures, "failures": failures, "warnings": warnings,
            "metrics": metrics, "rules": rules.__dict__}


def state_sequence_report(reference: ElectronicStateEvidence,
                          candidates: list[tuple[str, ElectronicStateEvidence]],
                          rules: StateRules | None = None) -> dict:
    rows = []
    for point_id, state in candidates:
        row = compare_states(reference, state, rules)
        rows.append({"point_id": point_id, **row})
    failures = [r["point_id"] for r in rows if not r["passed"]]
    return {"passed": not failures, "failed_points": failures, "rows": rows}
