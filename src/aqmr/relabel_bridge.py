"""Bridge library for the CC-MACE neutral relabel batches (bridge plan P0).

Sources (read-only, CC-MACE repo):
  A. experiments/2026-10-29_label_audit/relabel/horm_pyscf_relabel.jsonl
     171 rows {split, idx, role, Z, R[A], E[eV], F[eV/A], H[eV/A^2],
     level, scf_converged, stable_internal, stable_external, source_file,
     compare_to_label}
  B. experiments/2026-11-01_tail_diag/pyscf/
     frames.json (geometry Z, R[A] and the ORIGINAL HORM labels) joined with
     pyscf_full_train_<idx>.json (PySCF recompute E_eV, F_eV_A, H_eV_A2,
     converged, stability, timing); 21 frames, no `level` string in the
     files -> protocol recorded as inferred-from-writer, never fabricated.

Both were written by the same writer (relabel_wave1/audit_pyscf.py) with
HA2EV = 27.211386245988, BOHR = 0.529177210903 and PySCF (N,N,3,3)
transpose(0,2,1,3).reshape(3N,3N) - identical to bridge plan §4 constants.

Protocol identity: PySCF RKS wB97X/6-31G(d) = HORM level.  This is NOT the
charged ωB97M-V/def2-TZVPD protocol and must never be merged with it
(user 2026-11-11; bridge plan §3.1).

These are ANALYTIC Hessians: zero finite-difference noise.  That makes them
the clean truth reference for fp32hess recovery calibration (see
validate_recovery_sim.py) - geometry stage P0, no new QM anywhere.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .orca import BOHR, EH, EH_BOHR2_TO_EV_A2

SOURCE_JSONL = "label_audit_jsonl"
SOURCE_TAIL = "tail_diag"
DATASET = "HORM-T1x-relabel"


@dataclass
class RelabelFrame:
    source: str
    split: str
    idx: int
    role: str
    frame_id: str
    Z: tuple[int, ...]
    R_A: np.ndarray                # (N, 3) Angstrom
    E_eV: float
    F_eV_A: np.ndarray             # (N, 3)
    H_eV_A2: np.ndarray            # (3N, 3N) raw, NOT symmetrised
    protocol: dict
    quality: dict
    provenance: dict
    checks: dict = field(default_factory=dict)

    @property
    def n_atoms(self) -> int:
        return len(self.Z)

    @property
    def n_dof(self) -> int:
        return 3 * len(self.Z)

    def coords_bohr(self) -> np.ndarray:
        return self.R_A / BOHR

    def H_eh_bohr2(self) -> np.ndarray:
        return self.H_eV_A2 / EH_BOHR2_TO_EV_A2

    def F_eh_bohr(self) -> np.ndarray:
        return self.F_eV_A / (EH / BOHR)


def _level_to_protocol(level: str) -> dict:
    """Parse the audit `level` string into structured protocol fields; the
    raw string travels along untouched.  NOTE (CC-MACE HANDOFF_2026-11-11
    §3A): the machine name inside the level string ("183, pyscf-env") is
    UNRELIABLE - wave1 frames were actually computed across
    <login-node>/183/181/<gpu-host>/180 (duplicate-frame energy spread 1e-10..4e-5 eV).
    Host attribution therefore stays 'unknown' here; the per-machine
    assignment lives in the label_audit README §4, not in this field."""
    p = {"level_string": level, "hessian": "analytic",
         "charge": 0, "mult": 1, "program": "PySCF", "method": "RKS wB97X/6-31G(d)"}
    low = level.lower()
    if "grids level" in low:
        p["grid_level"] = int(level.split("grids level")[1].strip().split()[0].rstrip(","))
    if "conv_tol" in low:
        p["conv_tol"] = float(level.split("conv_tol")[1].strip().split()[0].rstrip(","))
    p["host"] = "unknown"
    p["host_note"] = ("level-string machine name unreliable; see CC-MACE "
                      "HANDOFF_2026-11-11_charged.md §3A and label_audit "
                      "README §4 per-machine assignment")
    p["structured_fields_parsed"] = True
    return p


def _protocol_inferred() -> dict:
    """tail_diag files carry no `level` string.  Same writer script
    (audit_pyscf.py) as source A, so the protocol is inferred from it and
    recorded as such - never silently equated to a verified identity."""
    return {
        "level_string": None,
        "protocol_source": "inferred from writer script relabel_wave1/audit_pyscf.py",
        "hessian": "analytic", "charge": 0, "mult": 1,
        "program": "PySCF", "method": "RKS wB97X/6-31G(d)",
        "grid_level": 4, "conv_tol": 1e-10,
        "structured_fields_parsed": False,
    }


# --- rotation generator (raw axis generators; bridge plan §3.2: never apply
# single-axis identities to SVD-mixed rigid bases) --------------------------

def _rot_gens():
    out = []
    for k in range(3):
        W = np.zeros((3, 3))
        W[(k + 1) % 3, (k + 2) % 3] = 1.0
        W[(k + 2) % 3, (k + 1) % 3] = -1.0
        out.append(W)
    return out


def check_frame(fr: RelabelFrame) -> dict:
    """P0 per-frame checks (bridge plan §5 gate): finite, dims, raw asymmetry,
    translation (ASR) residual, rotation residual via F.  Nothing is
    symmetrised away; everything is reported."""
    H, F, R = fr.H_eV_A2, fr.F_eV_A, fr.R_A
    n = fr.n_atoms
    finite = bool(np.isfinite(H).all() and np.isfinite(F).all()
                  and np.isfinite(R).all() and np.isfinite(fr.E_eV))
    dims_ok = (H.shape == (fr.n_dof, fr.n_dof) and F.shape == (n, 3)
               and R.shape == (n, 3))
    asym = float(np.abs(H - H.T).max())
    asr = float(np.abs(H.sum(axis=1)).max())
    rot = 0.0
    if dims_ok:
        for W in _rot_gens():
            u = (R @ W.T).ravel()                      # H(OR) in eV/A
            target = -(F @ W.T).ravel()                # H(OR) = -O F
            rot = max(rot, float(np.linalg.norm(H @ u - target)))
    fr.checks = {
        "finite": finite, "dims_ok": dims_ok, "n_atoms": n,
        "asym_max_eV_A2": asym, "asr_max_eV_A2": asr, "rot_max_eV_A": rot,
        "abs_F_max_eV_A": float(np.abs(F).max()) if dims_ok else None,
        "H_diag_absmax_eV_A2": float(np.abs(np.diag(H)).max()) if dims_ok else None,
    }
    return fr.checks


# --- readers ---------------------------------------------------------------

def read_relabel_jsonl(path: str | Path) -> list[RelabelFrame]:
    frames = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        n = len(d["Z"])
        frames.append(RelabelFrame(
            source=SOURCE_JSONL, split=d["split"], idx=int(d["idx"]),
            role=d.get("role", ""), frame_id=f"{SOURCE_JSONL}:{d['split']}:{d['idx']}",
            Z=tuple(int(z) for z in d["Z"]),
            R_A=np.asarray(d["R"], float),
            E_eV=float(d["E"]),
            F_eV_A=np.asarray(d["F"], float),
            H_eV_A2=np.asarray(d["H"], float).reshape(3 * n, 3 * n),
            protocol=_level_to_protocol(d["level"]),
            quality={"scf_converged": d.get("scf_converged"),
                     "stable_internal": d.get("stable_internal"),
                     "stable_external": d.get("stable_external")},
            provenance={"source_file": d.get("source_file"),
                        "writer": "relabel_wave1/audit_pyscf.py",
                        "compare_to_label": d.get("compare_to_label")},
        ))
    return frames


def read_tail_diag(pyscf_dir: str | Path) -> list[RelabelFrame]:
    """Join frames.json geometry with pyscf_full_train_<idx>.json values."""
    d = Path(pyscf_dir)
    fjson = json.loads((d / "frames.json").read_text())
    by_idx = {int(e["idx"]): e for e in fjson}
    frames, missing_geom = [], []
    for p in sorted(d.glob("pyscf_full_train_*.json")):
        r = json.loads(p.read_text())
        idx = int(r["idx"])
        if idx not in by_idx:
            missing_geom.append(idx)
            continue
        g = by_idx[idx]
        n = len(g["Z"])
        frames.append(RelabelFrame(
            source=SOURCE_TAIL, split=r["split"], idx=idx,
            role=r.get("role", ""), frame_id=f"{SOURCE_TAIL}:{r['split']}:{idx}",
            Z=tuple(int(z) for z in g["Z"]),
            R_A=np.asarray(g["R"], float),
            E_eV=float(r["E_eV"]),
            F_eV_A=np.asarray(r["F_eV_A"], float),
            H_eV_A2=np.asarray(r["H_eV_A2"], float).reshape(3 * n, 3 * n),
            protocol=_protocol_inferred(),
            quality={"scf_converged": r.get("converged"),
                     "converged_diis": r.get("converged_diis"),
                     "stable_internal": r.get("stable_internal"),
                     "stable_external": r.get("stable_external"),
                     "E_label_eV": r.get("E_label_eV")},
            provenance={"source_file": str(p.name),
                        "geometry_from": "frames.json",
                        "writer": "relabel_wave1/audit_pyscf.py"},
        ))
    if missing_geom:
        raise ValueError(f"tail_diag frames without geometry in frames.json: "
                         f"{missing_geom}")
    return frames


# --- export (bridge plan §4 contract: one npz per frame, no torch) ----------

def axis_order_selftest() -> None:
    """P0 gate '非对称哨兵阵验证轴序': push a deliberately asymmetric array
    through the writer's transpose(0,2,1,3).reshape(3N,3N) pipeline and
    verify element mapping.  Raises on any mismatch."""
    rng = np.random.default_rng(0)
    S = rng.uniform(-1, 1, size=(3, 3, 3, 3))     # (N, N, 3, 3), asymmetric
    flat = S.transpose(0, 2, 1, 3).reshape(9, 9)
    for i in range(3):
        for j in range(3):
            for a in range(3):
                for b in range(3):
                    if flat[i * 3 + a, j * 3 + b] != S[i, j, a, b]:
                        raise AssertionError(
                            f"axis-order sentinel mismatch at ({i},{j},{a},{b})")


def write_frame_npz(fr: RelabelFrame, path: Path) -> None:
    np.savez(
        path,
        Z=np.asarray(fr.Z, dtype=np.int64),
        R_A=fr.R_A, R_bohr=fr.coords_bohr(),
        E_eV=fr.E_eV, E_eh=fr.E_eV / EH,
        F_eV_A=fr.F_eV_A, F_eh_bohr=fr.F_eh_bohr(),
        H_eV_A2=fr.H_eV_A2,                      # raw, asymmetry preserved
        H_eh_bohr2=fr.H_eh_bohr2(),
        H_sym_eV_A2=0.5 * (fr.H_eV_A2 + fr.H_eV_A2.T),   # explicit view only
    )


def frame_manifest(fr: RelabelFrame) -> dict:
    return {
        "schema_version": "1.0",
        "frame_id": fr.frame_id,
        "identity": {"dataset": DATASET, "source": fr.source,
                     "split": fr.split, "idx": fr.idx, "role": fr.role},
        "protocol": fr.protocol,
        "reference_level": "wB97X/6-31G(d) (HORM level; NOT the charged "
                           "wB97M-V/def2-TZVPD protocol)",
        "quality": {**fr.quality, **fr.checks},
        "provenance": fr.provenance,
        "units": {"R": "Angstrom (npz also R_bohr)", "E": "eV (npz also Eh)",
                  "F": "eV/A (npz also Eh/bohr)", "H": "eV/A^2 raw "
                  "(npz also Eh/bohr^2 and an explicit symmetrised view)"},
        "constants": {"EH": EH, "BOHR": BOHR},
    }
