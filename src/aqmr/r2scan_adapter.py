"""P4 external r2scan_jax adapter (energy/state only, no Hessian claims)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from .batch_schema import Frame, Protocol
from .state_evidence import evidence_from_mf

# r2scan_jax is a separate project, expected next to this repository by default.
R2SCAN_ROOT = os.environ.get("R2SCAN_ROOT", str(Path(__file__).resolve().parents[3] / "r2scan_jax"))


class R2scanEnergyAdapter:
    """Adapt r2scan_jax phase-1 UKS energy backend to AQMR frame input.

    The upstream phase-1 design explicitly excludes nuclear gradients and
    Hessians.  This adapter therefore cannot be admitted for FD/native/response
    paths, regardless of what a model might predict.
    """

    def __init__(self, protocol: Protocol):
        self.protocol = protocol
        p = protocol.values
        if p["engine"] != "r2scan_jax":
            raise ValueError("R2scanEnergyAdapter requires engine='r2scan_jax'")
        if p.get("spin_form", "UKS").upper() != "UKS":
            raise ValueError("r2scan_jax phase-1 adapter is UKS-only")

    def compute(self, frame: Frame) -> dict:
        p = self.protocol.values
        root = Path(p.get("r2scan_root", R2SCAN_ROOT))
        src = root / "src"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        try:
            from r2scan_jax.backend import R2scanBackend, R2scanSpec
        except Exception as exc:
            raise ImportError(f"r2scan_jax is not importable from {src}: {exc}") from exc
        from pyscf import gto
        mol = gto.M(atom=[(z, tuple(r)) for z, r in zip(frame.Z, frame.R_bohr)],
                    unit="Bohr", basis=p["basis"], charge=frame.charge,
                    spin=frame.multiplicity - 1, verbose=int(p.get("verbose", 0)),
                    max_memory=int(p.get("max_memory_mb", 40000)))
        spec = R2scanSpec(a=float(p.get("hf_fraction_a", 0.25)),
                          conv_tol=float(p.get("conv_tol", 1e-7)),
                          max_cycle=int(p.get("max_cycle", 100)),
                          grid_level=int(p.get("grid_level", 3)),
                          sgx_level=int(p.get("sgx_level", 2)),
                          verbose=int(p.get("verbose", 0)))
        backend = R2scanBackend(spec)
        t0 = time.monotonic()
        try:
            outcome = backend.run(mol, final=p.get("final", "fp64"))
        finally:
            backend.release()
        wall = time.monotonic() - t0
        if not outcome.converged:
            raise RuntimeError("r2scan_jax UKS SCF did not converge")
        evidence = evidence_from_mf(outcome.mf, geometry_id=frame.identity,
                                    include_arrays=bool(p.get("state_evidence_full", False)))
        return {"energy_eh": float(outcome.energy), "state": evidence.to_dict(
                    include_arrays=bool(p.get("state_evidence_full", False))),
                "cost": {"total_s": wall},
                "provenance": {"engine": "r2scan_jax", "path": "energy_only",
                               "hf_fraction_a": spec.a, "final": p.get("final", "fp64"),
                               "gradient_supported": False, "hessian_supported": False}}
