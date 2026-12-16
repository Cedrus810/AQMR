"""P4 capability declarations and requested/effective admission checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .batch_schema import Protocol


class CapabilityStatus(str, Enum):
    UNSUPPORTED = "unsupported"
    EXPERIMENTAL = "experimental"
    VERIFIED = "verified"


@dataclass(frozen=True)
class Capability:
    status: CapabilityStatus
    scope: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class BackendCapabilities:
    engine: str
    features: dict[str, Capability]

    def get(self, feature: str) -> Capability:
        return self.features.get(feature, Capability(CapabilityStatus.UNSUPPORTED,
                                                     "not declared"))

    def to_dict(self) -> dict:
        return {"engine": self.engine,
                "features": {k: {"status": v.status.value, "scope": v.scope,
                                  "evidence": list(v.evidence)}
                             for k, v in self.features.items()}}


def _c(status: CapabilityStatus, scope: str, *evidence: str) -> Capability:
    return Capability(status, scope, evidence)


REGISTRY: dict[str, BackendCapabilities] = {
    "pyscf": BackendCapabilities("pyscf", {
        "energy": _c(CapabilityStatus.VERIFIED, "RKS/UKS SCF", "existing integration"),
        "gradient": _c(CapabilityStatus.VERIFIED, "RKS/UKS analytic gradients", "existing integration"),
        "native_hessian": _c(CapabilityStatus.EXPERIMENTAL, "RKS; UKS without NLC", "P1 code path"),
        "direct_hvp": _c(CapabilityStatus.EXPERIMENTAL, "RKS/UKS shared response", "P3 code path"),
        "response_operator": _c(CapabilityStatus.EXPERIMENTAL, "RKS/UKS CPSCF", "P3 code path"),
        "state_evidence": _c(CapabilityStatus.EXPERIMENTAL, "occupations/S2/orbitals/density", "P4"),
        "restart": _c(CapabilityStatus.EXPERIMENTAL, "density checkpoint", "P0/P2"),
        "uks": _c(CapabilityStatus.EXPERIMENTAL, "stock PySCF UKS", "P4"),
    }),
    "gpu4pyscf": BackendCapabilities("gpu4pyscf", {
        "energy": _c(CapabilityStatus.EXPERIMENTAL, "device/method dependent", "hardware validation required"),
        "gradient": _c(CapabilityStatus.EXPERIMENTAL, "device/method dependent", "2080 Ti kernel failure recorded"),
        "native_hessian": _c(CapabilityStatus.EXPERIMENTAL, "DF RKS prototype", "16.1 s single-frame prototype"),
        "direct_hvp": _c(CapabilityStatus.UNSUPPORTED, "not exposed as a validated direct HVP"),
        "response_operator": _c(CapabilityStatus.UNSUPPORTED, "not admitted"),
        "state_evidence": _c(CapabilityStatus.EXPERIMENTAL, "device objects must be synchronised", "P4"),
        "restart": _c(CapabilityStatus.EXPERIMENTAL, "density checkpoint", "P0/P2"),
        "uks": _c(CapabilityStatus.EXPERIMENTAL, "not numerically admitted", "P4"),
    }),
    "pyscf_wb97mv": BackendCapabilities("pyscf_wb97mv", {
        "energy": _c(CapabilityStatus.EXPERIMENTAL, "RKS staged/final", "gate1/gate2"),
        "gradient": _c(CapabilityStatus.EXPERIMENTAL, "RKS COSX", "gate1/gate2"),
        "native_hessian": _c(CapabilityStatus.UNSUPPORTED, "not implemented"),
        "direct_hvp": _c(CapabilityStatus.UNSUPPORTED, "not implemented"),
        "response_operator": _c(CapabilityStatus.UNSUPPORTED, "not implemented"),
        "state_evidence": _c(CapabilityStatus.EXPERIMENTAL, "RKS occupations/orbitals", "P4"),
        "restart": _c(CapabilityStatus.EXPERIMENTAL, "reference density", "P2"),
        "uks": _c(CapabilityStatus.UNSUPPORTED, "RKS-only backend", "explicit NotImplementedError"),
    }),
    "orca": BackendCapabilities("orca", {
        "energy": _c(CapabilityStatus.VERIFIED, "EnGrad/NumFreq file import", "ORCA IO tests"),
        "gradient": _c(CapabilityStatus.EXPERIMENTAL, "EnGrad probes", "F0 smoke recorded"),
        "native_hessian": _c(CapabilityStatus.EXPERIMENTAL, "external NumFreq import", "P1"),
        "direct_hvp": _c(CapabilityStatus.UNSUPPORTED, "not exposed"),
        "response_operator": _c(CapabilityStatus.UNSUPPORTED, "not exposed"),
        "state_evidence": _c(CapabilityStatus.EXPERIMENTAL, "termination/S2 only", "P1"),
        "restart": _c(CapabilityStatus.UNSUPPORTED, "external process lifecycle not admitted"),
        "uks": _c(CapabilityStatus.EXPERIMENTAL, "ORCA supports UKS; AQMR validation pending"),
    }),
    "r2scan_jax": BackendCapabilities("r2scan_jax", {
        "energy": _c(CapabilityStatus.EXPERIMENTAL, "phase-1 UKS energy only", "r2scan_jax spec M0-M4"),
        "gradient": _c(CapabilityStatus.UNSUPPORTED, "phase-1 explicitly not implemented", "r2scan_jax spec §2.2"),
        "native_hessian": _c(CapabilityStatus.UNSUPPORTED, "phase-1 explicitly not implemented"),
        "direct_hvp": _c(CapabilityStatus.UNSUPPORTED, "not implemented"),
        "response_operator": _c(CapabilityStatus.UNSUPPORTED, "not implemented"),
        "state_evidence": _c(CapabilityStatus.EXPERIMENTAL, "UKS occupations/orbitals/S2", "P4 adapter"),
        "restart": _c(CapabilityStatus.EXPERIMENTAL, "one geometry context", "r2scan_jax spec §4.3"),
        "uks": _c(CapabilityStatus.EXPERIMENTAL, "phase-1 target", "r2scan_jax spec"),
    }),
    "synthetic": BackendCapabilities("synthetic", {
        "energy": _c(CapabilityStatus.VERIFIED, "offline test only"),
        "gradient": _c(CapabilityStatus.VERIFIED, "offline test only"),
        "native_hessian": _c(CapabilityStatus.EXPERIMENTAL, "offline test only"),
        "direct_hvp": _c(CapabilityStatus.EXPERIMENTAL, "offline test only"),
        "response_operator": _c(CapabilityStatus.EXPERIMENTAL, "offline test only"),
        "state_evidence": _c(CapabilityStatus.VERIFIED, "offline test only"),
        "restart": _c(CapabilityStatus.VERIFIED, "offline test only"),
        "uks": _c(CapabilityStatus.VERIFIED, "offline test only"),
    }),
}


class CapabilityError(RuntimeError):
    pass


PATH_REQUIREMENTS = {
    "native": ("energy", "native_hessian"),
    "fd": ("energy", "gradient"),
    "response": ("energy", "response_operator"),
    "energy_only": ("energy",),
}


def admit(engine: str, protocol: Protocol, path: str,
          allow_experimental: bool = True) -> dict:
    if engine not in REGISTRY:
        raise CapabilityError(f"unknown backend engine {engine!r}")
    if path not in PATH_REQUIREMENTS:
        raise CapabilityError(f"unknown execution path {path!r}")
    caps = REGISTRY[engine]
    requested = list(PATH_REQUIREMENTS[path])
    if protocol.values.get("spin_form", "RKS").upper() == "UKS":
        requested.append("uks")
    evidence = {}
    for feature in requested:
        cap = caps.get(feature)
        evidence[feature] = {"status": cap.status.value, "scope": cap.scope,
                             "evidence": list(cap.evidence)}
        if cap.status is CapabilityStatus.UNSUPPORTED:
            raise CapabilityError(f"{engine} does not support {feature}: {cap.scope}")
        if not allow_experimental and cap.status is not CapabilityStatus.VERIFIED:
            raise CapabilityError(f"{engine}.{feature} is {cap.status.value}, "
                                  "but policy requires verified capabilities")
    return {"engine": engine, "path": path, "requested": requested,
            "allow_experimental": bool(allow_experimental),
            "capabilities": evidence}


def capability_report(engine: str) -> dict:
    if engine not in REGISTRY:
        raise CapabilityError(f"unknown backend engine {engine!r}")
    return REGISTRY[engine].to_dict()
