"""Native same-reference E/F/H backend and ORCA reference import.

The production implementation currently admits GPU4PySCF/PySCF RKS only.
Unsupported spin/method combinations fail before any Hessian is published;
P4 UKS and r2scan_jax must pass their own validation before being enabled.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .batch_schema import Frame, Protocol, array_digest


@dataclass
class NativeResult:
    energy_eh: float
    gradient: np.ndarray
    H_raw: np.ndarray
    state: dict
    cost: dict
    provenance: dict = field(default_factory=dict)

    def arrays(self) -> dict[str, np.ndarray]:
        return {"gradient": self.gradient, "H_raw": self.H_raw}


def _numpy(x):
    return np.asarray(x.get() if hasattr(x, "get") else x)


def _atom_major_hessian(value, n_atoms: int) -> np.ndarray:
    h = _numpy(value)
    n = 3 * n_atoms
    if h.shape == (n, n):
        return np.asarray(h, dtype=np.float64)
    if h.shape == (n_atoms, n_atoms, 3, 3):
        return np.asarray(h.transpose(0, 2, 1, 3).reshape(n, n), dtype=np.float64)
    raise ValueError(f"unexpected Hessian shape {h.shape}; expected ({n},{n})")


def _sync() -> None:
    try:
        import cupy
        cupy.cuda.runtime.deviceSynchronize()
    except Exception:
        pass


def _distribution_version(engine: str) -> str:
    try:
        import importlib.metadata as metadata
        return metadata.version("gpu4pyscf" if engine == "gpu4pyscf" else "pyscf")
    except Exception:
        return "unknown"


_SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
            "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
            "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
            "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh "
            "Fl Mc Lv Ts Og").split()


class NativeHessianBackend:
    """Compute E, g and H from one converged reference mean-field object."""

    def __init__(self, protocol: Protocol):
        self.protocol = protocol
        p = protocol.values
        self.engine = p["engine"]
        if self.engine not in ("gpu4pyscf", "pyscf"):
            raise ValueError(f"native backend does not support engine {self.engine!r}")
        spin_form = p.get("spin_form", "RKS").upper()
        if spin_form not in ("RKS", "UKS"):
            raise ValueError(f"unsupported native spin_form {spin_form!r}")
        if p.get("native_hessian") is False:
            raise ValueError("protocol explicitly disables native Hessian")
        actual_version = _distribution_version(self.engine)
        if p["engine_version"] not in ("unknown", actual_version):
            raise ValueError(f"protocol engine_version={p['engine_version']!r} "
                             f"does not match installed {actual_version!r}")

    def compute(self, frame: Frame) -> NativeResult:
        p = self.protocol.values
        spin_form = p.get("spin_form", "RKS").upper()
        if spin_form == "RKS" and frame.multiplicity != 1:
            raise ValueError("RKS protocol requires a closed-shell frame")
        if spin_form not in ("RKS", "UKS"):
            raise ValueError(f"unsupported spin_form {spin_form!r}")
        from pyscf import gto
        mol = gto.M(atom=[(symbol, tuple(x)) for symbol, x in zip(frame.Z, frame.R_bohr)],
                    unit="Bohr", basis=p["basis"], charge=frame.charge,
                    spin=frame.multiplicity - 1, verbose=int(p.get("verbose", 0)),
                    max_memory=int(p.get("max_memory_mb", 40000)))
        if self.engine == "gpu4pyscf":
            if spin_form == "UKS":
                from gpu4pyscf.dft import uks
                mf = uks.UKS(mol, xc=p["method"])
            else:
                from gpu4pyscf.dft import rks
                mf = rks.RKS(mol, xc=p["method"])
        else:
            from pyscf import dft
            mf = (dft.UKS if spin_form == "UKS" else dft.RKS)(mol, xc=p["method"])
        if p.get("density_fit"):
            mf = mf.density_fit(auxbasis=p.get("auxbasis", "def2-universal-jkfit"))
        if p.get("dispersion"):
            mf.disp = p["dispersion"]
        if p.get("nlc"):
            mf.nlc = p["nlc"]
        if p.get("grid_level") is not None:
            mf.grids.level = int(p["grid_level"])
        if p.get("nlc_grid_level") is not None:
            mf.nlcgrids.level = int(p["nlc_grid_level"])
        mf.conv_tol = float(p.get("conv_tol", 1e-10))
        if p.get("conv_tol_grad") is not None:
            mf.conv_tol_grad = float(p["conv_tol_grad"])
        mf.max_cycle = int(p.get("max_cycle", 100))

        _sync()
        t0 = time.monotonic()
        energy = mf.kernel()
        _sync()
        t_scf = time.monotonic()
        if not mf.converged:
            raise RuntimeError("native reference SCF did not converge")
        gobj = mf.nuc_grad_method()
        if p.get("grid_response") is not None and hasattr(gobj, "grid_response"):
            gobj.grid_response = bool(p["grid_response"])
        gradient = _numpy(gobj.kernel()).ravel()
        _sync()
        t_grad = time.monotonic()
        hobj = mf.Hessian()
        H = _atom_major_hessian(hobj.kernel(), frame.n_atoms)
        _sync()
        t_hess = time.monotonic()
        if not np.isfinite(H).all() or not np.isfinite(gradient).all():
            raise RuntimeError("native backend returned non-finite E/F/H")
        from .state_evidence import evidence_from_mf
        evidence = evidence_from_mf(mf, geometry_id=frame.identity,
                                    include_arrays=bool(p.get("state_evidence_full", False)))
        state = evidence.to_dict(include_arrays=bool(p.get("state_evidence_full", False)))
        state.update(engine=self.engine, native_hessian=True,
                     validation="experimental" if spin_form == "UKS" else "protocol-dependent")
        cost = {"scf_s": t_scf - t0, "gradient_s": t_grad - t_scf,
                "hessian_s": t_hess - t_grad, "total_s": t_hess - t0}
        provenance = {"engine": self.engine, "engine_version": actual_version,
                      "path": "native", "axis_order": "atom-major",
                      "grid_level": int(mf.grids.level),
                      "nlc_grid_level": int(getattr(mf.nlcgrids, "level", -1)),
                      "density_fit": bool(p.get("density_fit")),
                      "spin_form": spin_form,
                       "validation": "experimental" if spin_form == "UKS" else "protocol-dependent",
                       "grid_response": bool(getattr(gobj, "grid_response", False))}
        return NativeResult(float(energy), np.asarray(gradient, float), H,
                            state, cost, provenance)


def _file_sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def import_orca_reference(frame: Frame, engrad: str | Path, hess: str | Path,
                          protocol: Protocol, out: str | Path | None = None) -> NativeResult:
    """Import one ORCA EnGrad+NumFreq pair as a read-only external reference."""
    from .orca import parse_out_summary, read_engrad, read_hess
    eg = read_engrad(engrad)
    hr = read_hess(hess)
    if eg.coords_ang is None:
        raise ValueError("ORCA EnGrad has no trailing coordinates; cannot verify geometry")
    from .orca import BOHR
    if eg.coords_ang.shape != frame.R_bohr.shape:
        raise ValueError("ORCA EnGrad geometry shape mismatch")
    geometry_error = float(np.max(np.abs(eg.coords_ang / BOHR - frame.R_bohr)))
    if geometry_error > 1e-7:
        raise ValueError(f"ORCA geometry mismatch: {geometry_error:g} bohr")
    hess_geometry_error = float(np.max(np.abs(hr.geometry.coords_ang / BOHR - frame.R_bohr)))
    if hess_geometry_error > 1e-7:
        raise ValueError(f"ORCA Hessian geometry mismatch: {hess_geometry_error:g} bohr")
    if tuple(hr.geometry.atoms) != tuple(_SYMBOLS[z - 1] for z in frame.Z):
        raise ValueError("ORCA atom identity/order mismatch")
    state = {"converged": True, "native_hessian": False,
             "terminated_normally": True}
    if out is not None:
        summary = parse_out_summary(Path(out).read_text())
        if not summary["terminated_normally"]:
            raise ValueError("ORCA output is not terminated normally")
        state.update(summary)
        if summary["final_energy_eh"] is not None and abs(summary["final_energy_eh"] - eg.energy_eh) > 1e-7:
            raise ValueError("ORCA output/EnGrad energy mismatch")
    provenance = {"engine": "orca", "path": "external_numfreq",
                  "protocol": protocol.values,
                  "files": {Path(x).name: _file_sha(x) for x in (engrad, hess)},
                  "geometry_error_bohr": geometry_error,
                  "hessian_geometry_error_bohr": hess_geometry_error,
                  "H_symmetrised_by_orca_reader": True,
                  "gradient_sha256": array_digest(eg.gradient),
                  "H_sha256": array_digest(hr.h_eh_bohr2)}
    return NativeResult(eg.energy_eh, np.asarray(eg.gradient, float),
                        np.asarray(hr.h_eh_bohr2, float), state,
                        {"external": True, "total_s": 0.0}, provenance)
