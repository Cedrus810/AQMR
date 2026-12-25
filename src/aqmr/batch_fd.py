"""Finite-difference point solvers used by the P2 batch executor.

A2g reproduces the validated gate-1/gate-2 protocol: staged seed only at the
reference, fixed final XC/NLC/SGX operators at every point, and gradient from
the same converged SCF object.  The staged variant is retained as a baseline.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np

from .backends import WB97MV_ROOT
from .batch_schema import Frame, Protocol


def _numpy(x):
    return np.asarray(x.get() if hasattr(x, "get") else x)


def _sync() -> None:
    try:
        import cupy
        cupy.cuda.runtime.deviceSynchronize()
    except Exception:
        pass


class PointSolver:
    def solve(self, coords_bohr: np.ndarray, reference_density: np.ndarray | None,
              reference: bool = False) -> dict:
        raise NotImplementedError


class StandardPointSolver(PointSolver):
    """PySCF/GPU4PySCF analytic-gradient point solve (generic FD path)."""

    def __init__(self, protocol: Protocol, frame: Frame):
        self.p, self.frame = protocol.values, frame
        if self.p["engine"] not in ("pyscf", "gpu4pyscf"):
            raise ValueError(f"unsupported FD engine {self.p['engine']!r}")
        spin_form = self.p.get("spin_form", "RKS").upper()
        if spin_form not in ("RKS", "UKS"):
            raise ValueError(f"unsupported FD spin_form {spin_form!r}")
        if spin_form == "RKS" and frame.multiplicity != 1:
            raise ValueError("RKS protocol requires a closed-shell frame")

    def _mol(self, coords_bohr):
        from pyscf import gto
        return gto.M(atom=[(z, tuple(r)) for z, r in zip(self.frame.Z, coords_bohr)],
                     unit="Bohr", basis=self.p["basis"], charge=self.frame.charge,
                     spin=self.frame.multiplicity - 1,
                     verbose=int(self.p.get("verbose", 0)),
                     max_memory=int(self.p.get("max_memory_mb", 40000)))

    def _mf(self, mol):
        spin_form = self.p.get("spin_form", "RKS").upper()
        if self.p["engine"] == "gpu4pyscf":
            if spin_form == "UKS":
                from gpu4pyscf.dft import uks
                mf = uks.UKS(mol, xc=self.p["method"])
            else:
                from gpu4pyscf.dft import rks
                mf = rks.RKS(mol, xc=self.p["method"])
        else:
            from pyscf import dft
            mf = (dft.UKS if spin_form == "UKS" else dft.RKS)(mol, xc=self.p["method"])
        if self.p.get("density_fit"):
            mf = mf.density_fit(auxbasis=self.p.get("auxbasis", "def2-universal-jkfit"))
        if self.p.get("dispersion"):
            mf.disp = self.p["dispersion"]
        if self.p.get("nlc"):
            mf.nlc = self.p["nlc"]
        mf.grids.level = int(self.p.get("grid_level", 3))
        if self.p.get("nlc_grid_level") is not None:
            mf.nlcgrids.level = int(self.p["nlc_grid_level"])
        mf.conv_tol = float(self.p.get("conv_tol", 1e-10))
        if self.p.get("conv_tol_grad") is not None:
            mf.conv_tol_grad = float(self.p["conv_tol_grad"])
        mf.max_cycle = int(self.p.get("max_cycle", 100))
        return mf

    def solve(self, coords_bohr, reference_density=None, reference: bool = False):
        mol = self._mol(coords_bohr)
        mf = self._mf(mol)
        _sync()
        t0 = time.monotonic()
        energy = mf.kernel(dm0=None if self.p.get("cold_start", True) else reference_density)
        _sync()
        t1 = time.monotonic()
        if not mf.converged:
            raise RuntimeError("FD point SCF did not converge")
        gobj = mf.nuc_grad_method()
        if self.p.get("grid_response") is not None and hasattr(gobj, "grid_response"):
            gobj.grid_response = bool(self.p["grid_response"])
        gradient = _numpy(gobj.kernel()).ravel()
        _sync()
        t2 = time.monotonic()
        if not np.isfinite(gradient).all():
            raise RuntimeError("FD point returned non-finite gradient")
        from .state_evidence import evidence_from_mf
        from .batch_schema import array_digest
        evidence = evidence_from_mf(mf, geometry_id=array_digest(np.asarray(coords_bohr)),
                                    include_arrays=bool(self.p.get("state_evidence_full", False)))
        state = evidence.to_dict(include_arrays=bool(self.p.get("state_evidence_full", False)))
        state.update(engine=self.p["engine"], spin_form=self.p.get("spin_form", "RKS"),
                     validation="experimental" if self.p.get("spin_form", "RKS").upper() == "UKS" else "protocol-dependent")
        return {"energy_eh": float(energy), "gradient": np.asarray(gradient, float),
                "_density": _numpy(mf.make_rdm1()),
                "state": state,
                "cost": {"scf_s": t1 - t0, "gradient_s": t2 - t1,
                         "total_s": t2 - t0},
                "provenance": {"engine": self.p["engine"], "path": "fd_standard",
                               "spin_form": self.p.get("spin_form", "RKS")}}


class Wb97mvPointSolver(PointSolver):
    """A2g/staged omegaB97M-V COSX solver from the validated gate scripts."""

    def __init__(self, protocol: Protocol, frame: Frame, reference_density=None):
        self.p, self.frame = protocol.values, frame
        self.reference_density = reference_density
        if frame.multiplicity != 1 or self.p.get("spin_form", "").upper() != "RKS":
            raise NotImplementedError("pyscf_wb97mv batch path is RKS-only")
        if self.p.get("path", "a2g") not in ("a2g", "staged"):
            raise ValueError("wb97mv FD path must be 'a2g' or 'staged'")
        import sys
        root = self.p.get("wb97mv_root", WB97MV_ROOT)
        for path in (root, f"{root}/benchmarks/xc"):
            if path not in sys.path:
                sys.path.insert(0, path)

    def _mol(self, coords_bohr):
        from pyscf import gto
        return gto.M(atom=[(z, tuple(r)) for z, r in zip(self.frame.Z, coords_bohr)],
                     unit="Bohr", basis=self.p["basis"], charge=self.frame.charge,
                     spin=0, verbose=int(self.p.get("verbose", 0)),
                     max_memory=int(self.p.get("max_memory_mb", 60000)))

    @staticmethod
    def _new_mf(mol):
        from pyscf import dft
        return dft.RKS(mol, xc="wb97m-v").COSX(pjs=True)

    def _staged(self, mf, dm0):
        from pyscf_wb97mv_fast.staging.schedule import StagedSCF
        mf.conv_tol = float(self.p.get("seed_conv_tol", 1e-9))
        st = StagedSCF(mf, gpu_stages=(0, 1, 2), fp64_final=True,
                       gpu_kwargs={"k": True, "k_tile_tol": 1e-11, "cache_ao": True},
                       fp64_conv_tol=float(self.p.get("energy_conv_tol", 1e-7)))
        with st:
            mf.kernel(dm0=dm0)
            st.add_nonscf_vv10()
        return {"stages": [s.get("to") for s in st.switches], "cycles": int(mf.cycles)}

    def _final(self, mf, dm0):
        from pyscf_wb97mv_fast.gpu import install
        mf.conv_tol = float(self.p.get("energy_conv_tol", 1e-7))
        mf.conv_tol_grad = float(self.p.get("orbital_grad_tol", 1e-6))
        mf.conv_check = False
        mf.max_cycle = int(self.p.get("max_cycle", 100))
        mf.grids.level = int(self.p.get("grid_level", 3))
        mf.nlcgrids.level = int(self.p.get("nlc_grid_level", 3))
        mf.with_df.grids_level_i = mf.with_df.grids_level_f = int(self.p.get("sgx_level", 2))
        kwargs = {}
        if self.p.get("gpu_memory_fraction") is not None:
            kwargs["mem_fraction"] = float(self.p["gpu_memory_fraction"])
        hooks = install.install_gpu(mf, semilocal=False, k=False, k_tile_tol=1e-11,
                                    cache_ao=True, **kwargs)
        try:
            mf.kernel(dm0=dm0)
        finally:
            hooks.restore_all()
        return {"cycles": int(mf.cycles), "grids": mf.grids.level,
                "nlcgrids": mf.nlcgrids.level, "sgx_level": mf.with_df.grids_level_f,
                "conv_tol": mf.conv_tol, "conv_tol_grad": mf.conv_tol_grad}

    def _solve_mf(self, mol, dm0, reference=False):
        from pyscf_wb97mv_fast.core.sgx_patch import apply, revert
        mf = self._new_mf(mol)
        scf = {}
        seed = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            apply()
            try:
                if self.p.get("path", "a2g") == "staged" or reference:
                    seed = self._staged(mf, dm0)
                    if reference and self.p.get("path", "a2g") == "a2g":
                        dm_seed = mf.make_rdm1()
                        mf = self._new_mf(mol)
                        scf = self._final(mf, dm_seed)
                    elif self.p.get("path", "a2g") == "a2g":
                        scf = self._final(mf, mf.make_rdm1())
                else:
                    scf = self._final(mf, dm0)
            finally:
                revert()
            fallbacks = sum("falling back" in str(w.message) for w in caught)
        if not mf.converged:
            raise RuntimeError("wb97mv FD SCF did not converge")
        return mf, seed, scf, fallbacks

    def solve(self, coords_bohr, reference_density=None, reference: bool = False):
        mol = self._mol(coords_bohr)
        _sync()
        t0 = time.monotonic()
        mf, seed, scf, fallbacks = self._solve_mf(
            mol, None if self.p.get("cold_start", False) else reference_density,
            reference=reference)
        _sync()
        t1 = time.monotonic()
        gobj = mf.nuc_grad_method()
        gobj.sgx_grid_response = False
        gobj.grid_response = bool(self.p.get("grid_response", False))
        gobj.verbose = 0
        gradient = _numpy(gobj.kernel()).ravel()
        _sync()
        t2 = time.monotonic()
        if not np.isfinite(gradient).all():
            raise RuntimeError("wb97mv FD returned non-finite gradient")
        return {"energy_eh": float(mf.e_tot), "gradient": np.asarray(gradient, float),
                "_density": _numpy(mf.make_rdm1()),
                "state": {"converged": True, "scf_cycles": int(mf.cycles),
                          "occupations": _numpy(mf.mo_occ).tolist(), "fallbacks": fallbacks},
                "cost": {"scf_s": t1 - t0, "gradient_s": t2 - t1,
                         "total_s": t2 - t0, "seed": seed, "final": scf},
                "provenance": {"engine": "pyscf_wb97mv", "path": self.p.get("path", "a2g"),
                               "cache_ao": True, "same_object_gradient": True}}


def make_point_solver(protocol: Protocol, frame: Frame,
                      reference_density: np.ndarray | None = None) -> PointSolver:
    engine = protocol.values["engine"]
    if engine == "pyscf_wb97mv":
        return Wb97mvPointSolver(protocol, frame, reference_density)
    return StandardPointSolver(protocol, frame)


def compute_fd_reference(protocol: Protocol, frame: Frame, workdir: str | Path,
                         solver: PointSolver | None = None) -> dict:
    solver = solver or make_point_solver(protocol, frame)
    out = solver.solve(frame.R_bohr, None, reference=True)
    out["density"] = out.pop("_density", None)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if out["density"] is not None:
        np.save(workdir / "reference_density.npy", out["density"])
    return out
