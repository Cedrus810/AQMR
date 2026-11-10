"""Gradient backends: PySCF (CPU reference), GPU4PySCF (guarded), synthetic
(for offline development) and replay (from recorded JSONL logs).

Backend contract: given a unit Cartesian direction v, a step h and a sign s,
return the gradient of E at R + s*h*v in Hartree/bohr, together with an
electronic-state snapshot for consistency bookkeeping (section 6 of the
design doc).

Everything not statically verifiable on the login node is explicitly marked
A0 in ``unverified`` and must be confirmed by the integration tests
(tests_integration/, compute node, run by the user).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import PrecisionMode, get_mode
from .systems import Geometry, MoleculeSpec


def call_key(vec: np.ndarray, h: float, sign: int, mode_label: str) -> str:
    """Stable dedup/replay key for one gradient call."""
    v = np.asarray(vec, float)
    payload = np.concatenate([np.round(v, 12), [round(float(h), 12),
                                                int(np.sign(sign)), mode_label]])
    return hashlib.sha1(payload.tobytes()).hexdigest()[:16]


@dataclass
class StateSnapshot:
    """Electronic-state bookkeeping attached to every SCF call."""

    energy: float | None = None
    converged: bool | None = None
    scf_iters: int | None = None
    occupations: tuple = ()               # tuple of occupation numbers
    mo_coeff: np.ndarray | None = None    # occupied columns only (for overlap)
    ao_overlap: np.ndarray | None = None  # S in the AO basis of mo_coeff
    s2: float | None = None               # <S^2>, UKS only
    term_reason: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class GradientResult:
    ok: bool
    gradient: np.ndarray                 # Hartree/bohr at R + s*h*v
    state: StateSnapshot
    wall_s: float
    key: str
    mode_label: str
    meta: dict = field(default_factory=dict)


class GradientBackend(ABC):
    name: str = "abstract"
    unverified: tuple[str, ...] = ()     # A0 items still to confirm

    @abstractmethod
    def prepare(self, spec: MoleculeSpec, geometry: Geometry) -> None:
        ...

    @abstractmethod
    def gradient(self, vec: np.ndarray, h: float, sign: int,
                 mode: PrecisionMode | str) -> GradientResult:
        ...

    def undisturbed(self, mode: PrecisionMode | str) -> GradientResult:
        return self.gradient(np.zeros(self._n_dof), 0.0, 0, mode)

    _n_dof: int = 0


# ---------------------------------------------------------------------------
# synthetic


class SyntheticBackend(GradientBackend):
    """Serves SyntheticGroundTruth; exact deterministic replays."""

    name = "synthetic"

    def __init__(self, truth, n_dof: int):
        from .synth import SyntheticGroundTruth  # local import avoids cycle
        if not isinstance(truth, SyntheticGroundTruth):
            raise TypeError("expected SyntheticGroundTruth")
        self.truth = truth
        self._n_dof = n_dof
        self._spec = None

    def prepare(self, spec, geometry):
        self._spec = spec
        self._n_dof = geometry.n_dof

    def gradient(self, vec, h, sign, mode):
        mode = get_mode(mode)
        v = np.asarray(vec, float)
        x = sign * h * v
        t0 = time.perf_counter()
        g, meta = self.truth.gradient(
            x, v, h, int(np.sign(sign)), mode.label,
        )
        occ = (2.0,) * (self._n_dof // 6 + 1)
        if meta.pop("occ_flip", False):
            # a doubly-occupied orbital becomes two singles (different branch)
            occ = occ[:-1] + (1.0, 1.0)
        snap = StateSnapshot(
            energy=self.truth.energy(x) if h > 0 else 0.0,
            converged=True, scf_iters=20, occupations=occ,
            meta=meta,
        )
        return GradientResult(
            ok=True, gradient=g, state=snap,
            wall_s=time.perf_counter() - t0,
            key=call_key(v, h, sign, mode.label), mode_label=mode.label,
        )


# ---------------------------------------------------------------------------
# replay


class ReplayBackend(GradientBackend):
    """Serves previously recorded gradient calls (calls.jsonl), enabling
    controller development and debugging against real runs without any new
    electronic-structure work."""

    name = "replay"
    unverified = ()

    def __init__(self, log_path: str | Path):
        self.records: dict[str, GradientResult] = {}
        with open(log_path) as fh:
            for line in fh:
                rec = json.loads(line)
                key = rec["key"]
                self.records[key] = GradientResult(
                    ok=rec["ok"],
                    gradient=np.asarray(rec["gradient"], float),
                    state=StateSnapshot(
                        energy=rec["state"].get("energy"),
                        converged=rec["state"].get("converged"),
                        scf_iters=rec["state"].get("scf_iters"),
                        occupations=tuple(rec["state"].get("occupations", ())),
                        s2=rec["state"].get("s2"),
                        term_reason=rec["state"].get("term_reason", ""),
                    ),
                    wall_s=rec.get("wall_s", 0.0),
                    key=key,
                    mode_label=rec["mode_label"],
                    meta=rec.get("meta", {}),
                )
        self._n_dof = len(next(iter(self.records.values())).gradient)

    def prepare(self, spec, geometry):
        if geometry.n_dof != self._n_dof:
            raise ValueError(
                f"replay log has {self._n_dof} dof, geometry has {geometry.n_dof}"
            )

    def gradient(self, vec, h, sign, mode):
        mode = get_mode(mode)
        key = call_key(np.asarray(vec, float), h, sign, mode.label)
        try:
            return self.records[key]
        except KeyError:
            raise KeyError(
                f"gradient call {key} not present in replay log; the recorded "
                f"run did not make this call"
            ) from None


# ---------------------------------------------------------------------------
# PySCF (CPU reference path)


class PySCFBackend(GradientBackend):
    """CPU PySCF analytic gradients (B3LYP-D3(BJ)/def2-* style methods).

    grid_response is applied on the gradient object
    (``pyscf.grad.rks.Gradients.grid_response``, present in PySCF 2.14).

    A0 items (integration tests must confirm):
      * warm start semantics: dm cache reuse per mode label; whether this
        reproduces PySCF's default hot-start behaviour needs a real check.
    """

    name = "pyscf"
    unverified = (
        "warm-start dm cache semantics",
        "dispersion string support per pyscf version",
    )

    def __init__(self, method: str = "b3lyp", basis: str = "def2-svp",
                 dispersion: str | None = "d3bj", verbose: int = 0,
                 nlc: str | None = None):
        self.method = method
        self.basis = basis
        self.dispersion = dispersion
        self.verbose = verbose
        # NLC (e.g. 'vv10' for wb97m_v): applied when the PySCF object carries
        # the knob; recorded as skipped otherwise.  Default None keeps the
        # historical behaviour for the B3LYP route.
        self.nlc = nlc
        self._mol_template = None
        self._spec = None
        self._dm_cache: dict[str, np.ndarray] = {}
        # knobs of the most recent _make_mf / gradient call (reset per call)
        self.applied_knobs: list[str] = []
        self.skipped_knobs: list[str] = []

    def prepare(self, spec: MoleculeSpec, geometry: Geometry):
        from pyscf import gto
        mol = gto.Mole()
        mol.atom = list(zip(geometry.atoms, geometry.coords_ang.tolist()))
        mol.basis = self.basis
        mol.charge = spec.charge
        mol.spin = spec.spin
        mol.verbose = self.verbose
        mol.unit = "Angstrom"
        mol.build()
        self._mol_template = mol
        self._spec = spec
        self._n_dof = geometry.n_dof
        self._atoms = list(geometry.atoms)
        self._base = geometry.coords_ang.copy()

    def _make_mf(self, mol, mode: PrecisionMode):
        from pyscf import dft
        self.applied_knobs = []
        self.skipped_knobs = []
        if self._spec is not None and self._spec.spin:
            mf = dft.UKS(mol)
        else:
            mf = dft.RKS(mol)
        mf.xc = self.method
        if self.dispersion:
            # plain attribute; whether the energy really changes is checked
            # by tests_integration (test_dispersion_changes_the_energy)
            mf.disp = self.dispersion
            self.applied_knobs.append(f"disp={self.dispersion}")
        mf.conv_tol = mode.conv_tol
        if mode.conv_tol_grad is not None:
            mf.conv_tol_grad = mode.conv_tol_grad
        mf.max_cycle = mode.max_cycle
        mf.grids.level = mode.grid_level
        self.applied_knobs.append(f"grids.level={mode.grid_level}")
        if self.nlc:
            if hasattr(mf, "nlc"):
                mf.nlc = self.nlc
                self.applied_knobs.append(f"nlc={self.nlc}")
            else:
                self.skipped_knobs.append(f"nlc={self.nlc} (no attribute on mf)")
        if mode.float_path != "fp64":
            self.skipped_knobs.append(
                f"float_path={mode.float_path} (PySCF backend is fp64 only)")
        return mf

    def _make_grad(self, mf, mode: PrecisionMode):
        g = mf.nuc_grad_method()
        g.grid_response = bool(mode.grid_response)
        self.applied_knobs.append(f"grid_response={g.grid_response}")
        return g

    @staticmethod
    def _np(x):
        """cupy -> numpy (GPU path); identity for numpy."""
        return np.asarray(x.get() if hasattr(x, "get") else x)

    def gradient(self, vec, h, sign, mode) -> GradientResult:
        mode = get_mode(mode)
        from pyscf import gto
        v = np.asarray(vec, float)
        # v is a flat (3N,) unit Cartesian direction, h is in bohr; the mol
        # uses Angstrom (N, 3) coordinates
        coords = self._base + sign * h * v.reshape(-1, 3) * 0.529177210903
        mol = gto.Mole()
        mol.atom = list(zip(self._atoms, coords.tolist()))
        mol.basis = self.basis
        mol.charge = self._spec.charge
        mol.spin = self._spec.spin
        mol.verbose = self.verbose
        mol.unit = "Angstrom"
        mol.build()
        mf = self._make_mf(mol, mode)
        dm0 = None
        if not mode.cold_start and mode.label in self._dm_cache:
            dm0 = self._dm_cache[mode.label]
        iters = {"n": 0}

        def _cb(env):
            iters["n"] += 1

        mf.callback = _cb
        t0 = time.perf_counter()
        e = mf.kernel(dm0=dm0)
        # PySCF returns (N, 3); responses and recovery work on flat (3N,)
        g = self._np(self._make_grad(mf, mode).kernel()).ravel()
        wall = time.perf_counter() - t0
        if not mode.cold_start and mf.converged:
            self._dm_cache[mode.label] = mf.make_rdm1()
        mo_occ = self._np(mf.mo_occ)
        mo_coeff = self._np(mf.mo_coeff)
        if mo_occ.ndim == 2:   # UKS: (alpha, beta) occupations / coefficients
            occ = tuple((mo_occ[0] + mo_occ[1]).tolist())
            mo_occ_cols = np.hstack([mo_coeff[0][:, mo_occ[0] > 0],
                                     mo_coeff[1][:, mo_occ[1] > 0]])
            s2 = float(mf.spin_square()[0])
        else:
            occ = tuple(mo_occ.tolist())
            mo_occ_cols = mo_coeff[:, mo_occ > 0]
            s2 = None
        snap = StateSnapshot(
            energy=float(e), converged=bool(mf.converged), scf_iters=iters["n"],
            occupations=occ,
            mo_coeff=mo_occ_cols,
            ao_overlap=mol.intor_symmetric("int1e_ovlp"),
            s2=s2,
            meta={},
        )
        return GradientResult(
            ok=bool(mf.converged), gradient=np.asarray(g, float), state=snap,
            wall_s=wall, key=call_key(v, h, sign, mode.label),
            mode_label=mode.label,
            meta={"applied": list(self.applied_knobs),
                  "skipped": list(self.skipped_knobs)},
        )


class GPU4PySCFBackend(PySCFBackend):
    """GPU4PySCF path: the CPU mean-field object is converted with
    ``mf.to_gpu()`` (PySCF >= 2.5 with gpu4pyscf installed); SCF and the
    analytic gradient then run on the GPU.  Knobs are re-applied after the
    conversion and the result type is checked, so a silent CPU fallback
    raises instead of masquerading as a GPU run."""

    name = "gpu4pyscf"
    unverified = PySCFBackend.unverified + (
        "gpu4pyscf method/gradient coverage for the target method",
    )

    def _make_mf(self, mol, mode: PrecisionMode):
        try:
            import gpu4pyscf  # noqa
        except ImportError as e:
            raise ImportError("gpu4pyscf not importable") from e
        mf = super()._make_mf(mol, mode).to_gpu()
        if not type(mf).__module__.startswith("gpu4pyscf"):
            raise RuntimeError(f"to_gpu() returned {type(mf)}; not a GPU object")
        mf.conv_tol = mode.conv_tol
        if mode.conv_tol_grad is not None:
            mf.conv_tol_grad = mode.conv_tol_grad
        mf.max_cycle = mode.max_cycle
        mf.grids.level = mode.grid_level
        if self.dispersion:
            mf.disp = self.dispersion
        self.applied_knobs.append(f"device=gpu ({type(mf).__module__})")
        return mf


# ---------------------------------------------------------------------------
# ORCA analytic-gradient probes (fp32hess charged-label route, track A)


class OrcaEnGradBackend(GradientBackend):
    """ORCA EnGrad probes at the wave1 charged protocol (wB97M-V/def2-TZVPD,
    DEFGRID2, TightSCF - keyword string fixed in aqmr.orca.grad_input_text).

    The SCF protocol lives in the ORCA keywords, not in PrecisionMode knobs:
    whatever the mode asks for beyond the fixed protocol (conv_tol etc.) is
    recorded as skipped knobs, never silently applied.  The ORCA binary comes
    from ``orca_cmd`` / env ``ORCA_CMD``; **stdin is /dev/null** (mpirun would
    eat it, 2026-11-08 charged_labels lesson).  Per-call input/output/.gbw
    files are kept under ``workdir`` for provenance and optional Moread
    guess reuse (``use_moread``: rate lever only, recorded per call)."""

    name = "orca_engrad"
    unverified = (
        "probe gradients vs wave1 gold EnGrad (F0 smoke must pass first)",
        "Moread reuse rate gain",
        "nlc survives GPU4PySCF to_gpu() (if ever combined)",
    )

    def __init__(self, nprocs: int | None = None, maxcore: int | None = None,
                 use_moread: bool = False, workdir: str | Path | None = None,
                 orca_cmd: str | None = None):
        self.nprocs = int(nprocs or os.environ.get("CCM_ORCA_NPROCS", "8"))
        self.maxcore = int(maxcore or os.environ.get("CCM_ORCA_MAXCORE", "1667"))
        self.use_moread = bool(use_moread)
        self.orca_cmd = orca_cmd or os.environ.get("ORCA_CMD", "orca")
        self.workdir = Path(workdir) if workdir else Path("orca_probe_calls")
        self._last_gbw: Path | None = None
        self._spec = None
        self._call_seq = 0

    def prepare(self, spec: MoleculeSpec, geometry: Geometry):
        self._spec = spec
        self._atoms = list(geometry.atoms)
        self._base = geometry.coords_ang.copy()
        self._n_dof = geometry.n_dof
        self.workdir.mkdir(parents=True, exist_ok=True)

    def _skipped_for_mode(self, mode: PrecisionMode) -> list[str]:
        return [
            f"conv_tol={mode.conv_tol} (ORCA protocol fixes TightSCF)",
            f"conv_tol_grad={mode.conv_tol_grad} (not an ORCA knob here)",
            f"grids.level={mode.grid_level} (ORCA protocol fixes DEFGRID2)",
        ]

    def gradient(self, vec, h, sign, mode) -> GradientResult:
        mode = get_mode(mode)
        from .orca import grad_input_text, parse_out_summary, read_engrad
        v = np.asarray(vec, float)
        coords = self._base + sign * h * v.reshape(-1, 3) * 0.529177210903
        geom = Geometry(tuple(self._atoms), coords)
        self._call_seq += 1
        cdir = self.workdir / f"call_{self._call_seq:06d}"
        cdir.mkdir(parents=True, exist_ok=True)
        moread = self._last_gbw if (self.use_moread and self._last_gbw) else None
        inp = cdir / "probe.inp"
        inp.write_text(grad_input_text(
            geom, self._spec.charge, self._spec.spin + 1,
            job="EnGrad", nprocs=self.nprocs, maxcore=self.maxcore,
            moread=moread))
        t0 = time.perf_counter()
        with open(cdir / "probe.stdout", "w") as fh:
            proc = subprocess.run([self.orca_cmd, "probe.inp"], cwd=cdir,
                                  stdin=subprocess.DEVNULL, stdout=fh,
                                  stderr=subprocess.STDOUT)
        wall = time.perf_counter() - t0
        out_text = (cdir / "probe.out").read_text() if (cdir / "probe.out").exists() else ""
        summary = parse_out_summary(out_text)
        if proc.returncode != 0 or not summary["terminated_normally"]:
            raise RuntimeError(
                f"ORCA probe failed (rc={proc.returncode}, "
                f"terminated={summary['terminated_normally']}); see {cdir}")
        rec = read_engrad(cdir / "probe.engrad")
        gbw = cdir / "probe.gbw"
        if gbw.exists():
            self._last_gbw = gbw
        snap = StateSnapshot(
            energy=summary["final_energy_eh"], converged=True,
            scf_iters=None, occupations=(), s2=summary["s2"],
            term_reason="terminated_normally",
            meta={"orca_input": str(inp), "nprocs": self.nprocs,
                  "maxcore": self.maxcore, "moread": str(moread) if moread else None},
        )
        return GradientResult(
            ok=True, gradient=rec.gradient, state=snap, wall_s=wall,
            key=call_key(v, h, sign, mode.label), mode_label=mode.label,
            meta={"skipped": self._skipped_for_mode(mode),
                  "orca_input": str(inp)},
        )
