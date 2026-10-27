"""Precision modes (the ``p`` of the design doc), budgets and thresholds.

Everything that influences accuracy is recorded as a frozen dataclass and
serialised per gradient call; "higher precision" is never a free-form phrase.

Preset values bound to the FP32_Hessian C1 findings (2026-10-11, C8 alkane,
B3LYP/def2-SVP):

  * PySCF's default orbital-gradient criterion is sqrt(conv_tol), i.e. only
    1e-5 at conv_tol 1e-10, which leaves a hot-start bias in finite differences;
    conv_tol_grad must be set explicitly.
  * grid_response=True removed the difference asymmetry (2.7e-4 -> 9.4e-8).

P_FAST is a PLACEHOLDER until stage B1 calibrates it; it is a guess, not a
measured operating point.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict


# ---------------------------------------------------------------------------
# precision mode


@dataclass(frozen=True)
class PrecisionMode:
    """One complete electronic-structure configuration for gradient calls."""

    label: str
    conv_tol: float                 # SCF energy criterion, Hartree
    conv_tol_grad: float | None     # orbital gradient criterion, PySCF units
    cold_start: bool                # True: fresh guess every call (no dm cache)
    grid_level: int                 # DFT grid level
    grid_response: bool             # include grid-weight response (A0: knob
                                    # location in the backend still unverified)
    float_path: str = "fp64"        # "fp64" | "staged-fp32"
    cosx: bool | None = None        # None: no COSX (CPU/PySCF path)
    max_cycle: int = 100
    notes: tuple[str, ...] = ()
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["notes"] = list(self.notes)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PrecisionMode":
        d = dict(d)
        d["notes"] = tuple(d.get("notes", ()))
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "PrecisionMode":
        return cls.from_dict(json.loads(s))


def _ref_mode() -> PrecisionMode:
    return PrecisionMode(
        label="p_ref",
        conv_tol=1e-12,
        conv_tol_grad=1e-8,
        cold_start=True,
        grid_level=3,
        grid_response=True,
        float_path="fp64",
        notes=("C1-anchored: kills hot-start bias; grid_response on",),
    )


def _strict_mode() -> PrecisionMode:
    # "one notch looser than p_ref"; exact placement is a stage-B calibration
    return PrecisionMode(
        label="p_strict",
        conv_tol=1e-10,
        conv_tol_grad=1e-7,
        cold_start=False,
        grid_level=3,
        grid_response=True,
        notes=("placeholder: candidate until B1",),
    )


def _fast_mode() -> PrecisionMode:
    return PrecisionMode(
        label="p_fast",
        conv_tol=1e-8,
        conv_tol_grad=1e-6,
        cold_start=False,
        grid_level=2,
        grid_response=False,
        float_path="staged-fp32",
        notes=("PLACEHOLDER: uncalibrated guess, must be re-set at B1",),
    )


P_REF = _ref_mode()
P_STRICT = _strict_mode()
P_FAST = _fast_mode()

PRESETS = {m.label: m for m in (P_REF, P_STRICT, P_FAST)}


def get_mode(label_or_mode) -> PrecisionMode:
    if isinstance(label_or_mode, PrecisionMode):
        return label_or_mode
    try:
        return PRESETS[label_or_mode]
    except KeyError:
        raise KeyError(
            f"unknown mode {label_or_mode!r}; known: {sorted(PRESETS)}"
        ) from None


# ---------------------------------------------------------------------------
# budget


@dataclass
class Budget:
    """Declared resource envelope.  Exhausted budget stops the loop with a
    "not met" report; it never triggers unbounded recomputation."""

    max_gradient_calls: int
    max_rounds: int = 4
    max_wallclock_s: float | None = None
    per_mode_caps: dict[str, int] = field(default_factory=dict)  # label -> cap


# ---------------------------------------------------------------------------
# thresholds (all candidate values, design doc v0.2, pending D-decisions)


@dataclass
class DiagnosticsThresholds:
    # direction classification
    trunc_config_ratio: float = 2.0     # TRUNCATE if T-hat > ratio * E-hat
    config_floor: float = 1e-4          # Hartree/bohr^2; below this = clean
    trunc_floor: float = 1e-4
    # slope test on log|y(h) - y_ref| vs log h:  +2 truncation, -1 random,
    # 0 systematic.  Bands are inclusive on the inner edges.
    slope_truncate: tuple[float, float] = (1.2, 2.8)
    slope_random: tuple[float, float] = (-1.8, -0.2)
    slope_systematic: tuple[float, float] = (-0.5, 0.5)
    # electronic-state consistency (closed-shell lightweight defaults)
    occ_must_match: bool = True
    energy_pair_tol: float = 1e-6       # Hartree, same geometry recheck
    occ_overlap_min: float = 0.99       # stage-D full criterion
    s2_tol: float | None = 0.01
    # subspace / metrics
    low_freq_cut: float = 200.0         # cm^-1, absolute-error regime
    virtual_cos_min: float = 0.9
    holdout_residual_max: float = 1e-3  # Hartree/bohr^2, |H v - y| trigger
    h_grid: tuple[float, ...] = (
        1e-2, 5e-3, 2e-3, 1e-3, 5e-4,
    )                                  # bohr, brackets C1's 0.005 / 0.001
    target_subspace_overlap: float = 0.5  # |<v, basis>|^2 fraction

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("slope_truncate", "slope_random", "slope_systematic", "h_grid"):
            d[k] = list(d[k])
        return d


# ---------------------------------------------------------------------------
# run specification


@dataclass
class RunSpec:
    """One AQMR run; TOML-loadable (see data/runspecs/)."""

    system: str
    backend: str = "pyscf"            # pyscf | gpu4pyscf | replay
    method: str = "b3lyp"
    basis: str = "def2-svp"
    dispersion: str | None = "d3bj"
    stage: str = "B1"
    recovery: str = "prior_ls"        # prior_ls | full_cartesian | fp32hess
    r_c_ang: float | None = None      # fp32hess adapter; A0 calibration item
    k_lowrank: int = 0
    seed: int = 0
    n_random: int = 8
    n_holdout: int = 4
    n_reserve: int = 8                 # ADD_PROBE pull pool
    k_subspace: int = 6
    cheap_hessian: str | None = None  # .npy Cartesian Hartree/bohr^2 (e.g. xTB)
    replay_log: str | None = None
    initial_h: float = 5e-3
    holdout_h: float = 1e-3
    working_mode: str = "p_fast"
    ref_mode: str = "p_ref"
    static: bool = False               # frozen-config baseline: no adaptation
    initial_set: str = "default"       # default | cartesian (full basis)
                                       # | coloring (fp32hess CPR, needs r_c_ang)
    out_root: str = "runs"
    budget: Budget = field(default_factory=lambda: Budget(max_gradient_calls=400))
    thresholds: DiagnosticsThresholds = field(
        default_factory=DiagnosticsThresholds)

    def to_dict(self) -> dict:
        return {
            **{k: v for k, v in asdict(self).items()},
            "budget": asdict(self.budget),
            "thresholds": self.thresholds.to_dict(),
        }


def load_runspec(path) -> RunSpec:
    import tomllib
    from pathlib import Path
    data = tomllib.loads(Path(path).read_text())
    section = dict(data.get("run", data))
    budget = section.pop("budget", None)
    thr = section.pop("thresholds", None)
    spec = RunSpec(**section)
    if budget:
        spec.budget = Budget(**budget)
    if thr:
        fields = {f.name for f in spec.thresholds.__dataclass_fields__.values()}
        for k, v in thr.items():
            if k not in fields:
                raise KeyError(f"unknown threshold {k!r}")
            setattr(spec.thresholds, k, tuple(v) if isinstance(v, list) else v)
    return spec
