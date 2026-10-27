"""Control policy v0: decision table, budget, and the AQMR loop.

The loop is backend-agnostic: with a SyntheticBackend it runs end-to-end
offline (that is exactly what tests/ verify); with PySCFBackend it is the
production pipeline.  Decision table = design doc v0.2 section 7.4:

  label            in target subspace   action
  -------------     ------------------   --------------------------------
  BRANCH_SUSPECT   any                  quarantine (drop from fit) + branch
                                        diagnosis; data never enters recovery
  TRUNCATE         yes                  shrink h one notch; at grid bottom
                                        raise order (double4); beyond -> tighten
  TRUNCATE         no                   record only
  CONFIG           any                  climb the mode ladder
                                        p_fast -> p_strict -> p_ref
  STABLE           any                  freeze
  INSUFFICIENT     any                  extend the h scan next round

Global rules: holdout residuals drive ADD_PROBE; budget exhaustion stops with
a "not met" report; nothing ever recomputes without a recorded reason.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

from .config import Budget, DiagnosticsThresholds, get_mode
from .diagnostics import (DirectionDiagnostics, build_diagnostics,
                          classify, config_difference,
                          energy_gradient_consistency)
from .directions import Direction, DirectionSet
from .metrics import CostLedger, freq_comparison, thermochemistry, zpe_cm1
from .recovery import RecoveryMethod, holdout_validation
from .response import ResponseDriver
from .state import lightweight_check
from .systems import Geometry
from .vib import vib_analysis, mw_vector_to_cartesian

MODE_LADDER = ("p_fast", "p_strict", "p_ref")


class Action(str, Enum):
    SHRINK_H = "shrink_h"
    RAISE_ORDER = "raise_order"
    TIGHTEN_P = "tighten_p"
    FREEZE = "freeze"
    BRANCH_DIAG = "branch_diag"
    DROP_FROM_FIT = "drop_from_fit"
    ADD_PROBE = "add_probe"
    RECORD_ONLY = "record_only"


@dataclass
class ProbeState:
    direction: Direction
    h: float
    sided: str = "double"
    mode_label: str = "p_fast"
    frozen: bool = False
    valid: bool = True          # False once branch-suspect (quarantined)
    diagnostics: DirectionDiagnostics | None = None
    note: str = ""


@dataclass
class ActionLogEntry:
    round: int
    action: str
    probe: str
    reason: str
    label: str
    n_calls_after: int


class DecisionEngine:
    def __init__(self, thr: DiagnosticsThresholds):
        self.thr = thr

    def decide(self, dd: DirectionDiagnostics, ps: ProbeState,
               in_target: bool) -> list[Action]:
        if dd.label == "BRANCH_SUSPECT":
            return [Action.DROP_FROM_FIT, Action.BRANCH_DIAG]
        if dd.label == "TRUNCATE":
            if not in_target:
                return [Action.RECORD_ONLY]
            grid = sorted(self.thr.h_grid, reverse=True)
            if ps.h > grid[-1] * 1.0001:
                return [Action.SHRINK_H]
            if ps.sided != "double4":
                return [Action.RAISE_ORDER]
            return [Action.TIGHTEN_P]
        if dd.label == "CONFIG":
            if ps.mode_label == MODE_LADDER[-1]:
                return [Action.FREEZE]   # nothing above the reference mode
            return [Action.TIGHTEN_P]
        if dd.label == "STABLE":
            return [Action.FREEZE]
        return []


class BudgetTracker:
    def __init__(self, budget: Budget, ledger: CostLedger):
        self.budget = budget
        self.ledger = ledger
        self.exhausted_reason: str | None = None

    def refresh(self) -> None:
        if self.exhausted_reason:
            return
        if self.ledger.n_calls >= self.budget.max_gradient_calls:
            self.exhausted_reason = (
                f"max_gradient_calls={self.budget.max_gradient_calls} reached")
            return
        for label, cap in self.budget.per_mode_caps.items():
            n = self.ledger.by_mode().get(label, {"n": 0})["n"]
            if n >= cap:
                self.exhausted_reason = f"per_mode cap {label}={cap} reached"
                return
        if (self.budget.max_wallclock_s is not None
                and self.ledger.total_wall >= self.budget.max_wallclock_s):
            self.exhausted_reason = "wallclock budget reached"

    def can_spend(self, label: str) -> bool:
        self.refresh()
        return self.exhausted_reason is None

    @property
    def exhausted(self) -> bool:
        self.refresh()
        return self.exhausted_reason is not None


@dataclass
class AqmrReport:
    status: str                    # converged | budget_exhausted | max_rounds
    n_rounds: int
    H: np.ndarray | None
    wavenumbers: np.ndarray | None
    modes: np.ndarray | None
    freq_metrics: dict | None
    zpe_cm1: float | None
    thermo: dict | None
    cost: dict
    holdout: dict
    quarantined: list
    unverified_claims: list
    action_log: list[ActionLogEntry] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "status": self.status, "n_rounds": self.n_rounds,
            "wavenumbers": None if self.wavenumbers is None
            else self.wavenumbers.tolist(),
            "freq_metrics": self.freq_metrics,
            "zpe_cm1": self.zpe_cm1, "thermo": self.thermo,
            "cost": self.cost, "holdout": self.holdout,
            "quarantined": self.quarantined,
            "unverified_claims": self.unverified_claims,
            "action_log": [a.__dict__ for a in self.action_log],
        }
        return d


def _target_flag(vec: np.ndarray, target_basis: np.ndarray | None,
                 thr: DiagnosticsThresholds) -> bool:
    if target_basis is None:
        return True
    Q = np.asarray(target_basis)
    proj = Q.T @ np.asarray(vec, float)
    return float(proj @ proj) >= thr.target_subspace_overlap


class AqmrLoop:
    def __init__(self, driver: ResponseDriver, recovery: RecoveryMethod,
                 geometry: Geometry, spec_masses: np.ndarray,
                 initial: DirectionSet, holdout: DirectionSet,
                 budget: Budget, thresholds: DiagnosticsThresholds,
                 target_basis: np.ndarray | None = None,
                 initial_h: float = 5e-3, holdout_h: float = 1e-3,
                 working_mode: str = "p_fast", ref_mode: str = "p_ref",
                 symmetry_number: int = 1,
                 reserve: DirectionSet | None = None,
                 static: bool = False,
                 free_probes: DirectionSet | None = None):
        self.driver = driver
        self.recovery = recovery
        self.geom = geometry
        self.masses = np.asarray(spec_masses, float)
        self.initial = initial
        self.holdout = holdout
        self.budget = budget
        self.thr = thresholds
        self.target_basis = (None if target_basis is None
                             else np.asarray(target_basis, float))
        self.h = initial_h
        self.holdout_h = holdout_h
        self.working_mode = working_mode
        self.ref_mode = ref_mode
        self.engine = DecisionEngine(thresholds)
        self.ledger = driver.ledger or CostLedger()
        self.tracker = BudgetTracker(budget, self.ledger)
        self.symmetry_number = symmetry_number
        self.static = static
        self.reserve: list[Direction] = list(reserve) if reserve else []
        self._holdout_list: list[Direction] = list(holdout) if holdout else []
        # rigid motions: H v = 0 at a stationary point, so they enter every
        # fit as zero responses without any gradient call (design doc 7.2)
        self.free_probes: list[tuple[np.ndarray, np.ndarray]] = [
            (np.asarray(d.vec, float), np.zeros(geometry.n_dof))
            for d in (free_probes or [])]
        self._hold_idx = 0
        self.actions: list[ActionLogEntry] = []
        self.probes: list[ProbeState] = []
        self.quarantined: list[str] = []
        self.holdout_report: dict = {}

    # -- helpers ------------------------------------------------------------

    def _log(self, rnd, action, probe, reason, label):
        self.actions.append(ActionLogEntry(rnd, action.value, probe, reason,
                                           label, self.ledger.n_calls))

    def _probe_key(self, ps: ProbeState) -> str:
        """Unique, readable probe id: position in the probe list + kind +
        provenance (random/reserve indices collide without the position)."""
        prov = ",".join(f"{k}={v}" for k, v in sorted(ps.direction.provenance.items()))
        # identity search: dataclass __eq__ would compare ndarray fields
        idx = next(i for i, p in enumerate(self.probes) if p is ps)
        return f"#{idx}:{ps.direction.kind}[{prov}]"

    def _response(self, ps: ProbeState, phase="probe"):
        return self.driver.response(ps.direction.vec, ps.h, ps.mode_label,
                                    sided=ps.sided, phase=phase)

    def _is_cached(self, ps: ProbeState) -> bool:
        return self.driver.is_cached(ps.direction.vec, ps.h, ps.mode_label,
                                     ps.sided)

    def _next_h(self, h: float) -> float:
        grid = sorted(self.thr.h_grid, reverse=True)
        smaller = [g for g in grid if g < h * (1 - 1e-12)]
        return smaller[0] if smaller else h

    def _next_mode(self, label: str) -> str:
        try:
            return MODE_LADDER[MODE_LADDER.index(label) + 1]
        except IndexError:
            return label

    # -- one diagnostic pass on one probe ------------------------------------

    def _diagnose(self, ps: ProbeState) -> None:
        """h-scan (two points) at the working mode plus one ref-mode response;
        everything charged as 'diagnostic' and budget-guarded."""
        scan = [self._response(ps, phase="probe")]
        h2 = self._next_h(ps.h)
        if h2 < ps.h and self.tracker.can_spend(ps.mode_label):
            r2 = self.driver.response(ps.direction.vec, h2, ps.mode_label,
                                      sided=ps.sided, phase="diagnostic")
            scan.append(r2)
        y_ref = None
        at_ref = ps.mode_label == self.ref_mode
        if not at_ref and self.tracker.can_spend(self.ref_mode):
            rr = self.driver.response(ps.direction.vec, ps.h, self.ref_mode,
                                      sided=ps.sided, phase="diagnostic")
            y_ref = rr.y
        # lightweight state check across the displacement points of the probe
        states = [p.state for p in scan[0].points.values()]
        ok, _ = lightweight_check(states, self.thr)
        dd = build_diagnostics(ps.direction.vec, ps.mode_label, scan,
                               ref_response=y_ref, state_ok=ok)
        if y_ref is not None:
            dd.config_diff = config_difference(scan[0].y, y_ref)
        elif at_ref:
            # E-hat = |y(p_work) - y(p_ref)| is zero by definition when the
            # probe already runs at the reference mode
            dd.config_diff = 0.0
        # energy-gradient consistency: needs E at R (one cached call per mode)
        e_plus = scan[0].points.get(+1)
        e_minus = scan[0].points.get(-1)
        if e_plus is not None and e_minus is not None \
                and self.tracker.can_spend(ps.mode_label):
            g0r = self.driver.g0(ps.mode_label)
            if g0r.state.energy is not None \
                    and e_plus.state.energy is not None \
                    and e_minus.state.energy is not None:
                dd.energy_grad_resid = energy_gradient_consistency(
                    scan[0], e_plus.state.energy, g0r.state.energy,
                    e_minus.state.energy)
        in_target = _target_flag(ps.direction.vec, self.target_basis, self.thr)
        classify(dd, self.thr, in_target)
        ps.diagnostics = dd

    # -- main loop ------------------------------------------------------------

    def run(self) -> AqmrReport:
        rnd = 0
        status = "max_rounds"
        for d in self.initial.computable:
            self.probes.append(ProbeState(d, self.h, mode_label=self.working_mode))

        if self.static:
            # frozen-configuration baseline (design doc section 9 comparison
            # table): probe everything once at one (h, mode), no adaptation
            for ps in self.probes:
                if not self.tracker.can_spend(ps.mode_label):
                    break
                self._response(ps)
            status = "static_baseline"
            return self._finalize(status, rnd)

        while rnd < self.budget.max_rounds:
            rnd += 1
            if self._probe_phase():
                status = "budget_exhausted"
                break
            if self._diagnostics_phase():
                status = "budget_exhausted"
                break
            self._refit_and_extend(rnd)
            if self._apply_decisions(rnd):
                status = "converged"
                break

        self.tracker.refresh()
        if self.tracker.exhausted and status == "converged":
            status = "budget_exhausted"
        return self._finalize(status, rnd)

    def _refit_and_extend(self, rnd: int) -> None:
        """Mid-round refit + follow-up probes (design doc section 7.4 rows
        4/5): holdout residual above threshold pulls a reserved direction;
        a negative eigenvalue pulls its own normal mode (O1NumHess p.16-17
        protocol).  All additions are budget-guarded and logged."""
        # branch-suspect data never enters recovery (design doc 7.4), also
        # not this mid-round refit that runs before the quarantine is applied
        probes = [(ps.direction.vec, self._response(ps).y)
                  for ps in self.probes
                  if ps.valid and not (ps.diagnostics is not None
                                       and ps.diagnostics.label == "BRANCH_SUSPECT")]
        if len(probes) < 2:
            return
        try:
            H = self.recovery.fit(probes + self.free_probes, self.geom).H
        except Exception as e:  # e.g. FullCartesian with partial probe set
            self._log(rnd, Action.RECORD_ONLY, "-", f"refit unavailable: {e}",
                      "-")
            return
        self._holdout_pull(rnd, H)
        self._negative_curve_followup(rnd, H)

    def _holdout_pull(self, rnd: int, H: np.ndarray) -> None:
        if not self.reserve or not self._holdout_list:
            return
        d = self._holdout_list[self._hold_idx % len(self._holdout_list)]
        self._hold_idx += 1
        if not self.tracker.can_spend(self.ref_mode):
            return
        r = self.driver.response(d.vec, self.holdout_h, self.ref_mode,
                                 phase="diagnostic")
        res = float(np.linalg.norm(H @ np.asarray(d.vec, float) - r.y))
        if res > self.thr.holdout_residual_max and self.reserve:
            nd = self.reserve.pop(0)
            self._log(rnd, Action.ADD_PROBE, "reserve",
                      f"holdout residual {res:.2e} > "
                      f"{self.thr.holdout_residual_max:.0e}", "-")
            self.probes.append(ProbeState(nd, self.h,
                                          mode_label=self.working_mode))

    def _negative_curve_followup(self, rnd: int, H: np.ndarray) -> None:
        if not self.tracker.can_spend(self.working_mode):
            return
        try:
            nu, C, _ = vib_analysis(H, self.geom.coords_bohr, self.masses)
        except np.linalg.LinAlgError:
            return
        added = 0
        for i in np.flatnonzero(np.asarray(nu) < 0):
            if added >= 2:
                break
            u = np.asarray(C)[:, i]
            x = mw_vector_to_cartesian(u, self.masses)
            x = x / np.linalg.norm(x)
            covered = any(
                abs(float(x @ np.asarray(ps.direction.vec, float))) >= 0.9
                for ps in self.probes)
            if covered:
                continue
            self._log(rnd, Action.ADD_PROBE, "negmode",
                      f"negative mode {i} (nu={nu[i]:.1f} cm^-1) not covered",
                      "-")
            self.probes.append(ProbeState(
                Direction(x, "followup", {"negative_mode": int(i)}),
                self.h, mode_label=self.working_mode))
            added += 1

    def _probe_phase(self) -> bool:
        """Compute responses for unfrozen valid probes; True = budget gone."""
        for ps in self.probes:
            if not ps.valid or ps.frozen:
                continue
            if not self.tracker.can_spend(ps.mode_label):
                return True
            self._response(ps)
            self.tracker.refresh()
            if self.tracker.exhausted:
                return True
        return False

    def _diagnostics_phase(self) -> bool:
        for ps in self.probes:
            if not ps.valid or ps.frozen:
                continue
            if not self.tracker.can_spend(ps.mode_label):
                return True
            self._diagnose(ps)
            self.tracker.refresh()
            if self.tracker.exhausted:
                return True
        return False

    def _apply_decisions(self, rnd: int) -> bool:
        for ps in self.probes:
            if not ps.valid or ps.frozen or ps.diagnostics is None:
                continue
            dd = ps.diagnostics
            in_target = _target_flag(ps.direction.vec, self.target_basis, self.thr)
            acts = self.engine.decide(dd, ps, in_target)
            key = self._probe_key(ps)
            for a in acts:
                self._log(rnd, a, key,
                          f"trunc={dd.trunc_est} cfg={dd.config_diff} "
                          f"regime={dd.regime}", dd.label)
                if a == Action.SHRINK_H:
                    ps.h = self._next_h(ps.h)
                elif a == Action.RAISE_ORDER:
                    ps.sided = "double4"
                elif a == Action.TIGHTEN_P:
                    ps.mode_label = self._next_mode(ps.mode_label)
                elif a == Action.FREEZE:
                    ps.frozen = True
                elif a == Action.DROP_FROM_FIT:
                    ps.valid = False
                    self.quarantined.append(key)
        # all frozen (and valid) -> converged condition
        active = [ps for ps in self.probes if ps.valid]
        return bool(active) and all(ps.frozen for ps in active)

    # -- finalisation ---------------------------------------------------------

    def _finalize(self, status: str, rnd: int) -> AqmrReport:
        # cached responses are free; a probe never computed at its current
        # (h, mode, sided) costs new gradients and must respect the budget
        probes = []
        unfunded = []
        for ps in self.probes:
            if not ps.valid:
                continue
            if not self._is_cached(ps) and not self.tracker.can_spend(ps.mode_label):
                unfunded.append(self._probe_key(ps))
                continue
            probes.append((ps.direction.vec,
                           self._response(ps, phase="recompute").y))
        H = None
        recovery_error = ""
        if probes:
            try:
                H = self.recovery.fit(probes + self.free_probes, self.geom).H
            except Exception as e:
                recovery_error = str(e)
        holdout_probes = []
        for d in self.holdout:
            if self.tracker.can_spend(self.ref_mode):
                r = self.driver.response(d.vec, self.holdout_h, self.ref_mode,
                                         phase="recompute")
                holdout_probes.append((d.vec, r.y))
        self.holdout_report = (holdout_validation(H, holdout_probes)
                               if H is not None and holdout_probes else {"n": 0})
        nu = modes = None
        fm = zpe = thermo = None
        if H is not None:
            nu, modes, _ = vib_analysis(H, self.geom.coords_bohr, self.masses)
            zpe = zpe_cm1(nu)
            # design doc section 8: report both conventions
            thermo = {
                conv: thermochemistry(nu, self.geom.coords_ang, self.masses,
                                      float(self.masses.sum()),
                                      symmetry_number=self.symmetry_number,
                                      quasi=quasi)
                for conv, quasi in (("rrho", False), ("qrrho", True))
            }
            fm = {"note": "no online reference; graded claims only"}
        unverified = [
            "no independent reference spectrum in this run; accuracy claims "
            "are limited to what the online diagnostics cover",
            "thermochemistry uses candidate conventions (1 bar, RRHO/qRRHO, "
            f"symmetry number {self.symmetry_number})",
        ]
        if recovery_error:
            unverified.insert(0, f"final recovery failed: {recovery_error}")
        if unfunded:
            unverified.insert(0, "budget exhausted before these probes were "
                              f"computed; excluded from the fit: {unfunded}")
        return AqmrReport(
            status=status, n_rounds=rnd, H=H,
            wavenumbers=nu, modes=modes, freq_metrics=fm, zpe_cm1=zpe,
            thermo=thermo, cost=self.ledger.summary(),
            holdout=self.holdout_report, quarantined=self.quarantined,
            unverified_claims=unverified, action_log=self.actions,
        )

    def dump(self, report: AqmrReport, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / "report.json"
        d = report.to_dict()
        if report.H is not None:
            np.save(out / "H.npy", report.H)
        p.write_text(json.dumps(d, indent=2, default=float))
        (out / "actions.jsonl").write_text(
            "\n".join(json.dumps(a.__dict__, default=float)
                      for a in report.action_log) + "\n")
        return p
