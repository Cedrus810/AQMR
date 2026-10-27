"""Controller: decision table, budget stop, and the end-to-end offline loop
on synthetic ground truth (the heart of stage B0)."""

import numpy as np
import pytest

from aqmr.backends import SyntheticBackend
from aqmr.config import Budget, DiagnosticsThresholds, P_REF, get_mode
from aqmr.controller import (Action, ActionLogEntry, AqmrLoop, DecisionEngine,
                             ProbeState)
from aqmr.diagnostics import build_diagnostics, classify
from aqmr.directions import Direction, DirectionSet, random_directions
from aqmr.metrics import CostLedger
from aqmr.response import ResponseDriver
from aqmr.synth import (InjectionSpec, QuadraticModel, SyntheticGroundTruth,
                        chain_hessian)
from aqmr.systems import synthetic_geometry
from aqmr.recovery import FullCartesianRecovery, PriorLSRecovery

THR = DiagnosticsThresholds()
N_AT = 6
N_DOF = 18


def _mk_loop(model, inj=None, budget=None, geometry=None, n_probes=6,
             n_holdout=4, recovery=None, target_basis=None, reserve=None,
             static=False, initial=None):
    geom = geometry or synthetic_geometry(N_AT, seed=0)
    truth = SyntheticGroundTruth(model, InjectionSpec(by_mode=inj or {}))
    led = CostLedger()
    driver = ResponseDriver(SyntheticBackend(truth, geom.n_dof),
                            None, led)
    initial = initial or random_directions(geom.n_dof, n_probes, seed=1)
    holdout = random_directions(geom.n_dof, n_holdout, seed=99)
    loop = AqmrLoop(
        driver=driver,
        recovery=recovery or PriorLSRecovery(),
        geometry=geom,
        spec_masses=geom.masses,
        initial=initial,
        holdout=holdout,
        budget=budget or Budget(max_gradient_calls=300),
        thresholds=THR,
        target_basis=target_basis,
        initial_h=5e-3,
        holdout_h=1e-3,
        working_mode="p_fast",
        ref_mode="p_ref",
        reserve=reserve if reserve is not None else DirectionSet(),
        static=static,
    )
    return loop


def _action_values(report):
    return [a.action for a in report.action_log]


# -------------------------------------------------------------- decision unit


def _probe(h=5e-3, mode="p_fast", sided="double", vec=None):
    d = Direction(vec if vec is not None else np.zeros(N_DOF), "random")
    d.vec = np.asarray(d.vec, float)
    return ProbeState(d, h, sided=sided, mode_label=mode)


def _dd(label, **kw):
    dd = build_diagnostics(np.zeros(N_DOF), "p_fast", [])
    dd.label = label
    for k, v in kw.items():
        setattr(dd, k, v)
    return dd


def test_decision_table_rows():
    eng = DecisionEngine(THR)
    v = np.zeros(N_DOF)
    v[0] = 1.0
    assert eng.decide(_dd("BRANCH_SUSPECT"), _probe(vec=v), True) == \
        [Action.DROP_FROM_FIT, Action.BRANCH_DIAG]
    assert eng.decide(_dd("TRUNCATE"), _probe(vec=v), False) == \
        [Action.RECORD_ONLY]
    assert eng.decide(_dd("TRUNCATE"), _probe(vec=v), True) == \
        [Action.SHRINK_H]
    at_bottom = _probe(h=THR.h_grid[-1], vec=v)
    assert eng.decide(_dd("TRUNCATE"), at_bottom, True) == [Action.RAISE_ORDER]
    at_bottom.sided = "double4"
    assert eng.decide(_dd("TRUNCATE"), at_bottom, True) == [Action.TIGHTEN_P]
    assert eng.decide(_dd("CONFIG"), _probe(vec=v), True) == [Action.TIGHTEN_P]
    assert eng.decide(_dd("CONFIG"), _probe(mode="p_ref", vec=v), True) == \
        [Action.FREEZE]
    assert eng.decide(_dd("STABLE"), _probe(vec=v), True) == [Action.FREEZE]
    assert eng.decide(_dd("INSUFFICIENT"), _probe(vec=v), True) == []


# ------------------------------------------------------------------- loops


def test_loop_clean_converges_and_freezes():
    # full Cartesian probe set + exact assembly: the recovered Hessian is
    # exact, so the holdout residual must vanish (6 random probes without a
    # prior cannot reproduce an 18-dof Hessian)
    from aqmr.directions import cartesian_directions
    loop = _mk_loop(QuadraticModel(chain_hessian(N_AT)),
                    initial=cartesian_directions(N_DOF),
                    recovery=FullCartesianRecovery())
    rep = loop.run()
    assert rep.status == "converged"
    acts = _action_values(rep)
    assert acts.count("freeze") == N_DOF
    assert "drop_from_fit" not in acts
    # probes 18x2 + diag 18x(2 at h2 + 2 at p_ref) + g0(p_fast) 1
    # + holdout 4x2 = 36 + 72 + 1 + 8
    assert rep.cost["n_calls"] == 117
    assert rep.wavenumbers is not None and rep.zpe_cm1 is not None
    assert rep.thermo is not None
    assert rep.holdout["n"] == 4
    assert rep.holdout["max"] == pytest.approx(0.0, abs=1e-10)
    assert rep.unverified_claims  # graded output must carry its limits


def test_loop_budget_exhaustion_stops():
    loop = _mk_loop(QuadraticModel(chain_hessian(N_AT)),
                    budget=Budget(max_gradient_calls=10))
    rep = loop.run()
    assert rep.status == "budget_exhausted"
    assert rep.cost["n_calls"] <= 12   # may slightly overshoot within a probe


def test_loop_quarantines_branch_suspect():
    loop = _mk_loop(QuadraticModel(chain_hessian(N_AT)),
                    inj={"p_fast": {"occ_flip": True}})
    rep = loop.run()
    assert len(rep.quarantined) == 6
    assert rep.status in ("converged", "max_rounds", "budget_exhausted")
    # frozen probes only among valid ones; quarantined excluded from fit


def test_loop_tightens_mode_under_systematic_error():
    # full Cartesian set: an exact recovery, so no spurious negative modes
    # keep adding follow-up probes and the loop can actually converge
    from aqmr.directions import cartesian_directions
    loop = _mk_loop(QuadraticModel(chain_hessian(N_AT)),
                    inj={"p_fast": {"grid_like": np.full(N_DOF, 1e-3)}},
                    initial=cartesian_directions(N_DOF),
                    recovery=FullCartesianRecovery())
    rep = loop.run()
    acts = _action_values(rep)
    assert "tighten_p" in acts
    assert acts.count("freeze") >= 1
    assert rep.status == "converged"


def test_loop_max_rounds_cap():
    # truncation-dominated target directions keep demanding work: max_rounds
    from aqmr.synth import QuarticModel
    loop = _mk_loop(QuarticModel(chain_hessian(N_AT), quartic=500.0),
                    budget=Budget(max_gradient_calls=200, max_rounds=2))
    rep = loop.run()
    assert rep.status in ("max_rounds", "budget_exhausted", "converged")
    assert rep.n_rounds <= 2


def test_report_dump(tmp_path):
    loop = _mk_loop(QuadraticModel(chain_hessian(N_AT)))
    rep = loop.run()
    p = loop.dump(rep, tmp_path / "out")
    import json
    d = json.loads((p).read_text())
    assert d["status"] == "converged"
    assert (tmp_path / "out" / "H.npy").exists()
    lines = (tmp_path / "out" / "actions.jsonl").read_text().splitlines()
    assert len(lines) == len(rep.action_log)
    json.loads(lines[0])


# ------------------------------------------------- static baseline / follow-up


def test_static_baseline_no_adaptation():
    """F3 paired-experiment baseline mode: one config, no diagnostics, no
    actions, no ADD_PROBE."""
    loop = _mk_loop(QuadraticModel(chain_hessian(N_AT)), static=True)
    rep = loop.run()
    assert rep.status == "static_baseline"
    assert rep.action_log == []
    assert rep.cost["by_phase"].get("diagnostic") is None
    # 6 probes x 2 points + 4 holdout x 2 points, nothing else
    assert rep.cost["n_calls"] == 20
    assert rep.H is not None


def test_holdout_residual_triggers_add_probe():
    """Underfit recovery (6 random probes of an 18-dof delocalized Hessian)
    must be caught by the holdout residual and pull a reserve direction."""
    from aqmr.synth import random_hessian
    loop = _mk_loop(QuadraticModel(random_hessian(N_AT, seed=21)),
                    recovery=PriorLSRecovery(),
                    reserve=random_directions(N_DOF, 8, seed=77),
                    budget=Budget(max_gradient_calls=300, max_rounds=4))
    rep = loop.run()
    acts = _action_values(rep)
    assert "add_probe" in acts
    assert any(a.reason.startswith("holdout residual")
               for a in rep.action_log)
    assert len(loop.probes) > 6


def test_negative_curve_followup_adds_mode_direction():
    """One negative internal mode -> its Cartesian direction becomes a
    follow-up probe (O1NumHess negative-eigenvalue protocol)."""
    from aqmr.vib import internal_basis
    geom = synthetic_geometry(N_AT, seed=2)
    B = internal_basis(geom.coords_bohr, geom.masses)
    d = np.linspace(0.3, 0.6, B.shape[1] - 1)
    H_neg = B @ np.diag(np.concatenate(([-0.05], d))) @ B.T
    H_neg = 0.5 * (H_neg + H_neg.T)
    loop = _mk_loop(QuadraticModel(H_neg), geometry=geom,
                    recovery=PriorLSRecovery(H0=H_neg, lam=1e-8),
                    n_probes=4)
    rep = loop.run()
    assert any("negative mode" in a.reason for a in rep.action_log)
    assert any(ps.direction.kind == "followup" for ps in loop.probes)
    nu = rep.wavenumbers
    assert nu is not None and (nu < 0).any()


def test_final_recovery_failure_is_reported_not_raised():
    """FullCartesian with a partial probe set: the report must degrade to an
    unverified-claim entry instead of crashing."""
    loop = _mk_loop(QuadraticModel(chain_hessian(N_AT)),
                    recovery=FullCartesianRecovery())
    rep = loop.run()
    assert rep.H is None
    assert any("final recovery failed" in c for c in rep.unverified_claims)


def test_free_rigid_probes_enter_fit():
    """Rigid motions enter the fit as zero responses at no gradient cost:
    the recovered Hessian annihilates them (it does not without them)."""
    from aqmr.directions import rigid_directions
    geom = synthetic_geometry(N_AT, seed=0)
    rig = rigid_directions(geom)
    Q = rig.matrix()
    P = np.eye(N_DOF) - Q @ Q.T
    H = P @ chain_hessian(N_AT) @ P          # TR-invariant Cartesian Hessian
    reps = {}
    for tag, free in (("with", rig), ("without", None)):
        loop = _mk_loop(QuadraticModel(H), geometry=geom, static=True)
        loop.free_probes = ([] if free is None else
                            [(d.vec, np.zeros(N_DOF)) for d in free])
        rep = loop.run()
        reps[tag] = (np.linalg.norm(rep.H @ Q), rep.cost["n_calls"])
    # PriorLS ridge lam = 1e-6 leaves an O(lam ||H||) residual on the free
    # directions; without them the rigid block is simply unconstrained
    lam = PriorLSRecovery().lam
    assert reps["with"][0] < 10 * lam * np.linalg.norm(H, 2)
    assert reps["without"][0] > 1e3 * reps["with"][0]
    assert reps["with"][1] == reps["without"][1]   # free: no extra calls
