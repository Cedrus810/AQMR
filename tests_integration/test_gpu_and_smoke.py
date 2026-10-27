"""GPU4PySCF path (skip if absent) and the end-to-end pipeline smoke run.

Compute node only (user runs).  The smoke test is NOT an accuracy acceptance:
it checks the plumbing (backend -> driver -> controller -> recovery -> vib ->
report) on real B3LYP gradients at a tiny grid.
"""

import json

import numpy as np
import pytest

from aqmr.backends import GPU4PySCFBackend, PySCFBackend
from aqmr.config import Budget, DiagnosticsThresholds
from aqmr.controller import AqmrLoop
from aqmr.directions import cartesian_directions, random_directions
from aqmr.metrics import CostLedger
from aqmr.recovery import FullCartesianRecovery
from aqmr.response import ResponseDriver
from aqmr.systems import load_system


def test_gpu4pyscf_matches_cpu():
    gpu4pyscf = pytest.importorskip("gpu4pyscf")
    spec, geom = load_system("water")
    bg = GPU4PySCFBackend()
    bg.prepare(spec, geom)
    bc = PySCFBackend()
    bc.prepare(spec, geom)
    v = np.zeros(9); v[0] = 1.0
    from aqmr.config import P_REF
    rg = bg.gradient(v, 1e-3, +1, P_REF)
    gc = bc.gradient(v, 1e-3, +1, P_REF).gradient
    # the GPU path must really have run on the GPU (no silent CPU fallback)
    assert any(k.startswith("device=gpu") for k in rg.meta["applied"])
    assert np.allclose(rg.gradient, gc, atol=1e-5), np.abs(rg.gradient - gc).max()


def test_pipeline_smoke_water(tmp_path):
    """Full loop on water: ~ (9 axes x 2 + diagnostics) SCF gradients at
    grid 2/3.  Expect n_vib = 3, no imaginary modes, gas-phase-ish OH/HH
    wavenumbers at this cheap setting.  Loose bounds on purpose."""
    spec, geom = load_system("water")
    backend = PySCFBackend()
    backend.prepare(spec, geom)
    led = CostLedger()
    driver = ResponseDriver(backend, tmp_path / "calls.jsonl", led)
    initial = cartesian_directions(9)
    holdout = random_directions(9, 2, seed=0)
    loop = AqmrLoop(
        driver=driver,
        recovery=FullCartesianRecovery(),
        geometry=geom,
        spec_masses=geom.masses,
        initial=initial,
        holdout=holdout,
        budget=Budget(max_gradient_calls=200, max_rounds=3),
        thresholds=DiagnosticsThresholds(),
        initial_h=5e-3,
        holdout_h=2e-3,
        working_mode="p_fast",
        ref_mode="p_ref",
        symmetry_number=2,
    )
    rep = loop.run()
    p = loop.dump(rep, tmp_path / "out")
    d = json.loads(p.read_text())
    assert d["status"] in ("converged", "max_rounds", "budget_exhausted")
    nu = np.asarray(d["wavenumbers"])
    assert len(nu) == 3
    assert (nu > 0).all()                    # water minimum: no imaginary
    assert 1400 < nu[0] < 1900               # bend, loose at grid 2
    assert 3300 < nu[1] < 4200 and 3300 < nu[2] < 4200
    assert d["holdout"]["max"] is not None
    lines = (tmp_path / "out" / "actions.jsonl").read_text().splitlines()
    assert lines
