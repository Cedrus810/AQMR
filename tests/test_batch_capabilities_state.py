"""P4 offline regression: capability admission and UKS state evidence."""
import json

import numpy as np
import pytest

from aqmr.batch_capabilities import CapabilityError, admit, capability_report
from aqmr.batch_runner import run_batch
from aqmr.batch_schema import Protocol
from aqmr.r2scan_adapter import R2scanEnergyAdapter
from aqmr.state_evidence import (ElectronicStateEvidence, StateRules,
                                 compare_states, state_sequence_report)


def _protocol(engine="pyscf", spin="RKS"):
    return Protocol({"engine": engine, "engine_version": "test", "method": "x",
                     "basis": "b", "spin_form": spin})


def test_strict_policy_rejects_experimental_native_capability():
    with pytest.raises(CapabilityError, match="requires verified"):
        admit("pyscf", _protocol(), "native", allow_experimental=False)
    admitted = admit("pyscf", _protocol(), "native", allow_experimental=True)
    assert admitted["capabilities"]["native_hessian"]["status"] == "experimental"


def test_r2scan_is_energy_only_and_cannot_enter_fd_or_native():
    p = _protocol("r2scan_jax", "UKS")
    assert admit("r2scan_jax", p, "energy_only")["requested"] == ["energy", "uks"]
    with pytest.raises(CapabilityError, match="does not support gradient"):
        admit("r2scan_jax", p, "fd")
    with pytest.raises(CapabilityError, match="does not support native_hessian"):
        admit("r2scan_jax", p, "native")
    assert capability_report("r2scan_jax")["features"]["gradient"]["status"] == "unsupported"
    with pytest.raises(ValueError, match="UKS-only"):
        R2scanEnergyAdapter(_protocol("r2scan_jax", "RKS"))


def _state(occ=((1, 1, 0), (1, 0, 0)), s2=0.75, energy=-1.0):
    return ElectronicStateEvidence(energy, True, occ, s2, geometry_id="same")


def test_state_compare_detects_occupation_and_spin_drift():
    ref = _state()
    same = compare_states(ref, _state(), StateRules(compare_energy=False))
    assert same["passed"]
    occ_flip = compare_states(ref, _state(occ=((1, 0, 1), (1, 0, 0))),
                              StateRules(compare_energy=False))
    assert not occ_flip["passed"] and "occupation pattern changed" in occ_flip["failures"]
    spin_drift = compare_states(ref, _state(s2=1.5), StateRules(compare_energy=False))
    assert not spin_drift["passed"]


def test_state_sequence_does_not_compare_energy_across_geometries_by_default():
    ref = _state(energy=-1.0)
    candidate = _state(energy=-0.9)
    report = state_sequence_report(ref, [("p1", candidate)], StateRules())
    assert report["passed"]
    strict = state_sequence_report(ref, [("p1", candidate)],
                                   StateRules(compare_energy=True, energy_tol=1e-3))
    assert not strict["passed"]


def test_energy_only_batch_dry_run_never_imports_r2scan(tmp_path):
    frames = tmp_path / "frames.jsonl"
    frames.write_text(json.dumps({"frame_id": "fe", "Z": [26],
                                  "R_A": [[0, 0, 0]], "Q": 2, "mult": 5}) + "\n")
    cfg = tmp_path / "energy.toml"
    cfg.write_text(f'''
[input]
frames_jsonl = "{frames}"
[protocol]
engine = "r2scan_jax"
engine_version = "local"
method = "r2scan"
basis = "def2-svp"
spin_form = "UKS"
[path]
kind = "energy_only"
[output]
root = "{tmp_path / 'out'}"
dataset_version = "energy-v1"
''')
    report = run_batch(cfg, dry_run=True)
    assert report["status"] == "planned"
    assert report["frames"][0]["planned_point_calls"] == 0
