"""Offline tests for aqmr.relabel_bridge (synthetic fixtures, no CC-MACE
files needed, no electronic structure)."""

import json

import numpy as np
import pytest

from aqmr.relabel_bridge import (
    SOURCE_JSONL, SOURCE_TAIL, axis_order_selftest, check_frame,
    read_relabel_jsonl, read_tail_diag, write_frame_npz,
)

LEVEL = ("PySCF 2.14.0 RKS wB97X/6-31G(d), neutral singlet, grids level 4, "
         "conv_tol 1e-10, analytic Hessian (183, pyscf-env)")


def spring_hessian(k=50.0):
    """Exact Hessian of a 1D spring between two atoms on x (eV/A^2):
    satisfies ASR and the rotation identity exactly (F = 0)."""
    H = np.zeros((6, 6))
    H[0, 0] = H[3, 3] = k
    H[0, 3] = H[3, 0] = -k
    return H


def _row(split, idx):
    return {"split": split, "idx": idx, "role": "type1", "Z": [8, 1],
            "R": [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]], "E": -2001.5,
            "F": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "H": spring_hessian().tolist(), "level": LEVEL,
            "scf_converged": True, "stable_internal": True,
            "stable_external": False,
            "source_file": f"relabel_wave1/pyscf_full_train_{idx}.json",
            "compare_to_label": {}}


def test_axis_order_selftest():
    axis_order_selftest()   # raises on mismatch


def test_read_relabel_jsonl(tmp_path):
    p = tmp_path / "relabel.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in
                           [_row("train", 1), _row("val", 2)]) + "\n")
    frames = read_relabel_jsonl(p)
    assert len(frames) == 2
    a = frames[0]
    assert a.source == SOURCE_JSONL and a.split == "train" and a.idx == 1
    assert a.frame_id == f"{SOURCE_JSONL}:train:1"
    assert a.protocol["grid_level"] == 4
    assert a.protocol["conv_tol"] == pytest.approx(1e-10)
    assert a.protocol["hessian"] == "analytic"
    assert a.quality["scf_converged"] is True
    assert a.H_eV_A2.shape == (6, 6)
    # raw asymmetry preserved, not silently symmetrised
    h = a.H_eV_A2
    h[1, 4] += 0.01
    assert abs(h - h.T).max() == pytest.approx(0.01)


def test_check_frame_spring_exact():
    fr = _one_frame_tmp(spring_hessian())
    checks = check_frame(fr)
    assert checks["finite"] and checks["dims_ok"]
    assert checks["asr_max_eV_A2"] < 1e-10          # exact by construction
    assert checks["rot_max_eV_A"] < 1e-8            # F = 0, H(OR) = -O F = 0


def test_check_frame_nan_flagged():
    H = spring_hessian()
    H[2, 2] = np.nan
    fr = _one_frame_tmp(H)
    checks = check_frame(fr)
    assert checks["finite"] is False


def test_write_npz_round_trip(tmp_path):
    fr = _one_frame_tmp(spring_hessian())
    out = tmp_path / "f.npz"
    write_frame_npz(fr, out)
    z = np.load(out)
    assert np.array_equal(z["H_eV_A2"], fr.H_eV_A2)
    # unit round-trip: eV family <-> Eh family at the contract constants
    from aqmr.orca import EH_BOHR2_TO_EV_A2
    assert np.allclose(z["H_eh_bohr2"] * EH_BOHR2_TO_EV_A2, z["H_eV_A2"], rtol=1e-14)
    assert np.allclose(z["R_bohr"] * 0.529177210903, z["R_A"], rtol=1e-14)
    # symmetrised view exists but raw is what round-trips
    assert "H_sym_eV_A2" in z


def test_read_tail_diag_join(tmp_path):
    d = tmp_path / "pyscf"
    d.mkdir()
    frames = [{"split": "train", "idx": 99, "role": "worst_c200k",
               "Z": [1, 1], "R": [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
               "E": -31.6, "F": [[0, 0, 0], [0, 0, 0]],
               "H": np.zeros((6, 6)).tolist()}]
    (d / "frames.json").write_text(json.dumps(frames))
    r = {"split": "train", "idx": 99, "role": "worst_c200k",
         "converged_diis": True, "nao": 10, "converged": True,
         "E_eV": -31.7, "E_label_eV": -31.6,
         "F_eV_A": [[0.001, 0, 0], [-0.001, 0, 0]],
         "H_eV_A2": spring_hessian().tolist(),
         "stable_internal": True, "stable_external": False, "t": {}}
    (d / "pyscf_full_train_99.json").write_text(json.dumps(r))
    got = read_tail_diag(d)
    assert len(got) == 1
    fr = got[0]
    assert fr.source == SOURCE_TAIL and fr.idx == 99
    assert fr.E_eV == pytest.approx(-31.7)          # PySCF value, not the label
    assert fr.quality["E_label_eV"] == pytest.approx(-31.6)
    assert fr.protocol["structured_fields_parsed"] is False   # no level string
    assert fr.protocol["protocol_source"].startswith("inferred")
    assert fr.R_A.shape == (2, 3)


def test_read_tail_diag_missing_geometry(tmp_path):
    d = tmp_path / "pyscf"
    d.mkdir()
    (d / "frames.json").write_text(json.dumps([]))
    r = {"split": "train", "idx": 100, "converged": True, "E_eV": -1.0,
         "F_eV_A": [[0, 0, 0], [0, 0, 0]], "H_eV_A2": np.zeros((6, 6)).tolist(),
         "role": "x"}
    (d / "pyscf_full_train_100.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="without geometry"):
        read_tail_diag(d)


# --- helpers ---------------------------------------------------------------

def _one_frame_tmp(H):
    from aqmr.relabel_bridge import RelabelFrame
    return RelabelFrame(
        source=SOURCE_JSONL, split="train", idx=1, role="type1",
        frame_id=f"{SOURCE_JSONL}:train:1", Z=(8, 1),
        R_A=np.array([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]]),
        E_eV=-2001.5,
        F_eV_A=np.zeros((2, 3)),
        H_eV_A2=H,
        protocol={"level_string": LEVEL, "hessian": "analytic",
                  "charge": 0, "mult": 1},
        quality={"scf_converged": True, "stable_internal": True,
                 "stable_external": False},
        provenance={"source_file": "x"},
    )
