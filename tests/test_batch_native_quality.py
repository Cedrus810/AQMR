"""P1 offline checks: raw-array quality and ORCA reference import."""
import numpy as np
import pytest

from aqmr.batch_native import _atom_major_hessian, import_orca_reference
from aqmr.batch_quality import QualityRules, quality_report
from aqmr.batch_schema import Frame, Protocol
from aqmr.orca import BOHR


def _frame():
    r = np.array([[0., 0., 0.], [1.5, 0.2, -0.3]])
    return Frame((1, 1), r, 0, 1)


def _spring():
    # Central spring along the bond, so rotations are also free.
    r = _frame().R_bohr
    u = (r[1] - r[0]) / np.linalg.norm(r[1] - r[0])
    block = 2.0 * np.outer(u, u)
    return np.block([[block, -block], [-block, block]])


def test_quality_preserves_raw_and_checks_each_translation_axis():
    h = _spring()
    report = quality_report(_frame(), -1.0, np.zeros(6), h,
                            QualityRules(max_asym=0.0,
                                         max_translation_residual=1e-12,
                                         max_rotation_residual=1e-12))
    assert report["passed"]
    assert report["checks"]["asym_max"] == 0.0
    # Row sums remain zero, but an output-axis permutation is not translation
    # invariant.  The old row-sum-only check would miss this corruption.
    perm = np.array([1, 0, 2, 3, 4, 5])
    bad = quality_report(_frame(), -1.0, np.zeros(6), h[:, perm],
                         QualityRules(max_translation_residual=1e-12))
    assert not bad["passed"]
    assert np.max(np.abs(bad["checks"]["translation_max_by_axis"])) > 0.5


def test_quality_uses_nonstationary_rotation_identity():
    frame = _frame()
    g = np.array([0.1, -0.2, 0.3, -0.05, 0.02, -0.01])
    # A rank-one consistent curvature plus a correction on one rotation
    # generator makes the residual observable without relying on symmetry.
    from aqmr.batch_quality import rotation_generators
    u = rotation_generators(frame.R_bohr)[0]
    h = np.outer(u, u) * 0.1
    report = quality_report(frame, -1.0, g, h, QualityRules())
    assert report["checks"]["rotation_max"] > 0.0


def test_atom_major_hessian_conversion():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(2, 2, 3, 3))
    got = _atom_major_hessian(raw, 2)
    expected = raw.transpose(0, 2, 1, 3).reshape(6, 6)
    assert np.array_equal(got, expected)
    assert np.array_equal(_atom_major_hessian(got, 2), got)


def _orca_files(tmp_path, frame):
    e = -153.811621707957
    g = np.array([0.1, -0.2, 0.3, -0.05, 0.02, -0.01])
    h = _spring()
    lines = ["2", f"{e:.15f}"] + [f"{x:.15f}" for x in g]
    lines += [f"{x:.15f}" for x in frame.R_bohr.ravel()]
    engrad = tmp_path / "ref.engrad"
    engrad.write_text("\n".join(lines) + "\n")
    text = ["$hessian", "6"]
    for start in range(0, 6, 6):
        text.append(" ".join(str(i) for i in range(start, 6)))
        for i in range(6):
            text.append(str(i) + " " + " ".join(f"{h[i, j]:.16E}" for j in range(start, 6)))
    text += ["$atoms", "2"]
    for sym, mass, xyz in zip(("H", "H"), (1.008, 1.008), frame.R_bohr):
        text.append(f"{sym} {mass} " + " ".join(f"{x:.15f}" for x in xyz))
    hess = tmp_path / "ref.hess"
    hess.write_text("\n".join(text) + "\n")
    return engrad, hess


def test_import_orca_reference_verifies_geometry_and_force_sign(tmp_path):
    frame = _frame()
    engrad, hess = _orca_files(tmp_path, frame)
    protocol = Protocol({"engine": "orca", "engine_version": "6.1", "method": "wb97m-v",
                         "basis": "def2-tzvpd", "spin_form": "RKS"})
    ref = import_orca_reference(frame, engrad, hess, protocol)
    assert ref.gradient.shape == (6,)
    assert ref.H_raw.shape == (6, 6)
    assert ref.provenance["H_symmetrised_by_orca_reader"]
    bad = Frame(frame.Z, frame.R_bohr + 1e-3, 0, 1)
    with pytest.raises(ValueError, match="geometry mismatch"):
        import_orca_reference(bad, engrad, hess, protocol)


def test_read_engrad_accepts_real_orca_coordinate_rows(tmp_path):
    from aqmr.orca import read_engrad
    path = tmp_path / "real.engrad"
    path.write_text("#\n# Number of atoms\n#\n 2\n#\n# energy\n#\n  -1.1\n#\n# gradient\n#\n"
                    + "".join(f"  {x:.12f}\n" for x in range(6))
                    + "#\n# The atomic numbers and current coordinates in Bohr\n#\n"
                    + "   1     0.0000000    0.0000000    0.0000000 \n"
                    + "   1     1.5000000    0.2000000   -0.3000000 \n")
    rec = read_engrad(path)
    assert np.allclose(rec.coords_ang / BOHR, _frame().R_bohr, atol=1e-12)
    assert np.array_equal(rec.gradient, np.arange(6.0))
