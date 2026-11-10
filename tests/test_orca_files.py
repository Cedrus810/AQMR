"""Offline tests for aqmr.orca (file IO, input template, failure paths).

Pure numpy/text; no ORCA, no PySCF, no network.  The parsing conventions
mirror CC-MACE qmio.py (validated there against disp_geoms at 7e-9 A).
"""

import numpy as np
import pytest

from aqmr.backends import OrcaEnGradBackend
from aqmr.orca import BOHR, grad_input_text, parse_out_summary, read_engrad, read_hess
from aqmr.systems import Geometry, MoleculeSpec, synthetic_geometry


def _engrad_text() -> tuple[str, float, np.ndarray, np.ndarray]:
    e = -153.811621707957
    g = np.array([0.1, -0.2, 0.3, -0.05, 0.02, -0.01])
    c_bohr = np.array([[0.0, 0.0, 0.0], [1.8, 0.1, -0.2]])
    lines = ["#", "# Number of atoms", "#", " 2",
             "#", "# The current total energy in Eh", "#", f"   {e:.15f}",
             "#", "# The current gradient in Eh/bohr", "#"]
    lines += [f"   {v:.12f}" for v in g]
    lines += ["#", "# The current cartesian coordinates in Bohr", "#"]
    lines += [f"   {v:.12f}" for v in c_bohr.ravel()]
    return "\n".join(lines) + "\n", e, g, c_bohr


def test_read_engrad(tmp_path):
    text, e, g, c_bohr = _engrad_text()
    p = tmp_path / "probe.engrad"
    p.write_text(text)
    rec = read_engrad(p)
    assert rec.energy_eh == pytest.approx(e)
    assert np.allclose(rec.gradient, g)
    assert rec.coords_ang is not None
    assert np.allclose(rec.coords_ang, c_bohr * BOHR)


def test_read_engrad_no_coords_block(tmp_path):
    text, e, g, _ = _engrad_text()
    text = text.split("# The current cartesian coordinates")[0]
    p = tmp_path / "probe.engrad"
    p.write_text(text)
    rec = read_engrad(p)
    assert rec.energy_eh == pytest.approx(e)
    assert rec.coords_ang is None


def _hess_text():
    """2 atoms (6 dof) in ORCA's column-block layout; values symmetric so
    symmetrisation is an identity (works for either storage convention)."""
    n, dof = 2, 6
    H = np.array([[0.01 * (i + j + 2) for j in range(dof)] for i in range(dof)])
    c_bohr = np.array([[0.0, 0.0, 0.0], [1.5, 0.2, -0.3]])
    lines = ["", "$orca_hessian_file", "", "$act_atom", " 0", "",
             "$act_coord", " 0", "", "$act_energy", "     -153.811622", "",
             "$multiplicity", "  1", "", "$hessian", str(dof)]
    for start in range(0, dof, 5):
        cols = list(range(start, min(start + 5, dof)))
        lines.append("".join(f"{c:>19d}" for c in cols))
        for r in range(dof):
            lines.append(f"{r:>6d}"
                         + "".join(f"  {H[r][c]:.16E}" for c in cols))
    lines += ["", "$atoms", str(n)]
    for sym, m, (x, y, z) in (("O", 15.99900, c_bohr[0]), ("H", 1.00800, c_bohr[1])):
        lines.append(f" {sym}     {m:.5f}    {x:.12f}    {y:.12f}    {z:.12f}")
    lines += ["", "$actual_temperature", "   0.000000"]
    return "\n".join(lines) + "\n", H, c_bohr


def test_read_hess(tmp_path):
    text, H_ref, c_bohr = _hess_text()
    p = tmp_path / "probe.hess"
    p.write_text(text)
    rec = read_hess(p)
    assert np.allclose(rec.h_eh_bohr2, H_ref, atol=1e-14)
    assert rec.h_eh_bohr2.shape == (6, 6)
    assert rec.geometry.atoms == ("O", "H")
    assert np.allclose(rec.geometry.coords_ang, c_bohr * BOHR)
    assert rec.multiplicity == 1
    assert rec.act_energy_eh == pytest.approx(-153.811622)


def test_grad_input_text_keywords():
    geom = Geometry(("C", "H"), np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]]))
    text = grad_input_text(geom, charge=1, mult=2, nprocs=36, maxcore=1667,
                           moread="/tmp/prev.gbw")
    assert "! wB97M-V def2-TZVPD DEFGRID2 TightSCF EnGrad" in text
    assert "%pal nprocs 36 end" in text
    assert "%maxcore 1667" in text
    assert 'guess Moread "/tmp/prev.gbw"' in text
    assert "* xyz 1 2" in text
    assert "  C 0.00000000 0.00000000 0.00000000" in text
    assert text.rstrip().endswith("*")


def test_parse_out_summary():
    out = ("blah\n FINAL SINGLE POINT ENERGY      -153.811621707957\n"
           " Expectation value of <S**2>     :     0.750000\n"
           " Expectation value of <S**2>     :     0.753000\n"
           "****ORCA TERMINATED NORMALLY****\n")
    s = parse_out_summary(out)
    assert s["terminated_normally"]
    assert s["final_energy_eh"] == pytest.approx(-153.811621707957)
    assert s["s2"] == pytest.approx(0.753)   # last block wins


def test_orca_backend_missing_binary(tmp_path):
    """Failure path only: a missing ORCA binary must raise cleanly on the
    first call (no execution of any electronic structure)."""
    backend = OrcaEnGradBackend(orca_cmd="nonexistent-orca-binary-xyz",
                                workdir=tmp_path / "calls")
    geom = synthetic_geometry(3)
    spec = MoleculeSpec(name="t", family="t", formula=geom.formula(),
                        charge=0, spin=0)
    backend.prepare(spec, geom)
    with pytest.raises(FileNotFoundError):
        backend.gradient(np.zeros(geom.n_dof), 0.0, 0, "p_ref")
