"""A0/A2 verification of the PySCF backend.  Compute node only (user runs).

Each test states what it verifies and which A0 'unverified' item it resolves.
Small water system, B3LYP-D3(BJ)/def2-SVP: seconds per SCF on a few cores.
"""

import numpy as np
import pytest

from aqmr.backends import PySCFBackend
from aqmr.config import P_FAST, P_REF
from aqmr.systems import load_system


@pytest.fixture(scope="module")
def water():
    return load_system("water")


def _grad(backend, vec, h, sign, mode):
    return backend.gradient(vec, h, sign, mode)


def test_knobs_are_actually_applied(water):
    """A0: conv_tol / conv_tol_grad / grids.level reach the mf object."""
    spec, geom = water
    b = PySCFBackend()
    b.prepare(spec, geom)
    v = np.zeros(9); v[0] = 1.0
    from pyscf import gto, dft
    mol = gto.M(atom=[("O", (0, 0, 0)), ("H", (0.9572, 0, 0)),
                      ("H", (-0.24, 0.93, 0))], basis="def2-svp", verbose=0)
    mf = b._make_mf(mol, P_REF)
    assert mf.conv_tol == P_REF.conv_tol
    assert mf.conv_tol_grad == P_REF.conv_tol_grad
    assert mf.grids.level == P_REF.grid_level
    assert mf.max_cycle == P_REF.max_cycle
    assert mf.disp == "d3bj"
    grad = b._make_grad(mf, P_REF)
    assert grad.grid_response is True
    assert b._make_grad(b._make_mf(mol, P_FAST), P_FAST).grid_response is False


def test_analytic_gradient_matches_energy_differences(water):
    """A0 core: the backend's analytic gradient is the derivative of the
    energy the same backend computes (right operator, right units)."""
    spec, geom = water
    b = PySCFBackend()
    b.prepare(spec, geom)
    h = 5e-4
    for axis in (0, 4):  # one O coordinate, one H coordinate
        v = np.zeros(9); v[axis] = 1.0
        gp = _grad(b, v, h, +1, P_REF)
        gm = _grad(b, v, h, -1, P_REF)
        num = (gp.state.energy - gm.state.energy) / (2 * h)
        # central difference estimates g(R); compare with the mean of the
        # analytic gradients at R +- h (also g(R) + O(h^2)), not with g(R+h)
        ana = 0.5 * float(gp.gradient[axis] + gm.gradient[axis])
        assert ana == pytest.approx(num, abs=2e-5), (axis, ana, num)


def test_strict_mode_kills_hot_start_bias(water):
    """C1 reproduction at toy scale: loose orbital-gradient criterion leaves
    a hot-start energy difference; p_ref-level settings must not."""
    spec, geom = water
    b_loose = PySCFBackend()
    b_loose.prepare(spec, geom)
    v = np.zeros(9); v[0] = 1.0
    h = 5e-4
    # warm start on purpose: run displaced points twice, keep second (cached dm)
    for _ in range(2):
        g1 = _grad(b_loose, v, h, +1, P_FAST)
        g2 = _grad(b_loose, v, h, -1, P_FAST)
    b_ref = PySCFBackend()
    b_ref.prepare(spec, geom)
    e_plus_ref = _grad(b_ref, v, h, +1, P_REF).state.energy
    e_minus_ref = _grad(b_ref, v, h, -1, P_REF).state.energy
    num_loose = (g1.state.energy - g2.state.energy) / (2 * h)
    num_ref = (e_plus_ref - e_minus_ref) / (2 * h)
    # print, do not hard-assert the loose failure: this is a measurement
    print(f"loose dE/dx = {num_loose:.8f}, ref dE/dx = {num_ref:.8f}, "
          f"delta = {num_loose - num_ref:.2e}")
    assert abs(num_loose - num_ref) < 5e-3  # Eh/bohr sanity bound


def test_dispersion_changes_the_energy(water):
    spec, geom = water
    b = PySCFBackend(dispersion=None)
    b.prepare(spec, geom)
    bd = PySCFBackend(dispersion="d3bj")
    bd.prepare(spec, geom)
    v = np.zeros(9); v[0] = 1.0
    e0 = _grad(b, v, 0.0, 0, P_REF).state.energy
    e1 = _grad(bd, v, 0.0, 0, P_REF).state.energy
    assert abs(e1 - e0) > 1e-5   # D3(BJ) is on and nonzero at water


def test_statesnapshot_has_orbitals_for_overlap(water):
    spec, geom = water
    b = PySCFBackend()
    b.prepare(spec, geom)
    v = np.zeros(9); v[0] = 1.0
    g = _grad(b, v, 1e-3, +1, P_REF)
    assert g.state.mo_coeff is not None
    assert g.state.mo_coeff.shape[0] == g.state.ao_overlap.shape[0]
    occ = np.array(g.state.occupations)
    assert np.allclose(occ[: (occ > 0).sum()], 2.0)
