"""Recovery, vibration analysis, metrics and cost accounting."""

import numpy as np
import pytest

from aqmr.directions import cartesian_directions, random_directions
from aqmr.metrics import (CostLedger, freq_comparison, thermochemistry,
                          vib_entropy_kj, vib_internal_energy_kj,
                          virtual_mode_check, zpe_cm1)
from aqmr.recovery import (FP32HessRecovery, FullCartesianRecovery,
                           PriorLSRecovery, holdout_validation)
from aqmr.synth import chain_hessian, random_hessian
from aqmr.systems import synthetic_geometry
from aqmr.vib import (CM1_PER_SQRT_LAMBDA, freq_to_lambda, internal_basis,
                      lambda_tol, mass_weight, tr_basis, vib_analysis,
                      wavenumbers, weyl_bound)
from aqmr.units import AMU2ME


def _unit(n, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n)
    return v / np.linalg.norm(v)


# ------------------------------------------------------------------ recovery


def test_full_cartesian_recovery_exact():
    n_at = 6
    H = random_hessian(n_at, seed=5)
    geom = synthetic_geometry(n_at, seed=0)
    axes = cartesian_directions(3 * n_at)
    probes = [(d.vec, H @ d.vec) for d in axes]
    rec = FullCartesianRecovery().fit(probes, geom)
    assert np.allclose(rec.H, H, atol=1e-10)


def test_full_cartesian_rejects_noncanonical():
    geom = synthetic_geometry(3, seed=1)
    v = _unit(9, 0)
    with pytest.raises(ValueError, match="non-canonical"):
        FullCartesianRecovery().fit([(v, np.zeros(9))], geom)


def test_prior_ls_exact_when_H0_is_truth():
    n_at = 6
    H = random_hessian(n_at, seed=8)
    geom = synthetic_geometry(n_at, seed=1)
    ds = random_directions(18, 7, seed=3)
    probes = [(d.vec, H @ d.vec) for d in ds]
    for lam in (1e-12, 1e-2, 1.0):
        rec = PriorLSRecovery(H0=H, lam=lam).fit(probes, geom)
        assert np.allclose(rec.H, H, atol=1e-8)


def test_prior_ls_full_basis_exact_with_small_lam():
    n_at = 5
    H = random_hessian(n_at, seed=9)
    geom = synthetic_geometry(n_at, seed=2)
    axes = cartesian_directions(15)
    probes = [(d.vec, H @ d.vec) for d in axes]
    rec = PriorLSRecovery(lam=1e-12).fit(probes, geom)
    assert np.allclose(rec.H, H, atol=1e-8)


def test_holdout_validation_residuals():
    n_at = 5
    H = random_hessian(n_at, seed=10)
    geom = synthetic_geometry(n_at, seed=3)
    ds = random_directions(15, 4, seed=4)
    probes = [(d.vec, H @ d.vec) for d in ds]
    rep = holdout_validation(H, probes)
    assert rep["max"] == pytest.approx(0.0, abs=1e-10)
    noisy = [(v, y + 1e-3 * _unit(len(y), i)) for i, (v, y) in enumerate(probes)]
    rep2 = holdout_validation(H, noisy)
    assert 0 < rep2["mean"] < 2e-3


def test_fp32hess_adapter_crosscheck():
    try:
        from aqmr.systems import load_fp32hess
        load_fp32hess()
    except ImportError:
        pytest.skip("fp32hess not importable")
    n_at = 6
    H = chain_hessian(n_at)
    geom = synthetic_geometry(n_at, seed=4)
    axes = cartesian_directions(18)
    probes = [(d.vec, H @ d.vec) for d in axes]
    rec = FP32HessRecovery(r_c_ang=6.0, k=0).fit(probes, geom)
    assert np.linalg.norm(rec.H - H) / np.linalg.norm(H) < 0.1


def test_fp32hess_needs_r_c():
    geom = synthetic_geometry(3, seed=5)
    with pytest.raises(ValueError, match="r_c_ang"):
        FP32HessRecovery().fit([], geom)


# ----------------------------------------------------------------- vibration


def test_tr_basis_counts():
    g = synthetic_geometry(6, seed=0)
    assert tr_basis(g.coords_bohr, g.masses).shape[1] == 6
    from aqmr.systems import Geometry
    lin = Geometry(("C", "O", "C"),
                   np.array([[0.0, 0, 0], [1.2, 0, 0], [2.3, 0, 0]]))
    assert tr_basis(lin.coords_bohr, lin.masses).shape[1] == 5
    B = internal_basis(g.coords_bohr, g.masses)
    assert B.shape == (18, 12)


def test_vib_analysis_uniform_diagonal():
    # all-carbon geometry, H = c I -> every internal mode has one wavenumber
    from aqmr.systems import Geometry
    rng = np.random.default_rng(7)
    coords = rng.uniform(-1, 1, (4, 3))
    g = Geometry(("C",) * 4, coords)
    c = 0.02
    nu, C, _ = vib_analysis(np.eye(12) * c, g.coords_bohr, g.masses)
    # lambda in Hartree/(bohr^2 amu) = c / m_C
    expected = CM1_PER_SQRT_LAMBDA * np.sqrt(c / 12.011)
    assert nu.shape == (6,)
    assert np.allclose(nu, expected, rtol=1e-10)
    assert np.allclose(C.T @ C, np.eye(6), atol=1e-10)


def test_wavenumbers_signed():
    lam = np.array([4.0, 1.0, -1.0])
    nu = wavenumbers(lam)
    assert nu[0] == pytest.approx(2 * nu[1])
    assert nu[2] == pytest.approx(-nu[1])


def test_cross_check_with_fp32hess_vib():
    try:
        from aqmr.systems import load_fp32hess
        fp = load_fp32hess()
    except ImportError:
        pytest.skip("fp32hess not importable")
    H = random_hessian(5, seed=11)
    g = synthetic_geometry(5, seed=6)
    nu1, C1, B1 = vib_analysis(H, g.coords_bohr, g.masses)
    nu2, C2, B2 = fp.vib.vib_analysis(H, g.coords_bohr, g.masses)
    assert np.allclose(nu1, nu2, atol=1e-9)
    assert np.allclose(np.abs(C1.T @ C2), np.eye(9), atol=1e-8)


def test_budget_chain_numbers():
    # design doc section 4.2 table: 1 cm^-1 at 1000 cm^-1 -> dlambda ~ 7.6e-5
    lam = freq_to_lambda(1000.0)
    assert lam == pytest.approx((1000.0 / CM1_PER_SQRT_LAMBDA) ** 2)
    assert lambda_tol(1000.0, 1.0) == pytest.approx(
        2 * 1000.0 / CM1_PER_SQRT_LAMBDA ** 2)
    # design table quotes 2 significant figures
    assert lambda_tol(1000.0, 1.0) == pytest.approx(7.6e-5, rel=1e-2)


def test_weyl_bound():
    H = random_hessian(4, seed=12)
    E = np.zeros_like(H)
    E[0, 0] = 0.1
    assert weyl_bound(H, H + E) == pytest.approx(0.1)


# ------------------------------------------------------------------- metrics


def test_freq_comparison_identical_and_bands():
    nu = np.array([-150.0, 60.0, 800.0, 3200.0])
    out = freq_comparison(nu, nu.copy())
    assert out["mad_dnu"] == 0 and out["max_abs_dnu"] == 0
    assert out["n_neg_ref"] == 1
    nu2 = nu + np.array([0, 0, 0, 1.0])
    out2 = freq_comparison(nu, nu2)
    assert out2["mad_dnu"] == pytest.approx(0.25)
    assert out2["band_1000_inf"]["max"] == pytest.approx(1.0)
    assert out2["low_abs_max"] == pytest.approx(0.0)


def test_virtual_mode_matching():
    nu_ref = np.array([-300.0, 500.0])
    C_ref = np.eye(2)
    nu_apx = np.array([-290.0, 505.0])
    C_apx = np.eye(2)
    out = virtual_mode_check(nu_ref, C_ref, nu_apx, C_apx)
    assert out["missed"] == 0 and out["matched"][0][2] > 0.99
    out2 = virtual_mode_check(nu_ref, C_ref, np.array([10.0, 505.0]),
                              C_apx)
    assert out2["missed"] == 1 and out2["spurious"] == 0


def test_zpe():
    assert zpe_cm1(np.array([-100.0, 500.0])) == pytest.approx(300.0)


def test_vib_entropy_quasi_harmonic():
    from aqmr.metrics import _free_rotor_entropy
    # Grimme free-rotor entropy at 50 cm^-1, 298.15 K, hand-evaluated:
    # mu = h/(8 pi^2 c nu) = 5.60e-48, mu' = 5.597e-48 kg m^2,
    # 8 pi^3 mu' kT / h^2 = 13.02, S_R/R = 0.5 + 0.5 ln 13.02 = 1.783
    # -> 14.83 J/(mol K)
    assert _free_rotor_entropy(np.array([50.0]), 298.15)[0] == \
        pytest.approx(0.01483, rel=2e-3)
    # near-zero modes: harmonic entropy diverges, qRRHO stays bounded
    nu_soft = np.array([1.0])
    assert vib_entropy_kj(nu_soft, quasi=True) < vib_entropy_kj(nu_soft)
    # w(2000) = 1 - 6.25e-6: qRRHO and RRHO differ by (1-w)(S_R - S_V),
    # a few 1e-9 kJ/(mol K)
    nu_hi = np.array([2000.0])
    assert vib_entropy_kj(nu_hi, quasi=True) == pytest.approx(
        vib_entropy_kj(nu_hi), abs=1e-8)
    assert vib_internal_energy_kj(np.array([2000.0])) < 0.01


def test_thermochemistry_waterball_smoke():
    from aqmr.systems import load_geometry
    g = load_geometry("water")
    nu = np.array([1600.0, 3800.0, 3900.0])
    th = thermochemistry(nu, g.coords_ang, g.masses, 18.015,
                         symmetry_number=2)
    assert 0.13 < th["S_trans_kj"] < 0.16
    assert 0.02 < th["S_rot_kj"] < 0.06
    assert th["G_kj"] < th["H_kj"]
    assert th["ZPE_kj"] == pytest.approx(zpe_cm1(nu) * 0.0119627, rel=1e-3)


def test_cost_ledger():
    led = CostLedger()
    led.charge("p_fast", 1.0, 10, "probe")
    led.charge("p_fast", 1.0, 10, "probe")
    led.charge("p_ref", 2.0, 20, "recompute")
    s = led.summary()
    assert s["n_calls"] == 3 and s["total_wall_s"] == pytest.approx(4.0)
    assert s["by_mode"]["p_ref"]["n"] == 1
    assert s["recompute_fraction"] == pytest.approx(1 / 3)


def test_dual_reference_report_flags_divergent_bands():
    from aqmr.metrics import dual_reference_report
    nu_a = np.array([-150.0, 60.0, 800.0, 3200.0])
    nu_b = nu_a + np.array([0.0, 0.0, 0.0, 8.0])   # high band off by 8
    rep = dual_reference_report(nu_a, nu_b, tol=5.0)
    assert rep["reference_ceiling"] == pytest.approx(8.0)
    assert "band_1000_inf" in rep["flagged_bands"]
    assert rep["flagged_bands"] == ["band_1000_inf"]
    ok = dual_reference_report(nu_a, nu_a.copy())
    assert ok["flagged_bands"] == []


def test_coloring_probes_recover_local_hessian_exactly():
    try:
        from aqmr.systems import load_fp32hess
        fp = load_fp32hess()
    except ImportError:
        pytest.skip("fp32hess not importable")
    from aqmr.directions import coloring_directions
    rng = np.random.default_rng(3)
    n_at, r_c = 10, 1.2
    from aqmr.systems import Geometry
    # a chain with 0.9 A spacing: neighbours within r_c are i +- 1 only
    coords = np.column_stack([0.9 * np.arange(n_at),
                              0.1 * rng.standard_normal(n_at),
                              0.1 * rng.standard_normal(n_at)])
    geom = Geometry(("C",) * n_at, coords)
    A = fp.recover.neighbor_graph(geom.coords_bohr, r_c)
    M = np.kron(A, np.ones((3, 3)))
    H = rng.standard_normal((3 * n_at, 3 * n_at))
    H = 0.5 * (H + H.T) * M                 # exactly on the local pattern
    ds = coloring_directions(geom, r_c)
    assert len(ds) < 3 * n_at               # fewer probes than Cartesian
    probes = [(d.vec, H @ d.vec) for d in ds]
    rec = FP32HessRecovery(r_c_ang=r_c, k=0).fit(probes, geom)
    assert np.linalg.norm(rec.H - H) / np.linalg.norm(H) < 1e-8
