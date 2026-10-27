import numpy as np
import pytest

from aqmr.config import (P_FAST, P_REF, P_STRICT, Budget, PrecisionMode,
                         DiagnosticsThresholds, RunSpec, load_runspec)
from aqmr.systems import REGISTRY, load_geometry, read_xyz, synthetic_geometry
from aqmr.units import (AMU2ME, ANG2BOHR, BOHR2ANG, CM1_2_KJ, CM1_PER_SQRT_LAMBDA,
                        HARTREE2CM)


def test_lambda_frequency_factor():
    # nu = F sqrt(lambda); F ~ 5140.5 cm^-1 for Hartree/(bohr^2 amu)
    assert CM1_PER_SQRT_LAMBDA == pytest.approx(5140.5, abs=0.5)
    # consistency with the electron-mass convention (fp32hess)
    assert HARTREE2CM / np.sqrt(AMU2ME) == pytest.approx(CM1_PER_SQRT_LAMBDA)


def test_unit_conversions():
    assert BOHR2ANG * ANG2BOHR == pytest.approx(1.0)
    assert CM1_2_KJ == pytest.approx(0.0119627, abs=2e-6)


# --------------------------------------------------------------------- config


def test_presets_frozen():
    with pytest.raises(Exception):
        P_REF.conv_tol = 1e-6


def test_presets_c1_anchored():
    assert P_REF.conv_tol == 1e-12
    assert P_REF.conv_tol_grad == 1e-8
    assert P_REF.cold_start is True
    assert P_REF.grid_response is True
    assert P_FAST.label not in ("p_ref",)  # distinct labels


def test_mode_json_roundtrip():
    for m in (P_REF, P_STRICT, P_FAST):
        m2 = PrecisionMode.from_json(m.to_json())
        assert m2 == m


def test_runspec_toml(tmp_path):
    toml = tmp_path / "spec.toml"
    toml.write_text("""
[run]
system = "water"
stage = "B1"
n_random = 6
initial_h = 0.005

[run.budget]
max_gradient_calls = 120
max_rounds = 3

[run.thresholds]
config_floor = 2e-4
h_grid = [0.01, 0.005, 0.001]
""")
    spec = load_runspec(toml)
    assert spec.system == "water"
    assert spec.budget.max_gradient_calls == 120
    assert spec.budget.max_rounds == 3
    assert spec.thresholds.config_floor == 2e-4
    assert spec.thresholds.h_grid == (0.01, 0.005, 0.001)


def test_runspec_unknown_threshold(tmp_path):
    toml = tmp_path / "bad.toml"
    toml.write_text('[run]\nsystem = "water"\n[run.thresholds]\nnonsense = 1\n')
    with pytest.raises(KeyError):
        load_runspec(toml)


def test_budget_defaults():
    b = Budget(max_gradient_calls=10)
    assert b.max_rounds == 4 and b.max_wallclock_s is None


# -------------------------------------------------------------------- systems


def test_builtin_water_geometry():
    g = load_geometry("water")
    assert g.atoms == ("O", "H", "H")
    v1 = g.coords_ang[1] - g.coords_ang[0]
    v2 = g.coords_ang[2] - g.coords_ang[0]
    ang = np.degrees(np.arccos(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2))))
    assert ang == pytest.approx(104.52, abs=0.05)
    assert np.linalg.norm(v1) == pytest.approx(0.9572, abs=1e-6)
    assert g.formula() == "H2O"
    assert g.n_dof == 9
    assert g.masses.tolist() == pytest.approx([15.999, 1.008, 1.008])


def test_missing_xyz_raises_informatively():
    with pytest.raises(FileNotFoundError, match="adamantane"):
        load_geometry("adamantane")   # registry placeholder, no xyz yet


def test_synthetic_geometry_deterministic():
    g1, g2 = synthetic_geometry(6, seed=3), synthetic_geometry(6, seed=3)
    assert np.array_equal(g1.coords_ang, g2.coords_ang)
    g3 = synthetic_geometry(6, seed=4)
    assert not np.array_equal(g1.coords_ang, g3.coords_ang)


def test_registry_integrity():
    for name, spec in REGISTRY.items():
        assert spec.xyz is not None or spec.builder is not None or \
            spec.role in ("candidate", "test", "ts", "open-shell", "calib",
                          "smoke"), name
        assert spec.family and spec.formula


def test_xyz_roundtrip(tmp_path):
    p = tmp_path / "x.xyz"
    g = synthetic_geometry(4, seed=1)
    p.write_text(f"{len(g.atoms)}\ntest\n" + "\n".join(
        f"{a} {x:.10f} {y:.10f} {z:.10f}"
        for a, (x, y, z) in zip(g.atoms, g.coords_ang)))
    g2 = read_xyz(p)
    assert g2.atoms == g.atoms
    assert g2.coords_ang == pytest.approx(g.coords_ang)


def test_fp32hess_builders_match_formula():
    try:
        g = load_geometry("octane")
    except ImportError:
        pytest.skip("fp32hess not importable")
    assert g.formula() == "C8H18"
    assert g.n_dof == 3 * 26
