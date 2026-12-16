"""P3 offline regression for response math and the zero-compute study CLI."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from aqmr.batch_response import CPSCFResponseContext, build_explicit_hessian
from aqmr.response_study import native_hessian, run_study


def _rks_contract_context():
    ctx = object.__new__(CPSCFResponseContext)
    ctx.restricted = True
    ctx.mf = SimpleNamespace(mol=SimpleNamespace(natm=1))
    ctx.de2 = np.zeros((1, 1, 3, 3))
    ctx.h1_cache = [np.arange(27, dtype=float).reshape(3, 3, 3) / 10]
    ctx.s1a = np.arange(27, dtype=float).reshape(3, 3, 3) / 20
    ctx.aoslices = [(0, 1, 0, 3)]
    ctx.mo_coeff = np.eye(3)
    ctx.mocc = np.eye(3)[:, :1]
    ctx.mo_energy = np.array([-1.0, 1.0, 2.0])
    ctx.mo_occ = np.array([2.0, 0.0, 0.0])
    ctx.viridx = ctx.mo_occ == 0
    return ctx


def test_rks_contract_matches_gen_hop_formula():
    ctx = _rks_contract_context()
    V = np.array([[0.2], [-0.3], [0.5]])
    mo1 = np.array([[[0.1], [0.2], [0.3]]])
    e1 = np.array([[[0.4]]])
    got = ctx.contract(V, mo1, e1)
    mo1ao = ctx.mo_coeff @ mo1[0]
    dm1 = mo1ao @ ctx.mocc.T
    dme1 = np.einsum("pi,qi,i->pq", mo1ao, ctx.mocc, ctx.mo_energy[ctx.mo_occ > 0])
    dme1 = dme1 + dme1.T + ctx.mocc @ e1[0].T @ ctx.mocc.T
    expected = np.einsum("xpq,pq->x", ctx.h1_cache[0], dm1) * 4
    expected -= np.einsum("xpq,pq->x", ctx.s1a, dme1) * 2
    expected -= np.einsum("xpq,qp->x", ctx.s1a, dme1) * 2
    assert np.allclose(got[:, 0], expected)


def test_residual_uses_virtual_block_equation():
    ctx = _rks_contract_context()
    ctx.fvind = lambda x: 2.0 * x
    ctx.operator_calls = 0
    h1 = np.arange(3, dtype=float).reshape(1, 3, 1) / 100
    s1 = np.ones((1, 3, 1)) / 50
    mo1 = np.ones((1, 3, 1)) / 10
    residual, full = ctx._residual(h1, s1, mo1)
    ei = ctx.mo_energy[ctx.mo_occ > 0]
    ea = ctx.mo_energy[ctx.mo_occ == 0]
    diagonal = np.zeros_like(full)
    diagonal[:, ctx.mo_occ == 0, :] = ea[None, :, None] - ei[None, None, :]
    assert np.allclose(full, h1 - s1 * ei)
    assert np.allclose(residual, full + 2 * mo1 + diagonal * mo1)
    assert ctx.operator_calls == 1


def test_residual_is_zero_for_an_exact_virtual_block_solution():
    ctx = _rks_contract_context()
    ctx.fvind = lambda x: 2.0 * x
    ctx.operator_calls = 0
    s1 = np.ones((1, 3, 1)) / 50
    mo1 = np.ones((1, 3, 1)) / 10
    ei = ctx.mo_energy[ctx.mo_occ > 0]
    ea = ctx.mo_energy[ctx.mo_occ == 0]
    diagonal = np.zeros_like(mo1)
    diagonal[:, ctx.mo_occ == 0, :] = ea[None, :, None] - ei[None, None, :]
    h1 = -2 * mo1 - diagonal * mo1 + s1 * ei
    residual, _ = ctx._residual(h1, s1, mo1)
    assert np.allclose(residual[:, ctx.mo_occ == 0, :], 0.0, atol=1e-15)


def test_explicit_hessian_includes_dispersion_like_native_kernel():
    class Base:
        def do_disp(self):
            return True

    class Hessian:
        max_memory = 1000
        base = Base()

        def partial_hess_elec(self, *args):
            return np.ones((1, 1, 3, 3))

        def hess_nuc(self):
            return 2 * np.ones((1, 1, 3, 3))

        def get_dispersion(self):
            return 3 * np.ones((1, 1, 3, 3))

    de2, dispersion = build_explicit_hessian(Hessian(), None, None, None, [0])
    assert dispersion is True
    assert np.allclose(de2, 6 * np.ones((1, 1, 3, 3)))


def test_native_hessian_records_and_sets_cpscf_tolerance(monkeypatch):
    import aqmr.batch_native as native_module
    monkeypatch.setattr(native_module, "_sync", lambda: None)

    class Mol:
        natm = 1

    class Hessian:
        grid_response = False

        def kernel(self):
            return np.arange(9, dtype=float).reshape(1, 1, 3, 3)

    class MF:
        conv_tol_cpscf = 1e-8
        mol = Mol()

        def Hessian(self):
            return Hessian()

    mf = MF()
    h, cost = native_hessian(mf, cpscf_tol=1e-10)
    assert h.shape == (3, 3)
    assert mf.conv_tol_cpscf == 1e-10
    assert cost["cpscf_tol"] == 1e-10
    assert cost["cpscf_tol_times_atoms"] == 1e-10
    assert cost["asym_max"] >= 0.0


def _study_config(tmp_path):
    frames = tmp_path / "frames.jsonl"
    frames.write_text(json.dumps({"frame_id": "h2", "Z": [1, 1],
                                  "R_A": [[0, 0, 0], [0.74, 0, 0]],
                                  "Q": 0, "mult": 1}) + "\n")
    cfg = tmp_path / "study.toml"
    cfg.write_text(f'''
[input]
frames_jsonl = "{frames}"
[protocol]
engine = "pyscf"
engine_version = "2.14.0"
method = "b3lyp"
basis = "sto-3g"
spin_form = "RKS"
[study]
block_widths = [1, 2]
n_random = 2
compare_native = true
compare_fd = false
[output]
root = "{tmp_path / 'out'}"
''')
    return cfg


def test_response_study_dry_run_has_no_qm_side_effect(tmp_path):
    report = run_study(_study_config(tmp_path), dry_run=True)
    assert report["status"] == "planned"
    assert report["frames"][0]["block_widths"] == [1, 2]
    assert (tmp_path / "out" / "study_report.json").exists()
