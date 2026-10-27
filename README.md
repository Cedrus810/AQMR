# AQMR — Adaptive Quantum Molecular Response

[English](README.md) | [简体中文](README.zh.md)

AQMR computes vibration-targeted quantum-chemistry responses adaptively:
given a geometry, a method and a harmonic-vibrational precision target, it
decides **in which directions, with which finite-difference steps and which
calculation settings** to evaluate gradient responses, and attributes errors
online (truncation / solver / system / branching) at every step.

This repository merges the two layers of the research line:

- **root — `aqmr`**: the adaptive controller (probing, diagnosis, decision
  table, budget, closed loop). Design: [DESIGN_DRAFT.md](DESIGN_DRAFT.md) (v0.2).
- **`fp32hess/`** — the engine: an FP32-first, FP64-on-demand structured QM
  Hessian and vibrational solver (ODLR/HODLR/HSS structure, matrix-free HVP
  probing, iterative local-mode solvers). Design memo:
  `fp32hess/QM_Hessian_FP32.md`.

`aqmr` uses `fp32hess` through a guarded adapter (`FP32HESS_SRC` env, default
`/home/ruigengji/FP32_Hessian/src` on the original workstation). When working
from this merged repository, point it at the in-repo copy:

```bash
export FP32HESS_SRC=/path/to/AQMR/fp32hess/src
```

## Closed loop

Each round: probe → diagnose (five estimators: truncation T̂, configuration
difference Ê, energy–gradient consistency, symmetry, slope test) → interim
refit + held-out-residual-triggered ADD_PROBE + negative-curvature eigenvector
follow-up (O1NumHess protocol) → decision table (§7.4). Runspecs with
`static = true` run a frozen-configuration baseline (the control leg of the
F3 paired experiment).

## Layout

```
src/aqmr/           units, config (PrecisionMode p_ref/p_strict/p_fast), systems (xyz + fp32hess.geom adapter),
                    synth (synthetic ground truth + error injection), backends (PySCF/GPU4PySCF/synth/replay),
                    response (y(v;h,p) two-/one-/four-point, per-call JSONL log), directions (rigid/breathing/
                    random/cheap-Hessian subspace), state (electronic-state consistency), diagnostics, recovery
                    (full-Cartesian / prior least squares / fp32hess adapter), vib (mass-weighted, projected
                    frequencies cross-checked against fp32hess), metrics (band-wise MAD/Max, ZPE, RRHO/qRRHO,
                    cost ledger), controller, runner (CLI, manifest, output layout)
tests/              offline suite (pure numpy/scipy; estimator validation + end-to-end loop)
tests_integration/  integration suite (needs pyscf + a compute node; user-run)
data/xyz/           optimized geometries (user-provided, see its README)
data/runspecs/      run-spec templates (B1 adaptive / BASE frozen baseline)
scripts/            thermo_check.py (RRHO/qRRHO cross-print)
fp32hess/           the engine subtree (src, tests, scripts, docs, experiments)
```

## Quick start

```bash
# offline suite (pure numpy; runs anywhere; run this first)
python -m pytest tests/ -q

# integration suite (compute node)
python -m pytest tests_integration/ -q

# dry run (login-node safe: zero gradient calls, writes the manifest only)
python -m aqmr.runner --spec data/runspecs/example_b1_c8.toml --dry-run
# real run (compute node)
python -m aqmr.runner --spec data/runspecs/example_b1_c8.toml
```

No install needed (tests/conftest.py mounts `src/` on `sys.path`);
`pip install -e .` also works.

## Status and discipline

Status (2026-10-18): code and tests written in full; only static validation
(compilation + collection) done on the login node — no tests executed, no
electronic-structure calculations run there. Acceptance checklist:
[HANDOVER.md](HANDOVER.md); current state: [STATUS.md](STATUS.md).

- No compute or tests on login nodes.
- All thresholds/presets are candidates (design §13 decision points ★D1–★D8);
  `p_fast` is a placeholder until B1 calibration.
- Backend relations (read-only): default CPU PySCF; `pyscf_wb97mv` /
  `r2scan_jax` gradient interfaces to be verified (A0) before wiring in.

## License

MIT — see [LICENSE](LICENSE).
