# AQMR — Adaptive Quantum Molecular Response

[English](README.md) | [简体中文](README.zh.md)

AQMR computes vibration-accuracy-directed adaptive quantum-chemical responses: given
a geometry, a method and a harmonic-frequency accuracy target, it decides
automatically **in which directions, at what finite-difference step, and with which
calculation configuration** to run gradient responses, attributing each step's error
source (truncation / solver / system / branching) online.

The repository merges the two layers of this research line:

- **root — `aqmr`**: the adaptive control layer (probing, diagnostics, decision
  table, budget, closed loop). Design: [`DESIGN_DRAFT.md`](DESIGN_DRAFT.md) (v0.2, Chinese).
- **`fp32hess/`** — the engine layer: FP32-first, FP64-on-demand structured QM
  Hessian and vibrational solvers (ODLR/HODLR/HSS structure, matrix-free HVP
  probing, local-mode iterative solves).

## Current main line (2026-11-11/12): Hessian label production for charged systems

The research focus has moved to **producing ωB97M-V/def2-TZVPD Hessian training
labels for the CC-MACE charged / multi-electronic-state line** (1k–5k configurations):

- Route design: [FP32HESS charged label recovery route](FP32HESS_CHARGED_LABEL_ROUTE_2026-11-11.md)
  (v0.1, Chinese; colored probes + holdout + rigid-body directions); upstream link:
  [CC-MACE bridge plan](CC_MACE_BRIDGE_PLAN_2026-10-30.md) — its P1/P2 gate carries
  over: few-direction recovery enters batch supply only if it matches accuracy at a
  total-cost win.
- **Key measurements** (details in [`HANDOFF_2026-11-11_label_route.md`](HANDOFF_2026-11-11_label_route.md),
  `experiments/2026-11-11_*`, `experiments/2026-11-12_hessian_algorithm_study/`):
  - `pyscf_wb97mv` with an AO cache (off by default): per-displacement gradient
    8.0 → **5.5 s** (warm start); regression on the default path 79 passed.
  - **Stationary-point Hessian prior: measured unusable** (negative result). At
    σ = 0.04 Å displacements the H differs too much (median |H−H_base|/|H| = 0.29);
    minimum-norm updates need m ≈ 3N directions. The only real saving is the free
    translation/rotation relations (0.83× the gradient count).
  - **Single-frame speed race** (CH₃OCH₂⁺, 8 atoms): gpu4pyscf 1.8.1
    density-fitted **analytic Hessian 16.1 s** (frequency MAD vs gold 0.83 cm⁻¹);
    parallel FD 125 s; ORCA NumFreq 118 s (cross-machine, magnitude only); a
    33-system panel ran 33/33 in ~13 min.
  - Cost-model correction (11-12): ORCA NumFreq's 3.7 s/gradient was a throughput
    average; single-gradient latency needs its own measurement. Whole task on one
    machine: ORCA NumFreq 159 s, AQMR × pyscf_wb97mv 771 s, PySCF CPU analytic 1278 s.
- **Algorithm-study conclusions (11-12, [RESEARCH.md](experiments/2026-11-12_hessian_algorithm_study/RESEARCH.md),
  Chinese)**: near term, feed displaced points directly into the final operator,
  share SCF/gradient data at one geometry, and test displacement concurrency at
  fixed resources; the follow-on main line is one reference SCF plus batched
  electronic linear response with shared operators; **few-probe recovery is
  deprioritized** (median coloring = atom count; priors and sparsity give no
  order-of-magnitude advantage here).

## The closed loop (adaptive layer)

Each round: probe → diagnostics (five estimators: truncation T̂, configuration
difference Ê, energy–gradient consistency, symmetry, slope test) → mid-loop refit +
holdout-residual-triggered ADD_PROBE + negative-curvature eigenvector follow-up
(O1NumHess protocol) → the decision table (§7.4). A runspec with `static = true`
runs a frozen-configuration baseline (the control leg of the F3 paired experiment).

## Layout

```
src/aqmr/           units, config (PrecisionMode p_ref/p_strict/p_fast), systems
                    (xyz + fp32hess.geom adapter), synth (synthetic ground truth +
                    error injection), backends (PySCF/GPU4PySCF/synthetic/replay),
                    response (y(v;h,p) two-sided/one-sided/four-point, per-call JSONL
                    log), directions (rigid/breathing/random/cheap-Hessian subspace),
                    state (electronic-state consistency), diagnostics, recovery
                    (full-Cartesian/prior least-squares/fp32hess adapter), vib
                    (mass-weighting, projected frequencies), metrics (per-band
                    MAD/Max, ZPE, RRHO/qRRHO, cost ledger), controller, runner
                    (CLI, manifest)
fp32hess/           engine subtree (src, tests, scripts, docs, experiments)
tests/              offline tests (pure numpy/scipy; estimator validation + end-to-end loop)
tests_integration/  integration tests (need pyscf + a compute node; run by the user)
data/xyz/           optimized-geometry inputs; data/runspecs/ run-spec templates
scripts/            cross-check printing helpers such as thermo_check.py
experiments/        dated experiment records (the evidence behind the label route)
```

`aqmr` uses `fp32hess` through a guarded adapter (environment variable
`FP32HESS_SRC`); from this merged repository point it at the in-repo copy:
`export FP32HESS_SRC=/path/to/AQMR/fp32hess/src`.

## Quick start

```bash
# offline suite (pure numpy; any machine; run this first)
python -m pytest tests/ -q

# integration suite (compute node)
python -m pytest tests_integration/ -q

# dry run (login-node safe: zero gradient calls, manifest only)
python -m aqmr.runner --spec data/runspecs/example_b1_c8.toml --dry-run
```

Runs without installation (`tests/conftest.py` puts `src/` on `sys.path`);
`pip install -e .` also works.

## Status and discipline

- The adaptive layer's code and tests were fully written by 2026-10-18 (static
  validation only on the login node); since late October all execution and
  acceptance happen on the label main line, recorded per item in the HANDOFFs and
  `experiments/`. Acceptance checklist: [`HANDOVER.md`](HANDOVER.md); historical
  status: [`STATUS.md`](STATUS.md).
- No computation or tests on the login node.
- All thresholds/presets are candidates (design §13 decision points ★D1–★D8);
  `p_fast` is a placeholder tier.
- Backend relations (read-only integration): CPU PySCF by default; the
  `pyscf_wb97mv` / `r2scan_jax` gradient interfaces are wired in after their A0
  verification.

## License

MIT — see [LICENSE](LICENSE).
