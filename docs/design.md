# Design of the adaptive layer

Reference for the "design doc" section numbers in the comments of `src/aqmr`. It describes the
adaptive finite-difference layer. Values marked *candidate* are uncalibrated defaults. Measured
results are in [results.md](results.md).

## 1. Goal

Given an optimized geometry, a method and a target accuracy for the harmonic spectrum, choose the
displacement directions vᵢ, steps hᵢ, calculation settings pᵢ and one- or two-sided differences so
that a recovery algorithm returns a Hessian within the target at the lowest total cost. AQMR
schedules and diagnoses; it does not rewrite the electronic-structure code.

## 2. Building blocks

- `FP32_Hessian/` supplies recovery, vibrational analysis and metrics.
- Gradients come from PySCF, GPU4PySCF, pyscf-wb97mv-fast or ORCA.
- Starting point: for closed-shell molecules the errors of finite-difference Hessians are
  systematic, not random ([results §6](results.md#6-what-limits-finite-difference-hessians)).
  Fixing the settings comes before averaging.

## 3. Related work

- O1NumHess ([arXiv:2508.07544](https://arxiv.org/abs/2508.07544)) recovers Hessians from about 100
  gradients using off-diagonal low rank; fixed precision, no online error diagnosis.
- Adaptive finite-difference intervals ([arXiv:2110.06380](https://arxiv.org/abs/2110.06380))
  balance truncation against random noise in one variable.
- Adaptive-precision density fitting ([arXiv:2601.08077](https://arxiv.org/abs/2601.08077))
  schedules precision inside the SCF, not across displacements.

## 4. Error model

**4.1 One direction.** y(v; h, p) = [g(R+hv; p) − g(R−hv; p)] / 2h, with error

    |c₂(v)| h²  +  ε_rand / h  +  ε_sys(p)  +  ε_branch
    truncation     random         settings     wrong electronic state

**4.2 From Hessian to frequencies.** ν̃ [cm⁻¹] = 5140.5 √λ for an eigenvalue λ in Eh/(bohr² amu), so
δν̃/ν̃ = δλ/2λ. One cm⁻¹ at 3000 cm⁻¹ allows δλ = 2.3e-4; at 1000 cm⁻¹, 7.6e-5. Below about 200 cm⁻¹
only absolute errors make sense.

**4.3 Uncertain reference.** Analytic Hessians without grid-weight response carry a relative error
near 1e-4. Reports therefore allow two references and list where they disagree.

## 5. Settings

A setting p records SCF thresholds, initial guess, grids, grid response, exchange approximation and
floating-point path. Presets: `p_ref` (strict), `p_strict` (one step tighter, for paired checks) and
`p_fast` (placeholder).

## 6. Electronic-state consistency

Every call records occupations, energy, convergence and, for UKS, ⟨S²⟩ and occupied-orbital
overlaps. Points that appear to be on another state are kept out of the fit. Candidate criterion:
same occupations and smallest occupied overlap ≥ 0.99.

## 7. The loop

**7.1** Start from a minimum. Non-stationary points need the rotational terms treated explicitly.

**7.2 First probes.** Translations and rotations are known and cost nothing. Further directions
come from coloring, random vectors or a low-frequency subspace of a cheap Hessian.

**7.3 Estimators.**

| Error | Estimator |
|---|---|
| truncation | T̂ = 4/3 ‖y(h) − y(h/2)‖ |
| settings | Ê = ‖y(p_fast) − y(p_ref)‖ |
| energy and gradient disagree | (E₊ − 2E₀ + E₋)/h² against vᵀy |
| asymmetry | ‖g₊ + g₋ − 2g₀‖ as a function of h |
| slope | log‖y(h) − y_ref‖ against log h: +2 truncation, −1 random, 0 systematic |

**7.4 Decision table.**

| Diagnosis | Action |
|---|---|
| truncation dominates, direction matters | smaller step, then a higher-order stencil |
| settings dominate, direction matters | stricter settings |
| both small and held-out directions predicted | freeze the direction |
| response stable, held-out directions not predicted | add directions or change the recovery |
| state suspicious | section 6; exclude from the fit |

**7.5** The budget is declared beforehand. When it is used up the run reports failure instead of
continuing.

**7.6** Reports list what was checked and what was not. A few held-out directions are no guarantee for
the whole spectrum.

## 8. Metrics

MAD and largest error over the 3N−6 modes, by frequency band; number of negative modes; zero-point
energy; RRHO and quasi-RRHO thermochemistry. Cost: wall time, gradient calls per setting, SCF
cycles, share spent on diagnosis.

## 9. Test systems

Alkanes and polyenes of increasing size, compact cages, noncovalent clusters, a transition state and
an open-shell complex: `REGISTRY` in `aqmr/systems.py`. Baselines are the double-sided Cartesian
Hessian, and the same recovery with fixed settings.

## 10. Run records

Each run writes `manifest.json` (versions, hardware, settings, seeds), `calls.jsonl` (one line per
gradient), `actions.jsonl` (decisions), `report.json`, `cost.json` and the Hessian.

## 13. Open choices

D1 first backend · D2 full spectrum or low-frequency part · D3 acceptance thresholds · D4 recovery
baseline · D5 one-sided differences · D6 state criteria · D7 calibration and test molecules · D8
hardware. The code comments refer to these labels.
