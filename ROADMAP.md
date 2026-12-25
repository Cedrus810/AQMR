# Roadmap

## Next

- [ ] Run several GPUs, warm start and `--shard` on a real batch; so far they were checked with stubs.
- [ ] Merge tool for shard directories.
- [ ] Run `fast_response = "fp32"` through the batch pipeline, not only through the benchmark.
- [ ] Repeat the GPU Hessian benchmark: more molecules and sizes, repeated timings, other hybrids.

## GPU Hessian

- [ ] DF-JK in the explicit terms, now the largest remaining piece for C₇H₇⁺.
- [ ] Evaluate the XC grid once for the second weight derivatives and the other explicit terms.
- [ ] Several GPUs for one molecule; UKS.
- [ ] Follow gpu4pyscf releases after 1.8.1, or offer the changes upstream.
- [ ] Turn the finite-difference check of the explicit-term formulas into an offline test.

## Labels

- [ ] Separate the causes of the remaining difference to ORCA NumFreq: COSX against DF, grids, numerical
      differentiation.
- [ ] Numerical validation of the UKS paths.
- [ ] Calibrated quality limits; at present nothing is rejected by default.

## Adaptive layer

- [ ] Drive the loop by the error budget of the spectrum (design §4.2) instead of absolute thresholds.
- [ ] Five-point step scan; the slope estimator needs more than the two steps the loop takes now.
- [ ] Require held-out directions to be predicted before freezing (design §7.4).
- [ ] Avoid false negative modes when a fit has few directions and no prior.
- [ ] Calibrate `p_fast` and the thresholds.
- [ ] Beat the fixed-setting baseline on at least one family of molecules, or drop the claim.

## Project

- [ ] Continuous integration for the offline tests.
- [ ] Geometries for the registry entries that have none (`data/xyz/README.md`).
- [ ] Publish `r2scan_jax`, or remove its adapter.
- [ ] Package `fp32hess` so that a plain `pip install` works without the checkout.
