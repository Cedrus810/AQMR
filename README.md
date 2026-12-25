**English** | [中文](README.zh.md)

# AQMR — Adaptive Quantum Molecular Response

**Hessian (E/F/H) labelling for Machine Learning Potentials (MLPs).**

Training and evaluating second-order MLPs (Hessian-supervised potentials, vibrational spectra,
charged/flexible molecules, transition states) requires accurate, reproducible **Energy / Force /
Hessian (E/F/H)** datasets at scale. AQMR provides the quantum-chemistry tooling to produce those
labels faster and verify their vibrational spectra:

- **Core AQMR (`src/aqmr/`)**: a faster GPU analytic DF-Hessian path for `gpu4pyscf`, a resumable
  batch E/F/H labelling pipeline with content-addressed storage and quality checks, and an adaptive
  finite-difference research layer.
- **`FP32_Hessian/` (`fp32hess`)**: structured Hessian recovery (local + low-rank, HODLR) and
  FP32/JAX vibrational spectrum solvers.

**Status: research code, alpha (0.1.0).** The GPU Hessian is verified against stock `gpu4pyscf`.
The batch labelling pipeline has completed small-scale panels. The adaptive finite-difference layer
runs end-to-end, but does not beat a plain finite-difference Hessian yet. See
[Performance & Status](#performance--status).

## Performance & Status

| Component | Performance & Accuracy | Evidence |
|---|---|---|
| GPU analytic DF Hessian (`aqmr.gpu_response`) | **3.1×–3.9× faster** than stock `gpu4pyscf 1.8.1` on 14- and 19-atom cations (RTX 5090, ωB97M-V/def2-TZVPD); max Hessian diff **< 7.1e-12 Eh/bohr²** | [results §1](docs/results.md#1-gpu-hessian) |
| Batch E/F/H labelling, analytic path (`aqmr.batch_runner`) | **33/33** molecules completed on the validation panel; agrees with finite differences to **1.1e-5 Eh/bohr²** with grid response enabled | [results §2](docs/results.md#2-native-df-hessian-against-finite-differences-and-orca) |
| Multi-GPU, warm start, `--shard` batching | Implemented, verified with stubs only | [ROADMAP](ROADMAP.md) |
| Batch labelling by finite differences (ωB97M-V/COSX) | Powered by [pyscf-wb97mv-fast](https://github.com/Cedrus810/pyscf-wb97mv-fast); 3.1× faster than naive PySCF FD, 1.6× slower than ORCA NumFreq on the one molecule compared | [results §4](docs/results.md#4-finite-difference-labels) |
| Shared CPSCF response (`aqmr.response_study`) | Numerically exact, 4% slower than native Hessian on octane; kept for research | [results §3](docs/results.md#3-shared-cpscf-response) |
| Adaptive finite differences (`aqmr.runner`) | Runs end-to-end; currently uses more gradients than reference FD on octane | [results §5](docs/results.md#5-adaptive-finite-differences) |
| Structured Hessian recovery & spectra (`FP32_Hessian/`) | FP32 LOBPCG adds **< 0.01 cm⁻¹** error on 26- and 50-atom alkanes; tested on model Hessians and real octane | [FP32_Hessian](FP32_Hessian/README.md) |

## Related Project: `pyscf-wb97mv-fast`

Part of AQMR's finite-difference labelling workflow builds on our companion project
**[pyscf-wb97mv-fast](https://github.com/Cedrus810/pyscf-wb97mv-fast)** — a high-throughput
ωB97M-V / COSX energy and analytic gradient engine for PySCF. In AQMR, it serves as the optional
fast gradient backend for finite-difference Hessian generation (`batch_fd` / `wb97mv` label routes),
while the GPU analytic DF-Hessian path (`aqmr.gpu_response`) runs directly on `gpu4pyscf` without
requiring it.

## Faster analytic Hessian for gpu4pyscf

For gpu4pyscf density-fitted RKS objects with a GGA or meta-GGA hybrid, on one GPU. Checked with
ωB97M-V; other hybrids take the same code but were not run:

```python
from pyscf import gto
from gpu4pyscf.dft import rks
from aqmr.gpu_response import install

mol = gto.M(atom="O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", basis="def2-tzvpd")
mf = rks.RKS(mol, xc="wb97m-v").density_fit(auxbasis="def2-universal-jkfit")
mf.kernel()

hess = mf.Hessian()
hess.grid_response = True          # the explicit terms and H1 are replaced only with grid response
install(hess, nlc_fp32=True)       # returns False and changes nothing if unsupported
H = hess.kernel()                  # (natm, natm, 3, 3), Hartree/bohr^2
```

RTX 5090, ωB97M-V/def2-TZVPD, one run each:

| Molecule | gpu4pyscf 1.8.1 | AQMR, FP64 | AQMR, FP32 VV10 sums | max difference in H |
|---|---|---|---|---|
| C₇H₇⁺ (14 atoms) | 52.8 s | 27.9 s | **16.9 s** | 6.9e-12 Eh/bohr² |
| C₆H₁₃⁺ (19 atoms) | 86.4 s | 39.9 s | **22.3 s** | 7.1e-12 Eh/bohr² |

It is written against gpu4pyscf **1.8.1** internals; other versions are untested. How it works:
[docs/gpu-hessian.md](docs/gpu-hessian.md).

## Installation

Python ≥ 3.11. Keep the checkout: `FP32_Hessian/` and the example data are used from it.

```bash
git clone https://github.com/Cedrus810/AQMR.git && cd AQMR
pip install -e .                 # numpy, scipy
pip install -e ".[pyscf,test]"   # plus PySCF and pytest
```

GPU parts need a [gpu4pyscf](https://github.com/pyscf/gpu4pyscf) build for your CUDA version, e.g.
`pip install gpu4pyscf-cuda12x==1.8.1`. The wheel we used has no kernels for an RTX 2080 Ti.

## Quick start

```bash
python -m pytest tests -q                              # offline tests, seconds, no GPU

# parse a batch, write the plan, compute nothing
python -m aqmr.batch_runner --config data/runspecs/batch_native_example.toml --dry-run

# E, forces and Hessian of the frames in the config (needs a GPU)
python -m aqmr.batch_runner --config data/runspecs/batch_native_example.toml

# compare stock and AQMR Hessians on your own molecule
python benchmarks/hessian_gpu.py molecule.xyz --charge 1
```

Input format, options, output files and resuming: [docs/batch-labelling.md](docs/batch-labelling.md).

## Layout

```
src/aqmr/
  gpu_response.py         faster gpu4pyscf DF Hessian
  batch_*.py              labelling: identities, store, budget, native/FD solvers, quality, CLI
  response_study.py       shared CPSCF response versus native Hessian and finite differences
  runner.py, controller.py, diagnostics.py, recovery.py, ...   adaptive finite differences
FP32_Hessian/             fp32hess: structured Hessian recovery and vibrational solvers
benchmarks/               GPU Hessian benchmark
data/                     example frames, geometries and run specifications
docs/                     design, usage, results
tests/                    offline tests;  tests_integration/ needs PySCF
```

Optional companions, not needed for the parts above:
[pyscf-wb97mv-fast](https://github.com/Cedrus810/pyscf-wb97mv-fast) (finite-difference labels) and
`r2scan_jax` (energies only, not public yet).

## Limits

- The GPU Hessian covers closed-shell hybrids on one GPU. Everything else falls back to gpu4pyscf.
- Timings are single runs on one machine.
- Density-fitted labels are **not** interchangeable with ORCA NumFreq labels: on 33 small molecules
  the median of the mean absolute frequency deviations is 1.3 cm⁻¹, the worst single mode 36 cm⁻¹.
- UKS paths exist but are not validated.
- Thresholds and presets of the adaptive layer are uncalibrated defaults.

## Roadmap

See [ROADMAP.md](ROADMAP.md). What was tried and when, including what failed:
[DEVELOPMENT.md](DEVELOPMENT.md).

## License

MIT, see [LICENSE](LICENSE), except `src/aqmr/gpu_response.py`, which is derived from GPU4PySCF and
stays under the Apache License 2.0. Bundled third-party code is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
