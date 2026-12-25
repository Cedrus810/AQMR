# fp32hess

Structured recovery and vibrational analysis of molecular Hessians. AQMR uses it from this
directory; it can also be used alone by adding `src/` to `PYTHONPATH`.

| Module | Content |
|---|---|
| `recover` | Hessian from Hessian-vector products: local part on atom pairs within a cutoff plus a low-rank term; coloring probes |
| `hodlr`, `tree` | symmetric HODLR compression on a cluster tree of the atoms |
| `spec`, `jaxspec` | lowest modes by deflated block LOBPCG, NumPy/SciPy and JAX |
| `refine` | residual certificates and selective refinement against the true operator |
| `vib`, `metrics` | mass weighting, translation/rotation projection, wavenumbers, comparison |
| `geom` | idealized alkanes, polyenes and diamondoids |

`python -m pytest tests -q` runs the tests; they need NumPy, SciPy and h5py, and JAX for `jaxspec`. The three
HF/STO-3G reference Hessians they use are in `data/ref/`.

Findings so far, on n-alkanes with 26 and 50 atoms (HF/STO-3G reference Hessians):

- LOBPCG on the compressed Hessian reproduces the dense spectrum of the same compression. Solving in
  FP32 adds less than 0.01 cm⁻¹; the risk of FP32 lies in building the Hessian, not in solving it.
- The residual certificates covered all comparable modes, typically 3–5 times too large.

Recovery from real gradients: [results §6](../docs/results.md#6-what-limits-finite-difference-hessians).

`scripts/` holds the research drivers. Most need further reference Hessians;
`gen_ref.py` computes them. "DESIGN" and "QM_Hessian_FP32.md" in the comments are
internal notes that are not part of the repository. `third_party/` contains O1NumHess for comparison,
see [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md).
