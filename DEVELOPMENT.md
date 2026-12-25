# Development record

Dated summary of the project's working notes. The commit history keeps the original dates and order;
internal notes, raw run directories, machine names and local paths were removed from it before
publication. Numbers are in [docs/results.md](docs/results.md).

## 2026

| Date | Work | Outcome |
|---|---|---|
| Oct 11 | `fp32hess`: compression of reference Hessians, recovery from simulated and real gradients on n-octane | finite-difference errors are systematic, not random; one-sided differences dominate the error |
| Oct 18 | AQMR design v0.2; adaptive layer written; matrix-free spectra and refinement added to `fp32hess` | offline code only, not yet run |
| Oct 19 | First execution of the adaptive layer | 23 failing tests fixed; wrong inertia tensor, step size and grid-response handling corrected; first octane run unusable because the fit was underdetermined; coloring probes added |
| Oct 28 | `fp32hess` merged into this repository | |
| Nov 11 | Octane spectra compared with the reference; ORCA reader and further backends | adaptive loop costs more than the reference, little gain in accuracy |
| Nov 11 | Hessians of displaced structures from that of the stationary point | rejected: median relative difference of the Hessians 0.29 |
| Nov 12 | Cost study of finite-difference labels | few-probe recovery given lower priority; focus moves to removing repeated work and to analytic response |
| Nov 15 | Displacements started from the final operators | accurate only with a tight orbital-gradient threshold; 3.1 times faster than before, still slower than ORCA NumFreq |
| Dec 16 | Batch labelling: identities, store, budget, native and finite-difference paths; shared CPSCF response; backend capabilities | shared response correct, 4% slower than the native Hessian on octane, not used for labels |
| Dec 22 | First execution of the batch pipeline | six source files fixed; native Hessian with grid response agrees with finite differences to 1.1e-5 Eh/bohr²; 33-molecule panel; grids chosen |
| Dec 22 | Decision on labels | density-fitted labels are published as their own set, not mixed with ORCA labels |
| Dec 23 | GPU Hessian: CPSCF rewritten, FP32 VV10 sums, then explicit terms and H1 | 3.1 and 3.9 times faster than gpu4pyscf 1.8.1 on two cations, same Hessian to 1e-11 Eh/bohr² |
| Dec 23 | Several GPUs, warm start and shards for the batch pipeline | checked with stubs only |
| Dec 25 | Documentation and preparation for publication | |
