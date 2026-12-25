# Measured results

Every number here comes from a run in this project; timings are single runs unless stated. Units:
H in Eh/bohr², frequencies in cm⁻¹, MAD = mean absolute deviation over the vibrational modes.

## 1. GPU Hessian

RTX 5090, gpu4pyscf 1.8.1, ωB97M-V/def2-TZVPD, density fitting with def2-universal-jkfit, XC grid
level 4, VV10 grid level 1, grid response on, SCF 1e-10 / orbital gradient 1e-8 (2026-12-23).
"FP32" means FP32 only inside the VV10 pair sums.

| Molecule | Version | Total | Explicit terms | H1 | CPSCF | Speedup | max \|ΔH\| |
|---|---|---|---|---|---|---|---|
| C₇H₇⁺, 14 atoms, 322 AOs | gpu4pyscf | 52.78 s | 13.73 | 7.82 | 31.21 | 1 | |
| | FP64 | 27.92 s | 12.86 | 1.61 | 13.44 | 1.89 | 9.4e-12 |
| | FP32 | 16.85 s | 9.98 | 1.61 | 5.25 | 3.13 | 6.9e-12 |
| C₆H₁₃⁺, 19 atoms, 339 AOs | gpu4pyscf | 86.35 s | 17.77 | 12.20 | 56.37 | 1 | |
| | FP64 | 39.87 s | 16.35 | 1.75 | 21.75 | 2.17 | 4.1e-12 |
| | FP32 | 22.29 s | 11.83 | 1.76 | 8.70 | 3.87 | 7.1e-12 |

- The XC and VV10 parts of H1 are computed together with the explicit terms, so compare the sum of
  those two columns.
- H2O shows no gain worth having; the first call also compiles kernels.
- The largest remaining piece is the library's DF-JK in the explicit terms: 6.6 s for C₇H₇⁺ in an
  earlier profile of the same system.
- The new formulas were also checked against finite differences of the energy on a small model
  system: 7e-8 (XC, largest element 5.3) and 3.5e-10 (VV10, largest element 0.01).

## 2. Native DF Hessian against finite differences and ORCA

Same method, XC grid level 3 (2026-12-22).

**Against finite differences of its own gradient** (4 molecules, 3 directions, 2 steps): with XC
grid response on, the largest deviation of H·v is 1.1e-5. With it off it is 6.8e-4 to 2.7e-3 per
molecule. Use `grid_response = true`.

**Against ORCA NumFreq** (ωB97M-V/def2-TZVPD, RIJCOSX; 33 small neutral and charged molecules):

| | grid response off | on |
|---|---|---|
| MAD, median / worst molecule | 1.74 / 7.17 | 1.32 / 3.65 |
| largest mode error, median / worst | 7.38 / 89.3 | 6.13 / 35.7 |
| number of negative modes agrees | 32/33 | 33/33 |

The two are not interchangeable as labels. Where the rest comes from (COSX against DF, grids, or
the numerical differentiation in the reference) has not been separated.

**Grid convergence** (6 molecules, worst case): XC level 4 against 5 changes frequencies by MAD
0.07, at most 0.58; VV10 level 3 against 1 by MAD 0.03, at most 0.26.

## 3. Shared CPSCF response

One reference SCF, then H·v for many directions with a block CPSCF (PySCF, CPU).

- H2O, B3LYP/def2-SVP, grid 7: relative L2 difference to the native Hessian 0.8–2.0e-8.
- Octane, B3LYP-D3(BJ)/def2-SVP, 78 random directions, 24 threads: 494 s at block width 16 against
  473 s for the full native Hessian. The direction-independent part alone takes about 220 s.

It is therefore not used for labels.

## 4. Finite-difference labels

C₂H₅O⁺, ωB97M-V/def2-TZVPD, 40 cores and an RTX 2080 Ti (2026-11-15), using
[pyscf-wb97mv-fast](https://github.com/Cedrus810/pyscf-wb97mv-fast) for SCF and gradients:

| Route | Wall time |
|---|---|
| ORCA NumFreq | 159 s |
| displacements starting from the final operators, 4 processes | 250 s |
| staged SCF for every displacement, sequential | 771 s |
| PySCF CPU analytic Hessian | 1278 s |

The fast finite-difference route agrees with its own strictly converged reference to MAD 0.06, at
most 0.62. Its accuracy depends on the orbital-gradient threshold: at 3.2e-5 the response error was
6.8e-4, at 1e-6 it was 3.1e-5.

## 5. Adaptive finite differences

Octane, B3LYP-D3(BJ)/def2-SVP, 72 vibrational modes, against a double-sided Cartesian Hessian with
strict settings (2026-10-19):

| Run | Gradients | Wall time | MAD | Largest error |
|---|---|---|---|---|
| strict Cartesian reference | 164 | 5678 s | | |
| fixed settings, 110 probes with recovery | 110 | 2115 s | 1.64 | 20.6 |
| adaptive loop | 506 | 11513 s | 1.36 | 21.3 |

The adaptive loop stopped at its round limit without converging, cost more than the reference and
improved little on the fixed run. The large errors sit below 200 cm⁻¹.

## 6. What limits finite-difference Hessians

n-C₈H₁₈ in an idealized geometry, B3LYP/def2-SVP (2026-10-11). In a scan over step sizes no error term grew as
1/h: the errors are systematic, not random noise.

- **Warm-started SCF.** PySCF's default orbital-gradient threshold is √conv_tol. A tighter threshold
  or a cold start removes the bias.
- **Missing grid-weight response.** Asymmetry of the finite-difference Hessian: 2.7e-4 without,
  9.4e-8 with `grid_response`.
- **One-sided differences.** With O1NumHess directions, against the conventional double-sided
  Hessian from the same gradients: MAD 1.22 (one-sided, h = 0.005), 0.61 (one-sided, h = 0.001),
  0.42 (double-sided).
