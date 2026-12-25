# How the GPU Hessian works

`aqmr.gpu_response.install(hess, nlc_fp32=False)` replaces three methods of one gpu4pyscf 1.8.1
`df.hessian.rks.Hessian` object: `gen_vind`, `partial_hess_elec` and `make_h1`. The installed
package is not touched. Equations and grids are the library's; the changes are algorithmic.

**Supported:** RKS, density fitting, GGA or meta-GGA hybrid, one visible GPU. Otherwise `install`
returns `False`. Without `grid_response = True` only the CPSCF part is replaced.

## CPSCF response

For every trial vector the library recomputes reference quantities and builds an nao×nao response
matrix, which it then projects onto the orbitals. Here:

1. ρ₀, f_xc and the O(N²) VV10 reference sums are computed once per CPSCF.
2. V·C_occ is formed directly. With a_c = (φ, ∂xφ, ∂yφ, ∂zφ) and Y_c = Cᵀa_c, all directions go
   through one matrix product per component. The cost of the XC part falls by about nao/nocc.
3. AO values and Y are kept across iterations if they fit in a quarter of the free GPU memory.

## Explicit terms and H1

`partial_hess_elec` and `make_h1` need the same first-order densities, potentials, weight
derivatives and VV10 pair sums. They are computed once.

At a grid point the energy at fixed potential is a quadratic form in the occupied orbitals,

    Σ_g w v·(ρ, ∇ρ, τ) = 2 Σ_g Yᵀ H Y,   H₀₀ = w v_ρ,  H₀ₓ = Hₓ₀ = w v_∇ρ,x,  Hₓₓ = w v_τ / 2

so its second derivative is 4 Σ [Y_Aᵀ H Y_B + (H Y)·Y_AB], and F·C_occ = Σ_c a_c (H Y)_cᵀ gives H1 by
differentiating a_c, H and Y. No nao×nao matrix appears. An AO moves with its atom, a grid block with
the atom that owns it.

## One VV10 pair sum instead of four

The library runs the pair sum for the density response and for the weight derivatives separately,
in both routines. Both enter the sum over j in the same place, as w_j ρ_t,j + ρ_j w_t,j, and the sum
is linear in that source. One pass is enough. Because the VV10 kernel is symmetric in i and j, the
transposes the library adds separately are already contained in the result.

## FP32

With `nlc_fp32=True` the pair sums use FP32 within a tile of 64 points and FP64 across tiles.
Everything pointwise, all matrix products and DF-JK stay in FP64. The CPSCF needed the same number
of trial vectors as in FP64 on all molecules tested.

## Checking it

`python benchmarks/hessian_gpu.py molecule.xyz` runs gpu4pyscf, FP64 and FP32 and prints times and
the largest difference in H. Numbers: [results §1](results.md#1-gpu-hessian).
