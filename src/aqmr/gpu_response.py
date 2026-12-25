# Portions derived from GPU4PySCF 1.8.1 (gpu4pyscf/hessian/rks.py, gpu4pyscf/df/hessian/rks.py,
# gpu4pyscf/lib/gdft/vv10.cu), Copyright 2021-2026 The PySCF Developers, licensed under the
# Apache License, Version 2.0 (see LICENSES/Apache-2.0.txt).  Modified: see the docstring.
"""Faster native DF Hessian for gpu4pyscf (RKS hybrids, one GPU): CPSCF response, H1, explicit terms.

Same equations and same grids as gpu4pyscf 1.8.1 `hessian/rks.py`; only the algorithm differs:
  CPSCF (gen_vind)
    1. everything that depends on the reference state only (rho0, fxc, VV10 omega/kappa/UWABC)
       is computed once per CPSCF;
    2. no nao x nao response matrix: V C_occ is formed directly, all directions in one GEMM;
    3. the VV10 first-order density uses the low-rank mo1; ao and C^T ao are kept across
       iterations when they fit.
  XC and VV10 parts of H1 (make_h1) and of the explicit terms (partial_hess_elec), replaced only
  when grid_response=True
    4. the library evaluates the same intermediates in both (first-order density, potential, grid
       weight derivatives, VV10 pair sums); here partial_hess_elec computes them once and make_h1
       takes the result;
    5. f_t and EUW_with_weight1 are linear in the source w rho_t + rho w_t, so two O(N^2) pair
       sums become one;
    6. H1 and the second-order terms at fixed potential are written as derivatives of the
       occupied orbitals Y = C^T ao, without nao x nao matrices.  DF-JK is still the library's.

Usage: hobj = mf.Hessian(); hobj.grid_response = True; install(hobj); hobj.kernel()
"""
from __future__ import annotations

import ctypes
import types

import cupy as cp
import cupyx
import numpy as np
from gpu4pyscf.df.hessian import rhf as df_rhf_hess
from gpu4pyscf.dft import numint
from gpu4pyscf.grad import rhf as rhf_grad
from gpu4pyscf.hessian import rks as rks_hess
from gpu4pyscf.lib.cupy_helper import batched_vec_norm2, get_avail_mem
from pyscf.gto.mole import ATOM_OF

libgdft = numint.libgdft
_dot = cp.ReductionKernel("T a, T b", "T y", "a*b", "a+b", "y = a", "0", name="aqmr_dot")


def _ptr(x):
    return ctypes.cast(x.data.ptr, ctypes.c_void_p)


def _stream():
    return ctypes.cast(cp.cuda.get_current_stream().ptr, ctypes.c_void_p)


def _chunks(n, bytes_each):
    """Split the directions so that a temporary takes at most 1/4 of the free GPU memory (as gpu4pyscf's VV10)."""
    m = max(1, int(get_avail_mem() * 0.25 / bytes_each))
    return [(i, min(i + m, n)) for i in range(0, n, m)]


def _block_cache(blocks):
    """Keep all grid blocks on the GPU if they fit in 1/4 of the free memory, else None (recompute)."""
    limit, used, out = get_avail_mem() * 0.25, 0, []
    for ao, *rest in blocks:
        used += ao.nbytes + sum(x.nbytes for x in rest if isinstance(x, cp.ndarray))
        if used > limit:
            return None
        out.append((ao.copy(), *rest))                     # block_loop reuses the buffer behind ao
    return out


def _rho1(ao, Y, M, tau):
    """First-order density of dm = 2(M C^T + C M^T); M: (n,o,nao_sub), returns (n, 4 or 5, g)."""
    n, o, nao = M.shape
    g = ao.shape[-1]
    M = M.reshape(n * o, nao)
    out = cp.empty((n, 5 if tau else 4, g))
    P0 = (M @ ao[0]).reshape(n, o, g)
    out[:, 0] = _dot(Y[0], P0, axis=1)
    if tau:
        out[:, 4] = 0
    for c in (1, 2, 3):
        P = (M @ ao[c]).reshape(n, o, g)
        out[:, c] = _dot(Y[0], P, axis=1) + _dot(Y[c], P0, axis=1)
        if tau:
            out[:, 4] += .5 * _dot(Y[c], P, axis=1)
    out *= 4
    return out


def _add_vocc(R, ao, idx, Y, h, wtau=None):
    """R[idx] += V C_occ with V = ao0 (h ao)^T + h.c. + 1/2 sum_c ao_c wtau ao_c^T.

    h: (n,4,g), h[:,0] already halved.  idx may hold repeated padding rows, hence scatter_add.
    """
    n, o, g = h.shape[0], Y.shape[1], ao.shape[-1]
    Z = 2 * h[:, None, 0] * Y[0]
    for c in (1, 2, 3):
        Z += h[:, None, c] * Y[c]
    G = ao[0] @ Z.reshape(n * o, g).T
    for c in (1, 2, 3):
        Z = h[:, None, c] * Y[0]
        if wtau is not None:
            Z += .5 * wtau[:, None] * Y[c]
        G += ao[c] @ Z.reshape(n * o, g).T
    cupyx.scatter_add(R, idx, G)


def _xc_reference(mf, mol, mo_coeff, mo_occ):
    grids = getattr(mf, "cphf_grids", None)
    if grids is None:
        grids = mf.grids
    if grids.coords is None:
        grids.build(mol=mol, with_non0tab=False, sort_grids=True)
    fxc = mf._numint.cache_xc_kernel(mol, grids, mf.xc, mo_coeff, mo_occ, 0)[2]
    return dict(grids=grids, fxc=fxc)


def _xc_blocks(mf, ref, opt, C):
    p1 = 0
    for ao, idx, weight, _ in mf._numint.block_loop(opt._sorted_mol, ref["grids"], C.shape[0], 1,
                                                    max_memory=None):
        p0, p1 = p1, p1 + weight.size
        yield ao, idx, cp.matmul(C[idx].T, ao), ref["fxc"][:, :, p0:p1] * weight


def _xc_response(mf, ref, opt, C, M1):
    tau = ref["fxc"].shape[0] == 5
    n, o, nao = M1.shape
    R = cp.zeros((nao, n * o))
    if "blocks" not in ref:
        ref["blocks"] = _block_cache(_xc_blocks(mf, ref, opt, C))
    for ao, idx, Y, fw in ref["blocks"] or _xc_blocks(mf, ref, opt, C):
        for i0, i1 in _chunks(n, 5 * o * ao.shape[-1] * 8):
            rho = _rho1(ao, Y, M1[i0:i1][:, :, idx], tau)
            wv = cp.einsum("nxg,xyg->nyg", rho, fw)
            wv[:, 0] *= .5
            _add_vocc(R[:, i0 * o:i1 * o], ao, idx, Y, wv[:, :4], wv[:, 4] if tau else None)
    return R


def _nlc_reference(mf, opt, C, ni=None, grids=None):
    ni = mf._numint if ni is None else ni
    grids = mf.nlcgrids if grids is None else grids
    if grids.coords is None:
        grids.build()
    coefs = ni.nlc_coeff(mf.xc if numint.libxc.is_nlc(mf.xc) else mf.nlc)
    if len(coefs) != 1:
        raise NotImplementedError("Additive NLC")
    (b, c_om), _ = coefs[0]
    kpre = b * 1.5 * np.pi * (9 * np.pi) ** (-1. / 6.)
    beta = 0.03125 * (3. / b ** 2) ** 0.75

    rho = cp.empty((4, grids.coords.shape[0]))
    g1 = 0
    for ao, idx, weight, _ in ni.block_loop(opt._sorted_mol, grids, deriv=1, strict_grid_order=True):
        g0, g1 = g1, g1 + weight.size
        if ao.shape[1] == 0:                               # block far from the molecule, no AOs
            rho[:, g0:g1] = 0
            continue
        Y = cp.matmul(C[idx].T, ao)
        rho[0, g0:g1] = 2 * _dot(Y[0], Y[0], axis=0)
        for c in (1, 2, 3):
            rho[c, g0:g1] = 4 * _dot(Y[0], Y[c], axis=0)
    mask = (rho[0] >= numint.NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD) & (cp.abs(grids.weights) > 1e-14)
    r = rho[0][mask]
    nab = cp.ascontiguousarray(rho[1:4][:, mask])
    xyz, w = cp.ascontiguousarray(grids.coords[mask]), grids.weights[mask]
    ng, gamma = r.size, batched_vec_norm2(nab.T)
    # omega, domega_drho, domega_dgamma, d2omega_drho2, d2omega_dgamma2, d2omega_drho_dgamma
    om = [cp.empty(ng) for _ in range(6)]
    libgdft.VXC_vv10nlc_hess_eval_omega_derivative(
        _stream(), *map(_ptr, om), _ptr(r), _ptr(gamma), ctypes.c_double(c_om), ctypes.c_int(ng))
    k = kpre * r ** (1. / 6.)
    dk = kpre / 6. * r ** (-5. / 6.)
    d2k = kpre * (-5. / 36.) * r ** (-11. / 6.)
    rw = r * w
    uw = [cp.empty(ng) for _ in range(6)]                 # U W A B C E
    libgdft.VXC_vv10nlc_hess_eval_UWABCE(
        _stream(), *map(_ptr, uw), _ptr(xyz), _ptr(rw), _ptr(om[0]), _ptr(k), ctypes.c_int(ng))
    U, W, A, B, Cc, E = uw
    f_gamma = r * om[2] * W
    # reference-state arguments of f_t, in the order of the C interface
    args = [xyz, w, r, om[0], k, U, W, A, B, Cc, om[1], om[2], dk, om[3], om[4], om[5], d2k]
    eps = beta + E                                         # d(energy)/d(w_i) = r_i eps_i
    f_rho = eps + r * (dk * U + om[1] * W)
    return dict(grids=grids, mask=mask, nab=nab, w=w, ng=ng, f_gamma=f_gamma, args=args,
                eps=eps, f_rho=f_rho)


def _nlc_blocks(mf, opt, ref, C):
    """Blocks without the zero-density points: (ao, idx, C^T ao, grid range)."""
    g0 = p1 = 0
    for ao, idx, weight, _ in mf._numint.block_loop(opt._sorted_mol, ref["grids"], deriv=1,
                                                    strict_grid_order=True):
        m = ref["mask"][g0:g0 + weight.size]
        g0 += weight.size
        ao = cp.ascontiguousarray(ao[:, :, m])
        p0, p1 = p1, p1 + ao.shape[-1]
        if ao.size:
            yield ao, idx, cp.matmul(C[idx].T, ao), p0, p1


_PAIR_SRC = r"""
#define ND %(nd)d
#define TILE %(tile)d      // j points per shared-memory tile; below the block size for occupancy
#define BLOCK %(block)d
typedef %(real)s REAL;
// for each i and direction d: S0 = sum_j P a + Pgp t,  S1 = sum_j Pg a + Pggp t,  S2 = sum_j R2 (as S1)
// t = b + R2 c;  P = -1.5/(g gp (g+gp)), g = om_i R2 + k_i, gp = om_j R2 + k_j
extern "C" __global__
void vv10_ft(const REAL* __restrict__ pt, const REAL* __restrict__ rhs, const int n, const int i0,
             const int i1, double* __restrict__ out)
{
    __shared__ REAL sp[TILE][5], sr[TILE][3 * ND];
    const int tid = threadIdx.x, i = i0 + blockIdx.x * BLOCK + tid;
    const bool on = i < i1;
    REAL xi = 0, yi = 0, zi = 0, oi = 0, ki = 1;
    if (on) { xi = pt[5*i]; yi = pt[5*i+1]; zi = pt[5*i+2]; oi = pt[5*i+3]; ki = pt[5*i+4]; }
    double acc[3 * ND];
    #pragma unroll
    for (int d = 0; d < 3 * ND; ++d) acc[d] = 0;
    for (int j0 = 0; j0 < n; j0 += TILE) {
        const int j = j0 + tid;
        if (tid < TILE && j < n) {
            #pragma unroll
            for (int c = 0; c < 5; ++c) sp[tid][c] = pt[5*j + c];
            #pragma unroll
            for (int c = 0; c < 3 * ND; ++c) sr[tid][c] = rhs[(size_t)3 * ND * j + c];
        }
        __syncthreads();
        if (on) {
            const int m = min(TILE, n - j0);
            REAL s[3 * ND];
            #pragma unroll
            for (int d = 0; d < 3 * ND; ++d) s[d] = 0;
            for (int t = 0; t < m; ++t) {
                const REAL dx = xi - sp[t][0], dy = yi - sp[t][1], dz = zi - sp[t][2];
                const REAL r2 = dx*dx + dy*dy + dz*dz;
                const REAL g = r2 * oi + ki, gp = r2 * sp[t][3] + sp[t][4], gs = g + gp;
                const REAL inv = (REAL)1 / (g * gp * gs);
                const REAL is = g * gp * inv, ug = gp * gs * inv + is, up = g * gs * inv + is;
                const REAL P = (REAL)-1.5 * inv, Pg = -P * ug, Pp = -P * up, Pgp = P * (ug * up + is * is);
                #pragma unroll
                for (int d = 0; d < ND; ++d) {
                    const REAL a = sr[t][3*d], v = sr[t][3*d+1] + r2 * sr[t][3*d+2];
                    const REAL h = Pg * a + Pgp * v;
                    s[3*d] += P * a + Pp * v;
                    s[3*d+1] += h;
                    s[3*d+2] += r2 * h;
                }
            }
            #pragma unroll
            for (int d = 0; d < 3 * ND; ++d) acc[d] += s[d];
        }
        __syncthreads();
    }
    if (on) {
        #pragma unroll
        for (int d = 0; d < 3 * ND; ++d) out[(size_t)3 * ND * i + d] = acc[d];
    }
}
"""
_pair_cache = {}
PAIR_ND = 4      # directions per launch; fastest on a 2080 Ti and a 5090, more costs registers and occupancy


def _pair_sums(pt, rhs, dtype, nd=None, tile=64, block=256, launch=65536):
    """pt: (ng,5), rhs: (n,3,ng) FP64 -> (n,3,ng) FP64; dtype within a tile, FP64 across tiles."""
    nd = nd or PAIR_ND
    n, _, ng = rhs.shape
    key = (np.dtype(dtype).char, nd, tile, block)
    if key not in _pair_cache:
        real = "float" if key[0] == "f" else "double"
        _pair_cache[key] = cp.RawKernel(_PAIR_SRC % dict(nd=nd, tile=tile, block=block, real=real), "vv10_ft")
    pt = cp.ascontiguousarray(pt.astype(dtype))
    res = cp.empty_like(rhs)
    for d0 in range(0, n, nd):
        d1 = min(d0 + nd, n)
        x = cp.zeros((ng, nd, 3), dtype)
        x[:, :d1 - d0] = rhs[d0:d1].transpose(2, 0, 1)
        out = cp.empty((ng, nd, 3))
        for i0 in range(0, ng, launch):
            i1 = min(i0 + launch, ng)
            _pair_cache[key]((-(-(i1 - i0) // block) * block,), (block,),
                             (pt, x, np.int32(ng), np.int32(i0), np.int32(i1), out))
        res[d0:d1] = out[:, :d1 - d0].transpose(1, 2, 0)
    return res


def _nlc_pair_response(ref, rho_t, gamma_t, dtype, w_t=None):
    """First-order change of (E, f_rho, f_gamma); pair sums in dtype, pointwise part in FP64.

    w_t is the first-order change of the grid weights.  It enters the sum over j only as
    rho_j w_t,j, in the same place as w_j rho_t,j, so adding it to the source gives f_t plus the
    library's EUW_with_weight1 without a second O(N^2) sum.
    """
    xyz, w, r, om, k, U, W, A, B, C, om_r, om_g, k_r, om_rr, om_gg, om_rg, k_rr = ref["args"]
    k_t = k_r * rho_t
    om_t = om_r * rho_t + om_g * gamma_t
    src = w * rho_t
    if w_t is not None:
        src += r * w_t
    pt = cp.concatenate([xyz - xyz.mean(axis=0), om[:, None], k[:, None]], axis=1)
    S = _pair_sums(pt, cp.stack([src, w * r * k_t, w * r * om_t], axis=1), dtype)
    U_t = S[:, 1] + k_t * A + om_t * B
    W_t = S[:, 2] + k_t * B + om_t * C
    e_t = S[:, 0] + k_t * U + om_t * W
    f_rho = (e_t + rho_t * (k_r * U + om_r * W)
             + r * (k_rr * rho_t * U + (om_rr * rho_t + om_rg * gamma_t) * W + k_r * U_t + om_r * W_t))
    f_gamma = (rho_t * om_g + r * (om_rg * rho_t + om_gg * gamma_t)) * W + r * om_g * W_t
    return e_t, f_rho, f_gamma


def _nlc_kernel_mixed(ref, rho_t, gamma_t, dtype=np.float32):
    """Same as VXC_vv10nlc_hess_eval_f_t."""
    return _nlc_pair_response(ref, rho_t, gamma_t, dtype)[1:]


def _nlc_kernel(ref, rho_t, gamma_t):
    if ref.get("fp32"):
        return _nlc_kernel_mixed(ref, rho_t, gamma_t)
    f_rho, f_gamma = cp.empty_like(rho_t), cp.empty_like(gamma_t)
    libgdft.VXC_vv10nlc_hess_eval_f_t(
        _stream(), _ptr(f_rho), _ptr(f_gamma), *map(_ptr, ref["args"]), _ptr(rho_t), _ptr(gamma_t),
        ctypes.c_int(ref["ng"]), ctypes.c_int(rho_t.shape[0]))
    return f_rho, f_gamma


def _nlc_response(mf, ref, opt, C, M1):
    n, o, nao = M1.shape
    nab, w = ref["nab"], ref["w"]
    R = cp.zeros((nao, n * o))
    if "blocks" not in ref:
        ref["blocks"] = _block_cache(_nlc_blocks(mf, opt, ref, C))
    for i0, i1 in _chunks(n, (4 + 4 + 4) * ref["ng"] * 8):
        rho = cp.zeros((i1 - i0, 4, ref["ng"]))
        for ao, idx, Y, p0, p1 in ref["blocks"] or _nlc_blocks(mf, opt, ref, C):
            for j0, j1 in _chunks(i1 - i0, 5 * o * (p1 - p0) * 8):
                rho[j0:j1, :, p0:p1] = _rho1(ao, Y, M1[i0 + j0:i0 + j1][:, :, idx], False)
        gamma_t = 2 * _dot(nab, rho[:, 1:4], axis=1)
        f_rho, f_gamma = _nlc_kernel(ref, cp.ascontiguousarray(rho[:, 0]), cp.ascontiguousarray(gamma_t))
        h = rho                                            # overwritten: (f_rho/2, 2 f_gamma terms) w
        h[:, 1:4] *= ref["f_gamma"]
        h[:, 1:4] += f_gamma[:, None] * nab
        h[:, 1:4] *= 2
        h[:, 0] = .5 * f_rho
        h *= w
        for ao, idx, Y, p0, p1 in ref["blocks"] or _nlc_blocks(mf, opt, ref, C):
            for j0, j1 in _chunks(i1 - i0, 5 * o * (p1 - p0) * 8):
                _add_vocc(R[:, (i0 + j0) * o:(i0 + j1) * o], ao, idx, Y, h[j0:j1, :, p0:p1])
    return R


def gen_vind(hobj, mo_coeff, mo_occ, nlc_fp32=False):
    mf, mol = hobj.base, hobj.mol
    ni = mf._numint
    mo_coeff, mo_occ = cp.asarray(mo_coeff), cp.asarray(mo_occ)
    nao, nmo = mo_coeff.shape
    occ = mo_coeff[:, mo_occ > 0]
    o = occ.shape[1]
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    ref = {}

    def fx(mo1):
        mo1 = cp.asarray(mo1).reshape(-1, nmo, o)
        n = mo1.shape[0]
        m1 = cp.matmul(mo_coeff, mo1)                      # (n, nao, o), original AO order
        if not ref:
            ref["xc"] = _xc_reference(mf, mol, mo_coeff, mo_occ)
            opt = ref["opt"] = ni.gdftopt
            ref["C"] = opt.sort_orbitals(occ, axis=[0])
            ref["mo"] = opt.sort_orbitals(mo_coeff, axis=[0])
            if mf.do_nlc():
                ref["nlc"] = _nlc_reference(mf, opt, ref["C"])
                ref["nlc"]["fp32"] = nlc_fp32
        opt, C = ref["opt"], ref["C"]
        M1 = cp.ascontiguousarray(opt.sort_orbitals(m1, axis=[1]).transpose(0, 2, 1))
        R = _xc_response(mf, ref["xc"], opt, C, M1)
        if "nlc" in ref:
            R += _nlc_response(mf, ref["nlc"], opt, C, M1)
        v = (ref["mo"].T @ R).reshape(nmo, n, o).transpose(1, 0, 2).reshape(n, nmo * o)
        R = M1 = None
        dms = types.SimpleNamespace(mo1=m1, occ_coeff=occ)  # all the with_k branch reads
        vj, vk = hobj.get_jk_mo(mol, dms, mo_coeff, mo_occ, hermi=1)
        v += vj
        v -= .5 * hyb * vk
        if omega > 1e-10:
            vk = hobj.get_jk_mo(mol, dms, mo_coeff, mo_occ, 1, with_j=False, omega=omega)[1]
            v -= .5 * (alpha - hyb) * vk
        return v

    return fx


# ---------------------------------------------------------------- H1 and the explicit terms
# a_c = (ao, dx ao, dy ao, dz ao), Y_c = C^T a_c, and H is the pointwise 4x4 matrix
# H00 = w0, H0x = Hx0 = wx, Hxx = w4/2.
# F C = sum_c a_c (H Y)_c^T; its derivative with respect to nucleus A has three parts: a_c, H and Y.
# An AO moving with its atom gives -d(ao)/dr; a grid block moving with its atom gives +d(ao)/dr.
_DAO = np.array([[1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]])   # rows of d(a_c)/dr_d in ao(deriv>=2)
_D2AO = np.array([[4, 10, 11, 12], [5, 11, 13, 14], [6, 12, 14, 15],       # xx xy xz
                  [7, 13, 16, 17], [8, 14, 17, 18], [9, 15, 18, 19]])      # yy yz zz, ao(deriv=3)
_SYM = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])


def _atom_grids(hobj, grids, mo_coeff, mo_occ):
    """Grids with one atom per block (needed for the grid response), built as in the library."""
    grids = grids.copy()
    grids.build(sort_grids_of_each_atom=True)
    ni = numint.NumInt()
    ni.gdftopt = None
    ni.build(hobj.mol, grids.coords)
    opt = ni.gdftopt
    mol = opt._sorted_mol
    mo = opt.sort_orbitals(mo_coeff, axis=[0])
    return types.SimpleNamespace(
        ni=ni, opt=opt, mol=mol, grids=grids, natm=mol.natm, mo=mo, C=mo[:, mo_occ > 0],
        atom_of_ao=np.repeat(mol._bas[:, ATOM_OF], np.diff(mol.ao_loc)))


def _atom_blocks(s, mask, deriv):
    """Screened grid blocks; AOs reordered by atom, rows off[A]:off[A+1] belong to atom A."""
    f1 = p1 = 0
    for ao, idx, weight, _ in s.ni.block_loop(s.mol, s.grids, s.mol.nao, deriv=deriv,
                                              strict_grid_order=True):
        f0, f1 = f1, f1 + weight.size
        m = mask[f0:f1]
        weight = weight[m]
        p0, p1 = p1, p1 + weight.size
        if ao.shape[1] == 0 or weight.size == 0:
            continue
        ih = cp.asnumpy(idx)
        atoms = s.atom_of_ao[ih]
        perm = np.argsort(atoms, kind="stable")
        yield types.SimpleNamespace(
            ao=cp.ascontiguousarray(ao[:, cp.asarray(perm)][:, :, m]), idx=cp.asarray(ih[perm]),
            atoms=atoms[perm], off=np.searchsorted(atoms[perm], np.arange(s.natm + 1)),
            w=weight, m=m, f0=f0, f1=f1, p0=p0, p1=p1, atom=int(s.grids.atm_idx[f0]))


def _orbitals_d1(b, C):
    """Y (4,o,g) and y (natm,10,o,g), signs and grid motion included: dY/dR_Ad = y[A, _DAO[d]]."""
    y = cp.zeros((len(b.off) - 1, 10, C.shape[1], b.w.size))
    Cb = C[b.idx]
    for A, (i, j) in enumerate(zip(b.off[:-1], b.off[1:])):
        if j > i:
            y[A] = cp.matmul(Cb[i:j].T, b.ao[:10, i:j])
    total = y.sum(axis=0)
    y *= -1
    y[b.atom] += total
    return total[:4], y


def _directions(y):
    """dY in batches of atoms: (slice of directions, (n,4,o,g))."""
    natm, _, o, g = y.shape
    dao = cp.asarray(_DAO)
    for a0, a1 in _chunks(natm, 3 * 12 * o * g * 8):       # 4 each for dY, d(H Y) and temporaries
        yield slice(3 * a0, 3 * a1), y[a0:a1][:, dao].reshape(3 * (a1 - a0), 4, o, g)


def _rho_d1(Y, T, tau):
    """First derivatives of rho, grad rho, tau for every direction, (n, 4 or 5, g)."""
    out = cp.empty((T.shape[0], 5 if tau else 4, T.shape[-1]))
    out[:, 0] = 4 * _dot(Y[0], T[:, 0], axis=1)
    if tau:
        out[:, 4] = 0
    for c in (1, 2, 3):
        out[:, c] = 4 * (_dot(Y[c], T[:, 0], axis=1) + _dot(Y[0], T[:, c], axis=1))
        if tau:
            out[:, 4] += 2 * _dot(Y[c], T[:, c], axis=1)
    return out


def _h_dot(w, X):
    """(H X)_c, c = 0..3; w: 4 or 5 broadcastable weights, X: 4 arrays (...,o,g)."""
    out = [w[0] * X[0]]
    for c in (1, 2, 3):
        out[0] += w[c] * X[c]
        z = w[c] * X[0]
        if len(w) == 5:
            z += .5 * w[4] * X[c]
        out.append(z)
    return out


def _h1_block(R, K, b, Y, y, wv, dH):
    """Contribution of one grid block to H1 C_occ.

    wv: (4 or 5, g), potential times weight; dH: its derivatives (3 natm, 4 or 5, g).
    R: (nao, 3 natm o).  K: (nao, 3 o), derivative of a_c only; the part of each AO's own atom is
    subtracted by _h1_finish.
    """
    o, g = Y.shape[1:]
    for sl, T in _directions(y):
        Z = [p + q for p, q in zip(_h_dot([dH[sl, c, None] for c in range(dH.shape[1])], Y),
                                   _h_dot(list(wv), [T[:, c] for c in range(4)]))]
        G = b.ao[0] @ Z[0].reshape(-1, g).T
        for c in (1, 2, 3):
            G += b.ao[c] @ Z[c].reshape(-1, g).T
        cupyx.scatter_add(R[:, sl.start * o:sl.stop * o], b.idx, G)
    HY = _h_dot(list(wv), Y)
    G = sum(cp.matmul(b.ao[cp.asarray(_DAO[:, c])], HY[c].T) for c in range(4))   # (3, nao_sub, o)
    G = G.transpose(1, 0, 2).reshape(-1, 3 * o)
    cupyx.scatter_add(K, b.idx, G)
    cupyx.scatter_add(R[:, 3 * b.atom * o:3 * (b.atom + 1) * o], b.idx, G)


def _h1_finish(s, R, K):
    """Subtract the motion of every AO with its atom, project onto the MOs: (natm, 3, nmo, nocc)."""
    nao, o = s.C.shape
    R = R.reshape(nao, s.natm, 3 * o)
    R[cp.arange(nao), cp.asarray(s.atom_of_ao)] -= K
    F = s.mo.T @ R.reshape(nao, -1)
    return F.reshape(-1, s.natm, 3, o).transpose(1, 2, 0, 3)


def _atom_pairs(M):
    """(3 natm, 3 natm) -> the library layout (natm, natm, 3, 3)."""
    natm = M.shape[0] // 3
    return M.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)


def _d2_orbitals(d2e, b, C, Y, y, wv):
    """Second-order terms at fixed potential, as rks_hess.contract_d2rho_dAdB_sparse.

    sum_g wv.(rho, grad rho, tau) = 2 sum Y^T H Y, so the second derivative is
    4 sum [dY_A^T H dY_B + (H Y).d2Y_AB].
    For one AO, d2Y_AB is (δ_GA - δ_MA)(δ_GB - δ_MB) d2(ao): M is its atom, G the atom of the grid.
    """
    natm = y.shape[0]
    M = cp.empty((3 * natm, 3 * natm))
    for sb, Tb in _directions(y):
        HT = _h_dot(list(wv), [Tb[:, c] for c in range(4)])
        whole = sb.stop - sb.start == 3 * natm
        for sa, Ta in [(sb, Tb)] if whole else _directions(y):
            M[sa, sb] = 4 * sum(Ta[:, c].reshape(len(Ta), -1) @ HT[c].reshape(len(Tb), -1).T for c in range(4))
    d2e += _atom_pairs(M)
    HY, Cb = _h_dot(list(wv), Y), C[b.idx]
    per_ao = sum(_dot(b.ao[cp.asarray(_D2AO[:, c])], Cb @ HY[c], axis=2) for c in range(4))   # (6, nao_sub)
    q = cp.zeros((natm, 6))
    cupyx.scatter_add(q, cp.asarray(b.atoms), per_ao.T)
    q = 4 * q[:, cp.asarray(_SYM)]
    i = cp.arange(natm)
    d2e[i, i] += q
    d2e[b.atom, b.atom] += q.sum(axis=0)
    d2e[b.atom] -= q
    d2e[:, b.atom] -= q


def _rho0(Y, tau):
    rho = cp.empty((5 if tau else 4, Y.shape[-1]))
    rho[0] = 2 * _dot(Y[0], Y[0], axis=0)
    for c in (1, 2, 3):
        rho[c] = 4 * _dot(Y[0], Y[c], axis=0)
    if tau:
        rho[4] = sum(_dot(Y[c], Y[c], axis=0) for c in (1, 2, 3))
    return rho


def _xc_d2weight(s, xc, xctype):
    """sum_g d2w/dAdB (energy density); as in the library, no screening by weight."""
    out, g1 = cp.zeros((s.natm, s.natm, 3, 3)), 0
    for ao, idx, weight, _ in s.ni.block_loop(s.mol, s.grids, s.mol.nao, deriv=1, strict_grid_order=True):
        g0, g1 = g1, g1 + weight.size
        if ao.size == 0:
            continue
        rho = _rho0(cp.matmul(s.C[idx].T, ao), xctype == "MGGA")
        exc = s.ni.eval_xc_eff(xc, rho, deriv=0, xctype=xctype, spin=0)[0]
        out += cp.tensordot(rks_hess.get_d2weight_dAdB(s.mol, s.grids, (g0, g1)), exc * rho[0], axes=1)
    return out


def _xc_explicit(hobj, mo_coeff, mo_occ, with_d2e):
    """(H1, explicit terms), as rks_hess._get_vxc_deriv1 and _get_exc_deriv2 with grid_response=True."""
    mf = hobj.base
    s = _atom_grids(hobj, mf.grids if hobj.grids is None else hobj.grids, mo_coeff, mo_occ)
    xctype = s.ni._xc_type(mf.xc)
    tau, n = xctype == "MGGA", 3 * s.natm
    nao, o = s.C.shape
    R, K = cp.zeros((nao, n * o)), cp.zeros((nao, 3 * o))
    d2e = _xc_d2weight(s, mf.xc, xctype) if with_d2e else None
    for b in _atom_blocks(s, cp.abs(s.grids.weights) > 1e-20, 3 if with_d2e else 2):   # library's threshold
        Y, y = _orbitals_d1(b, s.C)
        vxc, fxc = s.ni.eval_xc_eff(mf.xc, _rho0(Y, tau), deriv=2, xctype=xctype, spin=0)[1:3]
        w_t = rks_hess.get_dweight_dA(s.mol, s.grids, (b.f0, b.f1))[:, :, b.m].reshape(n, -1)
        rho_t = cp.concatenate([_rho_d1(Y, T, tau) for _, T in _directions(y)])
        P = cp.einsum("nxg,xyg->nyg", rho_t, fxc * b.w) + w_t[:, None] * vxc       # d(w vxc)
        wv = vxc * b.w
        if with_d2e:
            d2e += _atom_pairs(rho_t.reshape(n, -1) @ P.reshape(n, -1).T
                               + w_t @ cp.einsum("nxg,xg->ng", rho_t, vxc).T)
            _d2_orbitals(d2e, b, s.C, Y, y, wv)
        _h1_block(R, K, b, Y, y, wv, P)
    return _h1_finish(s, R, K), d2e


def _nlc_grid_shift(s, ref, double):
    """(E, U, W) change when grids move with their atoms, and D_B if double; kernels as in the library."""
    xyz, w, r, om, k = ref["args"][:5]
    natm, ng = s.natm, ref["ng"]
    of_grid = cp.ascontiguousarray(s.grids.atm_idx[ref["mask"]])
    off = np.concatenate([[0], np.cumsum(cp.asnumpy(cp.bincount(of_grid, minlength=natm)))])
    tail = [_ptr(xyz), None, _ptr(om), _ptr(k), _ptr(of_grid), None, ctypes.c_int(ng), ctypes.c_int(natm)]
    rw, off_gpu = r * w, cp.asarray(off, dtype=cp.int32)
    tail[1], tail[5] = _ptr(rw), _ptr(off_gpu)

    def diagonal(x):
        for A in range(natm):
            sl = slice(int(off[A]), int(off[A + 1]))
            x[A, ..., sl] = -x[..., sl].sum(axis=0)

    euw = [cp.empty((natm, 3, ng)) for _ in range(3)]
    libgdft.VXC_vv10nlc_hess_eval_EUW_grid_response_offdiagonal(_stream(), *map(_ptr, euw), *tail)
    for x in euw:
        diagonal(x)
    d2 = None
    if double:
        D = cp.empty((natm, 3, 3, ng))
        libgdft.VXC_vv10nlc_hess_eval_D_B_in_double_grid_response_offdiagonal(_stream(), _ptr(D), *tail)
        diagonal(D)
        d2 = cp.stack([cp.tensordot(D[..., int(i):int(j)], rw[int(i):int(j)], axes=1)
                       for i, j in zip(off[:-1], off[1:])])
    return [x.reshape(3 * natm, ng) for x in euw], d2


def _nlc_d2weight(s, ref):
    """sum_g d2w/dAdB rho eps, batched as in the library."""
    natm, mask, ngf = s.natm, ref["mask"], ref["mask"].size
    batch = int(int(get_avail_mem() * 0.5) / ((18 * natm * natm + 3 * natm + 2) * 8))
    if batch < 16:
        raise MemoryError(f"NLC d2weight: available gpu memory = {get_avail_mem()} bytes, natm = {natm}")
    batch = min((batch + 15) // 16 * 16, np.iinfo(np.int32).max // (natm * natm * 9))
    v, out, p1 = ref["args"][2] * ref["eps"], cp.zeros((natm, natm, 3, 3)), 0
    for f0 in range(0, ngf, batch):
        f1 = min(f0 + batch, ngf)
        d2w = rks_hess.get_d2weight_dAdB(s.mol, s.grids, (f0, f1))[..., mask[f0:f1]]
        p0, p1 = p1, p1 + d2w.shape[-1]
        out += cp.tensordot(d2w, v[p0:p1], axes=1)
    return out


def _nlc_explicit(hobj, mo_coeff, mo_occ, dtype, with_d2e):
    """(H1, explicit terms), as rks_hess._get_vnlc_deriv1 and _get_enlc_deriv2 with grid_response=True.

    Treat (rho, gamma, w, grid positions) as functions of the nuclei in
    E = sum_i w_i rho_i (beta + 1/2 sum_j w_j rho_j Phi_ij).  Then
    d2E = sum_i [rho_A d_B(w f_rho) + gamma_A d_B(w f_gamma) + w_A d_B(rho eps)]
          + grid-position terms + second-derivative terms.
    Phi_ij is symmetric, so the transposes the library adds separately are already inside d_B;
    only the grid-position row needs its transpose added.
    """
    mf = hobj.base
    s = _atom_grids(hobj, mf.nlcgrids, mo_coeff, mo_occ)
    ref = _nlc_reference(mf, s.opt, s.C, s.ni, s.grids)
    r, om_r, om_g, k_r = ref["args"][2], ref["args"][10], ref["args"][11], ref["args"][12]
    w, nab, mask, ng, n = ref["w"], ref["nab"], ref["mask"], ref["ng"], 3 * s.natm
    wf_rho, wf_gamma = w * ref["f_rho"], w * ref["f_gamma"]

    wv = cp.concatenate([wf_rho[None], 2 * wf_gamma * nab])
    drho = cp.empty((n, 4, ng))
    d2e = cp.zeros((s.natm, s.natm, 3, 3)) if with_d2e else None
    for b in _atom_blocks(s, mask, 3 if with_d2e else 2):
        Y, y = _orbitals_d1(b, s.C)
        g = slice(b.p0, b.p1)
        for sl, T in _directions(y):
            drho[sl, :, g] = _rho_d1(Y, T, False)
        if with_d2e:
            _d2_orbitals(d2e, b, s.C, Y, y, wv[:, g])

    rho_t = cp.ascontiguousarray(drho[:, 0])
    gamma_t = 2 * _dot(nab, drho[:, 1:4], axis=1)
    w_t = rks_hess.get_dweight_dA(s.mol, s.grids)[:, :, mask].reshape(n, ng)
    e_t, f_rho_t, f_gamma_t = _nlc_pair_response(ref, rho_t, gamma_t, dtype, w_t)
    (E, U, W), D = _nlc_grid_shift(s, ref, with_d2e)
    s_rho, s_gamma = E + (U * k_r + W * om_r) * r, W * om_g * r
    e_t += E
    f_rho_t += s_rho
    f_gamma_t += s_gamma
    P_rho = w_t * ref["f_rho"] + w * f_rho_t               # d(w f_rho)
    P_gamma = w_t * ref["f_gamma"] + w * f_gamma_t         # d(w f_gamma)
    if with_d2e:
        M = rho_t @ P_rho.T + gamma_t @ P_gamma.T + w_t @ (rho_t * ref["eps"] + r * e_t).T
        M += (rho_t @ (w * s_rho).T + gamma_t @ (w * s_gamma).T + w_t @ (r * E).T).T
        dn = drho[:, 1:4]
        M += 2 * (dn * wf_gamma).reshape(n, -1) @ dn.reshape(n, -1).T
        d2e += _atom_pairs(M) + D + _nlc_d2weight(s, ref)

    P = drho                                               # overwritten with d(wv), needed by H1
    P[:, 1:4] *= 2 * wf_gamma
    P[:, 1:4] += 2 * P_gamma[:, None] * nab
    P[:, 0] = P_rho
    nao, o = s.C.shape
    R, K = cp.zeros((nao, n * o)), cp.zeros((nao, 3 * o))
    for b in _atom_blocks(s, mask, 2):
        Y, y = _orbitals_d1(b, s.C)
        _h1_block(R, K, b, Y, y, wv[:, b.p0:b.p1], P[:, :, b.p0:b.p1])
    return _h1_finish(s, R, K), d2e


def _dft_explicit(hobj, mo_coeff, mo_occ, dtype, with_d2e):
    h1, d2e = _xc_explicit(hobj, mo_coeff, mo_occ, with_d2e)
    if hobj.base.do_nlc():
        h1_nlc, d2e_nlc = _nlc_explicit(hobj, mo_coeff, mo_occ, dtype, with_d2e)
        h1 += h1_nlc
        if with_d2e:
            d2e += d2e_nlc
    return h1, d2e


def partial_hess_elec(hobj, shared, dtype, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None,
                      max_memory=4000, verbose=None):
    """df/hessian/rks.py::partial_hess_elec with the XC and VV10 terms replaced."""
    mf = hobj.base
    shared.clear()
    if not hobj.grid_response:
        return type(hobj).partial_hess_elec(hobj, mo_energy, mo_coeff, mo_occ, atmlst, max_memory, verbose)
    key = mo_coeff
    mo_energy = cp.asarray(mf.mo_energy if mo_energy is None else mo_energy)
    mo_occ = cp.asarray(mf.mo_occ if mo_occ is None else mo_occ)
    mo_coeff = cp.asarray(mf.mo_coeff if mo_coeff is None else mo_coeff)
    if mf.with_df.intopt is None:
        mf.with_df.build(build_cderi=False)
    intopt = mf.with_df.intopt
    mf.with_df.reset()                                     # release GPU memory
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=hobj.mol.spin)
    dm0 = mf.make_rdm1(mo_coeff, mo_occ)
    de2 = df_rhf_hess._jk_energy_per_atom(intopt, dm0, 1., hyb, verbose=verbose)
    if abs(omega) > 1e-10 and abs(alpha - hyb) > 1e-10:
        de2 += df_rhf_hess._jk_energy_per_atom(intopt, dm0, 0., alpha - hyb, omega, verbose=verbose)
    mocc = mo_coeff[:, mo_occ > 0]
    de2 += df_rhf_hess._hcore_energy(hobj, dm0, mocc @ (mocc * mo_energy[mo_occ > 0] * 2).T)
    h1, d2e = _dft_explicit(hobj, mo_coeff, mo_occ, dtype, True)
    shared.update(mo_coeff=key, h1=h1)
    return de2 + d2e


def make_h1(hobj, shared, dtype, mo_coeff, mo_occ, chkfile=None, atmlst=None, verbose=None):
    """df/hessian/rks.py::make_h1 with the XC and VV10 terms replaced."""
    mf = hobj.base
    if not hobj.grid_response:
        return type(hobj).make_h1(hobj, mo_coeff, mo_occ, chkfile, atmlst, verbose)
    # hess_elec passes the same mo_coeff object to both; otherwise (h1 alone) compute it here
    h1 = shared.get("h1") if shared.get("mo_coeff") is mo_coeff else None
    shared.clear()
    mo_coeff, mo_occ = cp.asarray(mo_coeff), cp.asarray(mo_occ)
    if mf.with_df.intopt is None:
        mf.with_df.build(build_cderi=False)
    intopt = mf.with_df.intopt
    mf._numint.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=hobj.mol.spin)
    h1mo = df_rhf_hess._get_veff(intopt, mo_coeff, mo_occ, 1., hyb)
    if abs(omega) > 1e-10 and abs(alpha - hyb) > 1e-10:
        h1mo += df_rhf_hess._get_veff(intopt, mo_coeff, mo_occ, 0., alpha - hyb, omega)
    h1mo += rhf_grad.get_grad_hcore(mf.nuc_grad_method())
    return h1mo + (_dft_explicit(hobj, mo_coeff, mo_occ, dtype, False)[0] if h1 is None else h1)


def supported(hobj):
    """RKS + DF + GGA/meta-GGA hybrid + one GPU; everything else keeps the library implementation."""
    from gpu4pyscf.__config__ import num_devices
    from gpu4pyscf.df.hessian import rks as df_rks_hess
    mf = hobj.base
    return (type(hobj) is df_rks_hess.Hessian and num_devices == 1
            and mf._numint.libxc.is_hybrid_xc(mf.xc)
            and mf._numint._xc_type(mf.xc) in ("GGA", "MGGA"))


def install(hobj, nlc_fp32=False):
    """Install gen_vind, partial_hess_elec and make_h1 of this module if supported; True if installed.

    nlc_fp32: FP32 for the VV10 f_t-type pair sums (CPSCF, H1, explicit terms); all else is FP64.
    """
    if not supported(hobj):
        return False
    shared = {}                                            # H1 (XC + VV10) from partial_hess_elec for make_h1
    dtype = np.float32 if nlc_fp32 else np.float64
    hobj.gen_vind = types.MethodType(
        lambda self, mo_coeff, mo_occ: gen_vind(self, mo_coeff, mo_occ, nlc_fp32), hobj)
    hobj.partial_hess_elec = types.MethodType(
        lambda self, *a, **k: partial_hess_elec(self, shared, dtype, *a, **k), hobj)
    hobj.make_h1 = types.MethodType(
        lambda self, *a, **k: make_h1(self, shared, dtype, *a, **k), hobj)
    return True
