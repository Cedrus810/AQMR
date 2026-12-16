"""P3 shared-reference electronic response and blocked CPSCF.

The context shares the converged reference density, response operator and
explicit second-order derivative tensors across all requested directions.
It deliberately reports the cost of building those tensors: this is not a
zero-Hessian-cost HVP implementation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ColumnEvidence:
    index: int
    residual_abs: float
    residual_rel: float
    rhs_norm: float
    response_norm: float
    converged: bool


@dataclass
class ResponseResult:
    Y: np.ndarray
    columns: list[ColumnEvidence]
    cost: dict
    provenance: dict = field(default_factory=dict)


def _numpy(x):
    return np.asarray(x.get() if hasattr(x, "get") else x)


def build_explicit_hessian(hobj, mo_energy, mo_coeff, mo_occ, atmlst,
                           max_memory: int = 4000):
    """Build explicit second-order terms exactly as Hessian.kernel() does."""
    de2 = np.array(hobj.partial_hess_elec(mo_energy, mo_coeff, mo_occ,
                                          atmlst, max_memory, None), copy=True)
    de2 += hobj.hess_nuc()
    dispersion = False
    if hobj.base.do_disp():
        de2 += hobj.get_dispersion()
        dispersion = True
    return de2, dispersion


class CPSCFResponseContext:
    """One prepared PySCF RKS/UKS response context.

    RKS follows the validated PySCF ``gen_hop`` equations.  UKS uses the same
    structure but remains experimental until its own numerical validation.
    """

    def __init__(self, mf, *, block_width: int = 4, max_cycle: int = 50,
                 level_shift: float = 0.0, tol: float | None = None,
                 grid_response: bool | None = None, max_memory: int = 4000):
        if not mf.converged:
            raise ValueError("response context requires a converged reference SCF")
        if block_width < 1:
            raise ValueError("block_width must be positive")
        self.mf = mf
        self.block_width = int(block_width)
        self.max_cycle = int(max_cycle)
        self.level_shift = float(level_shift)
        self.tol = float(tol if tol is not None else getattr(mf, "conv_tol_cpscf", 1e-9))
        self.max_memory = int(max_memory)
        self.restricted = np.asarray(mf.mo_occ).ndim == 1
        self.operator_calls = 0
        self.prepare_cost = {}
        self.provenance = {"engine": "pyscf", "path": "shared_cpscf",
                           "restricted": self.restricted,
                           "explicit_second_order_built": True,
                           "block_width": self.block_width,
                           "max_cycle": self.max_cycle, "level_shift": self.level_shift,
                           "tol": self.tol,
                           "max_memory": self.max_memory}
        t0 = time.monotonic()
        if self.restricted:
            from pyscf.hessian import rhf as hmod
            from pyscf.scf import cphf
            self.solver = cphf
        else:
            from pyscf.hessian import uhf as hmod
            from pyscf.scf import ucphf
            self.solver = ucphf
        self.hmod = hmod
        self.hobj = mf.Hessian()
        self.hobj.max_cycle = self.max_cycle
        self.hobj.level_shift = self.level_shift
        if grid_response is not None and hasattr(self.hobj, "grid_response"):
            self.hobj.grid_response = bool(grid_response)
        self.provenance["grid_response"] = bool(getattr(self.hobj, "grid_response", False))
        self.mo_energy = mf.mo_energy
        self.mo_coeff = mf.mo_coeff
        self.mo_occ = mf.mo_occ
        atmlst = range(mf.mol.natm)
        self.de2, dispersion = build_explicit_hessian(
            self.hobj, self.mo_energy, self.mo_coeff, self.mo_occ, atmlst,
            max_memory=self.max_memory)
        self.provenance["dispersion_hessian_included"] = dispersion
        t1 = time.monotonic()
        self.h1_cache = self.hobj.make_h1(self.mo_coeff, self.mo_occ, None,
                                          atmlst, None)
        self.s1a = -mf.mol.intor("int1e_ipovlp", comp=3)
        self.aoslices = mf.mol.aoslice_by_atom()
        self.fvind = hmod.gen_vind(mf, self.mo_coeff, self.mo_occ)
        t2 = time.monotonic()
        self.prepare_cost = {"partial_hessian_s": t1 - t0,
                             "h1_and_operator_s": t2 - t1,
                             "total_s": t2 - t0}
        self.provenance["de2_shape"] = list(self.de2.shape)
        if self.restricted:
            mocc = self.mo_coeff[:, self.mo_occ > 0]
            self.mocc, self.nocc, self.nmo = mocc, mocc.shape[1], self.mo_coeff.shape[1]
            self.viridx = self.mo_occ == 0
        else:
            self.mocca = self.mo_coeff[0][:, self.mo_occ[0] > 0]
            self.moccb = self.mo_coeff[1][:, self.mo_occ[1] > 0]
            self.nocca, self.noccb = self.mocca.shape[1], self.moccb.shape[1]
            self.nmoa, self.nmob = self.mo_coeff[0].shape[1], self.mo_coeff[1].shape[1]
            self.viridxa, self.viridxb = self.mo_occ[0] == 0, self.mo_occ[1] == 0

    def _direction_matrices(self, vec: np.ndarray):
        x = np.asarray(vec, float).reshape(-1, 3)
        nao = self.mf.mol.nao
        h1ao = np.zeros((nao, nao)) if self.restricted else (np.zeros((nao, nao)), np.zeros((nao, nao)))
        s1ao = np.zeros((nao, nao))
        for ia in range(self.mf.mol.natm):
            shl0, shl1, p0, p1 = self.aoslices[ia]
            if self.restricted:
                h1ao += np.einsum("x,xij->ij", x[ia], self.h1_cache[ia])
            else:
                h1ao[0] += np.einsum("x,xij->ij", x[ia], self.h1_cache[0][ia])
                h1ao[1] += np.einsum("x,xij->ij", x[ia], self.h1_cache[1][ia])
            s1i = np.zeros((3, nao, nao))
            s1i[:, p0:p1] += self.s1a[:, p0:p1]
            s1i[:, :, p0:p1] += self.s1a[:, p0:p1].transpose(0, 2, 1)
            s1ao += np.einsum("x,xij->ij", x[ia], s1i)
        return h1ao, s1ao

    def rhs(self, V: np.ndarray):
        """Build MO occupied-virtual RHS blocks for Cartesian directions."""
        v = np.asarray(V, float)
        if v.ndim == 1:
            v = v[:, None]
        if v.ndim != 2 or v.shape[0] != 3 * self.mf.mol.natm:
            raise ValueError("V must have shape (3N, n_directions)")
        if self.restricted:
            h1vo, s1vo = [], []
            for j in range(v.shape[1]):
                h1ao, s1ao = self._direction_matrices(v[:, j])
                h1vo.append(self.mo_coeff.T @ h1ao @ self.mocc)
                s1vo.append(self.mo_coeff.T @ s1ao @ self.mocc)
            return np.asarray(h1vo), np.asarray(s1vo)
        h1voa, h1vob, s1voa, s1vob = [], [], [], []
        for j in range(v.shape[1]):
            h1ao, s1ao = self._direction_matrices(v[:, j])
            h1voa.append(self.mo_coeff[0].T @ h1ao[0] @ self.mocca)
            h1vob.append(self.mo_coeff[1].T @ h1ao[1] @ self.moccb)
            s1voa.append(self.mo_coeff[0].T @ s1ao @ self.mocca)
            s1vob.append(self.mo_coeff[1].T @ s1ao @ self.moccb)
        return (np.asarray(h1voa), np.asarray(h1vob)), (np.asarray(s1voa), np.asarray(s1vob))

    def apply(self, X):
        """Apply the shared electronic response operator and count calls."""
        self.operator_calls += 1
        return self.fvind(X)

    def _residual(self, h1vo, s1vo, mo1):
        if self.restricted:
            ax = self.apply(mo1)
            ei = self.mo_energy[self.mo_occ > 0]
            ea = self.mo_energy[self.mo_occ == 0]
            full = h1vo - s1vo * ei
            diagonal = np.zeros_like(full)
            diagonal[:, self.viridx, :] = ea[None, :, None] - ei[None, None, :]
            return full + ax + diagonal * mo1, full
        xa = mo1[0].reshape(mo1[0].shape[0], -1)
        xb = mo1[1].reshape(mo1[1].shape[0], -1)
        ax = self.apply(np.hstack([xa, xb]))
        na = self.nmoa * self.nocca
        axa = ax[:, :na].reshape(mo1[0].shape)
        axb = ax[:, na:].reshape(mo1[1].shape)
        eia = self.mo_energy[0][self.mo_occ[0] > 0]
        eib = self.mo_energy[1][self.mo_occ[1] > 0]
        eaa = self.mo_energy[0][self.mo_occ[0] == 0]
        eab = self.mo_energy[1][self.mo_occ[1] == 0]
        fulla = h1vo[0] - s1vo[0] * eia
        fullb = h1vo[1] - s1vo[1] * eib
        diag_a = np.zeros_like(fulla)
        diag_b = np.zeros_like(fullb)
        diag_a[:, self.viridxa, :] = eaa[None, :, None] - eia[None, None, :]
        diag_b[:, self.viridxb, :] = eab[None, :, None] - eib[None, None, :]
        return (fulla + axa + diag_a * mo1[0],
                fullb + axb + diag_b * mo1[1]), (fulla, fullb)

    def solve(self, h1vo, s1vo):
        mo1, e1 = self.solver.solve(self.apply, self.mo_energy, self.mo_occ,
                                    h1vo, s1vo, max_cycle=self.max_cycle,
                                    tol=self.tol, level_shift=self.level_shift)
        return mo1, e1

    def contract(self, V: np.ndarray, mo1, e1) -> np.ndarray:
        """Contract orbital response and explicit terms into Cartesian HV."""
        v = np.asarray(V, float)
        if v.ndim == 1:
            v = v[:, None]
        natm = self.mf.mol.natm
        out = np.empty_like(v)
        if self.restricted:
            if mo1.ndim != 3:
                raise ValueError("RKS mo1 must have shape (n_directions, nmo, nocc)")
            for k in range(v.shape[1]):
                x = v[:, k].reshape(natm, 3)
                hx = np.einsum("abxy,ax->by", self.de2, x)
                mo1ao = self.mo_coeff @ mo1[k]
                dm1 = mo1ao @ self.mocc.T
                eocc = self.mo_energy[self.mo_occ > 0]
                dme1 = np.einsum("pi,qi,i->pq", mo1ao, self.mocc, eocc)
                dme1 = dme1 + dme1.T + self.mocc @ e1[k].T @ self.mocc.T
                for ja in range(natm):
                    q0, q1 = self.aoslices[ja][2:]
                    hx[ja] += np.einsum("xpq,pq->x", self.h1_cache[ja], dm1) * 4
                    hx[ja] -= np.einsum("xpq,pq->x", self.s1a[:, q0:q1], dme1[q0:q1]) * 2
                    hx[ja] -= np.einsum("xpq,qp->x", self.s1a[:, q0:q1], dme1[:, q0:q1]) * 2
                out[:, k] = hx.ravel()
            return out
        for k in range(v.shape[1]):
            x = v[:, k].reshape(natm, 3)
            hx = np.einsum("abxy,ax->by", self.de2, x)
            mo1aoa = self.mo_coeff[0] @ mo1[0][k]
            mo1aob = self.mo_coeff[1] @ mo1[1][k]
            dm1a = mo1aoa @ self.mocca.T
            dm1b = mo1aob @ self.moccb.T
            eoa = self.mo_energy[0][self.mo_occ[0] > 0]
            eob = self.mo_energy[1][self.mo_occ[1] > 0]
            dme1a = np.einsum("pi,qi,i->pq", mo1aoa, self.mocca, eoa)
            dme1a = dme1a + dme1a.T + self.mocca @ e1[0][k].T @ self.mocca.T
            dme1b = np.einsum("pi,qi,i->pq", mo1aob, self.moccb, eob)
            dme1b = dme1b + dme1b.T + self.moccb @ e1[1][k].T @ self.moccb.T
            dme1 = dme1a + dme1b
            for ja in range(natm):
                q0, q1 = self.aoslices[ja][2:]
                hx[ja] += np.einsum("xpq,pq->x", self.h1_cache[0][ja], dm1a) * 2
                hx[ja] += np.einsum("xpq,pq->x", self.h1_cache[1][ja], dm1b) * 2
                hx[ja] -= np.einsum("xpq,pq->x", self.s1a[:, q0:q1], dme1[q0:q1])
                hx[ja] -= np.einsum("xpq,qp->x", self.s1a[:, q0:q1], dme1[:, q0:q1])
            out[:, k] = hx.ravel()
        return out

    def hvp(self, V: np.ndarray, *, residual_atol: float = 1e-8,
            residual_rtol: float = 1e-6) -> ResponseResult:
        """Compute HV in blocks; each column gets a true virtual-block residual."""
        v = np.asarray(V, float)
        if v.ndim == 1:
            v = v[:, None]
        if v.ndim != 2 or v.shape[0] != 3 * self.mf.mol.natm or not np.isfinite(v).all():
            raise ValueError("V must be a finite (3N, n_directions) array")
        t0 = time.monotonic()
        calls0 = self.operator_calls
        rhs = self.rhs(v)
        t1 = time.monotonic()
        y = np.empty_like(v)
        evidence: list[ColumnEvidence] = []
        solve_s = 0.0
        contract_s = 0.0
        for start in range(0, v.shape[1], self.block_width):
            stop = min(start + self.block_width, v.shape[1])
            if self.restricted:
                h1vo, s1vo = rhs[0][start:stop], rhs[1][start:stop]
            else:
                h1vo = tuple(x[start:stop] for x in rhs[0])
                s1vo = tuple(x[start:stop] for x in rhs[1])
            ts = time.monotonic()
            mo1, e1 = self.solve(h1vo, s1vo)
            solve_s += time.monotonic() - ts
            residual, full = self._residual(h1vo, s1vo, mo1)
            if self.restricted:
                r = residual[:, self.viridx, :]
                b = full[:, self.viridx, :]
                rn = np.linalg.norm(r.reshape(stop - start, -1), axis=1)
                bn = np.linalg.norm(b.reshape(stop - start, -1), axis=1)
            else:
                ra = residual[0][:, self.viridxa, :].reshape(stop - start, -1)
                rb = residual[1][:, self.viridxb, :].reshape(stop - start, -1)
                ba = full[0][:, self.viridxa, :].reshape(stop - start, -1)
                bb = full[1][:, self.viridxb, :].reshape(stop - start, -1)
                rn = np.sqrt(np.sum(ra * ra, axis=1) + np.sum(rb * rb, axis=1))
                bn = np.sqrt(np.sum(ba * ba, axis=1) + np.sum(bb * bb, axis=1))
            ts = time.monotonic()
            y[:, start:stop] = self.contract(v[:, start:stop], mo1, e1)
            contract_s += time.monotonic() - ts
            for j in range(stop - start):
                rel = float(rn[j] / max(bn[j], 1e-30))
                evidence.append(ColumnEvidence(start + j, float(rn[j]), rel, float(bn[j]),
                                               float(np.linalg.norm(y[:, start + j])),
                                               bool(np.isfinite(rn[j]) and
                                                    (rn[j] <= residual_atol or rel <= residual_rtol))))
        cost = {"prepare": dict(self.prepare_cost), "rhs_s": t1 - t0,
                "solve_s": solve_s, "contract_s": contract_s,
                "total_s": time.monotonic() - t0,
                "operator_calls": self.operator_calls - calls0}
        return ResponseResult(y, evidence, cost,
                              {**self.provenance, "residual_atol": residual_atol,
                               "residual_rtol": residual_rtol})

    def full_hessian(self, **kwargs) -> ResponseResult:
        result = self.hvp(np.eye(3 * self.mf.mol.natm), **kwargs)
        result.provenance["constructed_full_hessian"] = True
        return result
