"""Locate the shared-response vs native-H gap on H2O (same protocol as response_study_example)."""
import numpy as np
from pyscf import gto, dft
from pyscf.hessian import rhf as hrhf
from pyscf.scf import cphf

mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
            basis="def2-svp", verbose=0, max_memory=40000)
mf = dft.RKS(mol, xc="b3lyp"); mf.disp = "d3bj"; mf.grids.level = 3
mf.conv_tol = 1e-10; mf.conv_tol_grad = 1e-8; mf.kernel(); assert mf.converged
n = 3 * mol.natm
mf.conv_tol_cpscf = 1e-10

def flat(h):  # (A,B,x,y) -> (3N,3N)
    return h.transpose(0, 2, 1, 3).reshape(n, n)

hobj = mf.Hessian()
H_kernel = flat(hobj.kernel())
disp = flat(hobj.get_dispersion()) if hobj.base.do_disp() else 0
H_hesselec = flat(hrhf.hess_elec(hobj, max_memory=4000) if False else hobj.hess_elec(max_memory=4000)) + flat(hobj.hess_nuc()) + disp
hop, _ = hrhf.gen_hop(hobj)
H_genhop = np.column_stack([hop(e) for e in np.eye(n)]) + disp

# hess_elec with mo1 from tight explicit solve (tol 1e-12)
atm = range(mol.natm)
h1ao = hobj.make_h1(mf.mo_coeff, mf.mo_occ, None, atm)
mo1, e1 = hrhf.solve_mo1(mf, mf.mo_energy, mf.mo_coeff, mf.mo_occ, h1ao, None, atm, 4000)
def r(a, b): return np.linalg.norm(a - b) / np.linalg.norm(b), np.abs(a - b).max()
print("kernel vs hess_elec+nuc+disp   rel %.2e max %.2e" % r(H_hesselec, H_kernel))
print("gen_hop+disp vs kernel         rel %.2e max %.2e" % r(H_genhop, H_kernel))
print("gen_hop asym max %.2e ; kernel asym max %.2e" % (np.abs(H_genhop - H_genhop.T).max(), np.abs(H_kernel - H_kernel.T).max()))
D = H_genhop - H_kernel
np.set_printoptions(precision=2, linewidth=160)
print("diff (gen_hop - kernel) x1e6:\n", D * 1e6)
