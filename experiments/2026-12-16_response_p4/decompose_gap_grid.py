"""gen_hop vs Hessian.kernel gap: RHF (no grid) and B3LYP at grid levels 3/5/7/9. H2O def2-SVP, no dispersion."""
import numpy as np
from pyscf import gto, dft, scf
from pyscf.hessian import rhf as hrhf

mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
            basis="def2-svp", verbose=0, max_memory=40000)
n = 3 * mol.natm
flat = lambda h: h.transpose(0, 2, 1, 3).reshape(n, n)

def gap(mf, label):
    mf.conv_tol = 1e-12; mf.conv_tol_grad = 1e-8; mf.kernel(); assert mf.converged
    mf.conv_tol_cpscf = 1e-10
    hobj = mf.Hessian()
    Hk = flat(hobj.kernel())
    hop, _ = hrhf.gen_hop(hobj)
    Hg = np.column_stack([hop(e) for e in np.eye(n)])
    d = Hg - Hk
    print(f"{label:22s} rel_l2 {np.linalg.norm(d)/np.linalg.norm(Hk):.2e}  maxabs {np.abs(d).max():.2e}  "
          f"kernel_asym {np.abs(Hk-Hk.T).max():.2e}  genhop_asym {np.abs(Hg-Hg.T).max():.2e}", flush=True)

gap(scf.RHF(mol), "RHF")
for lvl in (3, 5, 7, 9):
    mf = dft.RKS(mol, xc="b3lyp"); mf.grids.level = lvl
    gap(mf, f"B3LYP grid {lvl}")
