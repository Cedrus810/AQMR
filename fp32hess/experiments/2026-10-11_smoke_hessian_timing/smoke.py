"""Smoke: wall time of analytic RKS Hessian, PySCF CPU vs GPU4PySCF, on small alkanes."""
import sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))
import numpy as np
from fp32hess.geom import alkane, to_pyscf

T0 = time.time()
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time()-T0:7.1f}s] {msg}", flush=True)

n_c, backend = int(sys.argv[1]), sys.argv[2]
xc = sys.argv[3] if len(sys.argv) > 3 else "b3lyp"
basis = os.environ.get("BASIS", "def2-svp")
use_df = len(sys.argv) > 4 and sys.argv[4] == "df"
from pyscf import gto
mol = gto.M(atom=to_pyscf(alkane(n_c)), basis=basis, verbose=0)
log(f"START df={use_df} C{n_c} natm={mol.natm} nao={mol.nao} {xc}/{basis} backend={backend} OMP={os.environ.get('OMP_NUM_THREADS')}")
if backend == "cpu":
    from pyscf import dft, scf
    mf = scf.RHF(mol) if xc == "hf" else dft.RKS(mol, xc=xc)
    if use_df: mf = mf.density_fit()
else:
    from gpu4pyscf import dft
    mf = dft.RKS(mol, xc=xc)
mf.conv_tol = 1e-10
t = time.time(); e = mf.kernel(); log(f"SCF E={e:.10f} conv={mf.converged} t={time.time()-t:.1f}s")
t = time.time(); g = mf.nuc_grad_method().kernel(); log(f"grad |g|max={np.abs(np.asarray(g.get() if hasattr(g,'get') else g)).max():.3e} t={time.time()-t:.1f}s")
t = time.time(); h = mf.Hessian().kernel(); h = np.asarray(h.get() if hasattr(h, "get") else h)
log(f"hess shape={h.shape} t={time.time()-t:.1f}s")
H = h.transpose(0, 2, 1, 3).reshape(3 * mol.natm, 3 * mol.natm)
log(f"asym |H-H^T|max={np.abs(H-H.T).max():.2e}  |H|max={np.abs(H).max():.3e}")
np.save(os.path.join(os.path.dirname(__file__), f"H_C{n_c}_{backend}_{xc}_{basis}{'_df' if use_df else ''}.npy"), H)
log("END")
