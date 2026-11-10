import os, sys, time
sys.path.insert(0, "/home/ruigengji/FP32_Hessian/src")
from pyscf import gto, dft
from fp32hess import geom
T0 = time.time()
def log(m): print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time()-T0:7.1f}s] {m}", flush=True)
for series, size in [("alkane", 8), ("alkane", 16), ("polyene", 16)]:
    mol = gto.M(atom=geom.to_pyscf(getattr(geom, series)(size)), basis="def2-svp", verbose=0, max_memory=16000)
    mf = dft.RKS(mol, xc="b3lyp"); mf.conv_tol = 1e-10
    t = time.time(); mf.kernel(); ts = time.time() - t
    dm = mf.make_rdm1()
    t = time.time(); mf.nuc_grad_method().kernel(); tg = time.time() - t
    # warm-start SCF at a displaced geometry (what a FD driver does)
    x = mol.atom_coords(); x[0, 0] += 0.005
    mf2 = dft.RKS(mol.set_geom_(x, unit="Bohr", inplace=False), xc="b3lyp"); mf2.conv_tol = 1e-10
    t = time.time(); mf2.kernel(dm0=dm); tw = time.time() - t
    log(f"{series} {size} natm={mol.natm} nao={mol.nao} cold SCF {ts:.1f}s ({mf.cycles} cyc) grad {tg:.1f}s warm SCF {tw:.1f}s ({mf2.cycles} cyc)")
