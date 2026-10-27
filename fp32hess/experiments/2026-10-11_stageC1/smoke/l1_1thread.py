import sys, time
sys.path.insert(0, "/home/ruigengji/FP32_Hessian/scripts"); sys.path.insert(0, "/home/ruigengji/FP32_Hessian/src")
from pyscf import lib, gto
from fp32hess import geom
import c1_real as c
lib.num_threads(1)
T0 = time.time()
mol = gto.M(atom=geom.to_pyscf(geom.alkane(8)), basis="def2-svp", verbose=0, max_memory=16000)
syms = [mol.atom_symbol(i) for i in range(mol.natm)]
x = mol.atom_coords().reshape(-1)
g, conv, dt = c._grad_task(syms, x, "def2-svp", 16000, "b3lyp", 1e-10, None, None)
print(f"[{time.strftime('%F %T')}] L1 C8H18 cold SCF+grad, 1 thread: {dt:.1f}s conv={conv}")
mf = c.make_mf(mol, "b3lyp", 1e-10); mf.kernel(); dm = mf.make_rdm1()
x2 = x.copy(); x2[0] += 0.005
g, conv, dt = c._grad_task(syms, x2, "def2-svp", 16000, "b3lyp", 1e-10, None, dm)
print(f"[{time.strftime('%F %T')}] L1 C8H18 warm SCF+grad, 1 thread: {dt:.1f}s conv={conv}")
