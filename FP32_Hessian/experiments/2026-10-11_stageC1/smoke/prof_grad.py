import sys, time
sys.path.insert(0, "/home/ruigengji/FP32_Hessian/scripts"); sys.path.insert(0, "/home/ruigengji/FP32_Hessian/src")
import numpy as np
from pyscf import scf
import c1_real as c
mol = c.load_opt_mol("/home/ruigengji/FP32_Hessian/experiments/2026-10-11_stageC1/alkC8L0", "sto-3g", 16000)
t = time.time(); mf = scf.RHF(mol); mf.conv_tol = 1e-6; mf.kernel(); print("cold scf", time.time() - t, mf.cycles)
dm = mf.make_rdm1(); x = mol.atom_coords().reshape(-1); x[0] += 0.005
t = time.time(); m2 = mol.set_geom_(x.reshape(-1, 3), unit="Bohr", inplace=False); print("set_geom", time.time() - t)
t = time.time(); mf2 = scf.RHF(m2); mf2.conv_tol = 1e-6; mf2.kernel(dm0=dm); print("warm scf", time.time() - t, mf2.cycles)
t = time.time(); g = mf2.nuc_grad_method().kernel(); print("grad", time.time() - t)
