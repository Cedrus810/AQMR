import sys, time, multiprocessing
sys.path.insert(0, "/home/ruigengji/FP32_Hessian/scripts")
import numpy as np
import c1_real as c
if __name__ == "__main__":
    wd = "/home/ruigengji/FP32_Hessian/experiments/2026-10-11_stageC1/alkC8L0"
    mol = c.load_opt_mol(wd, "sto-3g", 16000)
    x = mol.atom_coords().reshape(-1).copy(); x[5] += 0.005
    syms = [mol.atom_symbol(i) for i in range(mol.natm)]
    g_ser = c._grad_task(syms, x, "sto-3g", 16000, "hf", 1e-10, None, None)[0]
    pool = multiprocessing.get_context("spawn").Pool(4, initializer=c._worker_init)
    t = time.time()
    out = pool.starmap(c._grad_task, [(syms, x, "sto-3g", 16000, "hf", 1e-10, None, None)] * 4)
    print(f"4 parallel grads in {time.time()-t:.1f}s; per-task {[round(o[2],1) for o in out]}; max|g_pool-g_serial|={max(np.abs(o[0]-g_ser).max() for o in out):.1e}")
    pool.close(); pool.join()
