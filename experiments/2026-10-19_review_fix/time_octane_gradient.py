"""Smoke: wall time of one octane gradient per mode (B1 cost estimate)."""
import sys, time
import numpy as np
sys.path.insert(0, "src")
from aqmr.backends import PySCFBackend
from aqmr.systems import load_system
spec, geom = load_system("octane")
b = PySCFBackend("b3lyp", "def2-svp", "d3bj")
b.prepare(spec, geom)
v = np.zeros(geom.n_dof); v[0] = 1.0
for mode in ("p_fast", "p_ref"):
    t = time.perf_counter()
    r = b.gradient(v, 5e-3, +1, mode)
    print(f"{mode}: wall {time.perf_counter()-t:.1f} s, scf_iters {r.state.scf_iters}, "
          f"converged {r.ok}, knobs {r.meta['applied']}", flush=True)
