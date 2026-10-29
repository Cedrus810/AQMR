"""Generate a GFN2-xTB numerical Hessian (level L2, DESIGN 1.2b) and store it in the same HDF5 layout as gen_ref.py.

usage: python scripts/gen_ref_xtb.py <series> <size> [--step 0.005] [--out data/ref] [--work DIR]
Resumable: skips if the output file already holds a 'hessian' dataset.
"""
import argparse, os, resource, socket, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import h5py
import numpy as np
from pyscf import gto
from fp32hess import geom

XTB = "/home/kasuga/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2/otool_xtb"
ACC = 1e-4  # both --acc and $hess sccacc; default sccacc=0.3 gives ~2e-4 relative noise (DESIGN 1.2b)
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


def _big_stack():
    # xtb segfaults in OpenMP regions on large systems with the default 8 MB main-thread stack
    hard = resource.getrlimit(resource.RLIMIT_STACK)[1]
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series"); ap.add_argument("size")
    ap.add_argument("--step", type=float, default=0.005)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "ref"))
    ap.add_argument("--work", default=None, help="xtb scratch dir (default: experiments/xtb_work/<name>)")
    a = ap.parse_args()
    atoms = geom.diamondoid(float(a.size)) if a.series == "diamondoid" else getattr(geom, a.series)(int(a.size))
    form = geom.check(atoms)[0]
    tag = "L2" if a.step == 0.005 else f"L2_step{a.step}"
    path = os.path.join(a.out, f"{a.series}_{form}_{tag}.h5")
    if os.path.exists(path):
        with h5py.File(path, "r") as f:
            if "hessian" in f:
                log(f"SKIP {path} (done)"); return
    work = a.work or os.path.join(os.path.dirname(__file__), "..", "experiments", "xtb_work", f"{a.series}_{form}_{tag}")
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "mol.xyz"), "w") as f:
        f.write(f"{len(atoms)}\n{a.series} {a.size}\n")
        for s, x in atoms:
            f.write(f"{s} {x[0]:.10f} {x[1]:.10f} {x[2]:.10f}\n")
    with open(os.path.join(work, "xc.inp"), "w") as f:
        f.write(f"$hess\n   sccacc={ACC}\n   step={a.step}\n$end\n")
    log(f"START {form} natm={len(atoms)} GFN2-xTB step={a.step} acc={ACC} host={socket.gethostname()} OMP={os.environ.get('OMP_NUM_THREADS')} work={work}")
    t = time.time()
    with open(os.path.join(work, "xtb.log"), "w") as lf:
        rc = subprocess.run([XTB, "mol.xyz", "--gfn", "2", "--hess", "--acc", str(ACC), "--input", "xc.inp"],
                            cwd=work, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=_big_stack).returncode
    t_hess = time.time() - t
    if rc != 0:
        log(f"xtb FAILED rc={rc}, see {work}/xtb.log"); sys.exit(2)
    n = 3 * len(atoms)
    vals = np.array([float(x) for x in open(os.path.join(work, "hessian")).read().split() if not x.startswith("$")])
    H = vals[: n * n].reshape(n, n)
    energy = np.nan
    for line in open(os.path.join(work, "xtb.log")):
        if "TOTAL ENERGY" in line:
            energy = float(line.split()[3])
    log(f"hess t={t_hess:.1f}s E={energy:.10f} |H|max={np.abs(H).max():.3e}")
    mol = gto.M(atom=geom.to_pyscf(atoms), basis="sto-3g", verbose=0)  # only for coordinates/masses
    tmp = path + ".part"
    with h5py.File(tmp, "w") as f:
        f["symbols"] = np.array([s for s, _ in atoms], dtype="S2")
        f["coords_bohr"] = mol.atom_coords()
        f["masses_amu"] = mol.atom_mass_list(isotope_avg=True)
        f["energy"] = energy; f["hessian"] = H
        m = f.create_group("meta")
        for k, v in dict(series=a.series, size=str(a.size), formula=form, level=tag, method="GFN2-xTB", basis="",
                         xtb_acc=ACC, xtb_sccacc=ACC, step=a.step, xtb="6.7.1 (ORCA otool_xtb)",
                         host=socket.gethostname(), omp=os.environ.get("OMP_NUM_THREADS", ""), t_hess=t_hess,
                         asym_max=0.0).items():
            m.attrs[k] = v
    os.replace(tmp, path)
    log(f"END wrote {path}")


if __name__ == "__main__":
    main()
