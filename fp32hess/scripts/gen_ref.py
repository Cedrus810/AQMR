"""Generate a reference analytic Hessian (PySCF CPU) and store it as HDF5.

usage: python scripts/gen_ref.py <series> <size> <level> [--out data/ref]
  series: alkane | polyene (size = n_C) | diamondoid (size = radius in A)
  level : L0 (HF/STO-3G) | L1 (B3LYP/def2-SVP)
Resumable: skips if the output file already holds a 'hessian' dataset.
"""
import argparse, os, socket, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import h5py
import numpy as np
import pyscf
from pyscf import dft, gto, scf
from fp32hess import geom

LEVELS = {"L0": ("hf", "sto-3g"), "L1": ("b3lyp", "def2-svp")}
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


def build(series, size):
    if series == "diamondoid":
        return geom.diamondoid(float(size))
    return getattr(geom, series)(int(size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series"); ap.add_argument("size"); ap.add_argument("level", choices=LEVELS)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "ref"))
    ap.add_argument("--max-memory", type=int, default=16000,
                    help="MB; PySCF default 4000 forces slow direct SCF once the ERI tensor exceeds it")
    a = ap.parse_args()
    atoms = build(a.series, a.size)
    form = geom.check(atoms)[0]
    path = os.path.join(a.out, f"{a.series}_{form}_{a.level}.h5")
    if os.path.exists(path):
        with h5py.File(path, "r") as f:
            if "hessian" in f:
                log(f"SKIP {path} (done)"); return
    xc, basis = LEVELS[a.level]
    mol = gto.M(atom=geom.to_pyscf(atoms), basis=basis, verbose=0, max_memory=a.max_memory)
    log(f"START {form} natm={mol.natm} nao={mol.nao} {xc}/{basis} max_memory={a.max_memory} eri_GB={mol.nao**4/8*8/1e9:.1f} host={socket.gethostname()} OMP={os.environ.get('OMP_NUM_THREADS')}")
    mf = scf.RHF(mol) if xc == "hf" else dft.RKS(mol, xc=xc)
    mf.conv_tol = 1e-10
    t = time.time(); e = mf.kernel(); t_scf = time.time() - t
    if not mf.converged:
        log("SCF NOT CONVERGED -> abort"); sys.exit(2)
    log(f"SCF E={e:.10f} t={t_scf:.1f}s")
    t = time.time(); g = mf.nuc_grad_method().kernel(); t_grad = time.time() - t
    log(f"grad max|g|={np.abs(g).max():.3e} t={t_grad:.1f}s")
    t = time.time(); h = mf.Hessian().kernel(); t_hess = time.time() - t
    n = 3 * mol.natm
    H = h.transpose(0, 2, 1, 3).reshape(n, n)
    asym = np.abs(H - H.T).max()
    log(f"hess t={t_hess:.1f}s asym_max={asym:.2e} |H|max={np.abs(H).max():.3e}")
    tmp = path + ".part"
    with h5py.File(tmp, "w") as f:
        f["symbols"] = np.array([mol.atom_symbol(i) for i in range(mol.natm)], dtype="S2")
        f["coords_bohr"] = mol.atom_coords()
        f["masses_amu"] = mol.atom_mass_list(isotope_avg=True)
        f["energy"] = e; f["gradient"] = g; f["hessian"] = H
        m = f.create_group("meta")
        for k, v in dict(series=a.series, size=str(a.size), formula=form, level=a.level, method=xc, basis=basis,
                         conv_tol=mf.conv_tol, max_memory=a.max_memory, grid_level=getattr(getattr(mf, "grids", None), "level", -1),
                         pyscf=pyscf.__version__, host=socket.gethostname(),
                         omp=os.environ.get("OMP_NUM_THREADS", ""), t_scf=t_scf, t_grad=t_grad, t_hess=t_hess,
                         asym_max=asym).items():
            m.attrs[k] = v
    os.replace(tmp, path)
    log(f"END wrote {path}")


if __name__ == "__main__":
    main()
