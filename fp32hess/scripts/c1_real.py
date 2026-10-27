"""Stage C1 (DESIGN 2b): O1NumHess end-to-end on real PySCF FP64 gradients + measured gradient noise.

Stages (each resumable; outputs in WORKDIR):
  opt   : geomeTRIC optimization (GAU_TIGHT)                      -> WORKDIR/opt.xyz
  hess  : analytic Hessian at the optimized geometry               -> WORKDIR/ref.h5 (gen_ref.py format)
  noise : finite-difference H u vs analytic H u for random unit u, scanning h and SCF conv_tol;
          plus g(x0) from a cold (minao) guess vs from the converged density   -> WORKDIR/noise.csv
  o1nh  : O1NumHess on real gradients, O1NumHess on the analytic-H oracle (sigma=0, same geometry),
          conventional double-sided FD Hessian on real gradients   -> WORKDIR/o1nh.csv
Real gradients run in a process pool (--nwork workers, 1 OpenMP thread each: PySCF's gradient J/K
derivative driver measured single-threaded here, 9 s for HF/STO-3G C8H18 at 1 and 8 threads).
Every real gradient is cached in WORKDIR/gcache_<tag>.npz (matched by coordinates), so a rerun skips them.

usage: python scripts/c1_real.py <series> <size> <level> WORKDIR [--stages opt,hess,noise,o1nh] [--nwork 16]
       [--conv 1e-6,1e-8,1e-10] [--hs 0.00125,0.0025,0.005,0.01,0.02] [--o1conv 1e-10] [--fd2]
"""
import argparse, csv, multiprocessing, os, signal, socket, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import h5py
import numpy as np
import pyscf
from pyscf import dft, gto, lib, scf
from fp32hess import geom
from fp32hess.metrics import compare
from fp32hess.vib import vib_analysis
import c0_scan  # also puts third_party/ on sys.path
from c0_scan import run_o1nh, Oracle

LEVELS = {"L0": ("hf", "sto-3g"), "L1": ("b3lyp", "def2-svp")}
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


def make_mf(mol, xc, conv_tol, grid_level=None, conv_grad=None):
    mf = scf.RHF(mol) if xc == "hf" else dft.RKS(mol, xc=xc)
    mf.conv_tol = conv_tol
    if conv_grad is not None:
        mf.conv_tol_grad = conv_grad
    if grid_level is not None and xc != "hf":
        mf.grids.level = grid_level
    return mf


def _grad_task(symbols, x, basis, max_memory, xc, conv_tol, grid_level, dm0, conv_grad=None):
    """Runs in a worker process (1 OpenMP thread): one SCF (warm start from dm0) + gradient."""
    t = time.time()
    mol = gto.M(atom=list(zip(symbols, x.reshape(-1, 3))), unit="Bohr", basis=basis, verbose=0, max_memory=max_memory)
    mf = make_mf(mol, xc, conv_tol, grid_level, conv_grad)
    mf.kernel(dm0=dm0)
    g = mf.nuc_grad_method().kernel().reshape(-1)
    return g, bool(mf.converged), time.time() - t


def _worker_init():
    lib.num_threads(1)


POOL = None  # set in main(): process pool shared by all QMGrad instances
NWORK = 1


class QMGrad:
    """Real gradient oracle: same interface as c0_scan.Oracle (grad(x), x0, calls).

    grad() is thread-safe; concurrent callers (O1NumHess threads, grad_many) run in POOL.
    """

    def __init__(self, mol, xc, conv_tol, x0, dm0, cache_path, grid_level=None, conv_grad=None):
        self.symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
        self.basis, self.max_memory = mol.basis, mol.max_memory
        self.xc, self.conv_tol, self.grid_level, self.conv_grad = xc, conv_tol, grid_level, conv_grad
        self.x0, self.dm0, self.cache_path = x0, dm0, cache_path
        self.calls = 0; self.computed = 0; self.t_grad = 0.0; self.not_conv = 0
        self.lock = threading.Lock()
        self.X, self.G = [], []
        if os.path.exists(cache_path):
            d = np.load(cache_path)
            self.X, self.G = list(d["X"]), list(d["G"])

    def _lookup(self, x):
        for xi, gi in zip(self.X, self.G):
            if np.abs(xi - x).max() < 1e-12:
                return gi.copy()
        return None

    def grad(self, x):
        x = np.asarray(x, float)
        with self.lock:
            self.calls += 1
            g = self._lookup(x)
        if g is not None:
            return g
        g, conv, dt = POOL.apply(_grad_task, (self.symbols, x, self.basis, self.max_memory, self.xc,
                                              self.conv_tol, self.grid_level, self.dm0, self.conv_grad))
        with self.lock:
            if not conv:
                self.not_conv += 1
                log(f"  WARN SCF not converged (call {self.calls})")
            self.t_grad += dt; self.computed += 1
            self.X.append(x.copy()); self.G.append(g.copy())
            tmp = self.cache_path + ".part.npz"
            np.savez(tmp, X=np.array(self.X), G=np.array(self.G))
            os.replace(tmp, self.cache_path)
        return g

    def grad_many(self, xs):
        with ThreadPoolExecutor(max_workers=NWORK) as ex:
            return list(ex.map(self.grad, xs))


def build_mol(atoms_or_xyz, basis, max_memory):
    return gto.M(atom=atoms_or_xyz, basis=basis, verbose=0, max_memory=max_memory)


def stage_opt(a, xc, basis, wd):
    path = os.path.join(wd, "opt.xyz")
    if os.path.exists(path):
        log(f"opt: SKIP ({path} exists)"); return
    atoms = c0_build(a.series, a.size)
    mol = build_mol(geom.to_pyscf(atoms), basis, a.max_memory)
    mf = make_mf(mol, xc, 1e-10)
    from pyscf.geomopt.geometric_solver import optimize
    t = time.time()
    cwd = os.getcwd(); os.chdir(wd)
    try:
        mol_eq = optimize(mf, maxsteps=200, convergence_set="GAU_TIGHT")
    finally:
        os.chdir(cwd)
    X = mol_eq.atom_coords(unit="Angstrom")
    with open(path + ".part", "w") as f:
        f.write(f"{mol_eq.natm}\n{xc}/{basis} geomeTRIC GAU_TIGHT t={time.time() - t:.1f}s\n")
        for i in range(mol_eq.natm):
            f.write(f"{mol_eq.atom_symbol(i)} {X[i, 0]:.10f} {X[i, 1]:.10f} {X[i, 2]:.10f}\n")
    os.replace(path + ".part", path)
    log(f"opt: done t={time.time() - t:.1f}s -> {path}")


def c0_build(series, size):
    return geom.diamondoid(float(size)) if series == "diamondoid" else getattr(geom, series)(int(size))


def load_opt_mol(wd, basis, max_memory):
    with open(os.path.join(wd, "opt.xyz")) as f:
        lines = f.read().splitlines()
    return build_mol("\n".join(lines[2:2 + int(lines[0])]), basis, max_memory)


def stage_hess(a, xc, basis, wd):
    path = os.path.join(wd, "ref.h5")
    if os.path.exists(path):
        log(f"hess: SKIP ({path} exists)"); return
    mol = load_opt_mol(wd, basis, a.max_memory)
    mf = make_mf(mol, xc, 1e-10)
    t = time.time(); e = mf.kernel(); t_scf = time.time() - t
    g = mf.nuc_grad_method().kernel()
    t = time.time(); h = mf.Hessian().kernel(); t_hess = time.time() - t
    n = 3 * mol.natm
    H = h.transpose(0, 2, 1, 3).reshape(n, n)
    asym = np.abs(H - H.T).max()
    with h5py.File(path + ".part", "w") as f:
        f["symbols"] = np.array([mol.atom_symbol(i) for i in range(mol.natm)], dtype="S2")
        f["coords_bohr"] = mol.atom_coords()
        f["masses_amu"] = mol.atom_mass_list(isotope_avg=True)
        f["energy"] = e; f["gradient"] = g; f["hessian"] = H
        m = f.create_group("meta")
        for k, v in dict(series=a.series, size=str(a.size), formula=geom_formula(mol), level=a.level, method=xc,
                         basis=basis, conv_tol=mf.conv_tol, geometry="optimized GAU_TIGHT",
                         grid_level=getattr(getattr(mf, "grids", None), "level", -1), pyscf=pyscf.__version__,
                         host=socket.gethostname(), omp=os.environ.get("OMP_NUM_THREADS", ""),
                         t_scf=t_scf, t_hess=t_hess, asym_max=asym).items():
            m.attrs[k] = v
    os.replace(path + ".part", path)
    log(f"hess: E={e:.10f} max|g|={np.abs(g).max():.2e} t_hess={t_hess:.1f}s asym={asym:.1e} -> {path}")


def geom_formula(mol):
    from collections import Counter
    c = Counter(mol.atom_symbol(i) for i in range(mol.natm))
    return "".join(f"{s}{c[s]}" for s in sorted(c, key=lambda s: (s != "C", s)))


def load_ref(wd):
    with h5py.File(os.path.join(wd, "ref.h5"), "r") as f:
        H = f["hessian"][()]; X = f["coords_bohr"][()]; m = f["masses_amu"][()]
        g = f["gradient"][()].reshape(-1)
        sym = [s.decode() for s in f["symbols"][()]]
    return 0.5 * (H + H.T), X, m, g, sym


def converged_dm(mol, xc, conv_tol, grid_level=None, conv_grad=None):
    mf = make_mf(mol, xc, conv_tol, grid_level, conv_grad)
    mf.kernel()
    return mf.make_rdm1(), mf


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path + ".part", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    os.replace(path + ".part", path)


def stage_noise(a, xc, basis, wd):
    H, X, m, g_ref, _ = load_ref(wd)
    mol = load_opt_mol(wd, basis, a.max_memory)
    x0 = mol.atom_coords().reshape(-1)
    n = len(x0)
    rng = np.random.default_rng(3)
    U = rng.standard_normal((n, a.ndir)); U /= np.linalg.norm(U, axis=0)
    rows = []
    for ct in [float(s) for s in a.conv.split(",")]:
        for gl in ([None] if xc == "hf" else [int(s) for s in a.grids.split(",")]):
            tag = f"noise_ct{ct:.0e}" + ("" if gl is None else f"_g{gl}") \
                + ("" if a.conv_grad is None else f"_cg{a.conv_grad:.0e}")
            dm0, mf0 = converged_dm(mol, xc, ct, gl, a.conv_grad)
            orc = QMGrad(mol, xc, ct, x0, dm0, os.path.join(wd, f"gcache_{tag}.npz"), gl, a.conv_grad)
            hs = [float(s) for s in a.hs.split(",")]
            xs = [x0] + [x0 + sgn * h * U[:, j] for h in hs for j in range(a.ndir) for sgn in (1, -1)]
            G = dict(zip(range(len(xs)), orc.grad_many(xs)))
            g0 = G[0]
            # cold start (minao guess) at x0: direct measure of SCF-convergence scatter in the gradient
            g_cold = POOL.apply(_grad_task, (orc.symbols, x0, basis, a.max_memory, xc, ct, gl, None, a.conv_grad))[0]
            rms_cw = np.sqrt(np.mean((g_cold - g0) ** 2))
            rows.append(dict(kind="g0_cold_vs_warm", conv_tol=ct, conv_grad=a.conv_grad, grid=gl, h=np.nan, dir=-1,
                             rms=rms_cw, maxabs=np.abs(g_cold - g0).max(), sigma_est=rms_cw / np.sqrt(2)))
            for ih, h in enumerate(hs):
                for j in range(a.ndir):
                    u = U[:, j]
                    k = 1 + 2 * (ih * a.ndir + j)
                    y = (G[k] - G[k + 1]) / (2 * h)
                    e = y - H @ u
                    rms = np.sqrt(np.mean(e ** 2))
                    # if e were pure noise: rms = sigma_g / (sqrt(2) h)
                    rows.append(dict(kind="fd_Hu", conv_tol=ct, conv_grad=a.conv_grad, grid=gl, h=h, dir=j, rms=rms,
                                     maxabs=np.abs(e).max(),
                                     rel=np.linalg.norm(e) / np.linalg.norm(H @ u), sigma_est=rms * np.sqrt(2) * h))
                r = [x for x in rows if x["kind"] == "fd_Hu" and x["conv_tol"] == ct and x["grid"] == gl and x["h"] == h]
                log(f"noise {tag} h={h:.5f} rms|FD-Hu|={np.mean([x['rms'] for x in r]):.2e} "
                    f"sigma_est={np.mean([x['sigma_est'] for x in r]):.1e}")
            log(f"noise {tag}: cold-vs-warm rms|dg|={rms_cw:.1e} "
                f"grads computed={orc.computed} t_grad/call={orc.t_grad / max(orc.computed, 1):.1f}s")
            write_csv(os.path.join(wd, "noise.csv"), rows)


def stage_o1nh(a, xc, basis, wd):
    H, X, m, g_ref, sym = load_ref(wd)
    from O1NumHess_QC.constants import periodic_table
    Z = np.array([periodic_table.index(s) for s in sym])
    mol = load_opt_mol(wd, basis, a.max_memory)
    x0 = mol.atom_coords().reshape(-1)
    n = len(x0)
    ref_vib = vib_analysis(H, X, m)
    rows, kept = [], []

    def add(method, grads, Hr, vs="analytic", Href=H, rvib=ref_vib, **extra):
        c = compare(Href, Hr, X, m, ref_vib=rvib)
        rows.append(dict(method=method, vs=vs, grads=grads, conv_grads=2 * n, **extra, **c))
        if vs == "analytic":
            kept.append((method, grads, Hr, extra))
        log(f"{method:12s} vs {vs:8s} grads={grads:4d} {extra} max|dnu|={c['max_abs_dnu']:7.2f} MAD={c['mad_dnu']:6.3f} "
            f"neg {c['n_neg_ref']}/{c['n_neg_apx']} nu_min ref/apx {c['nu_min_ref']:.1f}/{c['nu_min_apx']:.1f}")
        write_csv(os.path.join(wd, "o1nh.csv"), rows)

    log(f"o1nh: ref nu_min={ref_vib[0][0]:.2f} n_neg={(ref_vib[0] < 0).sum()} n={n}")
    for dmax in [float(s) for s in a.dmaxs.split(",")]:
        orc = Oracle(H, x0, g_ref, 0.0, seed=11)
        Hs, D, _, nimag = run_o1nh(H, X, Z, g_ref, orc, dmax=dmax)
        add("o1nh_sim", orc.calls, Hs, dmax=dmax, conv_tol=np.nan, conv_grad=np.nan, nimag=nimag)
    for ct in [float(s) for s in a.o1conv.split(",")]:
        tag = f"o1_ct{ct:.0e}" + ("" if a.o1conv_grad is None else f"_cg{a.o1conv_grad:.0e}")
        dm0, _ = converged_dm(mol, xc, ct, None, a.o1conv_grad)
        orc = QMGrad(mol, xc, ct, x0, dm0, os.path.join(wd, f"gcache_{tag}.npz"), None, a.o1conv_grad)
        cg = np.nan if a.o1conv_grad is None else a.o1conv_grad
        for dmax in [float(s) for s in a.dmaxs.split(",")]:
            c0 = orc.calls
            Hr, D, _, nimag = run_o1nh(H, X, Z, g_ref, orc, dmax=dmax, total_cores=NWORK)
            add("o1nh_real", orc.calls - c0, Hr, dmax=dmax, conv_tol=ct, conv_grad=cg, nimag=nimag,
                t_grad_per_call=orc.t_grad / max(orc.computed, 1))
            for dl in ([float(v) for v in a.o1deltas.split(",")] if a.o1deltas else []):  # one-sided, smaller step
                c0 = orc.calls
                Hr, D, _, nimag = run_o1nh(H, X, Z, g_ref, orc, dmax=dmax, total_cores=NWORK, delta=dl)
                add("o1nh_real_h", orc.calls - c0, Hr, dmax=dmax, conv_tol=ct, conv_grad=cg, nimag=nimag, delta=dl)
            if a.o1ds:  # every direction double-sided: separates O(h) one-sided truncation from noise
                c0 = orc.calls
                Hr, D, _, nimag = run_o1nh(H, X, Z, g_ref, orc, dmax=dmax, total_cores=NWORK, all_double=True)
                add("o1nh_real_ds", orc.calls - c0, Hr, dmax=dmax, conv_tol=ct, conv_grad=cg, nimag=nimag)
        if a.fd2:
            h = 0.005
            c0 = orc.calls
            E = np.eye(n) * h
            Gp = np.array(orc.grad_many([x0 + E[i] for i in range(n)])).T
            Gm = np.array(orc.grad_many([x0 - E[i] for i in range(n)])).T
            Y = (Gp - Gm) / (2 * h)
            add("fd2_real", orc.calls - c0, 0.5 * (Y + Y.T), dmax=np.nan, conv_tol=ct, conv_grad=cg, nimag=0,
                asym=np.abs(Y - Y.T).max() / np.abs(H).max())
        log(f"o1nh {tag}: computed {orc.computed} new gradients, not converged {orc.not_conv}")
    np.savez(os.path.join(wd, "hessians.npz"), **{f"{k:02d}_{mt}": Hr for k, (mt, _, Hr, _) in enumerate(kept)})
    # Second reference: the conventional FD Hessian from the same gradients. For DFT it removes the
    # gradient/analytic-Hessian inconsistency (neither includes the grid-weight response; FD of such
    # gradients is asymmetric, ~3e-4 for B3LYP/def2-SVP grid 3).
    fd = [k for k in kept if k[0] == "fd2_real"]
    if fd:
        Hf = fd[-1][2]; fvib = vib_analysis(Hf, X, m)
        for mt, gr, Hr, extra in kept:
            if mt != "fd2_real":
                add(mt, gr, Hr, vs="fd2", Href=Hf, rvib=fvib, **extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series"); ap.add_argument("size"); ap.add_argument("level", choices=LEVELS); ap.add_argument("workdir")
    ap.add_argument("--stages", default="opt,hess,noise,o1nh")
    ap.add_argument("--conv", default="1e-6,1e-8,1e-10", help="SCF conv_tol values for the noise scan")
    ap.add_argument("--grids", default="3", help="DFT grid levels for the noise scan (ignored for HF)")
    ap.add_argument("--hs", default="0.00125,0.0025,0.005,0.01,0.02", help="FD steps (Bohr) for the noise scan")
    ap.add_argument("--ndir", type=int, default=3)
    ap.add_argument("--o1conv", default="1e-10", help="SCF conv_tol values for O1NumHess on real gradients")
    ap.add_argument("--conv-grad", type=float, default=None,
                    help="conv_tol_grad for the noise stage (default: PySCF sqrt(conv_tol))")
    ap.add_argument("--o1conv-grad", type=float, default=None,
                    help="conv_tol_grad for the o1nh stage (default: PySCF sqrt(conv_tol))")
    ap.add_argument("--dmaxs", default="1.0")
    ap.add_argument("--o1deltas", default="", help="extra one-sided O1NumHess runs with these steps (Bohr)")
    ap.add_argument("--o1ds", action="store_true", help="also O1NumHess with every direction double-sided")
    ap.add_argument("--fd2", action="store_true", help="also conventional double-sided FD Hessian (2n gradients)")
    ap.add_argument("--max-memory", type=int, default=16000)
    ap.add_argument("--nwork", type=int, default=16, help="gradient worker processes (1 OpenMP thread each)")
    a = ap.parse_args()
    global POOL, NWORK
    NWORK = a.nwork
    # workers must start with 1 BLAS thread: lib.num_threads(1) only sets OpenMP, while OpenBLAS/MKL size their
    # pools from the environment at import (inheriting 24 made 24 workers x 24 threads, 2.5x slower per gradient)
    saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({k: "1" for k in saved})
    POOL = multiprocessing.get_context("spawn").Pool(a.nwork, initializer=_worker_init)
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    # kill by PID of the main process must not orphan the workers
    # os._exit, not sys.exit: SystemExit in the main thread waits on O1NumHess worker threads that block
    # forever in POOL.apply once the pool is terminated (seen 2026-10-25: timeout could not stop the run)
    signal.signal(signal.SIGTERM, lambda *_: (POOL.terminate(), os._exit(143)))
    xc, basis = LEVELS[a.level]
    wd = os.path.abspath(a.workdir); os.makedirs(wd, exist_ok=True)
    log(f"START {a.series} {a.size} {a.level} {xc}/{basis} stages={a.stages} host={socket.gethostname()} "
        f"OMP={os.environ.get('OMP_NUM_THREADS')} lib.num_threads={lib.num_threads()} nwork={a.nwork}")
    for s in a.stages.split(","):
        {"opt": stage_opt, "hess": stage_hess, "noise": stage_noise, "o1nh": stage_o1nh}[s](a, xc, basis, wd)
    POOL.close(); POOL.join()
    log("END")


if __name__ == "__main__":
    main()
