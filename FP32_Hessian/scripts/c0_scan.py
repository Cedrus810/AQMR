"""Stage C0 scan (DESIGN 2): Hessian recovery from simulated noisy gradients.

Oracle: grad(x) = g0 + H (x - x0) + N(0, sigma_g^2) per component, fresh noise per call.
Methods (all fed by the same oracle):
  color   : our coloring probes, double-sided differences, local LSQR (+ rank-k)
  random  : our LSQR on random orthonormal probes, double-sided, same budget as o1nh
  o1nh    : O1NumHess + O1NumHess_QC pipeline (Swart H0, vdW distance, TR + breathing,
            single-sided except breathing, imaginary-mode stage), third_party/, unmodified
  o1dir   : our LSQR on the O1NumHess displacement directions/gradients (solver swap)
  o1nh_base: O1NumHess recovering Delta = H - H_base (multi-fidelity), then + H_base   [needs --base]
  o1nh_H0 : O1NumHess with H_base as the model Hessian for direction generation only     [needs --base]
Optional --base also adds base variants of color/random.

usage: python scripts/c0_scan.py OUT.csv TARGET.h5 [--base BASE.h5] [--sigmas 0,1e-6,...]
"""
import argparse, csv, os, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "O1NumHess"))
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "O1NumHess_QC"))
import h5py
import numpy as np
from fp32hess import recover as rc
from fp32hess.metrics import compare
from fp32hess.vib import vib_analysis

H_STEP = 0.005  # Bohr, as in O1NumHess paper and xtb default
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:8.1f}s] {msg}", flush=True)


class Oracle:
    def __init__(self, H, x0, g0, sigma, seed):
        self.H, self.x0, self.g0, self.sigma = H, x0, g0, sigma
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def grad(self, x):
        self.calls += 1
        g = self.g0 + self.H @ (x - self.x0)
        if self.sigma > 0:
            g = g + self.rng.standard_normal(g.shape) * self.sigma
        return g

    def double_sided(self, U):
        Y = np.empty_like(U)
        for j in range(U.shape[1]):
            Y[:, j] = (self.grad(self.x0 + H_STEP * U[:, j]) - self.grad(self.x0 - H_STEP * U[:, j])) / (2 * H_STEP)
        return Y


def run_o1nh(H, X, Z, g0, oracle, dmax=1.0, H_base=None, H0_override=None, total_cores=1, all_double=False, delta=H_STEP):
    """Mirror of O1NumHess_QC.runO1NumHess (transinvar=rotinvar=True) on a simulated oracle.

    H_base: recover Delta = H - H_base from the shifted oracle grad(x) - H_base (x - x0), return H_base + Delta.
    H0_override: model Hessian for direction generation (default: modified Swart).
    total_cores: number of concurrent oracle.grad calls O1NumHess issues (threads; core=1 each).
    all_double: double-sided differences along every direction (paper: only the breathing mode).
    delta: step (Bohr) of the largest displacement component (O1NumHess convention).
    """
    from O1NumHess import O1NumHess
    from O1NumHess_QC.Swart import Swart
    from O1NumHess_QC.constants import vdw_radii
    from O1NumHess_QC.geometry import vecTransRot, symmetricBreathing, rotationGradient
    N = len(Z)
    R = np.linalg.norm(X[:, None] - X[None], axis=2) - vdw_radii[Z][:, None] - vdw_radii[Z][None, :]
    distmat = np.kron(R, np.ones((3, 3)))
    H0 = Swart(X, Z) if H0_override is None else H0_override
    displdir = np.zeros([3 * N, 7])
    displdir[:, 0:6], Ntr = vecTransRot(X)
    displdir[:, Ntr] = symmetricBreathing(X)
    displdir = displdir[:, 0:Ntr + 1]
    g0n = oracle.grad(oracle.x0)  # the unperturbed gradient is one oracle call
    g = np.zeros([3 * N, Ntr])
    g[:, 3:Ntr] = rotationGradient(X, g0n, Ntr - 3)
    x0 = oracle.x0
    if H_base is not None:  # gradients of the Delta problem along the known T/R directions
        g = g - H_base @ displdir[:, :Ntr]
        gf = lambda x, index, core, **kw: oracle.grad(np.asarray(x)) - H_base @ (np.asarray(x) - x0)
    else:
        gf = lambda x, index, core, **kw: oracle.grad(np.asarray(x))
    doublesided = np.zeros(3 * N, dtype=bool); doublesided[Ntr] = True
    if all_double:
        doublesided[Ntr:] = True
    o1 = O1NumHess(x=X.reshape(-1), grad_func=gf)
    with tempfile.TemporaryDirectory(dir=os.getcwd()) as td:
        cwd = os.getcwd(); os.chdir(td)
        try:
            Hn, displdir2, gout = o1.O1NumHess(core=1, total_cores=total_cores, delta=delta, task_name="s1", dmax=dmax,
                                               distmat=distmat, H0=H0, displdir=displdir, g=g, g0=g0n,
                                               doublesided=doublesided)
            Hfull = Hn if H_base is None else H_base + Hn
            eigval, eigvec = np.linalg.eig(Hfull)
            order = np.argsort(eigval.real); eigval, eigvec = eigval.real[order], eigvec.real[:, order]
            nimag = min(int(np.sum(eigval < -1e-8)), 3 * N - displdir2.shape[1])
            if nimag > 0:
                displdir3 = np.hstack((displdir2, eigvec[:, :nimag]))
                Hn, displdir2, gout = o1.O1NumHess(core=1, total_cores=total_cores, delta=delta, task_name="s2", dmax=dmax,
                                                   distmat=distmat, H0=H0, displdir=displdir3, g=gout, g0=g0n,
                                                   doublesided=doublesided)
        finally:
            os.chdir(cwd)
    Hn = 0.5 * (Hn + Hn.T)
    return (Hn if H_base is None else H_base + Hn), displdir2, gout, nimag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("target"); ap.add_argument("--base", default=None)
    ap.add_argument("--sigmas", default="0,1e-7,1e-6,1e-5,1e-4")
    ap.add_argument("--rcs", default="4,5,6")
    ap.add_argument("--ks", default="0,10")
    ap.add_argument("--dmaxs", default="1.0", help="O1NumHess dmax values (Bohr); controls accuracy vs #gradients")
    ap.add_argument("--methods", default="o1nh,o1dir,color,o1nh_base,o1nh_H0",
                    help="subset of o1nh,o1dir,color,random,o1nh_base,o1nh_H0")
    a = ap.parse_args()
    with h5py.File(a.target, "r") as f:
        H = f["hessian"][()]; H = 0.5 * (H + H.T)
        X = f["coords_bohr"][()]; m = f["masses_amu"][()]
        sym = [s.decode() for s in f["symbols"][()]]
        g0 = f["gradient"][()].reshape(-1) if "gradient" in f else np.zeros(H.shape[0])
        meta = dict(f["meta"].attrs)
    Hb = None
    if a.base:
        with h5py.File(a.base, "r") as f:
            Hb = f["hessian"][()]; Hb = 0.5 * (Hb + Hb.T)
            assert np.abs(f["coords_bohr"][()] - X).max() < 1e-6
            base_tag = str(f["meta"].attrs["level"])
    from O1NumHess_QC.constants import periodic_table
    Z = np.array([periodic_table.index(s) for s in sym])
    n = H.shape[0]
    x0 = X.reshape(-1)
    ref_vib = vib_analysis(H, X, m)
    sigmas = [float(s) for s in a.sigmas.split(",")]
    rcs = [float(s) for s in a.rcs.split(",")]
    ks = [int(s) for s in a.ks.split(",")]
    dmaxs = [float(s) for s in a.dmaxs.split(",")]
    rows = []

    def add(method, sigma, grads, Hr, **extra):
        c = compare(H, Hr, X, m, ref_vib=ref_vib)
        rows.append(dict(target=os.path.basename(a.target), formula=meta["formula"], level=meta["level"],
                         natm=len(m), n=n, method=method, base=(base_tag if (Hb is not None and extra.get("use_base")) else "none"),
                         sigma_g=sigma, grads=grads, conv_grads=2 * n, **{k: v for k, v in extra.items() if k != "use_base"}, **c))
        log(f"{method:7s} base={rows[-1]['base']:4s} sigma={sigma:.0e} grads={grads:4d} {extra}  "
            f"max|dnu|={c['max_abs_dnu']:8.2f} MAD={c['mad_dnu']:6.2f} neg {c['n_neg_ref']}/{c['n_neg_apx']}")

    log(f"START {meta['formula']} {meta['level']} n={n} base={a.base} sigmas={sigmas}")
    for sigma in sigmas:
        budget = None
        M = set(a.methods.split(","))
        for dmax in (dmaxs if "o1nh" in M else []):
            orc = Oracle(H, x0, g0, sigma, seed=11)
            Ho, D_o, G_o, nimag = run_o1nh(H, X, Z, g0, orc, dmax=dmax)
            budget = orc.calls
            add("o1nh", sigma, orc.calls, Ho, r_c=np.nan, k=-1, m=D_o.shape[1], nimag=nimag, dmax=dmax)
            for r_c in (rcs if "o1dir" in M else []):  # same directions and gradients, our solver
                for k in ks:
                    Hr, info = rc.recover(X, D_o, G_o, r_c, k=k)
                    add("o1dir", sigma, orc.calls, Hr, r_c=r_c, k=k, m=D_o.shape[1])
        for dmax in (dmaxs if Hb is not None and "o1nh_base" in M else []):
            orc = Oracle(H, x0, g0, sigma, seed=11)
            Hr, D_o, _, nimag = run_o1nh(H, X, Z, g0, orc, dmax=dmax, H_base=Hb)
            add("o1nh_base", sigma, orc.calls, Hr, r_c=np.nan, k=-1, m=D_o.shape[1], nimag=nimag, dmax=dmax, use_base=True)
        for dmax in (dmaxs if Hb is not None and "o1nh_H0" in M else []):
            orc = Oracle(H, x0, g0, sigma, seed=11)
            Hr, D_o, _, nimag = run_o1nh(H, X, Z, g0, orc, dmax=dmax, H0_override=Hb)
            add("o1nh_H0", sigma, orc.calls, Hr, r_c=np.nan, k=-1, m=D_o.shape[1], nimag=nimag, dmax=dmax)
        for use_base in (([False, True] if Hb is not None else [False]) if "color" in M or "random" in M else []):
            Hbase = Hb if use_base else None
            for r_c in (rcs if "color" in M else []):
                U = rc.coloring_probes(X, r_c)
                orc = Oracle(H, x0, g0, sigma, seed=12)
                Y = orc.double_sided(U)
                for k in ks:
                    Hr, info = rc.recover(X, U, Y, r_c, k=k, H_base=Hbase)
                    add("color", sigma, orc.calls, Hr, r_c=r_c, k=k, m=U.shape[1], use_base=use_base)
            if budget is not None and "random" in M:
                mr = max(1, budget // 2)
                U = rc.random_probes(n, mr, seed=5)
                orc = Oracle(H, x0, g0, sigma, seed=13)
                Y = orc.double_sided(U)
                for r_c in rcs:
                    for k in ks:
                        Hr, info = rc.recover(X, U, Y, r_c, k=k, H_base=Hbase)
                        add("random", sigma, orc.calls, Hr, r_c=r_c, k=k, m=mr, use_base=use_base)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    log(f"END wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
