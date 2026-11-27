"""Run harness: manifest, output directories, CLI.

Output layout (design doc v0.2 section 10):

    runs/aqmr-<stage>-<family>-<sys>-<date>-<seed>/
        manifest.json    versions, hardware, spec, thresholds
        calls.jsonl      one record per gradient call
        actions.jsonl    controller decision log
        report.json      graded output (spectra, cost, holdout, claims)
        cost.json        cost ledger summary
        H.npy            recovered Hessian

``--dry-run`` builds everything and writes manifest + spec only, with ZERO
gradient calls — safe to execute on the login node.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import socket
import sys
from pathlib import Path

import numpy as np

from .config import Budget, DiagnosticsThresholds, RunSpec, load_runspec
from .controller import AqmrLoop
from .directions import DirectionSet, breathing, cartesian_directions, \
    coloring_directions, random_directions, rigid_directions, \
    subspace_directions
from .metrics import CostLedger
from .recovery import (FP32HessRecovery, FullCartesianRecovery,
                       PriorLSRecovery)
from .response import ResponseDriver
from .systems import REGISTRY, load_system

REPO = Path(__file__).resolve().parents[2]


def new_run_dir(root: str | Path, stage: str, family: str, system: str,
                seed: int) -> Path:
    date = _dt.date.today().strftime("%Y%m%d")
    d = Path(root) / f"aqmr-{stage}-{family}-{system}-{date}-{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _versions() -> dict:
    import scipy
    v = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
    }
    try:
        import pyscf
        v["pyscf"] = pyscf.__version__
    except Exception:
        v["pyscf"] = None
    try:
        import gpu4pyscf
        v["gpu4pyscf"] = getattr(gpu4pyscf, "__version__", "unknown")
    except Exception:
        v["gpu4pyscf"] = None
    try:
        from .systems import load_fp32hess
        load_fp32hess()
        v["fp32hess"] = "importable"
    except Exception:
        v["fp32hess"] = None
    return v


def write_manifest(run_dir: Path, spec: RunSpec, backend_name: str,
                   unverified: tuple[str, ...]) -> None:
    man = {
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "spec": spec.to_dict(),
        "backend": backend_name,
        "backend_unverified": list(unverified),
        "versions": _versions(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(man, indent=2))


def make_backend(spec: RunSpec):
    if spec.backend == "synthetic":
        raise ValueError(
            "synthetic backend is test-only; build it in tests directly")
    if spec.backend == "replay":
        from .backends import ReplayBackend
        return ReplayBackend(spec.replay_log)
    if spec.backend == "pyscf":
        from .backends import PySCFBackend
        return PySCFBackend(spec.method, spec.basis, spec.dispersion)
    if spec.backend == "gpu4pyscf":
        from .backends import GPU4PySCFBackend
        return GPU4PySCFBackend(spec.method, spec.basis, spec.dispersion)
    if spec.backend == "wb97mv":
        from .backends import PyscfWb97mvBackend
        return PyscfWb97mvBackend(basis=spec.basis)
    raise ValueError(f"unknown backend {spec.backend!r}")


def make_recovery(spec: RunSpec, n_dof: int):
    if spec.recovery == "full_cartesian":
        return FullCartesianRecovery()
    if spec.recovery == "prior_ls":
        return PriorLSRecovery()
    if spec.recovery == "fp32hess":
        return FP32HessRecovery(spec.r_c_ang, spec.k_lowrank)
    raise ValueError(f"unknown recovery {spec.recovery!r}")


def initial_directions(spec: RunSpec, geometry, n_dof: int) -> DirectionSet:
    if spec.initial_set == "cartesian":
        ds = cartesian_directions(n_dof)   # full 3N basis (conventional
        return ds                           # double-sided Hessian baseline)
    ds = rigid_directions(geometry)      # rigid: never computed; free probes
    if spec.initial_set == "coloring":
        if spec.r_c_ang is None:
            raise ValueError("initial_set='coloring' needs r_c_ang")
        for d in coloring_directions(geometry, spec.r_c_ang):
            ds.add(d)
        return ds
    if spec.initial_set != "default":
        raise ValueError(f"unknown initial_set {spec.initial_set!r}")
    ds.add(breathing(geometry))
    if spec.cheap_hessian:
        Hc = np.load(spec.cheap_hessian)
        ds2 = subspace_directions(Hc, geometry, spec.k_subspace)
        for d in ds2:
            ds.add(d)
    rds = random_directions(n_dof, spec.n_random, spec.seed)
    for d in rds:
        ds.add(d)
    return ds


def reserve_directions(spec: RunSpec, n_dof: int) -> DirectionSet:
    return random_directions(n_dof, spec.n_reserve, spec.seed + 20_000)


def holdout_directions(spec: RunSpec, n_dof: int) -> DirectionSet:
    return random_directions(n_dof, spec.n_holdout, spec.seed + 10_000)


def target_basis(spec: RunSpec, geometry) -> np.ndarray | None:
    if not spec.cheap_hessian:
        return None
    Hc = np.load(spec.cheap_hessian)
    sub = subspace_directions(Hc, geometry, spec.k_subspace)
    # Cartesian mode directions are not mutually orthogonal; the overlap
    # test in the controller needs an orthonormal basis of their span
    Q, _ = np.linalg.qr(sub.matrix())
    return Q


def run(spec: RunSpec, out_root: str | Path | None = None,
        dry_run: bool = False) -> Path:
    mol, geometry = load_system(spec.system)
    run_dir = new_run_dir(out_root or spec.out_root, spec.stage, mol.family,
                          spec.system, spec.seed)
    # constructing a backend does not import pyscf or touch the GPU
    backend = make_backend(spec)
    write_manifest(run_dir, spec, backend.name, backend.unverified)
    if dry_run:
        (run_dir / "DRY_RUN.txt").write_text(
            "dry run: zero gradient calls; manifest only\n")
        return run_dir

    backend.prepare(mol, geometry)
    ledger = CostLedger()
    driver = ResponseDriver(backend, run_dir / "calls.jsonl", ledger)
    initial = initial_directions(spec, geometry, geometry.n_dof)
    loop = AqmrLoop(
        driver=driver,
        recovery=make_recovery(spec, geometry.n_dof),
        geometry=geometry,
        spec_masses=geometry.masses,
        initial=initial,
        holdout=holdout_directions(spec, geometry.n_dof),
        budget=spec.budget,
        thresholds=spec.thresholds,
        target_basis=target_basis(spec, geometry),
        initial_h=spec.initial_h,
        holdout_h=spec.holdout_h,
        working_mode=spec.working_mode,
        ref_mode=spec.ref_mode,
        symmetry_number=mol.symmetry_number,
        reserve=reserve_directions(spec, geometry.n_dof),
        static=spec.static,
        # exact Cartesian assembly accepts canonical axes only
        free_probes=(None if spec.recovery == "full_cartesian"
                     else initial.by_kind("rigid")),
    )
    report = loop.run()
    loop.dump(report, run_dir)
    ledger.dump(run_dir / "cost.json")
    return run_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="aqmr-run")
    ap.add_argument("--spec", required=True, help="run spec TOML "
                    "(template: data/runspecs/example_b1_c8.toml)")
    ap.add_argument("--dry-run", action="store_true",
                    help="write manifest only, zero gradient calls "
                    "(login-node safe)")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--list-systems", action="store_true")
    args = ap.parse_args(argv)

    if args.list_systems:
        for name, m in REGISTRY.items():
            src = m.xyz or m.builder or "(MISSING)"
            print(f"{name:24s} {m.family:10s} {m.role:10s} {src}")
        return 0

    spec = load_runspec(args.spec)
    if args.seed is not None:
        spec.seed = args.seed
    out = run(spec, out_root=args.out_root, dry_run=args.dry_run)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
