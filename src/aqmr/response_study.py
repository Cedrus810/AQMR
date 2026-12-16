"""P3 response-study harness: shared CPSCF versus native H and FD HVP."""
from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np

from .batch_native import _atom_major_hessian
from .batch_capabilities import admit
from .batch_response import CPSCFResponseContext
from .batch_runner import load_frames
from .batch_schema import Frame, Protocol, atomic_write_json, digest


def build_reference_mf(frame: Frame, protocol: Protocol):
    """Build and converge the PySCF reference used by the response study."""
    p = protocol.values
    if p["engine"] != "pyscf":
        raise NotImplementedError("P3 study currently admits PySCF CPU references only")
    from pyscf import dft, gto
    mol = gto.M(atom=[(z, tuple(r)) for z, r in zip(frame.Z, frame.R_bohr)],
                unit="Bohr", basis=p["basis"], charge=frame.charge,
                spin=frame.multiplicity - 1, verbose=int(p.get("verbose", 0)),
                max_memory=int(p.get("max_memory_mb", 40000)))
    spin = p.get("spin_form", "RKS").upper()
    if spin == "RKS":
        if frame.multiplicity != 1:
            raise ValueError("RKS protocol requires a closed-shell frame")
        mf = dft.RKS(mol, xc=p["method"])
    elif spin == "UKS":
        mf = dft.UKS(mol, xc=p["method"])
    else:
        raise ValueError(f"unknown spin_form {spin!r}")
    if p.get("density_fit") and p.get("cosx"):
        raise ValueError("density_fit and cosx are alternative protocols")
    if p.get("density_fit"):
        mf = mf.density_fit(auxbasis=p.get("auxbasis", "def2-universal-jkfit"))
    if p.get("cosx"):
        mf = mf.COSX(auxbasis=p.get("auxbasis", "def2-universal-jkfit"), pjs=True)
        mf.with_df.grids_level_i = mf.with_df.grids_level_f = int(p.get("sgx_level", 2))
    if p.get("dispersion"):
        mf.disp = p["dispersion"]
    if p.get("nlc"):
        mf.nlc = p["nlc"]
    mf.grids.level = int(p.get("grid_level", 3))
    if p.get("nlc_grid_level") is not None:
        mf.nlcgrids.level = int(p["nlc_grid_level"])
    mf.conv_tol = float(p.get("conv_tol", 1e-10))
    if p.get("conv_tol_grad") is not None:
        mf.conv_tol_grad = float(p["conv_tol_grad"])
    mf.max_cycle = int(p.get("max_cycle", 100))
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("response reference SCF did not converge")
    return mf


def native_hessian(mf, grid_response: bool | None = None,
                   cpscf_tol: float | None = None) -> tuple[np.ndarray, dict]:
    import time
    from .batch_native import _sync
    if cpscf_tol is not None:
        mf.conv_tol_cpscf = float(cpscf_tol)
    hobj = mf.Hessian()
    if grid_response is not None and hasattr(hobj, "grid_response"):
        hobj.grid_response = bool(grid_response)
    _sync()
    t0 = time.monotonic()
    h = _atom_major_hessian(hobj.kernel(), mf.mol.natm)
    _sync()
    return h, {"total_s": time.monotonic() - t0,
               "grid_response": bool(getattr(hobj, "grid_response", False)),
               "cpscf_tol": float(getattr(mf, "conv_tol_cpscf", 1e-8)),
               "cpscf_tol_times_atoms": float(getattr(mf, "conv_tol_cpscf", 1e-8)) * mf.mol.natm,
               "asym_max": float(np.max(np.abs(h - h.T)))}


def fd_hvp(frame: Frame, protocol: Protocol, mf, V: np.ndarray,
           h: float = 0.005) -> tuple[np.ndarray, dict]:
    """Independent same-protocol gradient difference for the study."""
    from .batch_fd import StandardPointSolver
    if protocol.values.get("spin_form", "RKS").upper() != "RKS":
        raise NotImplementedError("FD study comparator is RKS-only")
    solver = StandardPointSolver(protocol.with_values(cold_start=False), frame)
    dm0 = mf.make_rdm1()
    y = np.empty_like(V)
    costs = []
    for j in range(V.shape[1]):
        plus = solver.solve(frame.R_bohr + h * V[:, j].reshape(-1, 3), dm0)
        minus = solver.solve(frame.R_bohr - h * V[:, j].reshape(-1, 3), dm0)
        y[:, j] = (plus["gradient"] - minus["gradient"]) / (2 * h)
        costs.append(plus["cost"]["total_s"] + minus["cost"]["total_s"])
    return y, {"h_bohr": h, "n_gradients": 2 * V.shape[1],
               "total_s": float(np.sum(costs))}


def _metrics(Y: np.ndarray, reference: np.ndarray | None) -> dict:
    if reference is None:
        return {}
    delta = Y - reference
    denom = max(float(np.linalg.norm(reference)), 1e-30)
    return {"maxabs": float(np.max(np.abs(delta))),
            "relative_l2": float(np.linalg.norm(delta) / denom),
            "per_direction_maxabs": np.max(np.abs(delta), axis=0).tolist()}


def _native_tolerances(study: dict) -> list[float | None]:
    if "native_cpscf_tols" in study:
        tolerances = [float(x) for x in study["native_cpscf_tols"]]
    else:
        value = study.get("native_cpscf_tol", study.get("cpscf_tol"))
        tolerances = [None if value is None else float(value)]
    if not tolerances or any(x is not None and x <= 0 for x in tolerances):
        raise ValueError("native CPSCF tolerances must be positive")
    return tolerances


def run_study(config_path: str | Path, *, dry_run: bool = False) -> dict:
    with Path(config_path).open("rb") as fh:
        cfg = tomllib.load(fh)
    frames = load_frames(cfg["input"]["frames_jsonl"])
    protocol = Protocol(cfg["protocol"])
    output = Path(cfg["output"]["root"])
    output.mkdir(parents=True, exist_ok=True)
    study = cfg.get("study", {})
    block_widths = tuple(int(x) for x in study.get("block_widths", (1, 2, 4, 8)))
    if not block_widths or min(block_widths) < 1:
        raise ValueError("block_widths must be positive")
    n_random = int(study.get("n_random", 3))
    seed = int(study.get("seed", 0))
    native_tolerances = _native_tolerances(study)
    manifest = {"schema": "aqmr-response-study-1", "config": cfg,
                "config_sha256": digest(cfg), "protocol_id": protocol.identity,
                "admission": admit(protocol.values["engine"], protocol, "response",
                                   allow_experimental=bool(cfg.get("policy", {}).get("allow_experimental", True))),
                "dry_run": dry_run}
    atomic_write_json(output / "study_manifest.json", manifest)
    if dry_run:
        report = {"status": "planned", "frames": [
            {"frame_id": f.source.get("frame_id", f.identity), "identity": f.identity,
             "n_dof": f.n_dof, "n_random": n_random, "block_widths": list(block_widths),
             "native_cpscf_tols": native_tolerances,
             "max_memory": int(study.get("max_memory", 4000)),
             "compare_native": bool(study.get("compare_native", True)),
             "compare_fd": bool(study.get("compare_fd", False))} for f in frames]}
        atomic_write_json(output / "study_report.json", report)
        return report

    rows = []
    for frame in frames:
        frame_id = frame.source.get("frame_id", frame.identity)
        try:
            mf = build_reference_mf(frame, protocol)
            rng = np.random.default_rng(seed)
            V = rng.standard_normal((frame.n_dof, n_random))
            V /= np.linalg.norm(V, axis=0, keepdims=True)
            native_H = native_cost = fd_Y = fd_cost = None
            native_runs = []
            if study.get("compare_native", True):
                for tol in _native_tolerances(study):
                    h_native, cost_native = native_hessian(
                        mf, study.get("grid_response"), tol)
                    native_runs.append({"tol": tol, "H": h_native,
                                        "cost": cost_native})
                native_H = native_runs[0]["H"]
                native_cost = native_runs[0]["cost"]
            if study.get("compare_fd", False):
                fd_Y, fd_cost = fd_hvp(frame, protocol, mf, V,
                                       float(study.get("fd_h_bohr", 0.005)))
            variants = []
            for width in block_widths:
                context = CPSCFResponseContext(
                    mf, block_width=width, max_cycle=int(study.get("max_cycle", 50)),
                    level_shift=float(study.get("level_shift", 0.0)),
                    tol=study.get("cpscf_tol"), grid_response=study.get("grid_response"),
                    max_memory=int(study.get("max_memory", 4000)))
                result = context.hvp(V, residual_atol=float(study.get("residual_atol", 1e-8)),
                                     residual_rtol=float(study.get("residual_rtol", 1e-6)))
                native_sym = None if native_H is None else 0.5 * (native_H + native_H.T)
                variants.append({"block_width": width, "Y": result.Y.tolist(),
                                 "cost": result.cost, "provenance": result.provenance,
                                 "columns": [c.__dict__ for c in result.columns],
                                 "vs_native": _metrics(result.Y, None if native_H is None else native_H @ V),
                                 "vs_native_sym": _metrics(result.Y, None if native_sym is None else native_sym @ V),
                                 "vs_native_by_tol": {
                                     str(run["tol"]): _metrics(result.Y, run["H"] @ V)
                                     for run in native_runs},
                                 "vs_fd": _metrics(result.Y, fd_Y),
                                 "reciprocity_maxabs": float(np.max(np.abs(V.T @ result.Y - result.Y.T @ V)))})
            rows.append({"frame_id": frame_id, "identity": frame.identity,
                         "status": "finished", "energy_eh": float(mf.e_tot),
                         "native": None if native_H is None else {
                             "cost": native_cost,
                             "tolerances": [{"tol": run["tol"], "cost": run["cost"]}
                                            for run in native_runs]},
                         "fd": None if fd_cost is None else fd_cost,
                         "variants": variants})
        except Exception as exc:
            rows.append({"frame_id": frame_id, "identity": frame.identity,
                         "status": "failed", "error": repr(exc)})
    report = {"status": "finished", "frames": rows}
    atomic_write_json(output / "study_report.json", report)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="aqmr-response-study")
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    report = run_study(args.config, dry_run=args.dry_run)
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
