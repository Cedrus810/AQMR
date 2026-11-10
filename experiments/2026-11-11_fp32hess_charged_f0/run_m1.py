"""M1 driver: fp32hess recovery route on wave1 charged configs.

Design: FP32HESS_CHARGED_LABEL_ROUTE_2026-11-11.md (AQMR root).  This script
does the two F0/M1 steps the design defines:

  --smoke   one undistplaced gradient call on a wave1 config, compared against
            the wave1 gold EnGrad at the SAME geometry (F0 item 2: PySCF
            wb97m_v(+vv10) vs ORCA wB97M-V; or ORCA-track self-check).
            Prints the delta; the human judges (no auto gate).

  default   full M1 on one config: coloring + holdout directions -> double-
            sided gradient probes -> fp32hess recover -> holdout residuals ->
            comparison vs the gold NumFreq Hessian (already on disk, zero new
            reference QM) -> npz + manifest export.

Discipline: compute nodes only (no login-node runs); production environments
run-only; this script performs no installations and touches no git.

Usage (compute node):
  PYTHONPATH=src python experiments/2026-11-11_fp32hess_charged_f0/run_m1.py \
      --id acetaldehyde_opt_01 --backend pyscf --smoke
  PYTHONPATH=src python experiments/2026-11-11_fp32hess_charged_f0/run_m1.py \
      --id acetaldehyde_opt_01 --backend pyscf
ORCA track (181 example):
  ORCA_CMD=/home/ruigengji/ORCA611/orca CCM_ORCA_NPROCS=36 \
  PYTHONPATH=src python experiments/2026-11-11_fp32hess_charged_f0/run_m1.py \
      --id acetaldehyde_opt_01 --backend orca --smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from aqmr.backends import GPU4PySCFBackend, OrcaEnGradBackend, PySCFBackend
from aqmr.config import PrecisionMode
from aqmr.directions import coloring_directions, random_directions
from aqmr.orca import EH_BOHR2_TO_EV_A2, read_engrad, read_hess
from aqmr.recovery import FP32HessRecovery, holdout_validation
from aqmr.response import ResponseDriver
from aqmr.systems import Geometry, MoleculeSpec

DEFAULT_WAVE1 = "/home/ruigengji/CC-MACE/experiments/2026-11-10_multistate_labels"
NEG_THRESH_EV_A2 = -1e-6   # HIP convention for negative-mode counting


# ---------------------------------------------------------------------------
# config location


def find_config(root: Path, config_id: str) -> dict:
    """Locate one wave1 config: manifest entry + gold .hess (+ .engrad)."""
    entry, manifest_file = None, None
    for mf in sorted((root / "manifests").glob("*.json")):
        for e in json.loads(mf.read_text()):
            if e.get("id") == config_id:
                entry, manifest_file = e, mf.name
                break
        if entry:
            break
    if entry is None:
        raise SystemExit(
            f"config id {config_id!r} not found under {root}/manifests; "
            f"try --list")
    hess_path = None
    for cand in (root / "out" / f"nf_{config_id}.hess",
                 root / "qm" / f"nf_{config_id}.hess",
                 root / "qm" / f"{config_id}.hess"):
        if cand.exists():
            hess_path = cand
            break
    if hess_path is None:
        raise SystemExit(f"no gold NumFreq hessian for {config_id!r}")
    engrad_path = None
    for cand in (root / "out" / f"wb_{config_id}.engrad",
                 root / "out" / f"nf_{config_id}.engrad",
                 root / "qm" / f"wb_{config_id}.engrad",
                 root / "qm" / f"nf_{config_id}.engrad"):
        if cand.exists():
            engrad_path = cand
            break
    disp_xyz = root / "disp_geoms" / f"{config_id}.xyz"
    return {"entry": entry, "manifest_file": manifest_file,
            "hess_path": hess_path, "engrad_path": engrad_path,
            "disp_xyz": disp_xyz if disp_xyz.exists() else None}


def load_config(root: Path, config_id: str) -> dict:
    info = find_config(root, config_id)
    rec = read_hess(info["hess_path"])
    geom = rec.geometry                      # exact geometry of the gold H
    entry = info["entry"]
    spec = MoleculeSpec(name=entry["system"], family=entry.get("family", "?"),
                        formula=geom.formula(), role="candidate",
                        charge=int(entry["charge"]),
                        spin=int(entry["mult"]) - 1)   # PySCF convention: 2S
    match = None
    if info["disp_xyz"] is not None:
        lines = info["disp_xyz"].read_text().splitlines()
        n = int(lines[0].split()[0])
        xyz = np.array([[float(v) for v in l.split()[1:4]]
                        for l in lines[2:2 + n]])
        if list(geom.atoms) == [l.split()[0] for l in lines[2:2 + n]]:
            match = float(np.abs(geom.coords_ang - xyz).max())
    info.update({"hess_record": rec, "geometry": geom, "spec": spec,
                 "geom_match_max_A": match})
    return info


# ---------------------------------------------------------------------------
# backend / mode


def build_backend(args, run_dir: Path):
    if args.backend == "pyscf":
        return PySCFBackend(method="wb97m_v", basis="def2-tzvpd",
                            dispersion=None, nlc="vv10")
    if args.backend == "gpu4pyscf":
        return GPU4PySCFBackend(method="wb97m_v", basis="def2-tzvpd",
                                dispersion=None, nlc="vv10")
    if args.backend == "orca":
        return OrcaEnGradBackend(
            nprocs=args.nprocs, maxcore=args.maxcore,
            use_moread=args.moread, orca_cmd=args.orca_cmd,
            workdir=run_dir / "orca_calls")
    raise SystemExit(f"unknown backend {args.backend!r}")


def build_mode(args) -> PrecisionMode:
    return PrecisionMode(
        label="wb97mv_tzvpd_p0",
        conv_tol=args.conv_tol,
        conv_tol_grad=args.conv_tol_grad,
        cold_start=True,
        grid_level=args.grid_level,
        grid_response=True,
        notes=("fp32hess charged route p0: C1-anchored (cold start kills "
               "warm-start FD bias; grid_response on; conv_tol_grad set "
               "explicitly). Protocol identity: PySCF grid != ORCA DEFGRID2, "
               "paired validation decides (route doc §4.1/§4.2)."),
    )


# ---------------------------------------------------------------------------
# metrics


def h_metrics(H_a: np.ndarray, H_b: np.ndarray) -> dict:
    d = H_a - H_b
    ev_a = np.linalg.eigvalsh(H_a)
    ev_b = np.linalg.eigvalsh(H_b)
    return {
        "mad_eh_bohr2": float(np.abs(d).mean()),
        "max_eh_bohr2": float(np.abs(d).max()),
        "mad_eV_A2": float(np.abs(d).mean() * EH_BOHR2_TO_EV_A2),
        "max_eV_A2": float(np.abs(d).max() * EH_BOHR2_TO_EV_A2),
        "eig_min_eV_A2": {"a": float(ev_a.min() * EH_BOHR2_TO_EV_A2),
                          "b": float(ev_b.min() * EH_BOHR2_TO_EV_A2)},
        "n_negative": {"a": int((ev_a * EH_BOHR2_TO_EV_A2 < NEG_THRESH_EV_A2).sum()),
                       "b": int((ev_b * EH_BOHR2_TO_EV_A2 < NEG_THRESH_EV_A2).sum())},
    }


def rot_generator_residuals(H: np.ndarray, geom: Geometry,
                            g0_flat: np.ndarray) -> list[float]:
    """Free diagnostic (route doc §4.3): H·(Ω R) = Ω·g for an isolated,
    rotation-invariant potential.  Uses RAW generators (bridge plan §3.2:
    never apply single-axis identities to SVD-mixed rigid bases)."""
    R = geom.coords_bohr
    n = len(R)
    res = []
    for k in range(3):
        W = np.zeros((3, 3))
        W[(k + 1) % 3, (k + 2) % 3] = 1.0
        W[(k + 2) % 3, (k + 1) % 3] = -1.0
        u = (R @ W.T).ravel()
        target = (g0_flat.reshape(n, 3) @ W.T).ravel()
        res.append(float(np.linalg.norm(H @ u - target)))
    return res


# ---------------------------------------------------------------------------
# modes


def run_smoke(args, run_dir: Path) -> None:
    cfg = load_config(Path(args.wave1_root), args.id)
    backend = build_backend(args, run_dir)
    backend.prepare(cfg["spec"], cfg["geometry"])
    mode = build_mode(args)
    t0 = time.perf_counter()
    res = backend.undisturbed(mode)
    wall = time.perf_counter() - t0
    gold_g = read_engrad(cfg["engrad_path"]).gradient
    d = res.gradient - gold_g
    rel = float(np.linalg.norm(d) / np.linalg.norm(gold_g))
    print(f"== SMOKE {args.id}  backend={backend.name} ==")
    print(f" atoms={len(cfg['geometry'].atoms)} charge={cfg['spec'].charge} "
          f"mult={cfg['spec'].spin + 1} wall={wall:.1f}s")
    print(f" max|dg| = {np.abs(d).max():.3e} Eh/bohr  "
          f"({np.abs(d).max() * 27.211386245988 / 0.529177210903:.3e} eV/A)")
    print(f" rms|dg| = {np.sqrt((d * d).mean()):.3e} Eh/bohr   ||dg||/||g|| = {rel:.3e}")
    print(f" applied knobs: {res.meta.get('applied', 'n/a (orca: fixed protocol)')}")
    if "skipped" in res.meta:
        print(f" skipped knobs: {res.meta['skipped']}")
    print(f" state: converged={res.state.converged} E={res.state.energy} "
          f"s2={res.state.s2}")
    print(" human judgement call: gradient-level agreement is necessary (not "
          "sufficient) for the PySCF protocol to enter paired validation.")
    (run_dir / "smoke.json").write_text(json.dumps({
        "config_id": args.id, "backend": backend.name, "wall_s": wall,
        "max_dg_eh_bohr": float(np.abs(d).max()),
        "rms_dg_eh_bohr": float(np.sqrt((d * d).mean())),
        "rel_norm": rel, "state": {"energy": res.state.energy,
                                   "s2": res.state.s2,
                                   "meta": res.meta},
    }, indent=1, default=str))


def run_probe(args, run_dir: Path) -> None:
    cfg = load_config(Path(args.wave1_root), args.id)
    geom, spec = cfg["geometry"], cfg["spec"]
    H_gold = cfg["hess_record"].h_eh_bohr2
    backend = build_backend(args, run_dir)
    backend.prepare(spec, geom)
    mode = build_mode(args)

    dirs_fit = coloring_directions(geom, args.r_c)
    dirs_hold = random_directions(geom.n_dof, args.n_holdout, args.seed)
    driver = ResponseDriver(backend, log_path=run_dir / "calls.jsonl")

    print(f"== M1 {args.id}  backend={backend.name}  "
          f"atoms={len(geom.atoms)} charge={spec.charge} mult={spec.spin + 1}")
    print(f" coloring probes={len(dirs_fit)} (r_c={args.r_c} A) + "
          f"holdout={args.n_holdout} -> {2 * (len(dirs_fit) + args.n_holdout) + 1} "
          f"gradient calls planned")

    t0 = time.perf_counter()
    resps_fit = [driver.response(d.vec, args.h, mode, "double", "probe")
                 for d in dirs_fit]
    resps_hold = [driver.response(d.vec, args.h, mode, "double", "holdout")
                  for d in dirs_hold]
    g0 = driver.g0(mode, phase="diagnostic")
    wall = time.perf_counter() - t0

    probes_fit = [(d.vec, r.y) for d, r in zip(dirs_fit, resps_fit)]
    probes_hold = [(d.vec, r.y) for d, r in zip(dirs_hold, resps_hold)]
    rec = FP32HessRecovery(r_c_ang=args.r_c, k=args.k).fit(probes_fit, geom)
    H_rec = rec.H
    hold = holdout_validation(H_rec, probes_hold)

    comp = h_metrics(H_rec, H_gold)
    rot_rec = rot_generator_residuals(H_rec, geom, g0.gradient)
    rot_gold = rot_generator_residuals(H_gold, geom, g0.gradient)
    n_calls = sum(1 for _ in open(run_dir / "calls.jsonl"))

    print(f" wall={wall:.1f}s  gradient calls={n_calls}")
    print(f" holdout residuals: max={hold['max']:.3e} mean={hold['mean']:.3e} "
          f"Eh/bohr^2 (m={hold['n']})")
    print(f" rec vs gold H: MAD={comp['mad_eh_bohr2']:.3e} "
          f"({comp['mad_eV_A2']:.4f} eV/A^2)  "
          f"max={comp['max_eh_bohr2']:.3e} ({comp['max_eV_A2']:.4f})")
    print(f" eig_min: rec {comp['eig_min_eV_A2']['a']:.2f} vs gold "
          f"{comp['eig_min_eV_A2']['b']:.2f} eV/A^2;  n_neg rec/gold = "
          f"{comp['n_negative']['a']}/{comp['n_negative']['b']}")
    print(f" rotation identity ||H(OR)-Og||: rec max={max(rot_rec):.3e} "
          f"gold max={max(rot_gold):.3e} Eh/bohr  "
          f"(gold value also calibrates the identity's own floor)")

    manifest = {
        "schema_version": "1.0",
        "route": "fp32hess-charged-m1",
        "config_id": args.id,
        "system": cfg["entry"]["system"],
        "family": cfg["entry"].get("family"),
        "kind": cfg["entry"].get("kind"),
        "parent": cfg["entry"].get("parent"),
        "charge": spec.charge, "mult": spec.spin + 1,
        "geometry_source": str(cfg["hess_path"]),
        "geometry_match_max_A": cfg["geom_match_max_A"],
        "gold_files": {"hess": str(cfg["hess_path"]),
                       "engrad": str(cfg["engrad_path"])},
        "protocol": {
            "backend": backend.name,
            "mode": mode.to_dict(),
            "h_bohr": args.h, "sided": "double",
            "r_c_ang": args.r_c, "k_lowrank": args.k,
            "n_colors": len(dirs_fit), "n_probes_fit": len(probes_fit),
            "n_holdout": len(probes_hold), "seed": args.seed,
            "backend_unverified": list(backend.unverified),
        },
        "cost": {"wall_s": wall, "n_gradient_calls": n_calls,
                 "mean_response_wall_s": float(np.mean(
                     [r.wall_s for r in resps_fit + resps_hold]))},
        "fp32hess_info": rec.info,
        "holdout": hold,
        "comparison_vs_gold": comp,
        "rotation_identity_eh_bohr": {"rec": rot_rec, "gold": rot_gold},
        "units": {"H": "Eh/bohr^2 (npz *_eh) and eV/A^2 (npz *_eV)",
                  "gradients": "Eh/bohr", "displacements": "bohr"},
        "unverified_notes": [
            "PySCF grid identity != ORCA DEFGRID2: paired validation (F1) decides",
            "recovery accuracy on charged systems never measured before this run",
        ],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    np.savez(run_dir / "label.npz",
             H_rec_eh=H_rec, H_gold_eh=H_gold,
             H_rec_eV=H_rec * EH_BOHR2_TO_EV_A2,
             H_gold_eV=H_gold * EH_BOHR2_TO_EV_A2,
             U_fit=dirs_fit.matrix(),
             Y_fit=np.array([r.y for r in resps_fit]).T,
             U_hold=dirs_hold.matrix(),
             Y_hold=np.array([r.y for r in resps_hold]).T,
             g0=g0.gradient)
    print(f" exported: {run_dir}/{{label.npz, manifest.json, calls.jsonl}}")


def list_configs(args) -> None:
    root = Path(args.wave1_root)
    done = {p.name[3:-5] for p in (root / "out").glob("nf_*.hess")}
    per_system: dict[str, list] = {}
    for mf in sorted((root / "manifests").glob("*.json")):
        for e in json.loads(mf.read_text()):
            per_system.setdefault(e["system"], []).append(e)
    total = sum(len(v) for v in per_system.values())
    print(f"{len(done)} gold displaced Hessians on disk; "
          f"{total} configs in manifests, {len(per_system)} systems")
    for sysname in sorted(per_system):
        ids = [e["id"] for e in per_system[sysname]]
        n_done = sum(1 for i in ids if i in done)
        chg = per_system[sysname][0]["charge"]
        mlt = per_system[sysname][0]["mult"]
        print(f"  {sysname:24s} Q={chg:+d} M={mlt}  {n_done}/{len(ids)} labeled")


# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wave1-root", default=DEFAULT_WAVE1)
    ap.add_argument("--id", help="wave1 config id, e.g. acetaldehyde_opt_01")
    ap.add_argument("--backend", default="pyscf",
                    choices=["pyscf", "gpu4pyscf", "orca"])
    ap.add_argument("--smoke", action="store_true",
                    help="single undistplaced gradient vs gold EnGrad, then stop")
    ap.add_argument("--list", action="store_true",
                    help="list wave1 systems/configs and gold coverage")
    ap.add_argument("--h", type=float, default=0.005, help="FD step, bohr")
    ap.add_argument("--r-c", type=float, default=4.0, help="coloring cutoff, A")
    ap.add_argument("--k", type=int, default=0, help="low-rank correction rank")
    ap.add_argument("--n-holdout", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conv-tol", type=float, default=1e-12)
    ap.add_argument("--conv-tol-grad", type=float, default=1e-8)
    ap.add_argument("--grid-level", type=int, default=4)
    ap.add_argument("--moread", action="store_true",
                    help="ORCA track: reuse previous .gbw as SCF guess")
    ap.add_argument("--orca-cmd", default=None)
    ap.add_argument("--nprocs", type=int, default=None)
    ap.add_argument("--maxcore", type=int, default=None)
    ap.add_argument("--out-root", default=str(HERE))
    args = ap.parse_args()

    if args.list:
        list_configs(args)
        return
    if not args.id:
        ap.error("--id required (or --list)")
    run_dir = Path(args.out_root) / f"m1_{args.id}_{args.backend}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        run_smoke(args, run_dir)
    else:
        run_probe(args, run_dir)


if __name__ == "__main__":
    main()
