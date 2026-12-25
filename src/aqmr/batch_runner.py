"""Batch Hessian labelling CLI (P0--P2).

Example config: data/runspecs/batch_native_example.toml.  ``--dry-run`` parses
identities and writes a plan only; it never imports a QM backend or computes.
"""
from __future__ import annotations

import argparse
import json
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np

from .batch_budget import BatchLedger, Budget, BudgetExceeded, Resources
from .batch_capabilities import admit
from .batch_executor import BatchExecutor, NativePool
from .batch_native import NativeHessianBackend, import_orca_reference
from .batch_planner import IncompleteHessian, assemble_fd, plan_fd_frame, rigid_system
from .batch_quality import QualityRules, quality_report
from .batch_schema import (Frame, HessianRecord, Protocol, Reference,
                           array_digest, atomic_write_json, digest, read_json)
from .batch_store import BatchStore, StoreError
from .r2scan_adapter import R2scanEnergyAdapter
from .state_evidence import ElectronicStateEvidence, StateRules, state_sequence_report


def load_frames(path: str | Path) -> list[Frame]:
    frames = []
    for line_no, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            frames.append(Frame.from_mapping(json.loads(line), angstrom=True))
        except Exception as exc:
            raise ValueError(f"{path}:{line_no}: invalid frame: {exc}") from exc
    if not frames:
        raise ValueError("frame input is empty")
    return frames


def load_config(path: str | Path) -> dict:
    with Path(path).open("rb") as fh:
        cfg = tomllib.load(fh)
    for section in ("protocol", "output"):
        if section not in cfg:
            raise ValueError(f"config missing [{section}]")
    Protocol(cfg["protocol"])  # validate before creating output
    return cfg


def _rules(cfg: dict) -> QualityRules:
    allowed = QualityRules.__dataclass_fields__
    unknown = set(cfg.get("quality", {})) - set(allowed)
    if unknown:
        raise ValueError(f"unknown quality rules: {sorted(unknown)}")
    return QualityRules(**cfg.get("quality", {}))


def _state_rules(cfg: dict) -> StateRules:
    allowed = StateRules.__dataclass_fields__
    unknown = set(cfg.get("state_rules", {})) - set(allowed)
    if unknown:
        raise ValueError(f"unknown state rules: {sorted(unknown)}")
    return StateRules(**cfg.get("state_rules", {}))


def _orca_reference(frame: Frame, protocol: Protocol, cfg: dict) -> dict | None:
    ref = cfg.get("reference")
    if not ref:
        return None
    name = frame.source.get("frame_id", frame.identity)
    def expand(key):
        return str(ref[key]).format(frame_id=name, identity=frame.identity)
    result = import_orca_reference(frame, expand("engrad"), expand("hess"),
                                   protocol, ref.get("out") and expand("out"))
    return {"energy_eh": result.energy_eh, "gradient": result.gradient,
            "H": result.H_raw, "state": result.state,
            "provenance": result.provenance}


def _spectral_view(frame: Frame, H: np.ndarray) -> tuple[np.ndarray | None, list[float]]:
    try:
        from pyscf.data import elements
        from .vib import vib_analysis
        masses = np.asarray(elements.MASSES)[list(frame.Z)]
        nu, _, _ = vib_analysis(0.5 * (H + H.T), frame.R_bohr, masses)
        return np.asarray(nu, float), masses.tolist()
    except Exception:
        return None, []


def _reference_quality(frame: Frame, H: np.ndarray, reference: dict | None,
                       rules: QualityRules) -> dict | None:
    if reference is None:
        return None
    ref_nu, masses = _spectral_view(frame, reference["H"])
    cand_nu, _ = _spectral_view(frame, H)
    return {"H": reference["H"], "energy_eh": reference["energy_eh"],
            "gradient": reference["gradient"], "state": reference["state"],
            "provenance": reference["provenance"], "masses": masses,
            "wavenumbers": None if ref_nu is None else ref_nu.tolist(),
            "wavenumbers_candidate": None if cand_nu is None else cand_nu.tolist()}


def _commit(store: BatchStore, frame: Frame, protocol: Protocol, result: dict,
            quality: dict, cost: dict, parents: list[str], cfg: dict,
            source_rows: list[dict]) -> tuple[str, str]:
    generation = result["generation"]
    rule_id = digest({"quality": quality["rules"], "generation": generation,
                      "quality_rules_version": cfg["output"].get("quality_rules_version", "1")})
    record = HessianRecord(frame.identity, protocol.identity, result["generation"]["path"],
                           generation, result["energy_eh"], result["gradient"],
                           result["H_raw"], quality, cost, sorted(set(parents)))
    extra = {"Z": np.asarray(frame.Z, dtype=np.int64), "R_bohr": frame.R_bohr,
             "E_eh": np.asarray(result["energy_eh"]),
             "F_eh_bohr": -np.asarray(result["gradient"]).reshape(-1, 3)}
    store.commit_hessian(record, result["H_sym"], extra)
    key = store.label_key(cfg["output"]["dataset_version"], frame.identity,
                          protocol.identity, rule_id)
    status = "committed" if quality["passed"] else "quarantined"
    store.commit_label(key, cfg["output"]["dataset_version"], frame.identity,
                       record.identity, rule_id, status=status, source_rows=source_rows)
    return key, status


def _find_reference(store: BatchStore, frame: Frame, protocol: Protocol) -> tuple[Reference, dict, np.ndarray] | None:
    for rid, rec in store.index.get("references", {}).items():
        summary = rec.get("summary", {})
        if (summary.get("frame_id") == frame.identity
                and summary.get("protocol_id") == protocol.identity
                and summary.get("replicate_id", "main") == "main"
                and store.get_reference(rid) is not None
                and store.path("references", rid, "reference.npz").exists()):
            ref = Reference(frame.identity, protocol.identity, summary,
                            rec["density_path"], rec["density_sha256"])
            return ref, rec, np.load(rec["density_path"])
    return None


def run_batch(config_path: str | Path, *, dry_run: bool = False,
              native_backend=None, point_solver=None, reference_solver=None,
              shard: tuple[int, int] | None = None) -> dict:
    pools: list[NativePool] = []
    try:
        return _run_batch(config_path, dry_run=dry_run, native_backend=native_backend,
                          point_solver=point_solver, reference_solver=reference_solver,
                          pools=pools, shard=shard)
    finally:
        for pool in pools:
            pool.close()


def _run_batch(config_path: str | Path, *, dry_run: bool, native_backend, point_solver,
               reference_solver, pools: list, shard: tuple[int, int] | None) -> dict:
    cfg = load_config(config_path)
    frames = load_frames(cfg["input"]["frames_jsonl"])
    protocol = Protocol(cfg["protocol"])
    output = Path(cfg["output"]["root"])
    if shard is not None:
        # One node per shard, each with its own store: large frames are dealt out in turn.
        index, count = shard
        if not 0 <= index < count:
            raise ValueError("shard must be I/N with 0 <= I < N")
        frames = sorted(frames, key=lambda f: -f.n_atoms)[index::count]
        output = output / f"shard_{index}of{count}"
    output.mkdir(parents=True, exist_ok=True)
    store = BatchStore(output / "store")
    resources = Resources(**cfg.get("resources", {}))
    budget = Budget(**cfg.get("budget", {}))
    ledger = BatchLedger(output / "ledger.json", budget)
    executor = BatchExecutor(store, ledger, resources, solver=point_solver,
                             native_backend=native_backend,
                             reference_solver=reference_solver)
    rules = _rules(cfg)
    path_kind = cfg.get("path", {}).get("kind", "fd")
    if path_kind not in ("native", "fd", "energy_only"):
        raise ValueError("path.kind must be 'native', 'fd' or 'energy_only'")
    if path_kind == "native" and protocol.values["engine"] not in ("gpu4pyscf", "pyscf"):
        raise ValueError("native path requires gpu4pyscf or pyscf")
    if path_kind == "fd" and protocol.values["engine"] not in ("pyscf", "gpu4pyscf", "pyscf_wb97mv"):
        raise ValueError("fd path requires a gradient-capable engine")
    if path_kind == "energy_only" and protocol.values["engine"] != "r2scan_jax":
        raise ValueError("energy_only path currently admits r2scan_jax")
    if protocol.values.get("spin_form", "RKS").upper() == "UKS":
        rules = replace(rules, require_spin_evidence=True)
    admission = admit(protocol.values["engine"], protocol, path_kind,
                      allow_experimental=bool(cfg.get("policy", {}).get("allow_experimental", True)))

    manifest = {"schema": "aqmr-batch-1", "config": cfg, "config_sha256": digest(cfg),
                "protocol_id": protocol.identity, "path": path_kind,
                "admission": admission,
                "resources": resources.to_dict(), "frames": len(frames),
                "dry_run": dry_run}
    atomic_write_json(output / "batch_manifest.json", manifest)
    if dry_run:
        plans = []
        for frame in frames:
            if path_kind in ("native", "energy_only"):
                n_points = 0
            else:
                _, _, rank = rigid_system(frame, np.zeros(frame.n_dof))
                sided = cfg.get("path", {}).get("sided", "double")
                n_stencil = {"double": 2, "single": 1, "double4": 4}[sided]
                n_points = (n_stencil * (frame.n_dof - rank)
                            + 2 * int(cfg.get("path", {}).get("n_holdout", 4)))
            plans.append({"frame_id": frame.source.get("frame_id", frame.identity),
                          "identity": frame.identity, "n_atoms": frame.n_atoms,
                          "planned_point_calls": n_points})
        report = {"status": "planned", "frames": plans, "store": store.summary()}
        atomic_write_json(output / "batch_report.json", report)
        return report

    if path_kind == "native" and native_backend is None:
        # [resources] max_workers > 1: one process per worker, GPUs taken in turn from gpu_ids.
        # [path] warm_start = true: start each SCF from the previous frame of its series.
        warm_start = bool(cfg.get("path", {}).get("warm_start", False))
        if resources.max_workers > 1:
            pool = NativePool(protocol, resources, warm_start)
            pools.append(pool)
            executor.native_backend = pool
            version = cfg["output"]["dataset_version"]
            limit = (None if budget.max_native_calls is None else
                     max(0, budget.max_native_calls - ledger.reserved_native))
            frames = pool.schedule(
                frames, lambda f: store.find_label(version, f.identity, protocol.identity)
                is not None, limit)
        elif warm_start:
            executor.native_backend = NativeHessianBackend(protocol, warm_start=True)

    rows = []
    for frame in frames:
        frame_id = frame.source.get("frame_id", frame.identity)
        store.put_source(frame.identity, frame.source or {"frame_id": frame_id})
        source_rows = store.source_rows(frame.identity)
        existing = (None if path_kind == "energy_only" else
                    store.find_label(cfg["output"]["dataset_version"], frame.identity, protocol.identity))
        if existing is not None:
            store.commit_label(existing["label_id"], existing["dataset_version"],
                               existing["frame_id"], existing["hessian_id"],
                               existing["quality_rules"], status=existing["status"],
                               source_rows=source_rows)
            ledger.record("native" if path_kind == "native" else "gradient", frame_id,
                          existing["label_id"], cached=True, ok=True, wall_s=0.0,
                          detail={"cached_label": existing["status"]})
            rows.append({"frame_id": frame_id, "identity": frame.identity,
                         "status": "cached_" + existing["status"], "label_id": existing["label_id"]})
            continue
        attempt = store.start_attempt("frame", frame.identity, payload={"path": path_kind})
        try:
            if path_kind == "energy_only":
                ledger.reserve("native", 1, frame_id)
                energy = R2scanEnergyAdapter(protocol).compute(frame)
                energy_id = store.commit_energy(frame.identity, protocol.identity,
                                                energy["energy_eh"], energy["state"],
                                                energy["cost"], energy["provenance"])
                ledger.record("native", frame_id, energy_id, cached=False, ok=True,
                              wall_s=energy["cost"]["total_s"], cost=energy["cost"])
                store.finish_attempt(attempt, "energy_committed")
                rows.append({"frame_id": frame_id, "identity": frame.identity,
                             "status": "energy_committed", "energy_id": energy_id})
                continue
            reference = _orca_reference(frame, protocol, cfg)
            if path_kind == "native":
                native = executor.execute_native(frame, protocol)
                result = {"energy_eh": native.energy_eh, "gradient": native.gradient,
                          "H_raw": native.H_raw, "H_sym": 0.5 * (native.H_raw + native.H_raw.T),
                          "generation": {"path": "native", "protocol_id": protocol.identity,
                                         "backend": native.provenance},
                          "directions": []}
                quality = quality_report(frame, native.energy_eh, native.gradient,
                                         native.H_raw, rules, native.state,
                                         reference=_reference_quality(frame, native.H_raw, reference, rules))
                cost = native.cost
                parents = [protocol.identity]
            else:
                cached_ref = _find_reference(store, frame, protocol)
                if cached_ref is None:
                    ref_out = executor.prepare_fd_reference(
                        frame, protocol, output / "reference_work" / frame.identity)
                    density = ref_out["density"]
                    summary = {"frame_id": frame.identity, "protocol_id": protocol.identity,
                               "replicate_id": "main", "energy_eh": ref_out["energy_eh"],
                               "gradient_sha256": array_digest(ref_out["gradient"]),
                               "state": ref_out["state"]}
                    checksum = array_digest(density)
                    provisional = Reference(frame.identity, protocol.identity, summary,
                                            "", checksum)
                    density_path = output / "store" / "references" / provisional.identity / "density.npy"
                    density_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(density_path, density)
                    ref = Reference(frame.identity, protocol.identity, summary,
                                    str(density_path), checksum)
                    store.put_reference(ref.identity, summary, density, density_path,
                                        gradient=ref_out["gradient"])
                    reference_gradient = ref_out["gradient"]
                else:
                    ref, ref_rec, density = cached_ref
                    ref_npz = output / "store" / "references" / ref.identity / "reference.npz"
                    with np.load(ref_npz) as z:
                        reference_gradient = np.asarray(z["gradient"], float)
                pcfg = cfg.get("path", {})
                plan = plan_fd_frame(frame, protocol, ref, float(ref.summary["energy_eh"]),
                                     reference_gradient, h=float(pcfg.get("h_bohr", 0.005)),
                                     holdout_h=float(pcfg.get("holdout_h_bohr", 0.001)),
                                     n_holdout=int(pcfg.get("n_holdout", 4)),
                                     seed=int(pcfg.get("seed", 0)),
                                     sided=pcfg.get("sided", "double"))
                execution = executor.execute_plan(plan)
                if execution["status"] == "budget_exhausted":
                    raise BudgetExceeded(execution["reason"])
                if execution["status"] != "complete":
                    raise IncompleteHessian(json.dumps(execution, sort_keys=True))
                assembled = assemble_fd(plan, store.get_point,
                                        None if reference is None else reference["H"])
                quality = quality_report(frame, plan.reference_energy, reference_gradient,
                                         assembled["H_raw"], rules, ref.summary.get("state", {}),
                                         assembled["directions"] + assembled["holdout"],
                                         _reference_quality(frame, assembled["H_raw"], reference, rules))
                quality["holdout"] = [{k: v.tolist() if isinstance(v, np.ndarray) else v
                                       for k, v in rec.items()} for rec in assembled["holdout"]]
                if protocol.values.get("spin_form", "RKS").upper() == "UKS":
                    ref_state = ElectronicStateEvidence.from_dict(ref.summary["state"])
                    candidates = []
                    for task in plan.tasks:
                        point = store.get_point(task.request)
                        candidates.append((task.request.identity,
                                           ElectronicStateEvidence.from_dict(point.state)))
                    sequence = state_sequence_report(ref_state, candidates, _state_rules(cfg))
                    quality["state_sequence"] = sequence
                    if not sequence["passed"]:
                        quality["passed"] = False
                        quality["status"] = "quarantined"
                        quality["failures"].append("UKS state sequence failed: "
                                                   + ",".join(sequence["failed_points"]))
                result = {**assembled, "energy_eh": plan.reference_energy,
                          "gradient": reference_gradient}
                cost = ledger.summary()["frames"].get(frame_id, {})
                parents = [ref.identity] + [t.request.identity for t in plan.tasks]
            key, status = _commit(store, frame, protocol, result, quality, cost,
                                  parents, cfg, source_rows)
            store.finish_attempt(attempt, status)
            rows.append({"frame_id": frame_id, "identity": frame.identity,
                         "status": status, "label_id": key,
                         "quality_failures": quality["failures"]})
        except BudgetExceeded as exc:
            store.finish_attempt(attempt, "budget_exhausted", str(exc))
            rows.append({"frame_id": frame_id, "identity": frame.identity,
                         "status": "budget_exhausted", "error": str(exc)})
            break
        except Exception as exc:
            store.finish_attempt(attempt, "failed", repr(exc))
            rows.append({"frame_id": frame_id, "identity": frame.identity,
                         "status": "failed", "error": repr(exc)})
    report = {"status": "finished", "frames": rows, "store": store.summary(),
              "cost": ledger.summary()}
    atomic_write_json(output / "batch_report.json", report)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="aqmr-batch")
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shard", metavar="I/N", help="compute only shard I of N (0-based), "
                    "written to <output.root>/shard_IofN")
    args = ap.parse_args(argv)
    shard = tuple(int(x) for x in args.shard.split("/")) if args.shard else None
    if shard is not None and len(shard) != 2:
        ap.error("--shard must be I/N")
    report = run_batch(args.config, dry_run=args.dry_run, shard=shard)
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
