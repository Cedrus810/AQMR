"""Single-writer, resumable content-addressed store for Hessian labels.

Workers never mutate this store.  The coordinator writes attempt-private
artifacts, verifies checksums, atomically installs them and only then updates
the index snapshot.  A crash can therefore cause recomputation, but not two
valid labels or a partially visible point.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .batch_schema import (SCHEMA_VERSION, HessianRecord, PointRequest,
                           PointResult, atomic_write_bytes, atomic_write_json,
                           array_digest, digest, read_json)


class StoreError(RuntimeError):
    pass


class BatchStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        if self.index_path.exists():
            self.index = read_json(self.index_path)
        else:
            self.index = {"schema": SCHEMA_VERSION, "points": {},
                          "hessians": {}, "labels": {}, "energies": {}, "attempts": [],
                          "sources": {}}
            self._save()
        if self.index.get("schema") != SCHEMA_VERSION:
            raise StoreError(f"unsupported store schema: {self.index.get('schema')}")

    def _save(self) -> None:
        atomic_write_json(self.index_path, self.index)

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def register_source(self, frame_id: str, source: dict) -> None:
        key = digest({"source": source})
        self.index["sources"].setdefault(frame_id, [])
        if key not in self.index["sources"][frame_id]:
            self.index["sources"][frame_id].append(key)
            self._save()

    def source_rows(self, frame_id: str) -> list[dict]:
        rows = []
        for key in self.index["sources"].get(frame_id, []):
            p = self.path("sources", f"{key}.json")
            if p.exists() and digest(read_json(p)) == key:
                rows.append(read_json(p))
        return rows

    def put_source(self, frame_id: str, source: dict) -> None:
        key = digest({"source": source})
        atomic_write_json(self.path("sources", f"{key}.json"), source)
        self.register_source(frame_id, source)

    # -- attempts ------------------------------------------------------------
    def start_attempt(self, kind: str, identity: str, owner: str = "coordinator",
                      payload: dict | None = None) -> str:
        seq = len(self.index["attempts"])
        attempt_id = f"{seq:08d}-{kind}-{identity[:16]}"
        rec = {"attempt_id": attempt_id, "kind": kind, "identity": identity,
               "owner": owner, "pid": os.getpid(), "status": "running",
               "payload": payload or {}}
        self.index["attempts"].append(rec)
        self._save()
        atomic_write_json(self.path("attempts", f"{attempt_id}.json"), rec)
        return attempt_id

    def finish_attempt(self, attempt_id: str, status: str, detail: Any = None) -> None:
        for rec in self.index["attempts"]:
            if rec["attempt_id"] == attempt_id:
                rec["status"] = status
                if detail is not None:
                    rec["detail"] = detail
                self._save()
                atomic_write_json(self.path("attempts", f"{attempt_id}.json"), rec)
                return
        raise StoreError(f"unknown attempt {attempt_id}")

    def recover(self) -> dict:
        """Reconcile interrupted attempts; completed artifacts remain valid."""
        recovered = []
        for rec in self.index["attempts"]:
            if rec["status"] != "running":
                continue
            rec["status"] = "interrupted"
            recovered.append(rec["attempt_id"])
        if recovered:
            self._save()
        return {"interrupted_attempts": recovered,
                "points": len(self.index["points"]),
                "hessians": len(self.index["hessians"]),
                "labels": len(self.index["labels"])}

    # -- reference and point cache ------------------------------------------
    def put_reference(self, reference_id: str, summary: dict, density: np.ndarray,
                      path: str | Path, gradient: np.ndarray | None = None) -> None:
        p = Path(path)
        checksum = array_digest(np.load(p))
        rec = {"reference_id": reference_id, "summary": summary,
               "density_path": str(p), "density_sha256": checksum}
        directory = self.path("references", reference_id)
        atomic_write_json(directory / "reference.json", rec)
        if gradient is not None:
            with (directory / "reference.npz").open("wb") as fh:
                np.savez(fh, gradient=np.asarray(gradient, float),
                         energy_eh=float(summary["energy_eh"]))
        self.index.setdefault("references", {})[reference_id] = rec
        self._save()

    def get_reference(self, reference_id: str) -> dict | None:
        rec = self.index.get("references", {}).get(reference_id)
        if rec is None:
            return None
        p = Path(rec["density_path"])
        return rec if p.exists() and array_digest(np.load(p)) == rec["density_sha256"] else None

    def get_point(self, request: PointRequest) -> PointResult | None:
        rec = self.index["points"].get(request.identity)
        if rec is None:
            return None
        try:
            p = self.path("points", request.identity, "point.npz")
            with np.load(p, allow_pickle=False) as z:
                if str(z["point_id"]) != request.identity:
                    return None
                gradient = np.asarray(z["gradient"], float)
                energy = float(z["energy_eh"])
            checksum = digest({"energy_eh": energy, "gradient": gradient.tolist()})
            if checksum != rec["value_sha256"]:
                return None
            return PointResult(request.identity, energy, gradient,
                               rec["state"], rec["cost"], rec["provenance"])
        except (OSError, ValueError, KeyError):
            return None

    def commit_point(self, request: PointRequest, result: PointResult,
                     attempt_id: str | None = None) -> bool:
        if result.point_id != request.identity:
            raise StoreError("point result identity mismatch")
        if result.gradient.shape != (request.coords_bohr.size,):
            raise StoreError("point gradient shape mismatch")
        if not np.isfinite(result.gradient).all() or not np.isfinite(result.energy_eh):
            raise StoreError("non-finite point result")
        if request.identity in self.index["points"]:
            return False
        directory = self.path("points", request.identity)
        tmp_npz = self.path("attempts", f"{attempt_id or request.identity}.point.npz")
        tmp_npz.parent.mkdir(parents=True, exist_ok=True)
        with tmp_npz.open("wb") as fh:
            np.savez(fh, point_id=request.identity, energy_eh=result.energy_eh,
                     gradient=result.gradient)
        target = directory / "point.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp_npz, target)
        rec = {"point_id": request.identity, "request": request.identity_payload,
               "energy_eh": result.energy_eh,
               "value_sha256": digest({"energy_eh": result.energy_eh,
                                       "gradient": result.gradient.tolist()}),
               "state": result.state, "cost": result.cost,
               "provenance": {**result.provenance, "attempt_id": attempt_id}}
        atomic_write_json(directory / "point.json", rec)
        self.index["points"][request.identity] = rec
        self._save()
        return True

    # -- Hessian and label publication --------------------------------------
    def commit_hessian(self, record: HessianRecord, H_sym: np.ndarray | None = None,
                       extra_arrays: dict | None = None) -> bool:
        hid = record.identity
        if hid in self.index["hessians"]:
            return False
        if record.H_raw.shape != (record.H_raw.shape[0],) * 2:
            raise StoreError("H_raw must be square")
        if not np.isfinite(record.H_raw).all() or not np.isfinite(record.gradient).all():
            raise StoreError("non-finite Hessian record")
        directory = self.path("hessians", hid)
        arrays = {"H_raw": record.H_raw, "H_sym": (record.H_raw if H_sym is None else H_sym),
                  "gradient": record.gradient}
        arrays.update(extra_arrays or {})
        tmp = self.path("attempts", f"{hid}.hessian.npz")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb") as fh:
            np.savez(fh, **arrays)
        directory.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, directory / "arrays.npz")
        manifest = {"schema": SCHEMA_VERSION, "hessian_id": hid,
                    "identity": record.identity_payload, "quality": record.quality,
                    "cost": record.cost, "parents": record.parents,
                    "arrays_sha256": {k: array_digest(v) for k, v in arrays.items()}}
        atomic_write_json(directory / "manifest.json", manifest)
        self.index["hessians"][hid] = manifest
        self._save()
        return True

    def label_key(self, dataset_version: str, frame_id: str, protocol_id: str,
                  quality_rules: str) -> str:
        return digest({"dataset": dataset_version, "frame": frame_id,
                       "protocol": protocol_id, "quality_rules": quality_rules})

    def find_label(self, dataset_version: str, frame_id: str, protocol_id: str) -> dict | None:
        for rec in self.index["labels"].values():
            if (rec["dataset_version"] == dataset_version and rec["frame_id"] == frame_id
                    and rec.get("identity", {}).get("protocol_id", rec.get("protocol_id")) == protocol_id):
                return rec
        return None

    def commit_label(self, key: str, dataset_version: str, frame_id: str,
                     hessian_id: str, quality_rules: str, status: str = "committed",
                     source_rows: list[dict] | None = None) -> bool:
        if hessian_id not in self.index["hessians"]:
            raise StoreError("label parent Hessian is not committed")
        old = self.index["labels"].get(key)
        if old is not None:
            if old["hessian_id"] != hessian_id:
                raise StoreError("conflicting label for the same physical identity")
            old.setdefault("source_rows", [])
            for row in source_rows or []:
                if row not in old["source_rows"]:
                    old["source_rows"].append(row)
            self._save()
            atomic_write_json(self.path("labels", key, "manifest.json"), old)
            return False
        rec = {"label_id": key, "dataset_version": dataset_version,
               "frame_id": frame_id, "hessian_id": hessian_id,
               "protocol_id": self.index["hessians"][hessian_id]["identity"]["protocol_id"],
               "quality_rules": quality_rules, "status": status,
               "source_rows": source_rows or []}
        directory = self.path("labels", key)
        atomic_write_json(directory / "manifest.json", rec)
        # The training view points at immutable arrays; no silent copy/symmetrisation.
        atomic_write_bytes(directory / "label.npz",
                           (self.path("hessians", hessian_id, "arrays.npz")).read_bytes())
        self.index["labels"][key] = rec
        self._save()
        return True

    def commit_energy(self, frame_id: str, protocol_id: str, energy_eh: float,
                      state: dict, cost: dict, provenance: dict) -> str:
        key = digest({"frame": frame_id, "protocol": protocol_id,
                      "energy": energy_eh, "state": state})
        rec = {"energy_id": key, "frame_id": frame_id, "protocol_id": protocol_id,
               "energy_eh": float(energy_eh), "state": state, "cost": cost,
               "provenance": provenance}
        atomic_write_json(self.path("energies", f"{key}.json"), rec)
        self.index.setdefault("energies", {})[key] = rec
        self._save()
        return key

    def summary(self) -> dict:
        return {"root": str(self.root), "schema": SCHEMA_VERSION,
                "points": len(self.index["points"]),
                "hessians": len(self.index["hessians"]),
                "labels": len(self.index["labels"]),
                "energies": len(self.index.get("energies", {})),
                "attempts": len(self.index["attempts"])}
