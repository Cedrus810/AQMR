"""P0 converter: CC-MACE neutral relabel batches -> AQMR bridge npz+manifest.

Bridge plan P0 (CC_MACE_BRIDGE_PLAN_2026-10-30.md §5): read-only conversion
of the existing audit library, zero new QM calls.  Exit gates implemented
here, each printed with a verdict:

  1 数量/唯一身份对账   171 = train 163 + val 8; tail 21; (split,idx) unique
                        per source; cross-source overlap reported
  2 E/F/H round-trip    reload every written npz and byte-compare against the
                        in-memory arrays; unit round-trip E_eh*EH == E_eV
  3 单位与符号          constants identical to the writer's (audit_pyscf.py);
                        F sign convention recorded; |E|,|F| magnitude sanity
  4 轴序哨兵阵          asymmetric sentinel through transpose(0,2,1,3)
  5 缺项处理            tail_diag has no `level` string -> protocol recorded
                        as inferred-from-writer; nothing fabricated

Login-node cost: seconds of numpy/parsing, zero electronic structure - but
per project discipline the run belongs to the user (compute node or their
call).

Usage:
  PYTHONPATH=src python experiments/2026-11-11_p0_relabel_bridge/convert_p0.py
  PYTHONPATH=src python experiments/2026-11-11_p0_relabel_bridge/convert_p0.py \
      --limit 5 --out /tmp/p0_smoke      # smoke: tiny subset, throwaway dir
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from aqmr.orca import EH
from aqmr.relabel_bridge import (
    SOURCE_JSONL, SOURCE_TAIL, axis_order_selftest, check_frame,
    frame_manifest, read_relabel_jsonl, read_tail_diag, write_frame_npz,
)

DEFAULT_JSONL = ("/home/ruigengji/CC-MACE/experiments/2026-10-29_label_audit/"
                 "relabel/horm_pyscf_relabel.jsonl")
DEFAULT_TAIL = "/home/ruigengji/CC-MACE/experiments/2026-11-01_tail_diag/pyscf"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jsonl", default=DEFAULT_JSONL)
    ap.add_argument("--tail-dir", default=DEFAULT_TAIL)
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--limit", type=int, default=None,
                    help="take only the first N frames of each source (smoke)")
    args = ap.parse_args()
    t0 = time.perf_counter()

    # gate 4: axis-order sentinel (hard fail)
    axis_order_selftest()
    print("[gate] axis-order sentinel: PASS")

    frames = read_relabel_jsonl(args.jsonl)
    tail = read_tail_diag(args.tail_dir)
    if args.limit:
        frames, tail = frames[:args.limit], tail[:args.limit]
    print(f"[read] jsonl={len(frames)}  tail_diag={len(tail)}")

    # gate 1: count / identity reconciliation
    n_train = sum(1 for f in frames if f.split == "train")
    n_val = sum(1 for f in frames if f.split == "val")
    ids_a = [f.frame_id for f in frames]
    ids_b = [f.frame_id for f in tail]
    dup_a = len(ids_a) - len(set(ids_a))
    dup_b = len(ids_b) - len(set(ids_b))
    key_a = {(f.split, f.idx) for f in frames}
    key_b = {(f.split, f.idx) for f in tail}
    overlap = sorted(key_a & key_b)
    ok_counts = (n_train + n_val == len(frames)) and dup_a == 0 and dup_b == 0
    print(f"[gate] counts: jsonl train={n_train} val={n_val} "
          f"({'PASS' if ok_counts else 'FAIL'}; duplicates a={dup_a} b={dup_b})")
    print(f"[gate] cross-source (split,idx) overlap: {len(overlap)}"
          + (f" e.g. {overlap[:5]}" if overlap else ""))
    if args.limit is None:
        assert len(frames) == 171, f"expected 171 jsonl rows, got {len(frames)}"
        assert len(tail) == 21, f"expected 21 tail frames, got {len(tail)}"
        assert (n_train, n_val) == (163, 8), f"expected 163/8, got {n_train}/{n_val}"
        print("[gate] expected counts 171=163+8, tail 21: PASS")

    # per-frame checks + gate 2/3 collection
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    for fr in frames + tail:
        checks = check_frame(fr)
        if not (checks["finite"] and checks["dims_ok"]):
            failures.append({"frame_id": fr.frame_id, "checks": checks})
            continue
        npz_path = out / f"{fr.frame_id.replace(':', '__')}.npz"
        write_frame_npz(fr, npz_path)
        # gate 2: reload + byte-compare + unit round-trip
        z = np.load(npz_path)
        rt = (np.array_equal(z["H_eV_A2"], fr.H_eV_A2)
              and np.array_equal(z["F_eV_A"], fr.F_eV_A)
              and np.array_equal(z["R_A"], fr.R_A)
              and abs(float(z["E_eh"]) * EH - fr.E_eV) <= 1e-9 * abs(fr.E_eV))
        manifest = frame_manifest(fr)
        manifest["export"] = {"npz": npz_path.name, "round_trip": bool(rt)}
        rows.append(manifest)
        if not rt:
            failures.append({"frame_id": fr.frame_id, "checks": {"round_trip": False}})
    with open(out / "manifest.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    def stat(key):
        vals = [r["quality"][key] for r in rows if r["quality"].get(key) is not None]
        return (float(np.median(vals)), float(np.max(vals))) if vals else (None, None)

    asym_med, asym_max = stat("asym_max_eV_A2")
    asr_med, asr_max = stat("asr_max_eV_A2")
    rot_med, rot_max = stat("rot_max_eV_A")
    report = {
        "gates": {
            "axis_order_sentinel": True,
            "counts_reconciled": bool(ok_counts),
            "unique_identity": bool(dup_a == 0 and dup_b == 0),
            "cross_source_overlap_n": len(overlap),
            "round_trip_all": all(r["export"]["round_trip"] for r in rows),
            "failures": failures,
        },
        "totals": {"jsonl": len(frames), "tail": len(tail), "written": len(rows)},
        "quality_summary": {
            "asym_max_eV_A2": {"median": asym_med, "max": asym_max},
            "asr_max_eV_A2": {"median": asr_med, "max": asr_max},
            "rot_max_eV_A": {"median": rot_med, "max": rot_max},
            "scf_converged_all": all(r["quality"].get("scf_converged") for r in rows),
            "protocol_inferred_frames": sum(
                1 for r in rows if r["protocol"].get("structured_fields_parsed") is False),
        },
        "wall_s": time.perf_counter() - t0,
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"[write] {len(rows)} frames -> {out}/ (npz + manifest.jsonl + report.json)")
    print(f"[quality] asym med/max {asym_med:.2e}/{asym_max:.2e}  "
          f"ASR med/max {asr_med:.2e}/{asr_max:.2e}  "
          f"rot med/max {rot_med:.2e}/{rot_max:.2e} (eV/A)")
    n_fail = len(failures)
    verdict = "PASS" if (n_fail == 0 and ok_counts and report["gates"]["round_trip_all"]) else "FAIL"
    print(f"[P0] overall: {verdict}  ({n_fail} frame failures, "
          f"wall {report['wall_s']:.1f}s)")
    if failures:
        print(json.dumps(failures[:3], indent=1))


if __name__ == "__main__":
    main()
