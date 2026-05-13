"""Merge ALFWorld traces from the original 50-task run and the remaining run
into a single 140/134-task trace per (split, mode) combination.

Output dir: output/alfworld_{id,ood}_gemma_full_<TS>/{mode}_round1_trace.json
where <TS> is the new run's timestamp suffix.

Pure list concatenation — task_ids are guaranteed disjoint (verified earlier).
"""

import json
import os
import sys
from collections import Counter

ORIG_DIRS = {
    "id":  "/scratch2/sunny5574/SequentialWM/output/alfworld_id_gemma_20260504_163830",
    "ood": "/scratch2/sunny5574/SequentialWM/output/alfworld_ood_gemma_20260504_163830",
}
NEW_DIRS = {
    "id":  "/scratch2/sunny5574/SequentialWM/output/alfworld_id_gemma_remaining_20260505_224400",
    "ood": "/scratch2/sunny5574/SequentialWM/output/alfworld_ood_gemma_remaining_20260505_224400",
}
OUT_BASE = "/scratch2/sunny5574/SequentialWM/output"
MODES = ["baseline", "watermark", "multi_channel"]


def merge_one(orig_path, new_path, out_path):
    orig = json.load(open(orig_path))
    new = json.load(open(new_path))
    if not isinstance(orig, list):
        orig = orig.get("trace", [])
    if not isinstance(new, list):
        new = new.get("trace", [])

    orig_ids = set(e["task_id"] for e in orig)
    new_ids = set(e["task_id"] for e in new)
    overlap = orig_ids & new_ids
    if overlap:
        raise SystemExit(f"FATAL: task_id overlap between orig and new: {sorted(overlap)[:5]}...")

    merged = list(orig) + list(new)
    with open(out_path, "w") as f:
        json.dump(merged, f)
    return len(orig), len(new), len(merged), len(orig_ids), len(new_ids)


def main():
    suffix = sys.argv[1] if len(sys.argv) > 1 else "20260505_224400"
    for split in ("id", "ood"):
        out_dir = os.path.join(OUT_BASE, f"alfworld_{split}_gemma_full_{suffix}")
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n=== {split} → {out_dir} ===")
        for mode in MODES:
            orig = os.path.join(ORIG_DIRS[split], f"{mode}_round1_trace.json")
            new = os.path.join(NEW_DIRS[split], f"{mode}_round1_trace.json")
            if not os.path.exists(new):
                print(f"  [{mode}] SKIP — new trace not found ({new})")
                continue
            out = os.path.join(out_dir, f"{mode}_round1_trace.json")
            no, nn, nm, idsa, idsb = merge_one(orig, new, out)
            print(f"  [{mode}] orig={no} step ({idsa} tasks) + new={nn} step ({idsb} tasks) = {nm} step ({idsa+idsb} tasks)")


if __name__ == "__main__":
    main()
