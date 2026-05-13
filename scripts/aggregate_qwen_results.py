#!/usr/bin/env python3
"""Aggregate Qwen3-4B-Instruct-2507 experiment results across 4 datasets.

Each mode (baseline / watermark / multi_channel) writes its own per-round JSON.
The shared summary.json gets overwritten by the last finishing mode (parallel
launches), so we rebuild a complete per-dataset summary by reading all three
per-mode JSONs and unifying keys (per CLAUDE.md §7.8).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Optional, List, Tuple

ROOT = Path("/scratch2/sunny5574/SequentialWM")
MODES = ["baseline", "watermark", "multi_channel"]


def latest(prefix: str) -> Path:
    cands = sorted(ROOT.glob(f"output/{prefix}_qwen3_4b_*"), reverse=True)
    if not cands:
        raise FileNotFoundError(f"no output dir matching {prefix}_qwen3_4b_*")
    return cands[0]


def load_round(out_dir: Path, mode: str, subdir: str = "") -> Optional[dict]:
    p = out_dir / subdir / f"{mode}_round1.json" if subdir else out_dir / f"{mode}_round1.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def unify(d: dict, dataset: str) -> dict:
    """Map per-mode JSON keys → unified summary keys."""
    if dataset == "toolbench":
        T = d.get("num_rounds", "-")
        pass_rate = d.get("eval_pass_rate", "-")
    elif dataset.startswith("alfworld"):
        T = d.get("num_selections", "-")
        pass_rate = d.get("success_rate", "-")
    elif dataset == "oasis":
        T = d.get("num_selections", d.get("num_steps", "-"))
        pass_rate = d.get("normalized_entropy", d.get("entropy", "-"))
    else:
        T = "-"
        pass_rate = "-"
    return {
        "mode": d.get("mode", "?"),
        "T": T,
        "z_sc": round(d.get("z_statistic", 0), 4),
        "z_mc": round(d.get("mc_z", 0), 4),
        "p_mc": round(d.get("mc_p_value", 1), 4),
        "mc_S": d.get("mc_S", "-"),
        "mc_S_exp": round(d.get("mc_S_expected", 0), 2) if isinstance(d.get("mc_S_expected"), (int, float)) else "-",
        "hit_rate": round(d.get("hit_rate", 0), 4),
        "pass_rate": round(pass_rate, 4) if isinstance(pass_rate, (int, float)) else pass_rate,
        "det_sc": d.get("detected_z", False),
        "det_mc": d.get("detected_mc", False),
        "det_mc_10pct": d.get("det_mc_10pct", False),
        "det_mc_5pct":  d.get("det_mc_5pct",  False),
        "det_mc_1pct":  d.get("det_mc_1pct",  False),
        "det_mc_01pct": d.get("det_mc_01pct", False),
    }


def fmt_table(rows: List[dict], dataset: str) -> str:
    cols = ["mode", "T", "z_sc", "z_mc", "p_mc", "mc_S", "mc_S_exp",
            "hit_rate", "pass_rate", "det_sc", "det_mc",
            "det_mc_10pct", "det_mc_5pct", "det_mc_1pct", "det_mc_01pct"]
    pass_label = {"toolbench": "Pass%", "oasis": "Entropy"}.get(dataset, "Succ%")
    headers = ["Mode", "T", "z(SC)", "z(MC)", "p(MC)", "S", "E[S]", "Hit%",
               pass_label, "Det(SC)", "Det(MC)",
               "TPR@10%", "TPR@5%", "TPR@1%", "TPR@0.1%"]
    widths = [max(len(h), max(len(str(r[c])) for r in rows)) for h, c in zip(headers, cols)]
    sep = "  ".join("-" * w for w in widths)
    out = [sep, "  ".join(h.ljust(w) for h, w in zip(headers, widths)), sep]
    for r in rows:
        out.append("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))
    out.append(sep)
    return "\n".join(out)


def aggregate_dataset(name: str, prefix: str, subdir: str = "") -> Tuple[List[dict], Path]:
    d = latest(prefix)
    rows = []
    for m in MODES:
        raw = load_round(d, m, subdir)
        if raw is None:
            print(f"  WARNING: missing {m} for {name}", file=sys.stderr)
            continue
        rows.append(unify(raw, name))
    return rows, d


def main():
    datasets = [
        ("toolbench", "toolbench", "active_calm"),
        ("alfworld_id", "alfworld_id", ""),
        ("alfworld_ood", "alfworld_ood", ""),
        ("oasis", "oasis", ""),
    ]
    all_results = {}
    for name, prefix, subdir in datasets:
        try:
            rows, outdir = aggregate_dataset(name, prefix, subdir)
        except FileNotFoundError as e:
            print(f"\n## {name.upper()}\n  SKIP: {e}", file=sys.stderr)
            continue
        all_results[name] = {"output_dir": str(outdir), "rows": rows}
        print(f"\n## {name.upper()}  ({outdir.name})")
        if rows:
            print(fmt_table(rows, name))
        else:
            print("  (no per-mode JSON found)")
    # save combined
    out = ROOT / "output" / "qwen3_4b_combined_summary.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nCombined summary written to: {out}")


if __name__ == "__main__":
    main()
