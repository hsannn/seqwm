#!/usr/bin/env python3
"""
Deletion-rate robustness sweep — AG (round_indexed) and AM (agent_mark) baselines.

Mirrors run_deletion_sweep.py for the two baseline methods. Loads the gemma
baseline traces, applies delete_random, re-runs each method's native detector
on the corrupted trace.

Detectors:
  - AG: detect_round_indexed → z-statistic. TPR at nominal z-thresholds
    matching FPR ∈ {10, 5, 1, 0.1}%.
  - AM: decode_trajectory_brr → BRR + random-key calibration over RLNC
    stream_key (M wrong keys), giving an empirical p-value.

Output schema mirrors run_deletion_sweep.py so the rows merge cleanly.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seq_wm.attacks import delete_random
from seq_wm.watermark import detect_round_indexed
from seq_wm.agentmark_adapter import decode_trajectory_brr


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Trace registry
# ---------------------------------------------------------------------------

def _entry(d: str, trace: str) -> Dict[str, str]:
    """For ToolBench-style runs, traces are in `<d>/active_calm/...` and config
    is in the parent (`<d>/config.json`). For others, both at `<d>/`."""
    full = os.path.join(REPO_ROOT, d)
    cfg_dir = os.path.dirname(full) if full.endswith("/active_calm") else full
    return {
        "dir": full,
        "config": os.path.join(cfg_dir, "config.json"),
        "trace": trace,
    }


REGISTRY: Dict[str, Dict[str, Dict[str, Dict[str, str]]]] = {
    "gemma": {
        "ag": {
            "toolbench":    _entry("output/bl_ag_toolbench_gemma_20260506_001708/active_calm", "round_indexed_round1_trace.json"),
            "alfworld_id":  _entry("output/bl_ag_alfworld_id_gemma_20260506_001706",           "round_indexed_round1_trace.json"),
            "alfworld_ood": _entry("output/bl_ag_alfworld_ood_gemma_20260506_001707",          "round_indexed_round1_trace.json"),
            "oasis":        _entry("output/bl_ag_oasis_gemma_20260506_001704",                 "round_indexed_round1_trace.json"),
        },
        "am": {
            "toolbench":    _entry("output/bl_am_toolbench_gemma_refix_20260506_223706/active_calm", "agent_mark_round1_trace.json"),
            "alfworld_id":  _entry("output/bl_am_alfworld_id_gemma_20260506_001712",           "agent_mark_round1_trace.json"),
            "alfworld_ood": _entry("output/bl_am_alfworld_ood_gemma_20260506_001715",          "agent_mark_round1_trace.json"),
            "oasis":        _entry("output/bl_am_oasis_gemma_20260506_001710",                 "agent_mark_round1_trace.json"),
        },
    },
    "llama": {
        "ag": {
            "toolbench":    _entry("output/bl_ag_toolbench_20260505_155843/active_calm", "round_indexed_round1_trace.json"),
            "alfworld_id":  _entry("output/bl_ag_alfworld_id_20260505_155845",           "round_indexed_round1_trace.json"),
            "oasis":        _entry("output/bl_ag_oasis_20260505_155753",                 "round_indexed_round1_trace.json"),
        },
        "am": {
            "toolbench":    _entry("output/bl_am_toolbench_20260505_162120/active_calm", "agent_mark_round1_trace.json"),
            "alfworld_id":  _entry("output/bl_am_alfworld_id_20260505_162120",           "agent_mark_round1_trace.json"),
            "oasis":        _entry("output/bl_am_oasis_20260505_161528",                 "agent_mark_round1_trace.json"),
        },
    },
}

DEFAULT_RATES = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
DEFAULT_N_SEEDS = 20
ATTACK_SEED_BASE = 0xC0FFEE
NULL_KEY_SEED_BASE = 0xBADBED


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def detect_ag_mode(trace: List[dict], wm: dict) -> Dict[str, Any]:
    """AG (round_indexed) z-test detection."""
    selected = [t["selected_behavior"] for t in trace]
    bl_per_pos = [t["behavior_list"] for t in trace]
    if not selected:
        return {"T": 0, "z_ri": 0.0}
    is_wm, z = detect_round_indexed(
        selected, selected,
        key=wm["key"], n_guide=wm["n_guide"], n_min=wm["n_min"],
        threshold=wm.get("threshold", 2.0),
        round_behavior_lists=bl_per_pos,
    )
    return {"T": len(selected), "z_ri": float(z)}


def detect_am_mode(trace: List[dict], wm: dict, M_calibration: int, cal_seed: int) -> Dict[str, Any]:
    """AM (agent_mark) BRR detection with random-key calibration over stream_key.

    `cal_seed` lets the caller use a different RNG state per attack seed so the
    null distribution is sampled independently each call. With a fixed seed,
    rate=0 (where all attack seeds yield identical traces) would give a
    deterministic p-value across all 20 seeds, hiding the calibration variance
    that's visible at rate>0 — making it look like detection improves with
    deletion when really it's just newly-sampled variance."""
    payload_bits = wm.get("am_payload_bits", "10110011")
    true_key = wm.get("am_stream_key", 2025)
    window_size = int(wm.get("window_size", 3))

    if not trace:
        return {"T": 0, "brr_true": 0.0, "p_brr": 1.0,
                "payload_recovered": False, "n_received_bits": 0}

    # True-key BRR
    true_res = decode_trajectory_brr(trace, payload_bits, true_key, window_size=window_size)
    brr_true = float(true_res.get("payload_brr") or 0.0)
    n_bits = int(true_res.get("n_received_bits") or 0)
    recovered = bool(true_res.get("payload_recovered"))

    # Random-key null distribution (cal_seed varies per attack seed)
    rng = random.Random(cal_seed)
    n_null_ge_true = 0
    for _ in range(M_calibration):
        # Pick a wrong stream_key (must be != true_key)
        while True:
            k = rng.randint(1, 10_000_000)
            if k != true_key:
                break
        null_res = decode_trajectory_brr(trace, payload_bits, k, window_size=window_size)
        brr_null = float(null_res.get("payload_brr") or 0.0)
        if brr_null >= brr_true:
            n_null_ge_true += 1

    p = (1 + n_null_ge_true) / (M_calibration + 1)
    return {
        "T": len(trace),
        "brr_true": brr_true,
        "p_brr": float(p),
        "payload_recovered": recovered,
        "n_received_bits": n_bits,
    }


# ---------------------------------------------------------------------------
# Per-cell sweep
# ---------------------------------------------------------------------------

def run_sweep_one_cell(
    model: str,
    method: str,
    dataset: str,
    rates: List[float],
    n_seeds: int,
    M_calibration: int,
) -> List[Dict[str, Any]]:
    cfg = REGISTRY[model][method][dataset]
    trace_path = os.path.join(cfg["dir"], cfg["trace"])
    if not os.path.exists(trace_path):
        logger.warning(f"Missing trace: {trace_path}")
        return []

    with open(trace_path) as f:
        raw_trace = json.load(f)
    with open(cfg["config"]) as f:
        config = json.load(f)
    wm = dict(config["watermark"])

    # Filter Finish (ToolBench-only)
    clean_trace = [e for e in raw_trace if e.get("selected_behavior") not in ("Finish", "finish")]
    if len(clean_trace) != len(raw_trace):
        logger.info(f"  filtered {len(raw_trace) - len(clean_trace)} Finish "
                    f"({len(raw_trace)} → {len(clean_trace)})")

    rows: List[Dict[str, Any]] = []
    T_clean = len(clean_trace)
    mode = "round_indexed" if method == "ag" else "agent_mark"
    logger.info(f"[{method}/{dataset}/{mode}] T_clean={T_clean}, rates={rates}, n_seeds={n_seeds}")

    for rate in rates:
        t0 = time.time()
        for seed_idx in range(n_seeds):
            seed = ATTACK_SEED_BASE + seed_idx
            attacked = (delete_random(clean_trace, rate=rate, seed=seed)
                        if rate > 0 else [dict(e) for e in clean_trace])
            if method == "ag":
                det = detect_ag_mode(attacked, wm)
            else:
                det = detect_am_mode(attacked, wm, M_calibration=M_calibration,
                                      cal_seed=NULL_KEY_SEED_BASE + seed_idx)
            row = {
                "model": model, "method": method, "dataset": dataset, "mode": mode,
                "rate": rate, "attack_seed": seed,
                "T_clean": T_clean, **det,
            }
            rows.append(row)
        dt = time.time() - t0
        if method == "ag":
            mean_z = sum(r["z_ri"] for r in rows[-n_seeds:]) / n_seeds
            logger.info(f"  rate={rate:.2f}: mean_z_ri={mean_z:.2f} ({n_seeds} seeds, {dt:.1f}s)")
        else:
            mean_brr = sum(r["brr_true"] for r in rows[-n_seeds:]) / n_seeds
            mean_p = sum(r["p_brr"] for r in rows[-n_seeds:]) / n_seeds
            logger.info(f"  rate={rate:.2f}: mean_brr={mean_brr:.3f}, mean_p={mean_p:.4f} "
                        f"({n_seeds} seeds, {dt:.1f}s)")

    return rows


# ---------------------------------------------------------------------------
# Aggregation: TPR at nominal-FPR thresholds
# ---------------------------------------------------------------------------

# z-table one-sided thresholds
Z_THR = {"10pct": 1.2816, "5pct": 1.6449, "1pct": 2.3263, "01pct": 3.0902}


def aggregate(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_cell: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in results:
        key = (r["method"], r["dataset"], r["mode"], r["rate"])
        by_cell.setdefault(key, []).append(r)

    out: List[Dict[str, Any]] = []
    for (method, dataset, mode, rate), rows in sorted(by_cell.items()):
        n = len(rows)
        cell = {
            "method": method, "dataset": dataset, "mode": mode,
            "rate": rate, "n_seeds": n,
            "T_clean": rows[0]["T_clean"],
            "T_attacked_mean": sum(r["T"] for r in rows) / n,
        }
        if method == "ag":
            cell["mean_z_ri"] = sum(r["z_ri"] for r in rows) / n
            for thr_name, z_thr in Z_THR.items():
                cell[f"det_rate_{thr_name}"] = sum(
                    1 for r in rows if r["z_ri"] > z_thr
                ) / n
        else:  # am
            cell["mean_brr"] = sum(r["brr_true"] for r in rows) / n
            cell["mean_p_brr"] = sum(r["p_brr"] for r in rows) / n
            cell["recovery_rate"] = sum(int(r["payload_recovered"]) for r in rows) / n
            for thr_name, alpha in (("10pct", 0.10), ("5pct", 0.05), ("1pct", 0.01), ("01pct", 0.001)):
                cell[f"det_rate_{thr_name}"] = sum(
                    1 for r in rows if r["p_brr"] < alpha
                ) / n
        out.append(cell)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma", choices=list(REGISTRY.keys()))
    parser.add_argument("--method", required=True, choices=["ag", "am"])
    parser.add_argument("--datasets", nargs="+",
                        default=["toolbench", "alfworld_id", "alfworld_ood", "oasis"])
    parser.add_argument("--rates", type=str, default=None)
    parser.add_argument("--n-seeds", type=int, default=DEFAULT_N_SEEDS)
    parser.add_argument("--M-calibration", type=int, default=200,
                        help="M for AM random-key calibration (ignored for AG).")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    rates = [float(x) for x in args.rates.split(",")] if args.rates else DEFAULT_RATES

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        REPO_ROOT, "output", f"deletion_sweep_{args.method}_{timestamp}"
    )
    os.makedirs(output_dir, exist_ok=True)

    if args.method not in REGISTRY[args.model]:
        raise SystemExit(f"method '{args.method}' not registered for model '{args.model}'")
    for d in args.datasets:
        if d not in REGISTRY[args.model][args.method]:
            raise SystemExit(f"dataset '{d}' not registered for model={args.model}/method={args.method}")

    all_rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for dataset in args.datasets:
        rows = run_sweep_one_cell(
            args.model, args.method, dataset, rates, args.n_seeds, args.M_calibration,
        )
        all_rows.extend(rows)
        with open(os.path.join(output_dir, "results.json"), "w") as f:
            json.dump(all_rows, f, indent=2)

    summary = aggregate(all_rows)
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Total wallclock: {time.time() - t0:.1f}s")
    logger.info(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
