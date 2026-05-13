#!/usr/bin/env python3
"""
Per-query (trajectory-wise) deletion-rate robustness sweep.

Same as run_deletion_sweep.py except detection is run **per query/task** rather
than over the flat concatenated trajectory. Each query yields its own (z, p)
and the aggregate metric is "fraction of queries detected" — naturally takes
values in [0, 1] rather than collapsing to 0 or 1.

Pipeline per (dataset, mode, rate, seed):
  1. Tag each step in the clean trace with its query/task id.
  2. Apply delete_random to the flat trace (query ids preserved on entries).
  3. Group surviving entries by query id → list of per-query sub-traces.
  4. Run native detector on each sub-trace independently. The first w-1
     positions of each sub-trace are BOS-padded (no cross-query history),
     consistent with treating each query as a standalone trajectory.
  5. Aggregate: detection_rate@α = (# queries with p<α) / (# queries scored).

OASIS is excluded — it's a single continuous simulation, not query-structured.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seq_wm.attacks import delete_random
from seq_wm.watermark import detect_watermark
from seq_wm.detection import detect_sliding_window


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_DATASETS: Dict[str, Dict[str, str]] = {
    "toolbench": {
        "trace_dir": os.path.join(REPO_ROOT, "output/gemma4e4b_react_20260504_122425/active_calm"),
        "config":    os.path.join(REPO_ROOT, "output/gemma4e4b_react_20260504_122425/config.json"),
        "query_id_field": "episode_idx",
    },
    "alfworld_id": {
        "trace_dir": os.path.join(REPO_ROOT, "output/alfworld_id_gemma_20260504_163830"),
        "config":    os.path.join(REPO_ROOT, "output/alfworld_id_gemma_20260504_163830/config.json"),
        "query_id_field": "task_id",
    },
    "alfworld_ood": {
        "trace_dir": os.path.join(REPO_ROOT, "output/alfworld_ood_gemma_20260504_163830"),
        "config":    os.path.join(REPO_ROOT, "output/alfworld_ood_gemma_20260504_163830/config.json"),
        "query_id_field": "task_id",
    },
}

DEFAULT_RATES = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
DEFAULT_N_SEEDS = 1
DEFAULT_MODES = ["watermark", "multi_channel"]
ATTACK_SEED_BASE = 0xC0FFEE


# ---------------------------------------------------------------------------
# Per-query splitting
# ---------------------------------------------------------------------------

def group_by_query(trace: List[dict], qid_field: str) -> List[Tuple[Any, List[dict]]]:
    """Group surviving entries by query/task id, preserving order of first
    occurrence. Returns list of (qid, sub_trace) tuples."""
    order: List[Any] = []
    bucket: Dict[Any, List[dict]] = defaultdict(list)
    for e in trace:
        qid = e.get(qid_field)
        if qid is None:
            continue
        if qid not in bucket:
            order.append(qid)
        bucket[qid].append(e)
    return [(qid, bucket[qid]) for qid in order]


# ---------------------------------------------------------------------------
# Per-query detection
# ---------------------------------------------------------------------------

def detect_one_query_watermark(sub: List[dict], wm: dict) -> Dict[str, Any]:
    selected = [t["selected_behavior"] for t in sub]
    bl = [t["behavior_list"] for t in sub]
    if not selected:
        return {"T": 0, "z_sc": 0.0, "det_sc": False}
    is_wm, z = detect_watermark(
        selected, selected,
        key=wm["key"], n_guide=wm["n_guide"], n_min=wm["n_min"],
        threshold=wm.get("threshold", 2.0),
        window_size=wm["window_size"],
        round_behavior_lists=bl,
    )
    return {"T": len(selected), "z_sc": float(z), "det_sc": bool(is_wm)}


def detect_one_query_mc(sub: List[dict], wm: dict) -> Dict[str, Any]:
    selected = [t["selected_behavior"] for t in sub]
    bl = [t["behavior_list"] for t in sub]
    if not selected:
        return {"T": 0, "z_mc": 0.0, "p_mc": 1.0,
                "det_mc_10pct": False, "det_mc_5pct": False,
                "det_mc_1pct": False, "det_mc_01pct": False}
    is_wm, cal = detect_sliding_window(
        selected,
        key=wm["key"], m=wm["m_channels"], window_size=wm["window_size"],
        n_guide=wm["n_guide"], n_min=wm["n_min"],
        round_behavior_lists=bl, default_behavior_list=None,
        M_calibration=wm.get("M_calibration", 1000),
        alpha=wm.get("detection_alpha", 0.01),
    )
    p = float(cal.p_value)
    return {
        "T": len(selected), "z_mc": float(cal.z), "p_mc": p,
        "det_mc_10pct": p < 0.10, "det_mc_5pct": p < 0.05,
        "det_mc_1pct": p < 0.01, "det_mc_01pct": p < 0.001,
    }


# ---------------------------------------------------------------------------
# Per-cell sweep
# ---------------------------------------------------------------------------

def run_sweep_one_cell(
    dataset: str,
    mode: str,
    cfg: Dict[str, str],
    rates: List[float],
    n_seeds: int,
    M_calibration_override: int = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Returns (per_query_rows, aggregate_rows)."""
    trace_path = os.path.join(cfg["trace_dir"], f"{mode}_round1_trace.json")
    if not os.path.exists(trace_path):
        logger.warning(f"Missing trace: {trace_path}")
        return [], []

    with open(trace_path) as f:
        raw_trace = json.load(f)
    with open(cfg["config"]) as f:
        config = json.load(f)
    wm = dict(config["watermark"])
    if M_calibration_override is not None:
        wm["M_calibration"] = M_calibration_override

    # Filter Finish (ToolBench-only)
    clean_trace = [e for e in raw_trace if e.get("selected_behavior") not in ("Finish", "finish")]

    qid_field = cfg["query_id_field"]
    n_queries_clean = len(set(e.get(qid_field) for e in clean_trace if e.get(qid_field) is not None))
    logger.info(f"[{dataset}/{mode}] T_clean={len(clean_trace)}, n_queries={n_queries_clean}")

    detect = detect_one_query_watermark if mode == "watermark" else detect_one_query_mc
    per_query_rows: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []

    for rate in rates:
        for seed_idx in range(n_seeds):
            seed = ATTACK_SEED_BASE + seed_idx
            attacked = (delete_random(clean_trace, rate=rate, seed=seed)
                        if rate > 0 else [dict(e) for e in clean_trace])
            sub_traces = group_by_query(attacked, qid_field)

            t0 = time.time()
            cell_per_q: List[Dict[str, Any]] = []
            for qid, sub in sub_traces:
                det = detect(sub, wm)
                row = {
                    "dataset": dataset, "mode": mode,
                    "rate": rate, "attack_seed": seed,
                    "qid": qid, **det,
                }
                cell_per_q.append(row)
            per_query_rows.extend(cell_per_q)

            # Aggregate over queries
            n = len(cell_per_q)
            if mode == "watermark":
                det_rate = sum(int(r["det_sc"]) for r in cell_per_q) / n if n else 0
                z_mean = sum(r["z_sc"] for r in cell_per_q) / n if n else 0
                agg = {"dataset": dataset, "mode": mode, "rate": rate, "seed": seed,
                       "n_queries": n, "mean_T": sum(r["T"] for r in cell_per_q)/n if n else 0,
                       "mean_z_sc": z_mean, "det_rate_sc": det_rate}
            else:
                agg = {"dataset": dataset, "mode": mode, "rate": rate, "seed": seed,
                       "n_queries": n, "mean_T": sum(r["T"] for r in cell_per_q)/n if n else 0,
                       "mean_z_mc": sum(r["z_mc"] for r in cell_per_q)/n if n else 0,
                       "mean_p_mc": sum(r["p_mc"] for r in cell_per_q)/n if n else 0}
                for thr in ("10pct", "5pct", "1pct", "01pct"):
                    k = f"det_mc_{thr}"
                    agg[f"det_rate_{thr}"] = sum(int(r[k]) for r in cell_per_q) / n if n else 0
            agg_rows.append(agg)

            dt = time.time() - t0
            disp_key = "det_rate_sc" if mode == "watermark" else "det_rate_1pct"
            logger.info(
                f"  rate={rate:.2f} seed={seed_idx}: n_queries={n}, "
                f"{disp_key}={agg[disp_key]:.0%} ({dt:.1f}s)"
            )

    return per_query_rows, agg_rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=list(DEFAULT_DATASETS.keys()),
                        choices=list(DEFAULT_DATASETS.keys()))
    parser.add_argument("--modes", nargs="+",
                        default=DEFAULT_MODES,
                        choices=["watermark", "multi_channel"])
    parser.add_argument("--rates", type=str, default=None,
                        help="comma-separated, e.g. '0,0.05,0.1,0.2,0.3,0.5'")
    parser.add_argument("--n-seeds", type=int, default=DEFAULT_N_SEEDS)
    parser.add_argument("--M-calibration", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    rates = [float(x) for x in args.rates.split(",")] if args.rates else DEFAULT_RATES

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        REPO_ROOT, "output", f"deletion_sweep_perquery_{timestamp}"
    )
    os.makedirs(output_dir, exist_ok=True)

    all_per_q: List[Dict[str, Any]] = []
    all_agg: List[Dict[str, Any]] = []
    t0 = time.time()
    for dataset in args.datasets:
        cfg = DEFAULT_DATASETS[dataset]
        for mode in args.modes:
            pq, agg = run_sweep_one_cell(
                dataset, mode, cfg, rates, args.n_seeds,
                M_calibration_override=args.M_calibration,
            )
            all_per_q.extend(pq)
            all_agg.extend(agg)
            with open(os.path.join(output_dir, "per_query.json"), "w") as f:
                json.dump(all_per_q, f, indent=2)
            with open(os.path.join(output_dir, "summary.json"), "w") as f:
                json.dump(all_agg, f, indent=2)

    logger.info(f"Total wallclock: {time.time() - t0:.1f}s")
    logger.info(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
