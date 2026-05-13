#!/usr/bin/env python3
"""
Deletion-rate robustness sweep — our method only (single-channel + multi-channel).

For each (dataset, mode), loads the gemma watermarked trace from a prior run,
applies `delete_random` at varying rates × multiple seeds, and re-runs the
native detector on the corrupted trace. LLM-free: generation already happened.

Output: row-level `results.json` (one row per (dataset, mode, rate, seed)) and
aggregate `summary.json` (one row per (dataset, mode, rate) with mean detection
rate at each FPR threshold).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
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


# ---------------------------------------------------------------------------
# Default trace registry: gemma-on-our-method runs
# ---------------------------------------------------------------------------

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_REGISTRY: Dict[str, Dict[str, Dict[str, Any]]] = {
    "gemma": {
        "toolbench":     {"dir": os.path.join(REPO_ROOT, "output/gemma4e4b_react_20260504_122425/active_calm"),
                          "config": os.path.join(REPO_ROOT, "output/gemma4e4b_react_20260504_122425/config.json")},
        "alfworld_id":   {"dir": os.path.join(REPO_ROOT, "output/alfworld_id_gemma_20260504_163830"),
                          "config": os.path.join(REPO_ROOT, "output/alfworld_id_gemma_20260504_163830/config.json")},
        "alfworld_ood":  {"dir": os.path.join(REPO_ROOT, "output/alfworld_ood_gemma_20260504_163830"),
                          "config": os.path.join(REPO_ROOT, "output/alfworld_ood_gemma_20260504_163830/config.json")},
        "oasis":         {"dir": os.path.join(REPO_ROOT, "output/oasis_gemma4e4b_20260504_225228"),
                          "config": os.path.join(REPO_ROOT, "output/oasis_gemma4e4b_20260504_225228/config.json")},
    },
    "llama": {
        "toolbench":     {"dir": os.path.join(REPO_ROOT, "output/main_20260503_162004/active_calm"),
                          "config": os.path.join(REPO_ROOT, "output/main_20260503_162004/config.json")},
        # ALFWorld llama runs use per-mode subdirs: {dir}/{mode}/{mode}_round1_trace.json + {dir}/{mode}/config.json
        "alfworld_id":   {"dir": os.path.join(REPO_ROOT, "output/alfworld_id_20260503_183339"),
                          "nested": True},
        "oasis":         {"dir": os.path.join(REPO_ROOT, "output/oasis_reddit_20260503_191057"),
                          "config": os.path.join(REPO_ROOT, "output/oasis_reddit_20260503_191057/config.json")},
    },
}

# Backwards-compat aliases (legacy callers)
DEFAULT_DATASETS = {k: v["dir"] for k, v in MODEL_REGISTRY["gemma"].items()}
DEFAULT_CONFIG_PATHS = {k: v["config"] for k, v in MODEL_REGISTRY["gemma"].items()}

DEFAULT_RATES = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
DEFAULT_N_SEEDS = 20
DEFAULT_MODES = ["watermark", "multi_channel"]
ATTACK_SEED_BASE = 0xC0FFEE


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def _selected_and_bl(trace: List[dict]):
    selected = [t["selected_behavior"] for t in trace]
    bl_per_pos = [t["behavior_list"] for t in trace]
    return selected, bl_per_pos


def detect_watermark_mode(trace: List[dict], wm: dict) -> Dict[str, Any]:
    selected, bl_per_pos = _selected_and_bl(trace)
    if not selected:
        return {"T": 0, "z_sc": 0.0, "det_sc": False}
    is_wm, z = detect_watermark(
        selected,
        selected,  # behavior_list placeholder (ignored when round_behavior_lists is set)
        key=wm["key"],
        n_guide=wm["n_guide"],
        n_min=wm["n_min"],
        threshold=wm.get("threshold", 2.0),
        window_size=wm["window_size"],
        round_behavior_lists=bl_per_pos,
    )
    return {
        "T": len(selected),
        "z_sc": float(z),
        "det_sc": bool(is_wm),
    }


def detect_multi_channel_mode(trace: List[dict], wm: dict) -> Dict[str, Any]:
    selected, bl_per_pos = _selected_and_bl(trace)
    if not selected:
        return {
            "T": 0, "z_mc": 0.0, "p_mc": 1.0, "mc_S": 0, "mc_S_exp": 0.0,
            "det_mc": False, "det_mc_10pct": False, "det_mc_5pct": False,
            "det_mc_1pct": False, "det_mc_01pct": False,
        }
    is_wm, cal = detect_sliding_window(
        selected,
        key=wm["key"],
        m=wm["m_channels"],
        window_size=wm["window_size"],
        n_guide=wm["n_guide"],
        n_min=wm["n_min"],
        round_behavior_lists=bl_per_pos,
        default_behavior_list=None,
        M_calibration=wm.get("M_calibration", 1000),
        alpha=wm.get("detection_alpha", 0.01),
    )
    p = float(cal.p_value)
    return {
        "T": len(selected),
        "z_mc": float(cal.z),
        "p_mc": p,
        "mc_S": int(cal.s_true),
        "mc_S_exp": float(cal.s_expected),
        "det_mc": bool(is_wm),
        "det_mc_10pct": p < 0.10,
        "det_mc_5pct":  p < 0.05,
        "det_mc_1pct":  p < 0.01,
        "det_mc_01pct": p < 0.001,
    }


# ---------------------------------------------------------------------------
# Per-(dataset, mode) sweep
# ---------------------------------------------------------------------------

def _resolve_paths(cfg: Dict[str, Any], mode: str) -> Tuple[str, str]:
    """Return (trace_path, config_path) for a (dataset cfg, mode), supporting
    flat layout ({dir}/{mode}_round1_trace.json + {dir}/config.json) and
    nested layout ({dir}/{mode}/{mode}_round1_trace.json + {dir}/{mode}/config.json)."""
    if cfg.get("nested"):
        sub = os.path.join(cfg["dir"], mode)
        return (os.path.join(sub, f"{mode}_round1_trace.json"),
                os.path.join(sub, "config.json"))
    return (os.path.join(cfg["dir"], f"{mode}_round1_trace.json"), cfg["config"])


def run_sweep_one_cell(
    dataset: str,
    mode: str,
    cfg_or_trace_dir,
    config_path_legacy: str,
    rates: List[float],
    n_seeds: int,
    M_calibration_override: int = None,
) -> List[Dict[str, Any]]:
    # Support both new dict-cfg and legacy (trace_dir, config_path) call-style.
    if isinstance(cfg_or_trace_dir, dict):
        trace_path, config_path = _resolve_paths(cfg_or_trace_dir, mode)
    else:
        trace_path = os.path.join(cfg_or_trace_dir, f"{mode}_round1_trace.json")
        config_path = config_path_legacy
    if not os.path.exists(trace_path):
        logger.warning(f"Missing trace for {dataset}/{mode}: {trace_path}")
        return []

    with open(trace_path) as f:
        raw_trace = json.load(f)
    with open(config_path) as f:
        config = json.load(f)
    wm = dict(config["watermark"])
    if M_calibration_override is not None:
        wm["M_calibration"] = M_calibration_override

    # Filter Finish entries: ToolBench ReAct traces store Finish actions in the
    # trace file, but the original detection runs on tool-call selections only
    # (CLAUDE.md §7.10). Drop Finish before attacks so detection matches the
    # generation-time numbers.
    clean_trace = [e for e in raw_trace if e.get("selected_behavior") not in ("Finish", "finish")]
    if len(clean_trace) != len(raw_trace):
        logger.info(f"  filtered {len(raw_trace) - len(clean_trace)} Finish entries "
                    f"({len(raw_trace)} → {len(clean_trace)})")

    detect = detect_watermark_mode if mode == "watermark" else detect_multi_channel_mode
    rows: List[Dict[str, Any]] = []
    T_clean = len(clean_trace)
    logger.info(f"[{dataset}/{mode}] T_clean={T_clean}, rates={rates}, n_seeds={n_seeds}")

    for rate in rates:
        t_rate0 = time.time()
        for seed_idx in range(n_seeds):
            seed = ATTACK_SEED_BASE + seed_idx
            attacked = delete_random(clean_trace, rate=rate, seed=seed) if rate > 0 \
                       else [dict(e) for e in clean_trace]
            det = detect(attacked, wm)
            row = {
                "dataset": dataset,
                "mode": mode,
                "rate": rate,
                "attack_seed": seed,
                "T_clean": T_clean,
                **det,
            }
            rows.append(row)
        dt = time.time() - t_rate0
        det_key = "det_sc" if mode == "watermark" else "det_mc_1pct"
        det_rate = sum(r[det_key] for r in rows[-n_seeds:]) / n_seeds
        logger.info(
            f"  rate={rate:.2f}: det@(α=0.01)={det_rate:.0%} ({n_seeds} seeds, {dt:.1f}s)"
        )

    return rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate (dataset, mode, rate) → mean detection rate at each threshold."""
    by_cell: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in results:
        key = (r["dataset"], r["mode"], r["rate"])
        by_cell.setdefault(key, []).append(r)

    summary: List[Dict[str, Any]] = []
    for (dataset, mode, rate), rows in sorted(by_cell.items()):
        n = len(rows)
        cell = {
            "dataset": dataset,
            "mode": mode,
            "rate": rate,
            "n_seeds": n,
            "T_clean": rows[0]["T_clean"],
            "T_attacked_mean": sum(r["T"] for r in rows) / n,
        }
        if mode == "watermark":
            cell["mean_z_sc"] = sum(r["z_sc"] for r in rows) / n
            cell["det_rate_sc"] = sum(int(r["det_sc"]) for r in rows) / n
        else:  # multi_channel
            cell["mean_z_mc"] = sum(r["z_mc"] for r in rows) / n
            cell["mean_p_mc"] = sum(r["p_mc"] for r in rows) / n
            for thr in ("10pct", "5pct", "1pct", "01pct"):
                key = f"det_mc_{thr}"
                cell[f"det_rate_{thr}"] = sum(int(r[key]) for r in rows) / n
        summary.append(cell)
    return summary


def print_table(summary: List[Dict[str, Any]]):
    print("\n" + "=" * 96)
    print("Deletion-rate robustness sweep — our method")
    print("=" * 96)
    print(f"{'dataset':<14} {'mode':<14} {'rate':<6} {'T~':<6} "
          f"{'z':<7} {'p':<7} {'TPR@10%':<8} {'TPR@5%':<8} {'TPR@1%':<8} {'TPR@.1%':<8}")
    print("-" * 96)
    for s in summary:
        if s["mode"] == "watermark":
            print(f"{s['dataset']:<14} {s['mode']:<14} {s['rate']:<6.2f} "
                  f"{int(s['T_attacked_mean']):<6} {s['mean_z_sc']:<7.2f} {'-':<7} "
                  f"{'-':<8} {'-':<8} {s['det_rate_sc']:<8.0%} {'-':<8}")
        else:
            print(f"{s['dataset']:<14} {s['mode']:<14} {s['rate']:<6.2f} "
                  f"{int(s['T_attacked_mean']):<6} {s['mean_z_mc']:<7.2f} "
                  f"{s['mean_p_mc']:<7.4f} "
                  f"{s['det_rate_10pct']:<8.0%} {s['det_rate_5pct']:<8.0%} "
                  f"{s['det_rate_1pct']:<8.0%} {s['det_rate_01pct']:<8.0%}")
    print("=" * 96 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--datasets", nargs="+",
                        default=list(DEFAULT_DATASETS.keys()))
    parser.add_argument("--modes", nargs="+",
                        default=DEFAULT_MODES,
                        choices=["watermark", "multi_channel"])
    parser.add_argument("--rates", type=str, default=None,
                        help="comma-separated, e.g. '0,0.05,0.1,0.2,0.3,0.5'")
    parser.add_argument("--n-seeds", type=int, default=DEFAULT_N_SEEDS)
    parser.add_argument("--M-calibration", type=int, default=None,
                        help="Override M_calibration from config (default: use config value)")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    rates = [float(x) for x in args.rates.split(",")] if args.rates else DEFAULT_RATES

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        REPO_ROOT, "output", f"deletion_sweep_{timestamp}"
    )
    os.makedirs(output_dir, exist_ok=True)

    registry = MODEL_REGISTRY[args.model]
    for d in args.datasets:
        if d not in registry:
            raise SystemExit(f"dataset '{d}' not registered for model '{args.model}'")
    meta = {
        "model": args.model,
        "datasets": args.datasets,
        "modes": args.modes,
        "rates": rates,
        "n_seeds": args.n_seeds,
        "trace_dirs": {d: registry[d].get("dir") for d in args.datasets},
        "timestamp": timestamp,
    }
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    all_rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for dataset in args.datasets:
        cfg = registry[dataset]
        for mode in args.modes:
            rows = run_sweep_one_cell(
                dataset, mode, cfg, None, rates, args.n_seeds,
                M_calibration_override=args.M_calibration,
            )
            for r in rows:
                r["model"] = args.model
            all_rows.extend(rows)
            # Save partial after each cell so a crash doesn't lose work
            with open(os.path.join(output_dir, "results.json"), "w") as f:
                json.dump(all_rows, f, indent=2)

    summary = aggregate(all_rows)
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print_table(summary)
    logger.info(f"Total wallclock: {time.time() - t0:.1f}s")
    logger.info(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
