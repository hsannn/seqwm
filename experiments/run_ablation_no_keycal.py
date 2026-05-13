#!/usr/bin/env python3
"""−Key Calibration ablation.

Same encoder (multi_channel mode), but replace random-key calibration with
chain-reconstruction z-test (analytical mean/variance under independence).

Reports z(MC), p(MC), Hit% per dataset on the existing gemma multi_channel
traces. No LLM inference — pure post-processing.

z-test formula (independence assumption, the very assumption our paper rejects):
    E[S] = sum_i m * (effective_n_i / |bl_i|)
    Var[S] = sum_i m * p_i * (1 - p_i)        # where p_i = effective_n_i / |bl_i|
    z = (S - E[S]) / sqrt(Var[S])
    p = 1 - Phi(z)
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Sequence, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seq_wm.detection import sliding_window_score


def normal_sf(z: float) -> float:
    """Standard-normal survival 1 - Phi(z)."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def ztest_score(
    selected_behaviors: Sequence[str],
    key: int,
    m: int,
    window_size: int,
    n_guide: int,
    n_min: int,
    round_behavior_lists: Optional[Sequence[Sequence[str]]] = None,
    default_behavior_list: Optional[Sequence[str]] = None,
) -> Tuple[int, float, float, float]:
    """Compute (S, E[S], Var[S], analytical_z) under independence."""
    S, N, p0_sum = sliding_window_score(
        selected_behaviors,
        key=key, m=m, window_size=window_size,
        n_guide=n_guide, n_min=n_min,
        round_behavior_lists=round_behavior_lists,
        default_behavior_list=default_behavior_list,
    )
    if N == 0:
        return 0, 0.0, 0.0, 0.0

    # Variance under independence: Var[S] = sum_i m * p_i (1 - p_i)
    var = 0.0
    T = len(selected_behaviors)
    for i in range(T):
        if round_behavior_lists is not None:
            bl = round_behavior_lists[i]
        else:
            bl = default_behavior_list
        if bl is None or len(bl) == 0:
            continue
        eff_n = min(max(n_guide, n_min), len(bl))
        p = eff_n / len(bl)
        var += m * p * (1 - p)

    z = (S - p0_sum) / math.sqrt(var) if var > 0 else 0.0
    return S, p0_sum, var, z


CASES = [
    {
        "name": "toolbench",
        "trace_wm":   "output/gemma4e4b_react_20260504_122425/active_calm/multi_channel_round1_trace.json",
        "trace_base": "output/gemma4e4b_react_20260504_122425/active_calm/baseline_round1_trace.json",
        "config":     "output/gemma4e4b_react_20260504_122425/config.json",
        "filter_finish": True,
    },
    {
        "name": "alfworld_id",
        "trace_wm":   "output/alfworld_id_gemma_20260504_163830/multi_channel_round1_trace.json",
        "trace_base": "output/alfworld_id_gemma_20260504_163830/baseline_round1_trace.json",
        "config":     "output/alfworld_id_gemma_20260504_163830/config.json",
        "filter_finish": False,
    },
    {
        "name": "oasis",
        "trace_wm":   "output/oasis_gemma4e4b_20260504_225228/multi_channel_round1_trace.json",
        "trace_base": "output/oasis_gemma4e4b_20260504_225228/baseline_round1_trace.json",
        "config":     "output/oasis_gemma4e4b_20260504_225228/config.json",
        "filter_finish": False,
    },
]


def evaluate_one(trace_path, wm, filter_finish):
    with open(trace_path) as f:
        trace = json.load(f)
    if filter_finish:
        entries = [t for t in trace if t.get("selected_behavior") not in ("Finish", "finish")]
    else:
        entries = trace
    selected = [t["selected_behavior"] for t in entries]
    bl_per_pos = [t["behavior_list"] for t in entries]
    T = len(selected)
    S, ES, Var, z = ztest_score(
        selected,
        key=wm["key"], m=wm["m_channels"], window_size=wm["window_size"],
        n_guide=wm["n_guide"], n_min=wm["n_min"],
        round_behavior_lists=bl_per_pos,
    )
    p = normal_sf(z)
    hit_count = sum(1 for t in entries if t.get("mc_score_of_selected", 0) > 0)
    hit_rate = hit_count / T if T > 0 else 0.0
    return {"T": T, "S": S, "E_S": ES, "Var_S": Var, "z": z, "p": p, "hit_rate": hit_rate}


def main():
    print("=" * 100)
    print("−Key Calibration ablation: z-test on Multi-Channel encoder traces")
    print("=" * 100)
    print(f"{'dataset':<13}  {'trace':<10}  {'T':>5}  {'S':>6}  {'E[S]':>7}  {'sqrtVar':>7}  {'z':>7}  {'p (z-test)':>13}  {'Hit%':>6}")
    print("-" * 100)

    rows = []
    for case in CASES:
        with open(case["config"]) as f:
            config = json.load(f)
        wm = config["watermark"]

        # Watermarked
        wm_res = evaluate_one(case["trace_wm"], wm, case["filter_finish"])
        print(f"{case['name']:<13}  {'WM':<10}  {wm_res['T']:>5}  {wm_res['S']:>6}  "
              f"{wm_res['E_S']:>7.1f}  {math.sqrt(wm_res['Var_S']):>7.2f}  "
              f"{wm_res['z']:>7.2f}  {wm_res['p']:>13.4g}  {wm_res['hit_rate']*100:>5.1f}%")

        # Baseline (non-watermarked) — used to estimate FPR of z-test
        try:
            base_res = evaluate_one(case["trace_base"], wm, case["filter_finish"])
            print(f"{case['name']:<13}  {'BASELINE':<10}  {base_res['T']:>5}  {base_res['S']:>6}  "
                  f"{base_res['E_S']:>7.1f}  {math.sqrt(base_res['Var_S']):>7.2f}  "
                  f"{base_res['z']:>7.2f}  {base_res['p']:>13.4g}  {base_res['hit_rate']*100:>5.1f}%")
        except FileNotFoundError:
            base_res = None
            print(f"{case['name']:<13}  {'BASELINE':<10}  (no baseline trace found)")

        rows.append({
            "dataset": case["name"],
            "watermarked": wm_res,
            "baseline": base_res,
        })

    # Save
    out_path = "output/ablation_no_keycal_gemma.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "_comment": "−Key Calibration ablation: chain-reconstruction z-test on existing gemma multi_channel traces.",
            "rows": rows,
        }, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
