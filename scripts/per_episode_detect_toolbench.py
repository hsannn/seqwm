"""Per-episode (per-query) detection on ToolBench ReAct traces.

Each ReAct episode = one ToolBench query → multi-step trajectory.
Groups trace by episode_idx, runs the multi-channel sliding-window detector
with random-key calibration on each episode independently, then aggregates.

Analogous to per-sentence z/p averaging in text watermarking — here the unit
is a query/episode = one trajectory.
"""

import json
import os
import sys
from collections import defaultdict
from statistics import mean, median, stdev

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from seq_wm.detection import detect_sliding_window

RUNS = [
    ("toolbench_llama32_3b",
     "/scratch2/sunny5574/SequentialWM/output/main_20260503_162004/active_calm"),
    ("toolbench_qwen3_4b",
     "/scratch2/sunny5574/SequentialWM/output/toolbench_qwen3_4b_20260505_002240/active_calm"),
]
MODES = ["baseline", "watermark", "multi_channel"]

WM_CFG = {
    "key": 2025,
    "n_guide": 3,
    "n_min": 2,
    "window_size": 3,
    "m_channels": 8,
    "M_calibration": 1000,
    "alpha": 0.01,
}


def group_by_episode(trace):
    # `round` is a global step counter (1..T), NOT exp_round. The unique unit
    # for "one ToolBench query" is `episode_idx`.
    eps = defaultdict(list)
    for e in trace:
        eps[e["episode_idx"]].append(e)
    for k in eps:
        eps[k].sort(key=lambda x: x.get("step_in_episode", 0))
    return eps


def per_episode_detect(entries, cfg):
    seq = [e["selected_behavior"] for e in entries]
    bls = [e["behavior_list"] for e in entries]
    if len(seq) < cfg["window_size"] + 1:
        return None  # too short for meaningful detection
    is_wm, cal = detect_sliding_window(
        selected_behaviors=seq,
        key=cfg["key"],
        m=cfg["m_channels"],
        window_size=cfg["window_size"],
        n_guide=cfg["n_guide"],
        n_min=cfg["n_min"],
        round_behavior_lists=bls,
        default_behavior_list=None,
        M_calibration=cfg["M_calibration"],
        alpha=cfg["alpha"],
    )
    return {
        "T": len(seq),
        "z": cal.z,
        "p": cal.p_value,
        "S": cal.s_true,
        "S_exp": cal.s_expected,
        "detected": is_wm,
    }


def aggregate(results):
    rs = [r for r in results if r is not None]
    if not rs:
        return {}
    zs = [r["z"] for r in rs]
    ps = [r["p"] for r in rs]
    ts = [r["T"] for r in rs]
    return {
        "n_episodes_used": len(rs),
        "mean_T": mean(ts),
        "mean_z": mean(zs),
        "median_z": median(zs),
        "std_z": stdev(zs) if len(zs) > 1 else 0.0,
        "mean_p": mean(ps),
        "median_p": median(ps),
        "frac_p_lt_10": sum(1 for p in ps if p < 0.10) / len(ps),
        "frac_p_lt_05": sum(1 for p in ps if p < 0.05) / len(ps),
        "frac_p_lt_01": sum(1 for p in ps if p < 0.01) / len(ps),
        "min_p": min(ps),
        "max_z": max(zs),
    }


def main():
    all_results = {}
    for run_label, run_dir in RUNS:
        all_results[run_label] = {}
        for mode in MODES:
            tp = os.path.join(run_dir, f"{mode}_round1_trace.json")
            if not os.path.exists(tp):
                print(f"[{run_label}/{mode}] SKIP — trace not found")
                continue
            trace = json.load(open(tp))
            eps = group_by_episode(trace)
            n_total = len(eps)
            print(f"\n[{run_label}/{mode}]  num_episodes={n_total}  total_T={len(trace)}  mean_T={len(trace)/n_total:.1f}")

            per_ep = []
            n_skipped = 0
            for k in sorted(eps.keys()):
                r = per_episode_detect(eps[k], WM_CFG)
                if r is None:
                    n_skipped += 1
                    continue
                r["episode_idx"] = k
                per_ep.append(r)

            agg = aggregate(per_ep)
            print(f"  agg: n_used={agg['n_episodes_used']}/{n_total} (skipped {n_skipped} short eps), mean_T={agg['mean_T']:.1f}")
            print(f"       mean_z={agg['mean_z']:+.3f} (med={agg['median_z']:+.3f}, std={agg['std_z']:.2f})")
            print(f"       mean_p={agg['mean_p']:.4f} (med={agg['median_p']:.4f})")
            print(f"       frac(p<.10)={agg['frac_p_lt_10']:.2f}  frac(p<.05)={agg['frac_p_lt_05']:.2f}  frac(p<.01)={agg['frac_p_lt_01']:.2f}")
            print(f"       max_z={agg['max_z']:+.2f}  min_p={agg['min_p']:.4f}")

            all_results[run_label][mode] = {"per_episode": per_ep, "aggregate": agg}

    out_path = os.path.join(os.path.dirname(__file__), "per_episode_toolbench_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved per-episode results → {out_path}")


if __name__ == "__main__":
    main()
