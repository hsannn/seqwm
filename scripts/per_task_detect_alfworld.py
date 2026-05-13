"""Per-task (per-trajectory) detection on ALFWorld traces.

For each task in the trace, runs the multi-channel sliding-window detector
with random-key calibration on that task's action sequence only, then
aggregates (mean / median / detection-rate) across tasks.

Analogous to per-sentence z/p averaging in text watermarking — here the unit
is a task = one trajectory.
"""

import json
import os
import sys
from collections import defaultdict
from statistics import mean, median, stdev

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from seq_wm.detection import detect_sliding_window

RUNS = [
    ("alfworld_id",  "/scratch2/sunny5574/SequentialWM/output/alfworld_id_gemma_20260504_163830"),
    ("alfworld_ood", "/scratch2/sunny5574/SequentialWM/output/alfworld_ood_gemma_20260504_163830"),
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


def group_by_task(trace):
    tasks = defaultdict(list)
    for e in trace:
        tasks[e["task_id"]].append(e)
    return tasks


def per_task_detect(task_entries, cfg):
    seq = [e["selected_behavior"] for e in task_entries]
    bls = [e["behavior_list"] for e in task_entries]
    if len(seq) < cfg["window_size"] + 1:
        return None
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
        "task_type": task_entries[0].get("task_type", ""),
    }


def aggregate(results):
    if not results:
        return {}
    zs = [r["z"] for r in results if r is not None]
    ps = [r["p"] for r in results if r is not None]
    return {
        "n_tasks": len(zs),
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
            trace_path = os.path.join(run_dir, f"{mode}_round1_trace.json")
            trace = json.load(open(trace_path))
            tasks = group_by_task(trace)
            print(f"\n[{run_label}/{mode}]  num_tasks={len(tasks)}  total_T={len(trace)}")

            per_task = []
            for tid in sorted(tasks.keys()):
                r = per_task_detect(tasks[tid], WM_CFG)
                if r is not None:
                    r["task_id"] = tid
                    per_task.append(r)

            agg = aggregate(per_task)
            print(f"  agg: n={agg['n_tasks']}  "
                  f"mean_z={agg['mean_z']:+.3f} (med={agg['median_z']:+.3f}, std={agg['std_z']:.2f})  "
                  f"mean_p={agg['mean_p']:.4f} (med={agg['median_p']:.4f})  "
                  f"frac(p<.10)={agg['frac_p_lt_10']:.2f} "
                  f"frac(p<.05)={agg['frac_p_lt_05']:.2f} "
                  f"frac(p<.01)={agg['frac_p_lt_01']:.2f}  "
                  f"max_z={agg['max_z']:+.2f} min_p={agg['min_p']:.4f}")

            all_results[run_label][mode] = {"per_task": per_task, "aggregate": agg}

    out_path = os.path.join(os.path.dirname(__file__), "per_task_alfworld_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved per-task results → {out_path}")


if __name__ == "__main__":
    main()
