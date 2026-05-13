"""Per-task detection on FULL ALFWorld traces (140 ID + 134 OOD).

Reads the merged traces produced by merge_alfworld_traces.py and runs the
multi-channel sliding-window detector with random-key calibration on each
task independently, then aggregates across tasks.
"""

import json
import os
import sys
from collections import defaultdict
from statistics import mean, median, stdev

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from seq_wm.detection import detect_sliding_window

DEFAULT_SUFFIX = "20260505_224400"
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
    rs = [r for r in results if r is not None]
    if not rs:
        return {}
    zs = [r["z"] for r in rs]
    ps = [r["p"] for r in rs]
    return {
        "n_tasks": len(rs),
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
    suffix = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SUFFIX
    runs = [
        ("alfworld_id",  f"/scratch2/sunny5574/SequentialWM/output/alfworld_id_gemma_full_{suffix}"),
        ("alfworld_ood", f"/scratch2/sunny5574/SequentialWM/output/alfworld_ood_gemma_full_{suffix}"),
    ]
    all_results = {}
    for run_label, run_dir in runs:
        all_results[run_label] = {}
        for mode in MODES:
            tp = os.path.join(run_dir, f"{mode}_round1_trace.json")
            if not os.path.exists(tp):
                print(f"[{run_label}/{mode}] SKIP — trace not found ({tp})")
                continue
            trace = json.load(open(tp))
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

    out_path = os.path.join(os.path.dirname(__file__), f"per_task_alfworld_full_{suffix}.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved per-task results → {out_path}")


if __name__ == "__main__":
    main()
