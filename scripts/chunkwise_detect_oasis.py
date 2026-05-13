"""Chunk-wise detection on OASIS baseline traces.

Splits each T=100 trajectory into fixed-size chunks, runs the multi-channel
sliding-window detector with random-key calibration on each chunk independently,
and reports per-chunk z(MC) / p(MC) plus their averages.

Analogous to per-sentence z/p averaging in text watermarking.
"""

import json
import os
import sys
from statistics import mean, stdev

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from seq_wm.detection import detect_sliding_window
from seq_wm.oasis_adapter import REDDIT_ACTIONS

TRACE_FILES = [
    ("bl_ag/baseline",       "/scratch2/sunny5574/SequentialWM/output/bl_ag_oasis_20260505_155753/baseline_round1_trace.json"),
    ("bl_ag/round_indexed",  "/scratch2/sunny5574/SequentialWM/output/bl_ag_oasis_20260505_155753/round_indexed_round1_trace.json"),
    ("bl_am/baseline",       "/scratch2/sunny5574/SequentialWM/output/bl_am_oasis_20260505_161528/baseline_round1_trace.json"),
    ("bl_am/agent_mark",     "/scratch2/sunny5574/SequentialWM/output/bl_am_oasis_20260505_161528/agent_mark_round1_trace.json"),
]

WM_CFG = {
    "key": 2025,
    "n_guide": 2,
    "n_min": 1,
    "window_size": 3,
    "m_channels": 8,
    "M_calibration": 1000,
    "alpha": 0.01,
}


def load_action_seq(path):
    trace = json.load(open(path))
    if isinstance(trace, list):
        entries = trace
    else:
        entries = trace.get("trace", [])
    return [t["selected_behavior"] for t in entries]


def chunk_eval(seq, chunk_size, cfg):
    """Run detector on each non-overlapping chunk; return list of per-chunk results."""
    results = []
    actions = list(REDDIT_ACTIONS)
    for start in range(0, len(seq), chunk_size):
        sub = seq[start:start + chunk_size]
        if len(sub) < cfg["window_size"] + 1:
            continue  # too short to score
        is_wm, cal = detect_sliding_window(
            selected_behaviors=sub,
            key=cfg["key"],
            m=cfg["m_channels"],
            window_size=cfg["window_size"],
            n_guide=cfg["n_guide"],
            n_min=cfg["n_min"],
            round_behavior_lists=None,
            default_behavior_list=actions,
            M_calibration=cfg["M_calibration"],
            alpha=cfg["alpha"],
        )
        results.append({
            "start": start,
            "T": len(sub),
            "z": cal.z,
            "p": cal.p_value,
            "S": cal.s_true,
            "S_exp": cal.s_expected,
            "detected": is_wm,
        })
    return results


def summarize(results):
    if not results:
        return {}
    zs = [r["z"] for r in results]
    ps = [r["p"] for r in results]
    return {
        "n_chunks": len(results),
        "mean_z": mean(zs),
        "std_z": stdev(zs) if len(zs) > 1 else 0.0,
        "mean_p": mean(ps),
        "median_p": sorted(ps)[len(ps) // 2],
        "frac_p_lt_05": sum(1 for p in ps if p < 0.05) / len(ps),
        "frac_p_lt_01": sum(1 for p in ps if p < 0.01) / len(ps),
        "min_p": min(ps),
        "max_z": max(zs),
    }


def main():
    chunk_sizes = [10, 20, 25, 50]
    for label, path in TRACE_FILES:
        seq = load_action_seq(path)
        print(f"\n{'=' * 70}\n[{label}]  T={len(seq)}\n{'=' * 70}")
        for csz in chunk_sizes:
            res = chunk_eval(seq, csz, WM_CFG)
            s = summarize(res)
            print(f"  chunk={csz:3d}  n={s['n_chunks']:2d}  "
                  f"mean_z={s['mean_z']:+.3f} (±{s['std_z']:.2f})  "
                  f"mean_p={s['mean_p']:.4f}  med_p={s['median_p']:.4f}  "
                  f"frac(p<.05)={s['frac_p_lt_05']:.2f}  frac(p<.01)={s['frac_p_lt_01']:.2f}  "
                  f"min_p={s['min_p']:.4f}  max_z={s['max_z']:+.2f}")
            # Per-chunk detail for largest chunk size to show distribution
            if csz == 25:
                print("    per-chunk:", " ".join(f"z={r['z']:+.2f},p={r['p']:.3f}" for r in res))


if __name__ == "__main__":
    main()
