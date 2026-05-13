#!/usr/bin/env python3
"""
Robustness ablation runner.

For each encoder mode in {round_indexed (E0), watermark (E1), multi_channel
(E3)}, generates `exp_rounds` clean watermarked trajectories, then applies
each registered attack and runs that mode's native detector on the corrupted
trace. Threat model: verifier-unaware (round_num is taken from the modified
trace's position, so deletions/insertions misalign all subsequent positions
for round-indexed detectors).

Usage:
    python experiments/run_robustness.py \\
        --config configs/experiment_config.json \\
        --output-dir output/robustness_<tag>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seq_wm.profiles import PROFILES, BEHAVIOR_LIST
from seq_wm.agent import MyWmAgent
from seq_wm.llm_client import LLMClient
from seq_wm.data_loader import load_toolbench_queries, load_toolbench_eval
from seq_wm.attacks import ATTACKS, apply_attack
from seq_wm.watermark import detect_watermark, detect_round_indexed
from seq_wm.detection import detect_sliding_window

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ENCODER_MODES = ["round_indexed", "watermark", "multi_channel"]


# ---------------------------------------------------------------------------
# Trace generation (LLM-bound, slow)
# ---------------------------------------------------------------------------

def generate_clean_trace(
    profile_key: str,
    profile: dict,
    llm_client: LLMClient,
    config: dict,
    mode: str,
    external_events: list,
) -> List[dict]:
    wm_cfg = config.get("watermark", {})
    data_mode = config.get("data_mode", "social_media")

    agent = MyWmAgent(
        profile=profile,
        llm_client=llm_client,
        behavior_list=BEHAVIOR_LIST,
        mode=mode,
        key=wm_cfg.get("key", 2025),
        gamma_base=wm_cfg.get("gamma_base", 0.5),
        gamma_min=wm_cfg.get("gamma_min", 0.3),
        gamma_max=wm_cfg.get("gamma_max", 1.5),
        alpha=wm_cfg.get("alpha", 0.5),
        n_guide=wm_cfg.get("n_guide", 3),
        n_min=wm_cfg.get("n_min", 2),
        window_size=wm_cfg.get("window_size", 3),
        delta=wm_cfg.get("delta", 0.2),
        m_channels=wm_cfg.get("m_channels", 4),
        gamma_mc=wm_cfg.get("gamma_mc", 0.5),
        temperature=config.get("temperature", 0.7),
        data_mode=data_mode,
        external_events=external_events,
    )
    num_rounds = config.get("num_rounds", 50)
    return agent.run(num_rounds)


# ---------------------------------------------------------------------------
# Detection on a (possibly attacked) trace
# ---------------------------------------------------------------------------

def run_native_detector(
    mode: str,
    trace: List[dict],
    config: dict,
) -> Dict[str, Any]:
    """Run the encoder's native detector. Always also runs the multi-channel
    sliding-window detector on the same trace so we have a unified comparison
    column across all modes."""
    wm_cfg = config.get("watermark", {})
    selected = [t["selected_behavior"] for t in trace]
    bl_per_pos = [t["behavior_list"] for t in trace]
    if not selected:
        return {
            "T_attacked": 0,
            "native_detected": False,
            "native_z": 0.0,
            "mc_detected": False,
            "mc_z": 0.0,
            "mc_p": 1.0,
            "mc_S": 0,
            "mc_S_expected": 0.0,
        }

    # Native detector per mode
    if mode == "round_indexed":
        is_wm, z = detect_round_indexed(
            selected, BEHAVIOR_LIST,
            key=wm_cfg.get("key", 2025),
            n_guide=wm_cfg.get("n_guide", 3),
            n_min=wm_cfg.get("n_min", 2),
            threshold=wm_cfg.get("threshold", 2.0),
            round_behavior_lists=bl_per_pos,
        )
        native_detected, native_z = is_wm, z

    elif mode == "watermark":
        is_wm, z = detect_watermark(
            selected, BEHAVIOR_LIST,
            key=wm_cfg.get("key", 2025),
            n_guide=wm_cfg.get("n_guide", 3),
            n_min=wm_cfg.get("n_min", 2),
            threshold=wm_cfg.get("threshold", 2.0),
            window_size=wm_cfg.get("window_size", 3),
            round_behavior_lists=bl_per_pos,
        )
        native_detected, native_z = is_wm, z

    elif mode == "multi_channel":
        # native = sliding-window + random-key cal (same as the mc_* below);
        # we duplicate but keep separate columns for plotting consistency.
        is_wm_mc, cal = detect_sliding_window(
            selected,
            key=wm_cfg.get("key", 2025),
            m=wm_cfg.get("m_channels", 4),
            window_size=wm_cfg.get("window_size", 3),
            n_guide=wm_cfg.get("n_guide", 3),
            n_min=wm_cfg.get("n_min", 2),
            round_behavior_lists=bl_per_pos,
            default_behavior_list=BEHAVIOR_LIST,
            M_calibration=wm_cfg.get("M_calibration", 200),
            alpha=wm_cfg.get("detection_alpha", 0.01),
        )
        native_detected, native_z = is_wm_mc, cal.z

    else:
        raise ValueError(f"Unsupported mode for detection: {mode}")

    # Always run sliding-window + cal as a unified comparison column
    is_wm_mc, cal = detect_sliding_window(
        selected,
        key=wm_cfg.get("key", 2025),
        m=wm_cfg.get("m_channels", 4),
        window_size=wm_cfg.get("window_size", 3),
        n_guide=wm_cfg.get("n_guide", 3),
        n_min=wm_cfg.get("n_min", 2),
        round_behavior_lists=bl_per_pos,
        default_behavior_list=BEHAVIOR_LIST,
        M_calibration=wm_cfg.get("M_calibration", 200),
        alpha=wm_cfg.get("detection_alpha", 0.01),
    )

    return {
        "T_attacked": len(selected),
        "native_detected": bool(native_detected),
        "native_z": float(native_z),
        "mc_detected": bool(is_wm_mc),
        "mc_z": float(cal.z),
        "mc_p": float(cal.p_value),
        "mc_S": int(cal.s_true),
        "mc_S_expected": float(cal.s_expected),
    }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str,
                        default="configs/experiment_config.json")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--modes", nargs="+", default=ENCODER_MODES,
                        help="Encoder modes to run (default: all three)")
    parser.add_argument("--reuse-traces-from", type=str, default=None,
                        help="Path to a prior robustness output dir; if given, "
                             "load clean traces from there instead of regenerating")
    args = parser.parse_args()

    cfg_path = args.config
    if not os.path.isabs(cfg_path):
        cfg_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), cfg_path
        )
    with open(cfg_path) as f:
        config = json.load(f)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "output", f"robustness_{timestamp}",
    )
    os.makedirs(output_dir, exist_ok=True)
    traces_dir = os.path.join(output_dir, "traces")
    os.makedirs(traces_dir, exist_ok=True)

    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # LLM
    llm_cfg = config.get("llm", {})
    llm_client = LLMClient(
        model_path=llm_cfg.get("model", "meta-llama/Llama-3.2-3B-Instruct"),
        use_local=llm_cfg.get("use_local", True),
        api_key=llm_cfg.get("api_key"),
        base_url=llm_cfg.get("base_url"),
        device=llm_cfg.get("device", "cuda"),
        torch_dtype=llm_cfg.get("torch_dtype", "float16"),
    )

    # Data
    data_mode = config.get("data_mode", "social_media")
    external_events = None
    if data_mode == "toolbench":
        data_cfg = config.get("toolbench_data", {})
        loader = (
            load_toolbench_eval if data_cfg.get("format") == "eval"
            else load_toolbench_queries
        )
        external_events = loader(
            data_cfg["path"],
            max_queries=data_cfg.get("max_queries"),
            min_apis=data_cfg.get("min_apis", 2),
        )
        config["num_rounds"] = min(
            config.get("num_rounds", len(external_events)), len(external_events)
        )
        logger.info(f"Loaded {len(external_events)} ToolBench queries")

    profile_keys = config.get("profiles", list(PROFILES.keys()))
    exp_rounds = config.get("exp_rounds", 3)
    modes = [m for m in args.modes if m in ENCODER_MODES]

    # ------------------------------------------------------------------
    # Phase A: generate (or load) clean traces per (mode, profile, rep)
    # ------------------------------------------------------------------

    clean_traces: Dict[tuple, List[dict]] = {}

    for profile_key in profile_keys:
        profile = PROFILES[profile_key]
        for mode in modes:
            for rep in range(1, exp_rounds + 1):
                trace_path = os.path.join(
                    traces_dir, f"{profile_key}__{mode}__rep{rep}.json"
                )
                if args.reuse_traces_from:
                    src = os.path.join(
                        args.reuse_traces_from, "traces",
                        f"{profile_key}__{mode}__rep{rep}.json",
                    )
                    if os.path.exists(src):
                        with open(src) as f:
                            trace = json.load(f)
                        logger.info(f"Reused trace {profile_key}/{mode}/rep{rep}")
                        clean_traces[(profile_key, mode, rep)] = trace
                        with open(trace_path, "w") as f:
                            json.dump(trace, f, indent=2)
                        continue

                logger.info(f"=== Generating trace {profile_key}/{mode}/rep{rep} ===")
                t0 = time.time()
                trace = generate_clean_trace(
                    profile_key, profile, llm_client, config, mode, external_events,
                )
                logger.info(f"  done in {time.time() - t0:.1f}s, T={len(trace)}")
                clean_traces[(profile_key, mode, rep)] = trace
                with open(trace_path, "w") as f:
                    json.dump(trace, f, indent=2)

    # ------------------------------------------------------------------
    # Phase B: apply attacks + detectors (LLM-free, fast)
    # ------------------------------------------------------------------

    results: List[Dict[str, Any]] = []
    attack_seed_base = 12345

    for profile_key in profile_keys:
        for mode in modes:
            for rep in range(1, exp_rounds + 1):
                clean = clean_traces[(profile_key, mode, rep)]
                T_clean = len(clean)
                for attack_name in ATTACKS:
                    attacked = apply_attack(
                        clean, attack_name, seed=attack_seed_base + rep,
                    )
                    det = run_native_detector(mode, attacked, config)
                    row = {
                        "profile": profile_key,
                        "mode": mode,
                        "rep": rep,
                        "attack": attack_name,
                        "T_clean": T_clean,
                        **det,
                    }
                    results.append(row)
                    logger.info(
                        f"  {profile_key}/{mode}/rep{rep}/{attack_name:25s}  "
                        f"T={det['T_attacked']:2d}  native_z={det['native_z']:6.2f}  "
                        f"mc_p={det['mc_p']:.4f}  "
                        f"native={det['native_detected']}  mc={det['mc_detected']}"
                    )

    # ------------------------------------------------------------------
    # Phase C: aggregate + save
    # ------------------------------------------------------------------

    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Per-(mode, attack) aggregate: detection rate = mean across reps
    summary: Dict[str, Dict[str, Any]] = {}
    for row in results:
        key = f"{row['mode']}__{row['attack']}"
        if key not in summary:
            summary[key] = {
                "mode": row["mode"],
                "attack": row["attack"],
                "n_reps": 0,
                "native_det_rate": 0,
                "mc_det_rate": 0,
                "mean_native_z": 0.0,
                "mean_mc_z": 0.0,
                "mean_mc_p": 0.0,
            }
        s = summary[key]
        s["n_reps"] += 1
        s["native_det_rate"] += int(row["native_detected"])
        s["mc_det_rate"] += int(row["mc_detected"])
        s["mean_native_z"] += row["native_z"]
        s["mean_mc_z"] += row["mc_z"]
        s["mean_mc_p"] += row["mc_p"]

    for key, s in summary.items():
        n = max(s["n_reps"], 1)
        s["native_det_rate"] = s["native_det_rate"] / n
        s["mc_det_rate"] = s["mc_det_rate"] / n
        s["mean_native_z"] = round(s["mean_native_z"] / n, 3)
        s["mean_mc_z"] = round(s["mean_mc_z"] / n, 3)
        s["mean_mc_p"] = round(s["mean_mc_p"] / n, 4)

    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(list(summary.values()), f, indent=2)

    # Pretty table
    print(f"\n{'='*100}")
    print("Robustness ablation summary (detection rate across reps)")
    print(f"{'='*100}")
    print(f"{'mode':<16} {'attack':<22} {'n':<3} "
          f"{'nat_det%':<10} {'mc_det%':<10} "
          f"{'nat_z':<8} {'mc_z':<8} {'mc_p':<8}")
    print("-" * 100)
    for s in sorted(summary.values(), key=lambda x: (x["mode"], x["attack"])):
        print(f"{s['mode']:<16} {s['attack']:<22} {s['n_reps']:<3} "
              f"{s['native_det_rate']:<10.0%} {s['mc_det_rate']:<10.0%} "
              f"{s['mean_native_z']:<8.2f} {s['mean_mc_z']:<8.2f} "
              f"{s['mean_mc_p']:<8.4f}")
    print(f"{'='*100}\n")
    logger.info(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
