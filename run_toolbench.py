#!/usr/bin/env python3
"""
Multi-Channel Watermark Experiment Runner.

Runs three modes side-by-side for the NeurIPS main table:
  - baseline:      no watermark (false-alarm control)
  - watermark:     single-channel history-aware (ablation baseline)
  - multi_channel: multi-channel + sliding-window detection + random-key calibration

Usage:
    python run_experiment.py --config configs/experiment_config.json
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from seq_wm.profiles import PROFILES, BEHAVIOR_LIST
from seq_wm.watermark import detect_watermark, compute_z_statistic, detect_round_indexed
from seq_wm.detection import detect_sliding_window, random_key_calibration, detect_round_multi_channel
from seq_wm.agentmark_adapter import decode_trajectory_brr
from seq_wm.agent import MyWmAgent
from seq_wm.llm_client import LLMClient
from seq_wm.data_loader import load_toolbench_queries, load_toolbench_eval
from seq_wm.evaluation import evaluate_trajectory, JudgeLLM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MODES = ["baseline", "watermark", "multi_channel", "multi_channel_round", "round_indexed", "agent_mark"]


def run_single_experiment(
    profile_key: str,
    profile: dict,
    llm_client: LLMClient,
    config: dict,
    mode: str,
    exp_round: int,
    external_events: list = None,
    judge_client=None,
) -> dict:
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
        am_payload_bits=wm_cfg.get("am_payload_bits", "10110011"),
        am_stream_key=wm_cfg.get("am_stream_key", wm_cfg.get("key", 2025)),
        temperature=config.get("temperature", 0.7),
        data_mode=data_mode,
        external_events=external_events,
        max_steps_per_episode=config.get("max_steps_per_episode", 6),
    )

    num_rounds = config.get("num_rounds", 50)
    trace = agent.run(num_rounds)
    selected = agent.get_selected_behaviors()
    round_behavior_lists = (
        agent.get_round_behavior_lists()
        if data_mode in ("toolbench", "react") else None
    )

    # --- Detection ---
    # 1) Single-channel z-test (works for all modes as a reference metric)
    is_wm_z, z_stat = detect_watermark(
        selected, BEHAVIOR_LIST,
        key=wm_cfg.get("key", 2025),
        n_guide=wm_cfg.get("n_guide", 3),
        n_min=wm_cfg.get("n_min", 2),
        threshold=wm_cfg.get("threshold", 2.0),
        window_size=wm_cfg.get("window_size", 3),
        round_behavior_lists=round_behavior_lists,
    )

    # 1b) AG native: round-indexed z-test (Agent Guide reproduction detector)
    is_wm_ri, z_ri = detect_round_indexed(
        selected, BEHAVIOR_LIST,
        key=wm_cfg.get("key", 2025),
        n_guide=wm_cfg.get("n_guide", 3),
        n_min=wm_cfg.get("n_min", 2),
        threshold=wm_cfg.get("threshold", 2.0),
        round_behavior_lists=round_behavior_lists,
    )

    # 2) Multi-channel detection: history-based (sliding-window) for the main
    # method, round-indexed for the −History ablation. Both use random-key cal.
    if mode == "multi_channel_round":
        is_wm_mc, cal = detect_round_multi_channel(
            selected,
            key=wm_cfg.get("key", 2025),
            m=wm_cfg.get("m_channels", 4),
            n_guide=wm_cfg.get("n_guide", 3),
            n_min=wm_cfg.get("n_min", 2),
            round_behavior_lists=round_behavior_lists,
            default_behavior_list=BEHAVIOR_LIST,
            M_calibration=wm_cfg.get("M_calibration", 200),
            alpha=wm_cfg.get("detection_alpha", 0.01),
        )
    else:
        is_wm_mc, cal = detect_sliding_window(
            selected,
            key=wm_cfg.get("key", 2025),
            m=wm_cfg.get("m_channels", 4),
            window_size=wm_cfg.get("window_size", 3),
            n_guide=wm_cfg.get("n_guide", 3),
            n_min=wm_cfg.get("n_min", 2),
            round_behavior_lists=round_behavior_lists,
            default_behavior_list=BEHAVIOR_LIST,
            M_calibration=wm_cfg.get("M_calibration", 200),
            alpha=wm_cfg.get("detection_alpha", 0.01),
        )

    # Multi-threshold detection (TPR @ FPR = 10%, 5%, 1%, 0.1%)
    det_thresholds = {
        "det_mc_10pct": cal.p_value < 0.10,
        "det_mc_5pct": cal.p_value < 0.05,
        "det_mc_1pct": cal.p_value < 0.01,
        "det_mc_01pct": cal.p_value < 0.001,
    }

    # Hit rate (fraction of scored positions where the selected action was
    # in at least 1 guided subset).  Uses per-round trace data for multi_channel,
    # falls back to single-channel Bg for mode=watermark.
    if mode in ("multi_channel", "multi_channel_round"):
        hit_trace = [t.get("mc_score_of_selected", 0) > 0 for t in trace]
    else:
        hit_trace = [t.get("in_Bg", False) for t in trace]
    hit_rate = sum(1 for h in hit_trace if h) / len(hit_trace) if hit_trace else 0.0

    # AM native (BRR): decode trajectory if agent_mark mode
    am_native = {"payload_brr": None, "payload_recovered": False, "n_received_bits": 0,
                 "rlnc_recoverable": False}
    if mode == "agent_mark" and trace:
        am_native = decode_trajectory_brr(
            step_trace=trace,
            payload_bits=wm_cfg.get("am_payload_bits", "10110011"),
            stream_key=wm_cfg.get("am_stream_key", wm_cfg.get("key", 2025)),
        )
        logger.info(
            f"  [agent_mark native] BRR={am_native['payload_brr']} "
            f"recovered={am_native['payload_recovered']} "
            f"bits={am_native['n_received_bits']}"
        )

    # 3) ToolEval: utility evaluation (ReAct mode only)
    eval_result = None
    if data_mode == "react" and agent.episodes:
        eval_cfg = config.get("evaluation", {})
        if eval_cfg.get("enable", True):
            eval_result = evaluate_trajectory(
                episodes=agent.episodes,
                llm_client=llm_client,
                trace=trace,
                evaluate_times=eval_cfg.get("evaluate_times", 1),
                temperature=eval_cfg.get("temperature", 0.0),
                judge_client=judge_client,
            )
            logger.info(f"  ToolEval pass_rate={eval_result['pass_rate']:.2%}")

    result = {
        "profile": profile_key,
        "profile_name": profile.get("name", profile_key),
        "mode": mode,
        "exp_round": exp_round,
        "num_rounds": len(selected),
        # Single-channel detector (history-aware z-test)
        "z_statistic": round(z_stat, 4),
        "detected_z": is_wm_z,
        # AG native detector (round-indexed z-test)
        "z_ri": round(z_ri, 4),
        "detected_ri": is_wm_ri,
        # AM native (RLNC BRR)
        "am_payload_brr": am_native["payload_brr"],
        "am_payload_recovered": am_native["payload_recovered"],
        "am_n_received_bits": am_native["n_received_bits"],
        "am_rlnc_recoverable": am_native["rlnc_recoverable"],
        # Multi-channel detector
        "mc_S": cal.s_true,
        "mc_S_expected": round(cal.s_expected, 2),
        "mc_S_std": round(cal.s_std, 2),
        "mc_z": round(cal.z, 4),
        "mc_p_value": round(cal.p_value, 6),
        "mc_n_trials": cal.n_trials,
        "detected_mc": is_wm_mc,
        # Common
        "hit_rate": round(hit_rate, 4),
        "selected_behaviors": selected,
        "trace": trace,
        # Multi-threshold detection
        **det_thresholds,
        # Utility (ReAct only)
        "eval_pass_rate": eval_result["pass_rate"] if eval_result else None,
        "eval_detail": eval_result if eval_result else None,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Multi-Channel WM Experiment Runner")
    parser.add_argument("--config", type=str, default="configs/experiment_config_my_wm_mc.json")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--modes", nargs="+", default=MODES,
                        help="Subset of modes to run (default: all three)")
    args = parser.parse_args()

    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), config_path)
    with open(config_path) as f:
        config = json.load(f)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "output", f"mc_{timestamp}"
    )
    os.makedirs(output_dir, exist_ok=True)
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

    # Judge LLM (for ToolEval)
    eval_cfg = config.get("evaluation", {})
    judge_client = None
    if eval_cfg.get("enable", False) and data_mode == "react":
        try:
            judge_client = JudgeLLM(model=eval_cfg.get("judge_model"))
            logger.info(f"Judge LLM: {judge_client.model}")
        except ValueError as e:
            logger.warning(f"Judge LLM not available ({e}), will use local LLM as fallback")
    external_events = None
    if data_mode in ("toolbench", "react"):
        data_cfg = config.get("toolbench_data", {})
        data_path = data_cfg.get("path")
        data_format = data_cfg.get("format", "instruction")
        max_queries = data_cfg.get("max_queries", None)
        min_apis = data_cfg.get("min_apis", 2)
        if data_format == "eval":
            external_events = load_toolbench_eval(data_path, max_queries=max_queries, min_apis=min_apis)
        else:
            external_events = load_toolbench_queries(data_path, max_queries=max_queries, min_apis=min_apis)
        logger.info(f"{data_mode} mode: loaded {len(external_events)} queries")
        config["num_rounds"] = min(config.get("num_rounds", len(external_events)), len(external_events))

    profile_keys = config.get("profiles", list(PROFILES.keys()))
    exp_rounds = config.get("exp_rounds", 2)
    modes = [m for m in args.modes if m in MODES]

    all_results = []
    summary_rows = []

    logger.info(f"Experiment: {len(profile_keys)} profiles x {exp_rounds} rounds x {len(modes)} modes")
    logger.info(f"Modes: {modes}")
    logger.info(f"Watermark config: {config.get('watermark', {})}")
    logger.info(f"Output: {output_dir}")

    for profile_key in profile_keys:
        profile = PROFILES[profile_key]
        logger.info(f"\n{'='*70}")
        logger.info(f"Profile: {profile['name']}")
        logger.info(f"{'='*70}")

        profile_results = {m: [] for m in modes}
        profile_dir = os.path.join(output_dir, profile_key)
        os.makedirs(profile_dir, exist_ok=True)

        for exp_round in range(1, exp_rounds + 1):
            for mode in modes:
                logger.info(f"\n--- {profile['name']} | {mode} | Round {exp_round}/{exp_rounds} ---")
                t0 = time.time()

                result = run_single_experiment(
                    profile_key, profile, llm_client, config,
                    mode, exp_round,
                    external_events=external_events,
                    judge_client=judge_client,
                )
                elapsed = time.time() - t0
                result["duration_sec"] = round(elapsed, 1)

                profile_results[mode].append(result)
                all_results.append(result)

                logger.info(
                    f"  -> z={result['z_statistic']:.2f}  "
                    f"mc_z={result['mc_z']:.2f}  "
                    f"mc_p={result['mc_p_value']:.4f}  "
                    f"det_mc={result['detected_mc']}  "
                    f"hit={result['hit_rate']:.2%}  "
                    f"time={elapsed:.1f}s"
                )

                # Save per-run (without trace for compact file)
                save_r = {k: v for k, v in result.items() if k != "trace"}
                with open(os.path.join(profile_dir, f"{mode}_round{exp_round}.json"), "w") as f:
                    json.dump(save_r, f, indent=2)
                with open(os.path.join(profile_dir, f"{mode}_round{exp_round}_trace.json"), "w") as f:
                    json.dump(result["trace"], f, indent=2)

        # Summary rows per (profile, mode)
        for mode in modes:
            runs = profile_results[mode]
            if not runs:
                continue
            avg_z = sum(r["z_statistic"] for r in runs) / len(runs)
            avg_mc_z = sum(r["mc_z"] for r in runs) / len(runs)
            avg_mc_p = sum(r["mc_p_value"] for r in runs) / len(runs)
            avg_hit = sum(r["hit_rate"] for r in runs) / len(runs)
            det_rate_z = sum(1 for r in runs if r["detected_z"]) / len(runs)
            det_rate_mc = sum(1 for r in runs if r["detected_mc"]) / len(runs)
            pass_rates = [r["eval_pass_rate"] for r in runs if r.get("eval_pass_rate") is not None]
            avg_pass_rate = sum(pass_rates) / len(pass_rates) if pass_rates else None

            for r in runs:
                summary_rows.append({
                    "profile": profile["name"],
                    "mode": mode,
                    "round": r["exp_round"],
                    "T": r["num_rounds"],
                    "z_sc": r["z_statistic"],
                    "z_ri": r.get("z_ri"),
                    "z_mc": r["mc_z"],
                    "p_mc": r["mc_p_value"],
                    "mc_S": r["mc_S"],
                    "mc_S_exp": r["mc_S_expected"],
                    "hit_rate": r["hit_rate"],
                    "pass_rate": r.get("eval_pass_rate"),
                    "det_sc": r["detected_z"],
                    "det_ri": r.get("detected_ri"),
                    "det_mc": r["detected_mc"],
                    "det_mc_10pct": r.get("det_mc_10pct"),
                    "det_mc_5pct": r.get("det_mc_5pct"),
                    "det_mc_1pct": r.get("det_mc_1pct"),
                    "det_mc_01pct": r.get("det_mc_01pct"),
                })
            # TPR at each threshold
            tpr_10 = sum(1 for r in runs if r.get("det_mc_10pct")) / len(runs)
            tpr_5 = sum(1 for r in runs if r.get("det_mc_5pct")) / len(runs)
            tpr_1 = sum(1 for r in runs if r.get("det_mc_1pct")) / len(runs)
            tpr_01 = sum(1 for r in runs if r.get("det_mc_01pct")) / len(runs)

            summary_rows.append({
                "profile": profile["name"],
                "mode": mode,
                "round": "AVG",
                "T": "-",
                "z_sc": round(avg_z, 4),
                "z_mc": round(avg_mc_z, 4),
                "p_mc": round(avg_mc_p, 6),
                "mc_S": "-",
                "mc_S_exp": "-",
                "hit_rate": round(avg_hit, 4),
                "pass_rate": round(avg_pass_rate, 4) if avg_pass_rate is not None else None,
                "det_sc": f"{det_rate_z:.0%}",
                "det_mc": f"{det_rate_mc:.0%}",
                "det_mc_10pct": f"{tpr_10:.0%}",
                "det_mc_5pct": f"{tpr_5:.0%}",
                "det_mc_1pct": f"{tpr_1:.0%}",
                "det_mc_01pct": f"{tpr_01:.0%}",
            })

    # Save summary — mode-tagged filename so parallel mode-restricted runs don't overwrite each other
    mode_tag = "_".join(sorted(modes))
    with open(os.path.join(output_dir, f"summary_{mode_tag}.json"), "w") as f:
        json.dump(summary_rows, f, indent=2)

    # Print table
    print(f"\n{'='*140}")
    print("Multi-Channel Watermark: Main Table")
    print(f"{'='*140}")
    hdr = (f"{'Profile':<16} {'Mode':<15} {'Rnd':<5} {'T':<6} "
           f"{'z(SC)':<9} {'z(MC)':<9} {'p(MC)':<10} "
           f"{'S':<7} {'E[S]':<8} {'Hit%':<8} {'Pass%':<8} "
           f"{'Det(SC)':<9} {'Det(MC)'}")
    print(hdr)
    print("-" * 140)
    for row in summary_rows:
        t_str = str(row.get("T", "-"))
        mc_s = str(row["mc_S"])
        mc_se = str(row["mc_S_exp"])
        hit_str = f"{row['hit_rate']:.2%}" if isinstance(row["hit_rate"], float) else str(row["hit_rate"])
        pr = row.get("pass_rate")
        pass_str = f"{pr:.2%}" if isinstance(pr, (int, float)) and pr is not None else "-"
        det_sc = str(row["det_sc"])
        det_mc = str(row["det_mc"])
        z_str = f"{row['z_sc']:.2f}" if isinstance(row["z_sc"], float) else str(row["z_sc"])
        mcz_str = f"{row['z_mc']:.2f}" if isinstance(row["z_mc"], float) else str(row["z_mc"])
        mcp_str = f"{row['p_mc']:.4f}" if isinstance(row["p_mc"], float) else str(row["p_mc"])
        print(
            f"{row['profile']:<16} {row['mode']:<15} {str(row['round']):<5} {t_str:<6} "
            f"{z_str:<9} {mcz_str:<9} {mcp_str:<10} "
            f"{mc_s:<7} {mc_se:<8} {hit_str:<8} {pass_str:<8} "
            f"{det_sc:<9} {det_mc}"
        )
    print(f"{'='*140}")

    logger.info(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
