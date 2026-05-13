#!/usr/bin/env python3
"""
OASIS Reddit Experiment Runner for SequentialWM.

Runs three watermark modes on OASIS Reddit simulation:
  - baseline:      no watermark
  - watermark:     single-channel history-aware (ablation)
  - multi_channel: multi-channel sliding-window (our method)

Usage:
    python run_oasis.py --config configs/oasis_reddit.json
    python run_oasis.py --config configs/oasis_reddit.json --modes multi_channel
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from seq_wm.oasis_adapter import OasisAdapter, REDDIT_ACTIONS
from seq_wm.oasis_prompts import (
    oasis_probability_prompt,
    parse_oasis_probabilities,
    oasis_content_prompt,
    parse_content_response,
)
from seq_wm.watermark import (
    baseline_selection,
    history_aware_selection,
    multi_channel_selection,
    multi_channel_round_indexed_selection,
    round_indexed_selection,
    detect_watermark,
    detect_round_indexed,
    compute_z_statistic,
)
from seq_wm.detection import detect_sliding_window, detect_round_multi_channel
from seq_wm.agentmark_adapter import (
    agentmark_selection,
    make_rlnc_stream,
    decode_trajectory_brr,
)
from seq_wm.llm_client import LLMClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MODES = ["baseline", "watermark", "multi_channel", "multi_channel_round", "round_indexed", "agent_mark"]


def run_simulation(
    env: OasisAdapter,
    llm: LLMClient,
    mode: str,
    wm_cfg: dict,
    num_steps: int,
    persona: str,
    temperature: float = 0.7,
    max_retries: int = 3,
) -> dict:
    """Run one complete OASIS simulation and return result dict."""

    selection_history: List[str] = []
    action_sequence: List[str] = []
    step_trace: List[dict] = []
    interaction_history: List[dict] = []
    cumulative_hits = 0
    cumulative_expected = 0.0

    # AgentMark mode: pre-compute RLNC bit stream
    am_payload = wm_cfg.get("am_payload_bits", "10110011")
    am_stream_key = wm_cfg.get("am_stream_key", wm_cfg.get("key", 2025))
    am_bit_index = 0
    am_bit_stream = ""
    if mode == "agent_mark":
        am_bit_stream, _codec = make_rlnc_stream(
            am_payload, stream_key=am_stream_key, length=8192
        )
        logger.info(
            f"  [agent_mark] payload={am_payload} stream_key={am_stream_key} "
            f"stream_len={len(am_bit_stream)}"
        )

    observation = env.reset()
    actions = list(REDDIT_ACTIONS)

    t0 = time.time()

    for step_num in range(1, num_steps + 1):
        obs_text, actions = env.get_observation()
        if not obs_text or obs_text.startswith("No posts"):
            obs_text = observation

        # 1. LLM: get probability distribution
        messages = oasis_probability_prompt(
            observation=obs_text,
            actions=actions,
            persona=persona,
            interaction_history=interaction_history,
            step_num=step_num,
            total_steps=num_steps,
        )

        probabilities = None
        for attempt in range(max_retries):
            try:
                response = llm.generate(messages, temperature=temperature, max_new_tokens=512)
                if response and len(response.strip()) > 5:
                    probabilities = parse_oasis_probabilities(response, actions)
                    break
            except Exception as e:
                logger.warning(f"  Step {step_num} LLM attempt {attempt+1} failed: {e}")

        if probabilities is None:
            n = len(actions)
            probabilities = {a: 1.0 / n for a in actions}

        # 2. Watermark: select action
        effective_n_guide = min(wm_cfg["n_guide"], len(actions))
        effective_n_min = min(wm_cfg["n_min"], len(actions))
        round_num = len(selection_history) + 1

        trace_entry = {
            "step": step_num,
            "behavior_list": list(actions),
            "raw_probabilities": probabilities,
            "mode": mode,
        }

        if mode == "multi_channel":
            selected, subsets, modified_probs, score = multi_channel_selection(
                behavior_list=list(actions),
                probabilities=probabilities,
                key=wm_cfg["key"],
                history=selection_history,
                gamma=wm_cfg["gamma_mc"],
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                m=wm_cfg["m_channels"],
                window_size=wm_cfg["window_size"],
                delta=wm_cfg["delta"],
            )
            trace_entry["mc_score_of_selected"] = score
            trace_entry["mc_m"] = wm_cfg["m_channels"]

        elif mode == "multi_channel_round":
            selected, subsets, modified_probs, score = multi_channel_round_indexed_selection(
                behavior_list=list(actions),
                probabilities=probabilities,
                key=wm_cfg["key"],
                round_num=round_num,
                gamma=wm_cfg["gamma_mc"],
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                m=wm_cfg["m_channels"],
                delta=wm_cfg["delta"],
            )
            trace_entry["mc_score_of_selected"] = score
            trace_entry["mc_m"] = wm_cfg["m_channels"]

        elif mode == "watermark":
            selected, Bg, modified_probs, gamma_used = history_aware_selection(
                behavior_list=list(actions),
                probabilities=probabilities,
                key=wm_cfg["key"],
                round_num=round_num,
                history=selection_history,
                cumulative_hits=cumulative_hits,
                cumulative_expected=cumulative_expected,
                gamma_base=wm_cfg["gamma_base"],
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                gamma_min=wm_cfg["gamma_min"],
                gamma_max=wm_cfg["gamma_max"],
                alpha=wm_cfg["alpha"],
                window_size=wm_cfg["window_size"],
                delta=wm_cfg["delta"],
            )
            p0_r = min(max(effective_n_guide, effective_n_min), len(actions)) / len(actions)
            cumulative_expected += p0_r
            if selected in Bg:
                cumulative_hits += 1
            trace_entry["in_Bg"] = selected in Bg
            trace_entry["guided_subset_Bg"] = Bg

        elif mode == "round_indexed":
            # Agent Guide reproduction: round-indexed bias, no history.
            # delta=0 makes this bit-identical to AG's algorithm.
            selected, Bg, modified_probs, gamma_used = round_indexed_selection(
                behavior_list=list(actions),
                probabilities=probabilities,
                key=wm_cfg["key"],
                round_num=round_num,
                gamma=wm_cfg.get("gamma_base", 0.5),
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                delta=wm_cfg.get("delta", 0.0),
            )
            trace_entry["in_Bg"] = selected in Bg
            trace_entry["guided_subset_Bg"] = Bg

        elif mode == "agent_mark":
            # AgentMark RLNC differential encoder. Same Llama LLM, same OASIS
            # Platform; only the action-selection step swaps to AM's encoder.
            bi_before = am_bit_index
            selected, target_list, bits_emb, ctx_used, am_bit_index = agentmark_selection(
                probabilities=probabilities,
                bit_stream=am_bit_stream,
                bit_index=am_bit_index,
                history=selection_history,
                round_num=round_num,
                window_size=wm_cfg["window_size"],
            )
            trace_entry["am_target_list"] = target_list
            trace_entry["am_bits_embedded"] = bits_emb
            trace_entry["am_context_used"] = ctx_used
            trace_entry["am_bit_index_before"] = bi_before
            trace_entry["am_round_num"] = round_num
            trace_entry["in_Bg"] = selected in target_list  # always True by construction

        else:  # baseline
            selected = baseline_selection(
                behavior_list=list(actions),
                probabilities=probabilities,
                round_num=round_num,
            )

        trace_entry["selected_behavior"] = selected
        trace_entry["history_window"] = selection_history[-wm_cfg["window_size"]:]

        # 3. Content generation (if needed)
        content = ""
        post_id = 0

        if selected in ("create_post", "create_comment"):
            target_post = None
            if selected == "create_comment":
                post_ids = env.get_available_post_ids()
                post_id = random.choice(post_ids) if post_ids else 1
                target_post = f"Post #{post_id}"
            try:
                content_msgs = oasis_content_prompt(selected, obs_text, persona, target_post)
                content_resp = llm.generate(content_msgs, temperature=temperature, max_new_tokens=256)
                content = parse_content_response(content_resp)
            except Exception:
                content = "Interesting discussion."

        elif selected in ("like_post", "dislike_post"):
            post_ids = env.get_available_post_ids()
            post_id = random.choice(post_ids) if post_ids else 1

        # 4. Execute
        try:
            new_obs, done = env.step(selected, content=content, post_id=post_id)
            observation = new_obs
        except Exception as e:
            logger.warning(f"  Step {step_num} exec failed: {e}")

        selection_history.append(selected)
        action_sequence.append(selected)
        step_trace.append(trace_entry)
        interaction_history.append({
            "action": selected,
            "result": f"content={content[:50]}" if content else "ok",
        })

        if step_num % 20 == 0:
            logger.info(f"  [{mode}] Step {step_num}/{num_steps} | last={selected}")

    elapsed = time.time() - t0
    T = len(action_sequence)

    # --- AgentMark native detection (BRR via RLNC decode) ---
    am_native = {"payload_brr": None, "payload_recovered": False, "n_received_bits": 0,
                 "rlnc_recoverable": False, "decoded_stream_prefix": ""}
    if mode == "agent_mark" and T > 0:
        am_native = decode_trajectory_brr(
            step_trace=step_trace,
            payload_bits=am_payload,
            stream_key=am_stream_key,
        )
        logger.info(
            f"  [agent_mark native] BRR={am_native['payload_brr']} "
            f"recovered={am_native['payload_recovered']} "
            f"bits_total={am_native['n_received_bits']}"
        )

    # --- Detection ---
    z_stat = 0.0
    is_wm_z = False
    z_ri = 0.0
    is_wm_ri = False
    cal_result = None
    det_thresholds = {
        "det_mc_10pct": False,
        "det_mc_5pct": False,
        "det_mc_1pct": False,
        "det_mc_01pct": False,
    }

    if T > 0:
        # Single-channel z-test (history-aware) — our SC reference
        is_wm_z, z_stat = detect_watermark(
            action_sequence,
            list(REDDIT_ACTIONS),
            key=wm_cfg["key"],
            n_guide=wm_cfg["n_guide"],
            n_min=wm_cfg["n_min"],
            threshold=wm_cfg.get("threshold", 2.0),
            window_size=wm_cfg["window_size"],
        )

        # AG native: round-indexed z-test (Agent Guide reproduction detector)
        is_wm_ri, z_ri = detect_round_indexed(
            action_sequence,
            list(REDDIT_ACTIONS),
            key=wm_cfg["key"],
            n_guide=wm_cfg["n_guide"],
            n_min=wm_cfg["n_min"],
            threshold=wm_cfg.get("threshold", 2.0),
        )

        # Multi-channel detection: history-based for main, round-indexed for −History.
        if mode == "multi_channel_round":
            is_wm_mc, cal_result = detect_round_multi_channel(
                selected_behaviors=action_sequence,
                key=wm_cfg["key"],
                m=wm_cfg["m_channels"],
                n_guide=wm_cfg["n_guide"],
                n_min=wm_cfg["n_min"],
                round_behavior_lists=None,
                default_behavior_list=list(REDDIT_ACTIONS),
                M_calibration=wm_cfg.get("M_calibration", 1000),
                alpha=wm_cfg.get("detection_alpha", 0.01),
            )
        else:
            is_wm_mc, cal_result = detect_sliding_window(
                selected_behaviors=action_sequence,
                key=wm_cfg["key"],
                m=wm_cfg["m_channels"],
                window_size=wm_cfg["window_size"],
                n_guide=wm_cfg["n_guide"],
                n_min=wm_cfg["n_min"],
                round_behavior_lists=None,
                default_behavior_list=list(REDDIT_ACTIONS),
                M_calibration=wm_cfg.get("M_calibration", 1000),
                alpha=wm_cfg.get("detection_alpha", 0.01),
            )

        det_thresholds = {
            "det_mc_10pct": cal_result.p_value < 0.10,
            "det_mc_5pct": cal_result.p_value < 0.05,
            "det_mc_1pct": cal_result.p_value < 0.01,
            "det_mc_01pct": cal_result.p_value < 0.001,
        }

    # --- Utility metrics ---
    action_counts = Counter(action_sequence)
    action_dist = {a: action_counts.get(a, 0) / T if T > 0 else 0.0 for a in REDDIT_ACTIONS}
    import math
    entropy = 0.0
    for p in action_dist.values():
        if p > 0:
            entropy -= p * math.log2(p)
    max_entropy = math.log2(len(REDDIT_ACTIONS)) if len(REDDIT_ACTIONS) > 1 else 1.0

    # --- Hit rate ---
    # NOTE: For agent_mark mode, "in_Bg" is always True (action picked from target bin),
    # so hit_rate=1.0 is uninformative. We still report it for symmetry; the meaningful
    # AM detection metric is payload_brr/payload_recovered above.
    hit_count = 0
    total_scored = 0
    for entry in step_trace:
        total_scored += 1
        if mode in ("multi_channel", "multi_channel_round"):
            if entry.get("mc_score_of_selected", 0) > 0:
                hit_count += 1
        elif mode in ("watermark", "round_indexed", "agent_mark"):
            if entry.get("in_Bg", False):
                hit_count += 1
    hit_rate = hit_count / total_scored if total_scored else 0.0

    result = {
        "mode": mode,
        "num_steps": num_steps,
        "num_selections": T,
        # Detection — single-channel (reference)
        "z_statistic": round(z_stat, 4),
        "detected_z": is_wm_z,
        # AG native: round-indexed z-test
        "z_ri": round(z_ri, 4),
        "detected_ri": is_wm_ri,
        # AM native: RLNC payload recovery (BRR)
        "am_payload_brr": am_native["payload_brr"],
        "am_payload_recovered": am_native["payload_recovered"],
        "am_n_received_bits": am_native["n_received_bits"],
        "am_rlnc_recoverable": am_native["rlnc_recoverable"],
        # Detection — multi-channel
        "mc_S": cal_result.s_true if cal_result else 0,
        "mc_S_expected": round(cal_result.s_expected, 2) if cal_result else 0,
        "mc_S_std": round(cal_result.s_std, 2) if cal_result else 0,
        "mc_z": round(cal_result.z, 4) if cal_result else 0,
        "mc_p_value": round(cal_result.p_value, 6) if cal_result else 1.0,
        "mc_n_trials": cal_result.n_trials if cal_result else 0,
        "detected_mc": cal_result.p_value < wm_cfg.get("detection_alpha", 0.01) if cal_result else False,
        **det_thresholds,
        "hit_rate": round(hit_rate, 4),
        # Utility
        "action_distribution": {k: round(v, 4) for k, v in action_dist.items()},
        "action_entropy": round(entropy, 4),
        "normalized_entropy": round(entropy / max_entropy, 4) if max_entropy > 0 else 0.0,
        # Meta
        "persona": persona if isinstance(persona, str) else "default",
        "duration_sec": round(elapsed, 1),
        "selected_behaviors": action_sequence,
    }
    return result, step_trace


def main():
    parser = argparse.ArgumentParser(description="OASIS Reddit Watermark Experiment Runner")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--modes", nargs="+", default=MODES)
    args = parser.parse_args()

    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), config_path)
    with open(config_path) as f:
        config = json.load(f)

    oasis_cfg = config["oasis"]
    wm_cfg = config["watermark"]
    llm_cfg = config.get("llm", {})
    persona = oasis_cfg.get("persona", "tech_geek")
    num_steps = oasis_cfg.get("num_steps", 100)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "output",
        f"oasis_reddit_{timestamp}",
    )
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    llm = LLMClient(
        model_path=llm_cfg.get("model", "meta-llama/Llama-3.2-3B-Instruct"),
        use_local=llm_cfg.get("use_local", True),
        api_key=llm_cfg.get("api_key"),
        base_url=llm_cfg.get("base_url"),
        device=llm_cfg.get("device", "cuda"),
        torch_dtype=llm_cfg.get("torch_dtype", "float16"),
    )

    modes = [m for m in args.modes if m in MODES]
    exp_rounds = config.get("exp_rounds", 1)

    logger.info(f"OASIS Reddit experiment: steps={num_steps}, persona={persona}, modes={modes}, rounds={exp_rounds}")
    logger.info(f"Watermark: m={wm_cfg['m_channels']}, gamma_mc={wm_cfg['gamma_mc']}, n_guide={wm_cfg['n_guide']}")
    logger.info(f"Output: {output_dir}")

    summary_rows = []

    for exp_round in range(1, exp_rounds + 1):
        for mode in modes:
            logger.info(f"\n{'='*70}")
            logger.info(f"Mode: {mode} | Round {exp_round}/{exp_rounds}")
            logger.info(f"{'='*70}")

            db_path = os.path.join(output_dir, f"{mode}_round{exp_round}.db")
            env = OasisAdapter(
                oasis_root=oasis_cfg["oasis_root"],
                db_path=db_path,
                num_npc=oasis_cfg.get("num_npc_agents", 3),
                seed=oasis_cfg.get("seed", 2025) + exp_round,
            )

            try:
                result, trace = run_simulation(
                    env=env,
                    llm=llm,
                    mode=mode,
                    wm_cfg=wm_cfg,
                    num_steps=num_steps,
                    persona=persona,
                    temperature=config.get("temperature", 0.7),
                )
                result["exp_round"] = exp_round
            finally:
                env.close()

            save_r = {k: v for k, v in result.items() if k != "selected_behaviors"}
            with open(os.path.join(output_dir, f"{mode}_round{exp_round}.json"), "w") as f:
                json.dump(save_r, f, indent=2)

            with open(os.path.join(output_dir, f"{mode}_round{exp_round}_trace.json"), "w") as f:
                json.dump(trace, f, indent=2)

            logger.info(
                f"  -> T={result['num_selections']} "
                f"z(SC)={result['z_statistic']:.2f} "
                f"z(MC)={result['mc_z']:.2f} "
                f"p(MC)={result['mc_p_value']:.4f} "
                f"S={result['mc_S']} E[S]={result['mc_S_expected']} "
                f"det_sc={result['detected_z']} det_mc={result['detected_mc']} "
                f"hit={result['hit_rate']:.2%} "
                f"entropy={result['normalized_entropy']:.2f} "
                f"time={result['duration_sec']:.1f}s"
            )

            summary_rows.append({
                "mode": mode,
                "round": exp_round,
                "T": result["num_selections"],
                "z_sc": result["z_statistic"],
                "z_ri": result.get("z_ri"),
                "z_mc": result["mc_z"],
                "p_mc": result["mc_p_value"],
                "mc_S": result["mc_S"],
                "mc_S_exp": result["mc_S_expected"],
                "hit_rate": result["hit_rate"],
                "pass_rate": result["normalized_entropy"],
                "det_sc": result["detected_z"],
                "det_ri": result.get("detected_ri"),
                "det_mc": result["detected_mc"],
                "det_mc_10pct": result["det_mc_10pct"],
                "det_mc_5pct": result["det_mc_5pct"],
                "det_mc_1pct": result["det_mc_1pct"],
                "det_mc_01pct": result["det_mc_01pct"],
                "action_entropy": result["action_entropy"],
                "norm_entropy": result["normalized_entropy"],
                "action_dist": result["action_distribution"],
                "duration_sec": result["duration_sec"],
            })

    # Mode-tagged filename so parallel mode-restricted runs don't overwrite each other
    mode_tag = "_".join(sorted(modes))
    with open(os.path.join(output_dir, f"summary_{mode_tag}.json"), "w") as f:
        json.dump(summary_rows, f, indent=2)

    # Print table
    print(f"\n{'='*140}")
    print(f"OASIS Reddit Watermark Experiment (persona={persona})")
    print(f"{'='*140}")
    hdr = (
        f"{'Mode':<15} {'Rnd':<5} {'T':<6} "
        f"{'z(SC)':<9} {'z(MC)':<9} {'p(MC)':<10} "
        f"{'S':<7} {'E[S]':<8} {'Hit%':<8} {'Pass%':<8} "
        f"{'Det(SC)':<9} {'Det(MC)'}"
    )
    print(hdr)
    print("-" * 140)
    for row in summary_rows:
        hit_str = f"{row['hit_rate']:.2%}" if isinstance(row["hit_rate"], float) else str(row["hit_rate"])
        pr = row.get("pass_rate")
        pass_str = f"{pr:.2%}" if isinstance(pr, (int, float)) and pr is not None else "-"
        print(
            f"{row['mode']:<15} {row['round']:<5} {row['T']:<6} "
            f"{row['z_sc']:<9.2f} {row['z_mc']:<9.2f} {row['p_mc']:<10.4f} "
            f"{row['mc_S']:<7} {row['mc_S_exp']:<8} {hit_str:<8} {pass_str:<8} "
            f"{str(row['det_sc']):<9} {str(row['det_mc'])}"
        )
    print(f"{'='*140}")

    logger.info(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
