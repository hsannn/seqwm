#!/usr/bin/env python3
"""
ALFWorld Experiment Runner for SequentialWM.

Runs three watermark modes on ALFWorld tasks (ID / OOD):
  - baseline:      no watermark
  - watermark:     single-channel history-aware (ablation)
  - multi_channel: multi-channel sliding-window (our method)

Usage:
    python run_alfworld.py --config configs/alfworld_id.json
    python run_alfworld.py --config configs/alfworld_ood.json
"""

import argparse
import json
import logging
import os
import re
import random
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from seq_wm.alfworld_adapter import ALFWorldAdapter, TASK_TYPE_MAX_STEPS
from seq_wm.alfworld_prompts import (
    alfworld_probability_prompt,
    parse_alfworld_probabilities,
    extract_task_description,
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
from seq_wm.detection import detect_sliding_window, random_key_calibration, detect_round_multi_channel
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

SPLIT_MAP = {
    "valid_seen": "eval_in_distribution",
    "seen": "eval_in_distribution",
    "id": "eval_in_distribution",
    "valid_unseen": "eval_out_of_distribution",
    "unseen": "eval_out_of_distribution",
    "ood": "eval_out_of_distribution",
}


def select_tasks(
    env: ALFWorldAdapter,
    num_tasks: int,
    seed: int,
    task_ids_override: Optional[List[int]] = None,
    exclude_task_ids: Optional[List[int]] = None,
) -> List[int]:
    total = env.get_num_games()
    if task_ids_override is not None:
        task_ids = sorted(set(task_ids_override))
        logger.info(f"Using task_ids_override: {len(task_ids)} tasks (out of {total})")
        return task_ids
    if num_tasks <= 0 or num_tasks >= total:
        task_ids = list(range(total))
    else:
        rng = random.Random(seed)
        task_ids = rng.sample(range(total), num_tasks)
    if exclude_task_ids:
        excluded = set(exclude_task_ids)
        before = len(task_ids)
        task_ids = [t for t in task_ids if t not in excluded]
        logger.info(f"Excluded {before - len(task_ids)} task_ids; {len(task_ids)} remain")
    task_ids.sort()
    logger.info(f"Selected {len(task_ids)} tasks from {total} available")
    return task_ids


def run_single_task(
    env: ALFWorldAdapter,
    llm: LLMClient,
    task_id: int,
    mode: str,
    wm_cfg: dict,
    selection_history: List[str],
    cumulative_hits: int,
    cumulative_expected: float,
    temperature: float = 0.7,
    num_few_shot: int = 2,
    max_retries: int = 3,
    am_bit_stream: str = "",
    am_bit_index: int = 0,
) -> dict:
    """Run one ALFWorld task and return result dict."""
    task_type = env.get_task_type(task_id)
    max_steps = env.get_max_steps(task_id)

    try:
        observation, commands = env.reset(task_id)
    except Exception as e:
        logger.error(f"Task {task_id} reset failed: {e}")
        return {
            "task_id": task_id,
            "task_type": task_type,
            "success": False,
            "total_steps": 0,
            "final_reward": 0.0,
            "action_sequence": [],
            "step_trace": [],
            "behavior_lists": [],
            "cumulative_hits": cumulative_hits,
            "cumulative_expected": cumulative_expected,
        }

    task_desc = extract_task_description(observation)
    interaction_history = []
    holding_item = None
    processed_item_status = {}
    action_sequence = []
    behavior_lists = []
    step_trace = []
    done = False
    final_reward = 0.0

    for step_num in range(1, max_steps + 1):
        if done:
            break

        # Think: get probability distribution from LLM
        messages = alfworld_probability_prompt(
            observation=observation,
            admissible_commands=commands,
            task_description=task_desc,
            interaction_history=interaction_history,
            holding_item=holding_item,
            processed_item_status=processed_item_status,
            num_few_shot=num_few_shot,
        )

        probabilities = None
        for attempt in range(max_retries):
            try:
                response = llm.generate(messages, temperature=temperature, max_new_tokens=128)
                if response and len(response.strip()) > 5:
                    probabilities = parse_alfworld_probabilities(response, commands)
                    break
            except Exception as e:
                logger.warning(f"  Task {task_id} step {step_num} LLM attempt {attempt+1} failed: {e}")
        if probabilities is None:
            n = len(commands)
            probabilities = {cmd: 1.0 / n for cmd in commands}

        # Decide: apply watermark
        effective_n_guide = min(wm_cfg["n_guide"], len(commands))
        effective_n_min = min(wm_cfg["n_min"], len(commands))
        round_num = len(selection_history) + 1

        trace_entry = {
            "task_id": task_id,
            "task_type": task_type,
            "step": step_num,
            "task_description": task_desc,
            "observation": observation[:500],
            "behavior_list": list(commands),
            "raw_probabilities": probabilities,
            "mode": mode,
        }

        if mode == "multi_channel":
            selected, subsets, modified_probs, score = multi_channel_selection(
                behavior_list=list(commands),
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
                behavior_list=list(commands),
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
                behavior_list=list(commands),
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
            p0_r = min(max(effective_n_guide, effective_n_min), len(commands)) / len(commands)
            cumulative_expected += p0_r
            if selected in Bg:
                cumulative_hits += 1
            trace_entry["in_Bg"] = selected in Bg
            trace_entry["guided_subset_Bg"] = Bg

        elif mode == "round_indexed":
            # Agent Guide reproduction: round-indexed bias, no history conditioning.
            # delta=0 in config makes this bit-identical to AG's algorithm.
            selected, Bg, modified_probs, gamma_used = round_indexed_selection(
                behavior_list=list(commands),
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
            # AgentMark RLNC differential encoder. Same Llama LLM, same ALFWorld env.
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
            trace_entry["in_Bg"] = selected in target_list  # by construction True

        else:  # baseline
            selected = baseline_selection(
                behavior_list=list(commands),
                probabilities=probabilities,
                round_num=round_num,
            )

        trace_entry["selected_behavior"] = selected
        trace_entry["history_window"] = selection_history[-wm_cfg["window_size"]:]

        # Execute
        try:
            new_obs, new_cmds, reward, done = env.step(selected)
        except Exception as e:
            logger.error(f"  Task {task_id} step {step_num} exec failed: {e}")
            done = True
            reward = 0.0
            new_obs = ""
            new_cmds = commands

        trace_entry["reward"] = reward
        trace_entry["done"] = done
        trace_entry["new_observation"] = new_obs[:500]

        selection_history.append(selected)
        action_sequence.append(selected)
        behavior_lists.append(list(commands))
        step_trace.append(trace_entry)

        interaction_history.append({
            "action": selected,
            "observation": new_obs[:200],
            "reward": reward,
        })

        # Update holding state
        if selected.startswith("take ") and " from " in selected and "You pick up" in new_obs:
            m = re.match(r"take\s+(.+?)\s+from\s+", selected)
            if m:
                holding_item = m.group(1).strip()
        if selected.startswith("move ") and " to " in selected:
            holding_item = None
        if selected.startswith("put "):
            holding_item = None
        for status, pattern in [
            ("cleaned", re.compile(r"^clean\s+(.+?)\s+with\s+sinkbasin", re.I)),
            ("heated", re.compile(r"^heat\s+(.+?)\s+with\s+microwave", re.I)),
            ("cooled", re.compile(r"^cool\s+(.+?)\s+with\s+fridge", re.I)),
        ]:
            pm = pattern.match(selected.strip())
            if pm:
                processed_item_status[pm.group(1).strip()] = status

        final_reward = reward
        observation = new_obs
        commands = new_cmds

        logger.debug(f"  Task {task_id} step {step_num}: {selected} | reward={reward} done={done}")

    success = final_reward > 0.0
    logger.info(
        f"  Task {task_id} ({task_type}): {'SUCCESS' if success else 'FAIL'} "
        f"in {len(action_sequence)} steps"
    )

    return {
        "task_id": task_id,
        "task_type": task_type,
        "success": success,
        "total_steps": len(action_sequence),
        "final_reward": final_reward,
        "action_sequence": action_sequence,
        "step_trace": step_trace,
        "behavior_lists": behavior_lists,
        "cumulative_hits": cumulative_hits,
        "cumulative_expected": cumulative_expected,
        "am_bit_index": am_bit_index,
    }


def run_mode_experiment(
    env: ALFWorldAdapter,
    llm: LLMClient,
    task_ids: List[int],
    mode: str,
    config: dict,
) -> dict:
    """Run all tasks for one mode and return results with detection metrics."""
    wm_cfg = config["watermark"]
    temperature = config.get("temperature", 0.7)
    num_few_shot = config.get("num_few_shot", 2)

    selection_history: List[str] = []
    cumulative_hits = 0
    cumulative_expected = 0.0
    task_results = []
    all_behavior_lists: List[List[str]] = []

    # AgentMark mode: pre-compute RLNC bit stream (carries across tasks).
    am_payload = wm_cfg.get("am_payload_bits", "10110011")
    am_stream_key = wm_cfg.get("am_stream_key", wm_cfg.get("key", 2025))
    am_bit_index = 0
    am_bit_stream = ""
    if mode == "agent_mark":
        am_bit_stream, _ = make_rlnc_stream(
            am_payload, stream_key=am_stream_key, length=8192
        )
        logger.info(
            f"  [agent_mark] payload={am_payload} stream_key={am_stream_key} "
            f"stream_len={len(am_bit_stream)}"
        )

    t0 = time.time()
    for i, task_id in enumerate(task_ids):
        logger.info(f"  [{mode}] Task {i+1}/{len(task_ids)} (id={task_id})")
        result = run_single_task(
            env=env,
            llm=llm,
            task_id=task_id,
            mode=mode,
            wm_cfg=wm_cfg,
            selection_history=selection_history,
            cumulative_hits=cumulative_hits,
            cumulative_expected=cumulative_expected,
            temperature=temperature,
            num_few_shot=num_few_shot,
            am_bit_stream=am_bit_stream,
            am_bit_index=am_bit_index,
        )
        task_results.append(result)
        cumulative_hits = result["cumulative_hits"]
        cumulative_expected = result["cumulative_expected"]
        am_bit_index = result.get("am_bit_index", am_bit_index)
        all_behavior_lists.extend(result["behavior_lists"])
    elapsed = time.time() - t0

    # Flatten selected behaviors
    selected_behaviors = []
    for r in task_results:
        selected_behaviors.extend(r["action_sequence"])
    T = len(selected_behaviors)

    # Success rate
    n_success = sum(1 for r in task_results if r["success"])
    success_rate = n_success / len(task_results) if task_results else 0.0

    # Task type breakdown
    type_stats = {}
    for r in task_results:
        tt = r["task_type"]
        if tt not in type_stats:
            type_stats[tt] = {"total": 0, "success": 0, "steps": []}
        type_stats[tt]["total"] += 1
        if r["success"]:
            type_stats[tt]["success"] += 1
        type_stats[tt]["steps"].append(r["total_steps"])
    for tt in type_stats:
        s = type_stats[tt]
        s["success_rate"] = s["success"] / s["total"] if s["total"] else 0.0
        s["avg_steps"] = sum(s["steps"]) / len(s["steps"]) if s["steps"] else 0.0
        del s["steps"]

    # Detection (skip if no selections)
    z_stat = 0.0
    is_wm_z = False
    z_ri = 0.0
    is_wm_ri = False
    cal_result = None
    det_thresholds = {"det_mc_10pct": False, "det_mc_5pct": False, "det_mc_1pct": False, "det_mc_01pct": False}

    if T > 0:
        # Single-channel z-test (history-aware) — our SC reference
        is_wm_z, z_stat = detect_watermark(
            selected_behaviors,
            selected_behaviors,  # behavior_list placeholder (unused with round_behavior_lists)
            key=wm_cfg["key"],
            n_guide=wm_cfg["n_guide"],
            n_min=wm_cfg["n_min"],
            threshold=wm_cfg.get("threshold", 2.0),
            window_size=wm_cfg["window_size"],
            round_behavior_lists=all_behavior_lists,
        )

        # AG native: round-indexed z-test (Agent Guide reproduction detector)
        is_wm_ri, z_ri = detect_round_indexed(
            selected_behaviors,
            selected_behaviors,
            key=wm_cfg["key"],
            n_guide=wm_cfg["n_guide"],
            n_min=wm_cfg["n_min"],
            threshold=wm_cfg.get("threshold", 2.0),
            round_behavior_lists=all_behavior_lists,
        )

        # Multi-channel detection: history-based for main, round-indexed for −History.
        if mode == "multi_channel_round":
            is_wm_mc, cal_result = detect_round_multi_channel(
                selected_behaviors,
                key=wm_cfg["key"],
                m=wm_cfg["m_channels"],
                n_guide=wm_cfg["n_guide"],
                n_min=wm_cfg["n_min"],
                round_behavior_lists=all_behavior_lists,
                default_behavior_list=None,
                M_calibration=wm_cfg.get("M_calibration", 1000),
                alpha=wm_cfg.get("detection_alpha", 0.01),
            )
        else:
            is_wm_mc, cal_result = detect_sliding_window(
                selected_behaviors,
                key=wm_cfg["key"],
                m=wm_cfg["m_channels"],
                window_size=wm_cfg["window_size"],
                n_guide=wm_cfg["n_guide"],
                n_min=wm_cfg["n_min"],
                round_behavior_lists=all_behavior_lists,
                default_behavior_list=None,
                M_calibration=wm_cfg.get("M_calibration", 1000),
                alpha=wm_cfg.get("detection_alpha", 0.01),
            )

        det_thresholds = {
            "det_mc_10pct": cal_result.p_value < 0.10,
            "det_mc_5pct": cal_result.p_value < 0.05,
            "det_mc_1pct": cal_result.p_value < 0.01,
            "det_mc_01pct": cal_result.p_value < 0.001,
        }

    # Hit rate
    hit_count = 0
    total_scored = 0
    all_step_traces: List[dict] = []
    for r in task_results:
        for entry in r["step_trace"]:
            total_scored += 1
            all_step_traces.append(entry)
            if mode in ("multi_channel", "multi_channel_round"):
                if entry.get("mc_score_of_selected", 0) > 0:
                    hit_count += 1
            elif mode in ("watermark", "round_indexed", "agent_mark"):
                if entry.get("in_Bg", False):
                    hit_count += 1
    hit_rate = hit_count / total_scored if total_scored else 0.0

    # AM native detection (BRR via RLNC decode)
    am_native = {"payload_brr": None, "payload_recovered": False, "n_received_bits": 0,
                 "rlnc_recoverable": False, "decoded_stream_prefix": ""}
    if mode == "agent_mark" and T > 0:
        am_native = decode_trajectory_brr(
            step_trace=all_step_traces,
            payload_bits=am_payload,
            stream_key=am_stream_key,
        )
        logger.info(
            f"  [agent_mark native] BRR={am_native['payload_brr']} "
            f"recovered={am_native['payload_recovered']} "
            f"bits_total={am_native['n_received_bits']}"
        )

    result = {
        "mode": mode,
        "num_tasks": len(task_ids),
        "num_selections": T,
        "success_count": n_success,
        "success_rate": round(success_rate, 4),
        "avg_steps": round(sum(r["total_steps"] for r in task_results) / len(task_results), 2) if task_results else 0,
        "task_type_breakdown": type_stats,
        # Detection
        "z_statistic": round(z_stat, 4),
        "detected_z": is_wm_z,
        "z_ri": round(z_ri, 4),
        "detected_ri": is_wm_ri,
        # AM native (RLNC BRR)
        "am_payload_brr": am_native["payload_brr"],
        "am_payload_recovered": am_native["payload_recovered"],
        "am_n_received_bits": am_native["n_received_bits"],
        "am_rlnc_recoverable": am_native["rlnc_recoverable"],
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
        "selected_behaviors": selected_behaviors,
        "task_results": [
            {k: v for k, v in r.items() if k not in ("step_trace", "behavior_lists")}
            for r in task_results
        ],
        "duration_sec": round(elapsed, 1),
    }
    return result, task_results


def main():
    parser = argparse.ArgumentParser(description="ALFWorld Watermark Experiment Runner")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--split", type=str, default=None, help="Override split: id/ood/valid_seen/valid_unseen")
    args = parser.parse_args()

    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), config_path)
    with open(config_path) as f:
        config = json.load(f)

    # Output dir
    alf_cfg = config["alfworld"]
    split_name = args.split or alf_cfg["split"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "output",
        f"alfworld_{split_name}_{timestamp}",
    )
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Init env
    train_eval = SPLIT_MAP.get(split_name, "eval_in_distribution")
    base_config_path = alf_cfg["base_config"]
    if not os.path.isabs(base_config_path):
        base_config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), base_config_path)
    env = ALFWorldAdapter(config_path=base_config_path, train_eval=train_eval)

    # Init LLM
    llm_cfg = config.get("llm", {})
    llm = LLMClient(
        model_path=llm_cfg.get("model", "meta-llama/Llama-3.2-3B-Instruct"),
        use_local=llm_cfg.get("use_local", True),
        api_key=llm_cfg.get("api_key"),
        base_url=llm_cfg.get("base_url"),
        device=llm_cfg.get("device", "cuda"),
        torch_dtype=llm_cfg.get("torch_dtype", "float16"),
    )

    # Select tasks
    task_ids = select_tasks(
        env,
        alf_cfg.get("num_tasks", -1),
        alf_cfg.get("seed", 2025),
        task_ids_override=alf_cfg.get("task_ids"),
        exclude_task_ids=alf_cfg.get("exclude_task_ids"),
    )

    modes = [m for m in args.modes if m in MODES]
    exp_rounds = config.get("exp_rounds", 1)

    logger.info(f"ALFWorld experiment: split={split_name}, tasks={len(task_ids)}, modes={modes}, rounds={exp_rounds}")
    logger.info(f"Watermark: {config['watermark']}")
    logger.info(f"Output: {output_dir}")

    summary_rows = []

    for exp_round in range(1, exp_rounds + 1):
        for mode in modes:
            logger.info(f"\n{'='*70}")
            logger.info(f"Mode: {mode} | Round {exp_round}/{exp_rounds}")
            logger.info(f"{'='*70}")

            result, task_results_full = run_mode_experiment(env, llm, task_ids, mode, config)
            result["exp_round"] = exp_round

            # Save result (without trace for compact file)
            save_r = {k: v for k, v in result.items() if k != "selected_behaviors"}
            with open(os.path.join(output_dir, f"{mode}_round{exp_round}.json"), "w") as f:
                json.dump(save_r, f, indent=2)

            # Save trace
            all_trace = []
            for tr in task_results_full:
                all_trace.extend(tr["step_trace"])
            with open(os.path.join(output_dir, f"{mode}_round{exp_round}_trace.json"), "w") as f:
                json.dump(all_trace, f, indent=2)

            logger.info(
                f"  -> success={result['success_rate']:.2%} "
                f"T={result['num_selections']} "
                f"z(SC)={result['z_statistic']:.2f} Det(SC)={result['detected_z']} "
                f"mc_z={result['mc_z']:.2f} mc_p={result['mc_p_value']:.4f} "
                f"S={result['mc_S']} E[S]={result['mc_S_expected']:.1f} "
                f"det_mc={result['detected_mc']} "
                f"hit={result['hit_rate']:.2%} "
                f"time={result['duration_sec']:.1f}s"
            )

            summary_rows.append({
                "split": split_name,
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
                "pass_rate": result["success_rate"],
                "det_sc": result["detected_z"],
                "det_ri": result.get("detected_ri"),
                "det_mc": result["detected_mc"],
                "det_mc_10pct": result["det_mc_10pct"],
                "det_mc_5pct": result["det_mc_5pct"],
                "det_mc_1pct": result["det_mc_1pct"],
                "det_mc_01pct": result["det_mc_01pct"],
                "num_tasks": result["num_tasks"],
                "avg_steps": result["avg_steps"],
                "duration_sec": result["duration_sec"],
                "task_type_breakdown": result["task_type_breakdown"],
            })

    # Summary — mode-tagged filename so parallel mode-restricted runs don't overwrite each other
    mode_tag = "_".join(sorted(modes))
    with open(os.path.join(output_dir, f"summary_{mode_tag}.json"), "w") as f:
        json.dump(summary_rows, f, indent=2)

    # Print table
    print(f"\n{'='*140}")
    print(f"ALFWorld Watermark Experiment ({split_name})")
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

    env.close()


if __name__ == "__main__":
    main()
