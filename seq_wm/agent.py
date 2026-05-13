"""
my_wm Agent.

Supports three modes:
  - mode="baseline": no watermark (control).
  - mode="watermark": single-channel history-aware watermark (BASELINE
    for ablation; the original v1 of this project).
  - mode="multi_channel": multi-channel sliding-window watermark
    (MAIN METHOD; NeurIPS contribution).

The trace produced by run_round() is shaped to be friendly for both
detectors:
  - For mode="watermark", the verifier reconstructs the chain via
    watermark.compute_z_statistic.
  - For mode="multi_channel", the verifier runs the position-agnostic
    detector in detection.py.
"""

import logging
from typing import Dict, List, Optional

from .memory import AgentMemory
from .profiles import BEHAVIOR_LIST
from .llm_client import LLMClient, parse_behavior_probabilities
from .prompts import (
    event_generation_prompt,
    behavior_probability_prompt,
    action_execution_prompt,
    tool_selection_probability_prompt,
    tool_action_execution_prompt,
    react_first_step_prompt,
    react_observation_message,
    react_simulate_observation_prompt,
    react_parse_action_weights,
)
from .watermark import (
    history_aware_selection,
    baseline_selection,
    multi_channel_selection,
    multi_channel_round_indexed_selection,
    round_indexed_selection,
)
from .agentmark_adapter import agentmark_selection, make_rlnc_stream

logger = logging.getLogger(__name__)


class MyWmAgent:
    """
    Watermarked agent with three operating modes (see module docstring).
    """

    def __init__(
        self,
        profile: dict,
        llm_client: LLMClient,
        behavior_list: List[str] = None,
        mode: str = "multi_channel",
        key: int = 2025,
        # Single-channel baseline params
        gamma_base: float = 0.5,
        gamma_min: float = 0.3,
        gamma_max: float = 1.5,
        alpha: float = 0.5,
        n_guide: int = 3,
        n_min: int = 2,
        window_size: int = 3,
        delta: float = 0.05,
        # Multi-channel params
        m_channels: int = 4,
        gamma_mc: float = 0.5,
        # AgentMark params
        am_payload_bits: str = "10110011",
        am_stream_key: int = 2025,
        # Common
        temperature: float = 0.7,
        max_retries: int = 3,
        data_mode: str = "social_media",
        external_events: Optional[List[Dict]] = None,
        # ReAct params
        max_steps_per_episode: int = 6,
    ):
        self.profile = profile
        self.llm = llm_client
        self.behavior_list = behavior_list or BEHAVIOR_LIST
        self.mode = mode
        _valid_modes = ("baseline", "watermark", "multi_channel", "multi_channel_round", "round_indexed", "agent_mark")
        if self.mode not in _valid_modes:
            raise ValueError(
                f"Unknown mode '{self.mode}'. Choose from {_valid_modes}."
            )
        self.key = key

        # Single-channel
        self.gamma_base = gamma_base
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.alpha = alpha
        self.n_guide = n_guide
        self.n_min = n_min
        self.window_size = window_size
        self.delta = delta

        # Multi-channel
        self.m_channels = m_channels
        self.gamma_mc = gamma_mc

        # AgentMark RLNC bit stream (lazy: only init if mode==agent_mark)
        self.am_payload_bits = am_payload_bits
        self.am_stream_key = am_stream_key
        self.am_bit_index = 0
        self.am_bit_stream = ""
        # Counter that increments only on actual agent_mark watermark steps
        # (i.e., excluding Finish in ReAct). Used as round_num for the AM
        # encoder so the verifier-unaware decoder can reconstruct the same
        # round_num purely from surviving_pos in the trace.
        self.am_step_counter = 0
        # Same idea for the multi_channel_round (−History) ablation: encoder
        # keys on round_num, so the verifier-unaware detector at surviving_pos
        # can match only if Finish steps don't bump the encoder's counter.
        self.mc_round_step_counter = 0
        if self.mode == "agent_mark":
            self.am_bit_stream, _ = make_rlnc_stream(
                am_payload_bits, stream_key=am_stream_key, length=8192
            )

        self.temperature = temperature
        self.max_retries = max_retries
        self.data_mode = data_mode
        self.external_events = external_events or []
        self.max_steps_per_episode = max_steps_per_episode

        self.memory = AgentMemory(
            persona=profile,
            behavior_list=self.behavior_list,
        )

        # Per-trajectory state
        self.selection_history: List[str] = []
        self.cumulative_hits: int = 0          # used by single-channel adaptive gamma
        self.cumulative_expected: float = 0.0  # used by single-channel adaptive gamma

        self.trace: List[dict] = []
        self.episodes: List[dict] = []  # ReAct episode records

    # ------------------------------------------------------------------
    # Per-round helpers
    # ------------------------------------------------------------------

    def _get_round_context(self, round_num: int) -> tuple:
        """Get event and behavior list for this round."""
        if self.data_mode == "toolbench" and self.external_events:
            idx = (round_num - 1) % len(self.external_events)
            entry = self.external_events[idx]
            return entry["event"], entry["behavior_list"]
        else:
            persona_desc = self.memory.format_persona_for_prompt()
            memory_text = self.memory.format_memory_for_prompt()
            event = self._generate_event(persona_desc, memory_text)
            return event, self.behavior_list

    def run_round(self, round_num: int) -> dict:
        memory_text = self.memory.format_memory_for_prompt()

        event, round_behaviors = self._get_round_context(round_num)
        logger.info(f"  Round {round_num} | Event: {event[:80]}...")
        logger.info(
            f"  Round {round_num} | Behaviors ({len(round_behaviors)}): {round_behaviors}"
        )

        probabilities = self._get_behavior_probabilities(event, round_behaviors, memory_text)
        logger.info(f"  Round {round_num} | Probabilities: {probabilities}")

        effective_n_guide = min(self.n_guide, len(round_behaviors))
        effective_n_min = min(self.n_min, len(round_behaviors))

        # Defaults shared across modes
        Bg: list = []                # single-channel guided set
        subsets: list = []           # multi-channel subsets
        modified_probs: Dict[str, float] = probabilities
        gamma_used: float = 0.0
        score_of_selected: int = 0
        in_Bg: Optional[bool] = None

        if self.mode == "watermark":
            selected, Bg, modified_probs, gamma_used = history_aware_selection(
                behavior_list=round_behaviors,
                probabilities=probabilities,
                key=self.key,
                round_num=round_num,
                history=self.selection_history,
                cumulative_hits=self.cumulative_hits,
                cumulative_expected=self.cumulative_expected,
                gamma_base=self.gamma_base,
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                gamma_min=self.gamma_min,
                gamma_max=self.gamma_max,
                alpha=self.alpha,
                window_size=self.window_size,
                delta=self.delta,
            )
            in_Bg = selected in Bg
            p0_r = (
                min(max(effective_n_guide, effective_n_min), len(round_behaviors))
                / len(round_behaviors)
            )
            self.cumulative_expected += p0_r
            if in_Bg:
                self.cumulative_hits += 1

        elif self.mode == "multi_channel":
            selected, subsets, modified_probs, score_of_selected = multi_channel_selection(
                behavior_list=round_behaviors,
                probabilities=probabilities,
                key=self.key,
                history=self.selection_history,
                gamma=self.gamma_mc,
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                m=self.m_channels,
                window_size=self.window_size,
                delta=self.delta,
            )
            gamma_used = self.gamma_mc
            in_Bg = score_of_selected > 0

        elif self.mode == "multi_channel_round":
            selected, subsets, modified_probs, score_of_selected = multi_channel_round_indexed_selection(
                behavior_list=round_behaviors,
                probabilities=probabilities,
                key=self.key,
                round_num=round_num,
                gamma=self.gamma_mc,
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                m=self.m_channels,
                delta=self.delta,
            )
            gamma_used = self.gamma_mc
            in_Bg = score_of_selected > 0

        elif self.mode == "round_indexed":
            selected, Bg, modified_probs, gamma_used = round_indexed_selection(
                behavior_list=round_behaviors,
                probabilities=probabilities,
                key=self.key,
                round_num=round_num,
                gamma=self.gamma_base,
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                delta=self.delta,
            )
            in_Bg = selected in Bg

        elif self.mode == "agent_mark":
            self.am_step_counter += 1
            am_round = self.am_step_counter
            bi_before = self.am_bit_index
            selected, target_list, bits_emb, ctx_used, self.am_bit_index = agentmark_selection(
                probabilities=probabilities,
                bit_stream=self.am_bit_stream,
                bit_index=self.am_bit_index,
                history=self.selection_history,
                round_num=am_round,
                window_size=self.window_size,
            )
            Bg = target_list  # treat AM target bin as Bg analog
            in_Bg = True  # AM picks from target by construction
            # Stash AM-specific fields on the trace dict by reusing the modified_probs slot
            modified_probs = probabilities  # AM doesn't shift the marginal in this slot
            # Save AM fields to round_data via shared dict below — capture in locals
            _am_fields = {
                "am_target_list": target_list,
                "am_bits_embedded": bits_emb,
                "am_context_used": ctx_used,
                "am_bit_index_before": bi_before,
                "am_round_num": am_round,
            }
            # We need to attach _am_fields to round_data; do it after dict construction.

        else:  # baseline (no watermark)
            selected = baseline_selection(
                behavior_list=round_behaviors,
                probabilities=probabilities,
                round_num=round_num,
            )

        self.selection_history.append(selected)

        logger.info(
            f"  Round {round_num} | Selected: {selected} (mode={self.mode}, "
            f"gamma={gamma_used:.3f})"
        )

        action = self._generate_action(event, selected, memory_text)
        logger.info(f"  Round {round_num} | Action: {action[:80]}...")

        self.memory.add_reflection(event, selected, action)

        round_data = {
            "round": round_num,
            "event": event,
            "behavior_list": round_behaviors,
            "raw_probabilities": probabilities,
            "mode": self.mode,
            "selected_behavior": selected,
            "modified_probabilities": modified_probs,
            "gamma_used": gamma_used,
            "action": action,
            "history_window": self.selection_history[-self.window_size :],
            # mode-specific fields
            "guided_subset_Bg": Bg,
            "in_Bg": in_Bg,
            "cumulative_hits": self.cumulative_hits,
            "cumulative_expected": round(self.cumulative_expected, 4),
            "mc_subsets": subsets,
            "mc_score_of_selected": score_of_selected,
            "mc_m": self.m_channels if self.mode == "multi_channel" else None,
        }
        if self.mode == "agent_mark":
            round_data.update(_am_fields)
        self.trace.append(round_data)
        return round_data

    def run(self, num_rounds: int = 50) -> List[dict]:
        logger.info(
            f"Starting my_wm {self.mode} run: "
            f"{self.profile.get('name', '?')} for {num_rounds} rounds"
        )
        if self.data_mode == "react":
            return self._run_react(num_rounds)

        if self.data_mode == "toolbench":
            num_rounds = min(num_rounds, len(self.external_events))
            logger.info(f"  ToolBench mode: using {num_rounds} queries as rounds")
        for r in range(1, num_rounds + 1):
            self.run_round(r)
        return self.trace

    # ------------------------------------------------------------------
    # ReAct episode-based execution
    # ------------------------------------------------------------------

    def _run_react(self, max_episodes: int) -> List[dict]:
        """Run ReAct-style multi-step episodes over ToolBench queries."""
        num_episodes = min(max_episodes, len(self.external_events))
        logger.info(f"  ReAct mode: {num_episodes} episodes, max {self.max_steps_per_episode} steps each")

        global_step = 0
        for ep_idx in range(num_episodes):
            entry = self.external_events[ep_idx]
            query = entry["event"]
            behavior_list = entry["behavior_list"]

            logger.info(f"\n  Episode {ep_idx+1}/{num_episodes} | Query: {query[:80]}...")

            episode_trace = self._run_single_episode(
                query, behavior_list, ep_idx, global_step
            )
            self.episodes.append({
                "episode_idx": ep_idx,
                "query": query,
                "behavior_list": behavior_list,
                "steps": episode_trace,
                "num_steps": len(episode_trace),
            })
            global_step += len(episode_trace)

        logger.info(
            f"  ReAct complete: {num_episodes} episodes, "
            f"{len(self.selection_history)} total tool selections"
        )
        return self.trace

    def _run_single_episode(
        self,
        query: str,
        behavior_list: List[str],
        ep_idx: int,
        global_step_offset: int,
    ) -> List[dict]:
        """Execute one ReAct episode: Thought → Action → Observation loop."""
        messages = react_first_step_prompt(query, behavior_list)
        step_history: List[Dict[str, str]] = []
        episode_trace = []

        for step in range(self.max_steps_per_episode):
            round_num = global_step_offset + step + 1

            # Get LLM response (Thought + action_weights)
            response = self._llm_generate_with_retry(messages)
            probabilities = react_parse_action_weights(response, behavior_list)
            if probabilities is None:
                logger.warning(f"    Step {step+1}: parse failed, using uniform")
                all_actions = list(behavior_list) + ["Finish"]
                probabilities = {a: 1.0 / len(all_actions) for a in all_actions}

            # Check if Finish is the dominant action (> 0.5 prob and mode is baseline)
            # or let the watermark mechanism decide
            finish_prob = probabilities.get("Finish", 0.0)

            # Separate Finish from tool probabilities for watermark selection
            tool_probs = {k: v for k, v in probabilities.items() if k != "Finish"}
            tool_prob_total = sum(tool_probs.values())

            # Decide: finish or select a tool
            mc_score = 0
            in_Bg = False
            if self.mode == "baseline":
                import random as _rand
                if _rand.random() < finish_prob:
                    selected = "Finish"
                else:
                    if tool_prob_total > 0:
                        tool_probs_norm = {k: v / tool_prob_total for k, v in tool_probs.items()}
                    else:
                        tool_probs_norm = {k: 1.0 / len(tool_probs) for k in tool_probs}
                    selected = baseline_selection(
                        behavior_list=behavior_list,
                        probabilities=tool_probs_norm,
                        round_num=round_num,
                    )
            else:
                # For watermark modes: if Finish prob > threshold, end episode
                if finish_prob > 0.6 and step > 0:
                    selected = "Finish"
                else:
                    # Normalize tool probs and apply watermark
                    if tool_prob_total > 0:
                        tool_probs_norm = {k: v / tool_prob_total for k, v in tool_probs.items()}
                    else:
                        tool_probs_norm = {k: 1.0 / len(tool_probs) for k in tool_probs}
                    selected, mc_score, in_Bg, am_meta = self._watermark_select(
                        behavior_list, tool_probs_norm, round_num
                    )

            # Build trace entry
            trace_entry = self._build_react_trace_entry(
                ep_idx, step, round_num, query, behavior_list,
                probabilities, response, selected,
                mc_score=mc_score if self.mode != "baseline" else 0,
                in_Bg=in_Bg if self.mode != "baseline" else False,
                am_meta=am_meta if self.mode != "baseline" else None,
            )
            episode_trace.append(trace_entry)
            self.trace.append(trace_entry)

            if selected == "Finish":
                logger.info(f"    Step {step+1}: Finish (episode done)")
                break

            # Record selection for watermark history
            self.selection_history.append(selected)
            step_history.append({"tool": selected, "observation": ""})

            logger.info(f"    Step {step+1}: {selected}")

            # Simulate tool observation
            observation = self._simulate_observation(query, selected, step_history)
            step_history[-1]["observation"] = observation

            # Append assistant response + observation to conversation
            messages.append({"role": "assistant", "content": response})
            messages.append(react_observation_message(selected, observation))

        return episode_trace

    def _watermark_select(
        self, behavior_list: List[str], probabilities: Dict[str, float], round_num: int
    ) -> tuple:
        """Apply watermark selection. Returns (selected, mc_score, in_Bg, am_meta).

        am_meta is None for non-agent_mark modes; for agent_mark it carries
        the per-step fields needed for AM's BRR decoder (am_context_used,
        am_bit_index_before, am_round_num, am_bits_embedded, am_target_list).
        """
        effective_n_guide = min(self.n_guide, len(behavior_list))
        effective_n_min = min(self.n_min, len(behavior_list))
        mc_score = 0
        in_Bg = False
        am_meta = None

        if self.mode == "multi_channel":
            selected, subsets, modified_probs, score = multi_channel_selection(
                behavior_list=behavior_list,
                probabilities=probabilities,
                key=self.key,
                history=self.selection_history,
                gamma=self.gamma_mc,
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                m=self.m_channels,
                window_size=self.window_size,
                delta=self.delta,
            )
            mc_score = score
            in_Bg = score > 0
        elif self.mode == "multi_channel_round":
            selected, subsets, modified_probs, score = multi_channel_round_indexed_selection(
                behavior_list=behavior_list,
                probabilities=probabilities,
                key=self.key,
                round_num=round_num,
                gamma=self.gamma_mc,
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                m=self.m_channels,
                delta=self.delta,
            )
            mc_score = score
            in_Bg = score > 0
        elif self.mode == "watermark":
            selected, Bg, modified_probs, gamma_used = history_aware_selection(
                behavior_list=behavior_list,
                probabilities=probabilities,
                key=self.key,
                round_num=round_num,
                history=self.selection_history,
                cumulative_hits=self.cumulative_hits,
                cumulative_expected=self.cumulative_expected,
                gamma_base=self.gamma_base,
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                gamma_min=self.gamma_min,
                gamma_max=self.gamma_max,
                alpha=self.alpha,
                window_size=self.window_size,
                delta=self.delta,
            )
            p0_r = min(max(effective_n_guide, effective_n_min), len(behavior_list)) / len(behavior_list)
            self.cumulative_expected += p0_r
            in_Bg = selected in Bg
            if in_Bg:
                self.cumulative_hits += 1
        elif self.mode == "round_indexed":
            selected, Bg, modified_probs, gamma_used = round_indexed_selection(
                behavior_list=behavior_list,
                probabilities=probabilities,
                key=self.key,
                round_num=round_num,
                gamma=self.gamma_base,
                n_guide=effective_n_guide,
                n_min=effective_n_min,
                delta=self.delta,
            )
            in_Bg = selected in Bg
        elif self.mode == "agent_mark":
            self.am_step_counter += 1
            am_round = self.am_step_counter
            bi_before = self.am_bit_index
            selected, target_list, bits_emb, ctx_used, self.am_bit_index = agentmark_selection(
                probabilities=probabilities,
                bit_stream=self.am_bit_stream,
                bit_index=self.am_bit_index,
                history=self.selection_history,
                round_num=am_round,
                window_size=self.window_size,
            )
            in_Bg = True
            mc_score = bits_emb  # repurpose mc_score field to carry bits_embedded for trace summary
            am_meta = {
                "am_target_list": target_list,
                "am_bits_embedded": bits_emb,
                "am_context_used": ctx_used,
                "am_bit_index_before": bi_before,
                "am_round_num": am_round,
            }
        else:
            selected = baseline_selection(
                behavior_list=behavior_list,
                probabilities=probabilities,
                round_num=round_num,
            )
        return selected, mc_score, in_Bg, am_meta

    def _build_react_trace_entry(
        self, ep_idx, step, round_num, query, behavior_list,
        probabilities, llm_response, selected,
        mc_score=0, in_Bg=False, am_meta=None,
    ) -> dict:
        """Build a trace entry compatible with existing detection pipeline."""
        entry = {
            "round": round_num,
            "episode_idx": ep_idx,
            "step_in_episode": step,
            "event": query,
            "behavior_list": behavior_list,
            "raw_probabilities": {k: v for k, v in probabilities.items() if k != "Finish"},
            "finish_prob": probabilities.get("Finish", 0.0),
            "mode": self.mode,
            "selected_behavior": selected,
            "llm_response": llm_response[:500],
            "history_window": self.selection_history[-self.window_size:],
            "mc_score_of_selected": mc_score,
            "in_Bg": in_Bg,
            "mc_m": self.m_channels if self.mode == "multi_channel" else None,
        }
        if am_meta:
            entry.update(am_meta)
        return entry

    def _simulate_observation(
        self, query: str, tool_name: str, step_history: List[Dict[str, str]]
    ) -> str:
        """Generate a simulated tool response via LLM."""
        messages = react_simulate_observation_prompt(query, tool_name, step_history)
        try:
            obs = self.llm.generate(messages, temperature=0.5, max_new_tokens=150)
            if obs and len(obs.strip()) > 5:
                return obs.strip()
        except Exception as e:
            logger.warning(f"Observation simulation failed: {e}")
        return f"{tool_name} returned relevant data for the query."

    def _llm_generate_with_retry(self, messages: List[dict]) -> str:
        """Generate LLM response with retries."""
        for attempt in range(self.max_retries):
            try:
                response = self.llm.generate(
                    messages, temperature=self.temperature, max_new_tokens=512
                )
                if response and len(response.strip()) > 5:
                    return response.strip()
            except Exception as e:
                logger.warning(f"LLM call attempt {attempt+1} failed: {e}")
        return '{"action_weights": {}}'

    def get_selected_behaviors(self) -> List[str]:
        if self.data_mode == "react":
            return [t["selected_behavior"] for t in self.trace if t["selected_behavior"] != "Finish"]
        return [t["selected_behavior"] for t in self.trace]

    def get_round_behavior_lists(self) -> List[List[str]]:
        if self.data_mode == "react":
            return [t["behavior_list"] for t in self.trace if t["selected_behavior"] != "Finish"]
        return [t["behavior_list"] for t in self.trace]

    # ------------------------------------------------------------------
    # LLM-driven event / probability / action helpers
    # ------------------------------------------------------------------

    def _generate_event(self, persona_desc: str, memory_text: str) -> str:
        messages = event_generation_prompt(persona_desc, memory_text)
        try:
            response = self.llm.generate(messages, temperature=self.temperature)
            if response and len(response.strip()) > 5:
                return response.strip()
        except Exception as e:
            logger.warning(f"Event generation failed: {e}")
        return "The user encounters a trending post on their social media feed about a popular topic."

    def _get_behavior_probabilities(
        self, event: str, round_behaviors: List[str], memory_text: str
    ) -> Dict[str, float]:
        if self.data_mode == "toolbench":
            messages = tool_selection_probability_prompt(event, round_behaviors, memory_text)
        else:
            persona_desc = self.memory.format_persona_for_prompt()
            messages = behavior_probability_prompt(persona_desc, event, round_behaviors, memory_text)

        for attempt in range(self.max_retries):
            try:
                response = self.llm.generate(messages, temperature=self.temperature)
                parsed = parse_behavior_probabilities(response, round_behaviors)
                if parsed:
                    return parsed
                logger.warning(f"  Attempt {attempt+1}: Could not parse probabilities from: {response[:200]}")
            except Exception as e:
                logger.warning(f"  Attempt {attempt+1}: LLM call failed: {e}")

        logger.warning("  Using uniform fallback distribution")
        n = len(round_behaviors)
        return {b: 1.0 / n for b in round_behaviors}

    def _generate_action(self, event: str, behavior: str, memory_text: str) -> str:
        if self.data_mode == "toolbench":
            messages = tool_action_execution_prompt(event, behavior, memory_text)
        else:
            persona_desc = self.memory.format_persona_for_prompt()
            messages = action_execution_prompt(persona_desc, event, behavior, memory_text)
        try:
            response = self.llm.generate(messages, temperature=self.temperature)
            if response and len(response.strip()) > 5:
                return response.strip()
        except Exception as e:
            logger.warning(f"Action generation failed: {e}")
        return f"The agent called {behavior}."
