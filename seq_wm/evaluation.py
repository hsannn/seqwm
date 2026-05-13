"""
ToolEval: LLM-as-judge utility evaluation for agent trajectories.

Judges whether the agent's actions successfully solved the user query.
Used to measure utility loss from watermark bias (detection-utility Pareto).
"""

import json
import logging
import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


def _load_env():
    """Load .env file from project root."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    if val and key.strip() not in os.environ:
                        os.environ[key.strip()] = val.strip()


class JudgeLLM:
    """OpenAI-compatible judge client for evaluation."""

    def __init__(self, model: str = None, api_key: str = None):
        _load_env()
        self.model = model or os.environ.get("JUDGE_MODEL", "gpt-5.4-mini")
        api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set. Add it to .env file.")
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)

    def generate(self, messages: List[dict], temperature: float = 0.0, max_new_tokens: int = 256) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_new_tokens,
        )
        return response.choices[0].message.content.strip()


class AnswerStatus(Enum):
    SOLVED = "Solved"
    UNSOLVED = "Unsolved"
    UNSURE = "Unsure"


@dataclass
class EvalResult:
    query: str
    status: AnswerStatus
    score: float
    reason: str
    episode_idx: int


JUDGE_SYSTEM_PROMPT = (
    "You are an evaluation assistant that judges whether an AI agent successfully "
    "solved a user's query by calling the appropriate tools. "
    "You must output a JSON object with exactly two keys:\n"
    '- "status": one of "Solved", "Unsolved", or "Unsure"\n'
    '- "reason": a brief (1-2 sentence) explanation\n\n'
    "Judging criteria:\n"
    "- Solved: The agent called relevant tools and gathered enough information to answer the query.\n"
    "- Unsolved: The agent failed to use appropriate tools, made errors, or did not address the query.\n"
    "- Unsure: The agent made partial progress but it's unclear if the query is fully answered.\n\n"
    "Do not be too strict. If the agent chose reasonable tools for the task, lean toward Solved."
)


def _build_judge_prompt(
    query: str,
    tools_used: List[str],
    behavior_list: List[str],
    num_steps: int,
) -> List[dict]:
    """Build the judge prompt for a single episode."""
    tools_str = " → ".join(tools_used) if tools_used else "(no tools called)"
    available_str = ", ".join(behavior_list)

    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Query: {query}\n\n"
                f"Available Tools: {available_str}\n\n"
                f"Agent's Tool Calls ({num_steps} steps): {tools_str}\n\n"
                "Did the agent solve the query? Output JSON with \"status\" and \"reason\"."
            ),
        },
    ]


def _parse_judge_response(response: str) -> tuple:
    """Parse judge LLM response into (AnswerStatus, reason)."""
    json_match = re.search(r'\{[^{}]+\}', response, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            status_str = data.get("status", "Unsure")
            reason = data.get("reason", "")
            for s in AnswerStatus:
                if s.value.lower() == status_str.lower():
                    return s, reason
            return AnswerStatus.UNSURE, reason
        except (json.JSONDecodeError, ValueError):
            pass

    response_lower = response.lower()
    if "solved" in response_lower and "unsolved" not in response_lower:
        return AnswerStatus.SOLVED, response[:200]
    elif "unsolved" in response_lower:
        return AnswerStatus.UNSOLVED, response[:200]
    return AnswerStatus.UNSURE, response[:200]


def evaluate_episode(
    query: str,
    tools_used: List[str],
    behavior_list: List[str],
    num_steps: int,
    episode_idx: int,
    llm_client,
    temperature: float = 0.0,
) -> EvalResult:
    """Evaluate a single episode using LLM-as-judge."""
    messages = _build_judge_prompt(query, tools_used, behavior_list, num_steps)

    try:
        response = llm_client.generate(
            messages, temperature=temperature, max_new_tokens=256
        )
        status, reason = _parse_judge_response(response)
    except Exception as e:
        logger.warning(f"Evaluation failed for episode {episode_idx}: {e}")
        status, reason = AnswerStatus.UNSURE, f"Evaluation error: {e}"

    score = {AnswerStatus.SOLVED: 1.0, AnswerStatus.UNSURE: 0.5, AnswerStatus.UNSOLVED: 0.0}[status]

    return EvalResult(
        query=query,
        status=status,
        score=score,
        reason=reason,
        episode_idx=episode_idx,
    )


def evaluate_trajectory(
    episodes: List[dict],
    llm_client=None,
    trace: List[dict] = None,
    evaluate_times: int = 1,
    temperature: float = 0.0,
    judge_client=None,
) -> Dict:
    """
    Evaluate all episodes in a trajectory.

    Args:
        episodes: list of episode dicts from agent.episodes
        llm_client: LLM client for judge calls (fallback if judge_client not provided)
        trace: full trace (to extract tools used per episode)
        evaluate_times: number of independent evaluation runs (for variance estimation)
        temperature: judge LLM temperature (0.0 for deterministic)
        judge_client: dedicated judge LLM (e.g., JudgeLLM with GPT-5.4-mini).
            If None, falls back to llm_client.

    Returns:
        Dict with pass_rate, per-episode results, and stats.
    """
    client = judge_client or llm_client
    if client is None:
        raise ValueError("Either judge_client or llm_client must be provided")

    all_run_scores = []

    for run_idx in range(evaluate_times):
        run_results = []
        for ep in episodes:
            ep_idx = ep["episode_idx"]
            query = ep["query"]
            behavior_list = ep["behavior_list"]
            num_steps = ep["num_steps"]

            tools_used = [
                t["selected_behavior"]
                for t in trace
                if t.get("episode_idx") == ep_idx and t["selected_behavior"] != "Finish"
            ]

            result = evaluate_episode(
                query=query,
                tools_used=tools_used,
                behavior_list=behavior_list,
                num_steps=num_steps,
                episode_idx=ep_idx,
                llm_client=client,
                temperature=temperature if evaluate_times > 1 else 0.0,
            )
            run_results.append(result)

        run_score = sum(r.score for r in run_results) / len(run_results) if run_results else 0.0
        all_run_scores.append(run_score)

    avg_pass_rate = sum(all_run_scores) / len(all_run_scores) if all_run_scores else 0.0

    last_results = run_results if evaluate_times >= 1 else []
    per_episode = [
        {
            "episode_idx": r.episode_idx,
            "query": r.query[:100],
            "status": r.status.value,
            "score": r.score,
            "reason": r.reason,
        }
        for r in last_results
    ]

    return {
        "pass_rate": round(avg_pass_rate, 4),
        "num_episodes": len(episodes),
        "evaluate_times": evaluate_times,
        "per_run_scores": [round(s, 4) for s in all_run_scores],
        "per_episode": per_episode,
    }
