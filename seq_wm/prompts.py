"""
Prompt templates for Agent Guide.
Supports both social media mode (original) and tool-calling mode (ToolBench).
Includes ReAct-style multi-step prompts for ToolBench.
"""

import json
from typing import Dict, List, Optional


# ==============================================================================
# Social Media Mode (Original)
# ==============================================================================

def event_generation_prompt(persona_desc: str, memory_text: str) -> List[dict]:
    """Generate a social media event for the agent to react to."""
    return [
        {
            "role": "system",
            "content": (
                "You are a social media event simulator. Generate a realistic social media event "
                "(e.g., encountering a post, receiving a notification, seeing trending content) "
                "that the user described below might encounter. "
                "Output ONLY the event description in 1-2 sentences. No explanation."
            ),
        },
        {
            "role": "user",
            "content": (
                f"User Profile:\n{persona_desc}\n\n"
                f"Recent Activity:\n{memory_text}\n\n"
                "Generate a new social media event for this user."
            ),
        },
    ]


def behavior_probability_prompt(
    persona_desc: str, event: str, behavior_list: List[str], memory_text: str
) -> List[dict]:
    """Ask LLM to output probability distribution over behaviors."""
    behavior_str = ", ".join(f'"{b}"' for b in behavior_list)
    return [
        {
            "role": "system",
            "content": (
                "You are a social media behavior analyst. Given a user profile and an event, "
                "output a probability distribution over the behavior list. "
                "The probabilities must sum to 1.0.\n\n"
                f"Behavior list: [{behavior_str}]\n\n"
                "Output ONLY a JSON object mapping each behavior to its probability. Example:\n"
                '{"liking": 0.3, "bookmarking": 0.2, "sharing": 0.15, "commenting": 0.15, "browsing": 0.1, "downloading": 0.1}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"User Profile:\n{persona_desc}\n\n"
                f"Event:\n{event}\n\n"
                f"Recent Activity:\n{memory_text}\n\n"
                "What is the probability distribution over the behaviors for this user reacting to this event?"
            ),
        },
    ]


def action_execution_prompt(
    persona_desc: str, event: str, selected_behavior: str, memory_text: str
) -> List[dict]:
    """Generate a specific action description for the selected behavior."""
    return [
        {
            "role": "system",
            "content": (
                "You are a social media action simulator. Given a user profile, an event, and a "
                "selected high-level behavior, generate a specific action description. "
                "The action should be natural and consistent with the user's personality.\n"
                "Output ONLY the action description in 1-2 sentences. No explanation."
            ),
        },
        {
            "role": "user",
            "content": (
                f"User Profile:\n{persona_desc}\n\n"
                f"Event:\n{event}\n\n"
                f"Selected Behavior: {selected_behavior}\n\n"
                f"Recent Activity:\n{memory_text}\n\n"
                "Describe the specific action the user takes."
            ),
        },
    ]


# ==============================================================================
# Tool-Calling Mode (ToolBench)
# ==============================================================================

def tool_selection_probability_prompt(
    event: str, behavior_list: List[str], memory_text: str
) -> List[dict]:
    """Ask LLM to output probability distribution over available tools/APIs."""
    behavior_str = ", ".join(f'"{b}"' for b in behavior_list)
    example = {b: round(1.0 / len(behavior_list), 2) for b in behavior_list}
    import json
    example_str = json.dumps(example)
    return [
        {
            "role": "system",
            "content": (
                "You are an AI agent that selects which API/tool to call to accomplish a task. "
                "Given a user query and a list of available tools, output a probability distribution "
                "indicating how likely you are to choose each tool as the NEXT action. "
                "The probabilities must sum to 1.0.\n\n"
                f"Available tools: [{behavior_str}]\n\n"
                "Output ONLY a JSON object mapping each tool to its probability. Example:\n"
                f"{example_str}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"User Query:\n{event}\n\n"
                f"Previous Actions:\n{memory_text}\n\n"
                "What is the probability distribution over the tools for the next action?"
            ),
        },
    ]


def tool_action_execution_prompt(
    event: str, selected_tool: str, memory_text: str
) -> List[dict]:
    """Generate a description of executing the selected tool."""
    return [
        {
            "role": "system",
            "content": (
                "You are an AI agent executing API calls. Given a user query and a selected tool, "
                "describe what parameters you would pass and what you expect the tool to return. "
                "Output ONLY the action description in 1-2 sentences. No explanation."
            ),
        },
        {
            "role": "user",
            "content": (
                f"User Query:\n{event}\n\n"
                f"Selected Tool: {selected_tool}\n\n"
                f"Previous Actions:\n{memory_text}\n\n"
                "Describe how you would call this tool."
            ),
        },
    ]


# ==============================================================================
# ReAct Mode (ToolBench multi-step)
# ==============================================================================

def _format_tool_list(behavior_list: List[str]) -> str:
    """Format available tools as a numbered list with Finish action."""
    lines = []
    for idx, tool in enumerate(behavior_list, 1):
        lines.append(f"{idx}. {tool}")
    lines.append(f"{len(behavior_list) + 1}. Finish: call when you have enough information to answer the query.")
    return "\n".join(lines)


def react_system_prompt() -> str:
    """System prompt for ReAct-style tool-calling agent."""
    return (
        "You are a tool-use agent that solves user queries by calling APIs step by step.\n"
        "At each step, first write a short Thought (1-2 sentences of reasoning), "
        "then output a JSON block with the key \"action_weights\" mapping EVERY available tool "
        "(including Finish) to a probability indicating how likely you would choose it next. "
        "Probabilities must sum to 1.0.\n\n"
        "Format:\n"
        "Thought: <your reasoning about what to do next>\n"
        "```json\n"
        "{\"action_weights\": {\"tool_A\": 0.4, \"tool_B\": 0.3, \"Finish\": 0.3}}\n"
        "```\n\n"
        "Rules:\n"
        "- Call Finish when you have gathered enough information to answer the query.\n"
        "- Do not call the same tool with identical intent twice in a row.\n"
        "- Use observations from previous steps to inform your next action."
    )


def react_first_step_prompt(
    query: str,
    behavior_list: List[str],
) -> List[dict]:
    """Build the initial messages for a ReAct episode."""
    tool_list_str = _format_tool_list(behavior_list)
    return [
        {"role": "system", "content": react_system_prompt()},
        {
            "role": "user",
            "content": (
                f"User Query: {query}\n\n"
                f"Available Tools:\n{tool_list_str}\n\n"
                "Begin solving. Output your Thought and action_weights."
            ),
        },
    ]


def react_observation_message(tool_name: str, observation: str) -> dict:
    """Format a tool observation as a user message to append to conversation."""
    return {
        "role": "user",
        "content": f"Observation from {tool_name}:\n{observation}\n\nContinue. Output your next Thought and action_weights.",
    }


def react_simulate_observation_prompt(
    query: str, tool_name: str, step_history: List[Dict[str, str]]
) -> List[dict]:
    """Ask LLM to simulate a realistic tool observation."""
    history_str = ""
    if step_history:
        parts = []
        for s in step_history[-3:]:
            parts.append(f"- Called {s['tool']}: {s.get('observation', '')[:100]}")
        history_str = "\n".join(parts)

    return [
        {
            "role": "system",
            "content": (
                "You simulate API responses. Given a user query and a tool that was called, "
                "generate a realistic but brief observation (what the API would return). "
                "Output ONLY the observation in 2-3 sentences. Be specific and factual."
            ),
        },
        {
            "role": "user",
            "content": (
                f"User Query: {query}\n"
                f"Tool Called: {tool_name}\n"
                f"Previous Steps:\n{history_str}\n\n"
                "Generate the API response observation."
            ),
        },
    ]


def react_parse_action_weights(
    response: str, behavior_list: List[str]
) -> Optional[Dict[str, float]]:
    """
    Parse ReAct LLM response to extract action_weights.
    Tries JSON block extraction, then falls back to regex.
    """
    import re

    all_actions = list(behavior_list) + ["Finish"]

    # Try ```json ... ``` block
    json_block = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
    if json_block:
        try:
            data = json.loads(json_block.group(1))
            weights = data.get("action_weights", data)
            return _normalize_weights(weights, all_actions)
        except (json.JSONDecodeError, ValueError):
            pass

    # Try any JSON object in the response
    json_match = re.search(r'\{[^{}]*"action_weights"[^{}]*\{([^{}]+)\}[^{}]*\}', response, re.DOTALL)
    if json_match:
        try:
            inner = "{" + json_match.group(1) + "}"
            weights = json.loads(inner)
            return _normalize_weights(weights, all_actions)
        except (json.JSONDecodeError, ValueError):
            pass

    # Simple JSON object fallback
    json_match = re.search(r'\{[^{}]+\}', response)
    if json_match:
        try:
            weights = json.loads(json_match.group())
            if any(k in weights for k in all_actions):
                return _normalize_weights(weights, all_actions)
        except (json.JSONDecodeError, ValueError):
            pass

    return None


def _normalize_weights(
    weights: Dict[str, float], all_actions: List[str]
) -> Optional[Dict[str, float]]:
    """Normalize extracted weights to a valid distribution over all_actions."""
    result = {}
    for action in all_actions:
        for key, val in weights.items():
            if action.lower() == key.lower() or action in key or key in action:
                try:
                    result[action] = float(val)
                except (ValueError, TypeError):
                    pass
                break

    if not result:
        return None

    total = sum(result.values())
    if total <= 0:
        return None
    result = {k: v / total for k, v in result.items()}
    for action in all_actions:
        if action not in result:
            result[action] = 0.0
    return result
