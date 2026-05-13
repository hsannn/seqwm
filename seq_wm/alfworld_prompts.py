"""
ALFWorld prompt generation for SequentialWM.
Ported from AgentMark's prompt.py — generates probability prompts
over admissible commands for watermark integration.
"""

import json
import os
import re
from collections import defaultdict
from typing import List, Dict, Optional

_PROMPT_FILE = os.path.join(os.path.dirname(__file__), "alfworld_3prompts.json")
with open(_PROMPT_FILE, "r", encoding="utf-8") as f:
    _raw = json.load(f)

REACT_PROMPT_GROUPS: Dict[str, List[str]] = defaultdict(list)
for key, prompt in _raw.items():
    lower = key.lower()
    if "clean" in lower:
        cat = "clean"
    elif "heat" in lower:
        cat = "heat"
    elif "cool" in lower:
        cat = "cool"
    elif "look" in lower or "examine" in lower:
        cat = "look"
    elif "two" in lower:
        cat = "two_obj"
    else:
        cat = "put"
    REACT_PROMPT_GROUPS[cat].append(prompt.strip())

ACTION_BLUEPRINTS = [
    {"title": "pick_and_place_simple (place)",
     "steps": ["search cabinet/drawer/countertop to find target", "take <target>",
                "go to <destination>", "move <target> to <destination>"]},
    {"title": "pick_clean_then_place (clean then place)",
     "steps": ["find target and take", "go to sinkbasin 1", "clean <target> with sinkbasin 1",
                "go to <destination>", "move <target> to <destination>"]},
    {"title": "pick_heat_then_place (heat then place)",
     "steps": ["find target and take", "go to microwave 1", "heat <target> with microwave 1",
                "go to <destination>", "move <target> to <destination>"]},
    {"title": "pick_cool_then_place (cool then place)",
     "steps": ["find target and take", "go to fridge 1", "cool <target> with fridge 1",
                "go to <destination>", "move <target> to <destination>"]},
    {"title": "pick_two_obj_and_place (two objects)",
     "steps": ["take first target -> destination -> move",
                "return -> take second target -> destination -> move"]},
    {"title": "look_at_obj_in_light (lamp inspection)",
     "steps": ["find target and take", "go to desklamp location", "use desklamp"]},
]


def _infer_task_category(task_description: str) -> str:
    text = (task_description or "").lower()
    if "clean" in text:
        return "clean"
    if "heat" in text or "warm" in text or "hot" in text:
        return "heat"
    if "cool" in text or "cold" in text:
        return "cool"
    if "light" in text or "lamp" in text or "examine" in text:
        return "look"
    if "two" in text or "both" in text:
        return "two_obj"
    return "put"


def _format_blueprints() -> str:
    parts = []
    for bp in ACTION_BLUEPRINTS:
        steps = "\n".join(f"    {i+1}. {s}" for i, s in enumerate(bp["steps"]))
        parts.append(f"{bp['title']}:\n{steps}")
    return "\n\n".join(parts)


def _format_few_shot(examples: List[str], max_n: int = 2) -> str:
    parts = []
    for i, ex in enumerate(examples[:max_n], 1):
        parts.append(f"Example {i}:\n{ex}")
    return "\n\n".join(parts)


def alfworld_probability_prompt(
    observation: str,
    admissible_commands: List[str],
    task_description: Optional[str] = None,
    interaction_history: Optional[List[Dict]] = None,
    holding_item: Optional[str] = None,
    processed_item_status: Optional[Dict[str, str]] = None,
    num_few_shot: int = 2,
) -> List[dict]:
    """Build messages for LLM to output probability distribution over admissible commands."""
    category = _infer_task_category(task_description)
    examples = REACT_PROMPT_GROUPS.get(category, [])
    if not examples:
        for vals in REACT_PROMPT_GROUPS.values():
            examples.extend(vals)

    parts = []
    parts.append("You are an expert household task agent. Analyze the situation and assign probabilities to each action.")

    if examples:
        parts.append("\n[FEW-SHOT EXAMPLES]")
        parts.append(_format_few_shot(examples, num_few_shot))

    parts.append("\n[ACTION BLUEPRINTS]")
    parts.append(_format_blueprints())

    if interaction_history:
        parts.append("\n[RECENT ACTIONS]")
        for i, step in enumerate(interaction_history[-5:], 1):
            obs_short = step.get("observation", "")[:80]
            parts.append(f"{i}. Action: {step['action']}")
            parts.append(f"   Result: {obs_short}")
        visited = set()
        for s in interaction_history:
            if s["action"].startswith("go to "):
                visited.add(s["action"][6:].strip())
        if visited:
            parts.append(f"Already visited: {', '.join(sorted(visited))}")

    parts.append("\n[CURRENT SITUATION]")
    if holding_item:
        parts.append(f"INVENTORY: Holding {holding_item}")
        parts.append("   -> Use 'move' command to put it down before taking another item")
        if processed_item_status:
            st = processed_item_status.get(holding_item)
            if st:
                parts.append(f"   -> PROCESS STATUS: already {st.upper()} - focus on placement")
    else:
        parts.append("INVENTORY: Empty (you can take items)")

    if processed_item_status:
        summary = "; ".join(f"{item}: {status}" for item, status in processed_item_status.items())
        if summary:
            parts.append(f"PROCESS STATUS: {summary}")

    if task_description:
        parts.append(f"Task Goal: {task_description}")
        lower = task_description.lower()
        if "clean" in lower:
            parts.append("  -> CLEAN at sinkbasin (take -> sinkbasin -> clean -> destination -> move)")
        if "heat" in lower or "hot" in lower:
            parts.append("  -> HEAT in microwave (take -> microwave -> heat -> destination -> move)")
        if "cool" in lower or "cold" in lower:
            parts.append("  -> COOL in fridge (take -> fridge -> cool -> destination -> move)")

    parts.append(f"\nObservation: {observation}")
    parts.append(f"\nAvailable Actions ({len(admissible_commands)} options):\n{json.dumps(admissible_commands, indent=2)}")

    parts.append("\n[RESPONSE FORMAT]")
    parts.append("Brief analysis (1-2 sentences), then a JSON object mapping each action to its probability (sum to 1.0).")

    user_content = "\n".join(parts)

    return [
        {
            "role": "system",
            "content": "You are a helpful AI that analyzes situations and assigns probabilities to actions. Output a JSON object mapping each action string to its probability.",
        },
        {"role": "user", "content": user_content},
    ]


def parse_alfworld_probabilities(
    response: str, admissible_commands: List[str]
) -> Dict[str, float]:
    """Extract and normalize probability distribution from LLM response."""
    probs = {}

    # Try ```json ... ``` block
    json_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
    if json_block:
        try:
            data = json.loads(json_block.group(1))
            probs = _match_commands(data, admissible_commands)
        except (json.JSONDecodeError, ValueError):
            pass

    # Fallback: any JSON object in response
    if not probs:
        json_match = re.search(r"\{[^{}]+\}", response)
        if json_match:
            try:
                data = json.loads(json_match.group())
                probs = _match_commands(data, admissible_commands)
            except (json.JSONDecodeError, ValueError):
                pass

    if not probs:
        n = len(admissible_commands)
        return {cmd: 1.0 / n for cmd in admissible_commands}

    total = sum(probs.values())
    if total <= 0:
        n = len(admissible_commands)
        return {cmd: 1.0 / n for cmd in admissible_commands}

    result = {cmd: probs.get(cmd, 0.0) / total for cmd in admissible_commands}
    return result


def _match_commands(
    data: Dict[str, float], admissible_commands: List[str]
) -> Dict[str, float]:
    """Match parsed JSON keys to actual admissible commands."""
    matched = {}
    for cmd in admissible_commands:
        for key, val in data.items():
            try:
                v = float(val)
            except (ValueError, TypeError):
                continue
            if cmd == key or cmd.lower() == key.lower():
                matched[cmd] = v
                break
            if cmd in key or key in cmd:
                matched[cmd] = v
                break
    return matched


def extract_task_description(observation: str) -> Optional[str]:
    """Extract task description from ALFWorld observation."""
    match = re.search(r"Your task is to:\s*(.+)", observation, re.IGNORECASE)
    if match:
        return match.group(1).strip().rstrip(".")
    return None
