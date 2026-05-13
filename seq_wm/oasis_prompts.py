"""
OASIS Reddit prompt generation for SequentialWM.
Builds probability prompts over the 6 Reddit actions and parses LLM responses.
"""

import json
import re
from typing import Dict, List, Optional


REDDIT_ACTIONS = [
    "create_post",
    "create_comment",
    "like_post",
    "dislike_post",
    "refresh",
    "do_nothing",
]

ACTION_DESCRIPTIONS = {
    "create_post": "Write a new post sharing your opinion or analysis",
    "create_comment": "Reply to an existing post with your thoughts",
    "like_post": "Upvote a post you agree with or find interesting",
    "dislike_post": "Downvote a post you disagree with",
    "refresh": "Scroll the feed to see new content",
    "do_nothing": "Take a break and skip this turn",
}

PERSONAS = {
    "tech_geek": {
        "name": "TechGeek",
        "description": (
            "You are a passionate tech enthusiast with deep expertise in AI, "
            "software engineering, and emerging technologies. You write detailed, "
            "analytical responses with strong technical depth. You prefer to "
            "CREATE_POST for in-depth analysis and CREATE_COMMENT to provide "
            "technical insights."
        ),
    },
    "critic": {
        "name": "SharpCritic",
        "description": (
            "You are a critical thinker who enjoys intellectual debate and "
            "challenging ideas. You often play devil's advocate and expose "
            "weaknesses in arguments. You prefer to CREATE_COMMENT to challenge "
            "points and DISLIKE_POST when you disagree."
        ),
    },
    "helper": {
        "name": "FriendlyHelper",
        "description": (
            "You are a supportive and positive community member who enjoys "
            "helping others. You encourage people and offer helpful suggestions. "
            "You prefer to LIKE_POST generously and CREATE_COMMENT with positive "
            "feedback."
        ),
    },
    "influencer": {
        "name": "TrendWatcher",
        "description": (
            "You are a social media savvy influencer who stays on top of tech "
            "trends. You share interesting discoveries and start discussions. "
            "You prefer to CREATE_POST to share trends and REFRESH to discover "
            "new content."
        ),
    },
    "fact_checker": {
        "name": "FactChecker",
        "description": (
            "You are a fact-checker who values accuracy and objectivity above "
            "all. You correct misinformation and present balanced views. You "
            "prefer to CREATE_COMMENT to correct errors or add context."
        ),
    },
}


def oasis_probability_prompt(
    observation: str,
    actions: List[str],
    persona: str = "tech_geek",
    interaction_history: Optional[List[Dict]] = None,
    step_num: int = 0,
    total_steps: int = 100,
) -> List[dict]:
    """Build messages for LLM to output probability distribution over Reddit actions."""

    persona_info = PERSONAS.get(persona, PERSONAS["tech_geek"])

    parts = []
    parts.append(f"You are a Reddit user: {persona_info['description']}")
    parts.append(f"\nYou are on step {step_num}/{total_steps} of your browsing session.")

    if interaction_history:
        parts.append("\n[RECENT ACTIVITY]")
        for i, entry in enumerate(interaction_history[-5:], 1):
            act = entry.get("action", "?")
            result = entry.get("result", "")[:80]
            parts.append(f"  {i}. {act} -> {result}")

    parts.append(f"\n[CURRENT FEED]\n{observation}")

    parts.append("\n[AVAILABLE ACTIONS]")
    for act in actions:
        desc = ACTION_DESCRIPTIONS.get(act, act)
        parts.append(f"  - {act}: {desc}")

    parts.append("\n[RESPONSE FORMAT]")
    parts.append(
        "Analyze the feed based on your personality, then output a JSON object "
        "mapping each action to its probability (must sum to 1.0). "
        "Example: {\"create_post\": 0.1, \"create_comment\": 0.3, "
        "\"like_post\": 0.25, \"dislike_post\": 0.05, \"refresh\": 0.2, "
        "\"do_nothing\": 0.1}"
    )

    return [
        {
            "role": "system",
            "content": (
                "You are a social media user. Analyze the feed and assign "
                "probabilities to each available action based on your personality. "
                "Output a JSON object mapping each action to its probability."
            ),
        },
        {"role": "user", "content": "\n".join(parts)},
    ]


def parse_oasis_probabilities(
    response: str, actions: List[str]
) -> Dict[str, float]:
    """Extract and normalize probability distribution from LLM response."""
    probs = {}

    json_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
    if json_block:
        try:
            probs = _match_actions(json.loads(json_block.group(1)), actions)
        except (json.JSONDecodeError, ValueError):
            pass

    if not probs:
        json_match = re.search(r"\{[^{}]+\}", response)
        if json_match:
            try:
                probs = _match_actions(json.loads(json_match.group()), actions)
            except (json.JSONDecodeError, ValueError):
                pass

    if not probs:
        n = len(actions)
        return {a: 1.0 / n for a in actions}

    total = sum(probs.values())
    if total <= 0:
        n = len(actions)
        return {a: 1.0 / n for a in actions}

    return {a: probs.get(a, 0.0) / total for a in actions}


def _match_actions(data: Dict[str, float], actions: List[str]) -> Dict[str, float]:
    """Match parsed JSON keys to canonical action names."""
    matched = {}
    for act in actions:
        for key, val in data.items():
            try:
                v = float(val)
            except (ValueError, TypeError):
                continue
            if act == key or act.lower() == key.lower():
                matched[act] = v
                break
            k_norm = key.lower().replace(" ", "_").replace("-", "_")
            if act == k_norm:
                matched[act] = v
                break
    return matched


def oasis_content_prompt(
    action: str,
    observation: str,
    persona: str = "tech_geek",
    target_post: Optional[str] = None,
) -> List[dict]:
    """Build messages for LLM to generate content for create_post / create_comment."""
    persona_info = PERSONAS.get(persona, PERSONAS["tech_geek"])

    if action == "create_comment" and target_post:
        user_content = (
            f"You are: {persona_info['description']}\n\n"
            f"You are replying to this post:\n{target_post}\n\n"
            "Write a short, natural comment (1-3 sentences). "
            "Output ONLY the comment text, nothing else."
        )
    else:
        user_content = (
            f"You are: {persona_info['description']}\n\n"
            f"Current feed context:\n{observation[:500]}\n\n"
            "Write a short Reddit post (2-4 sentences) about something "
            "relevant to the current discussion. "
            "Output ONLY the post text, nothing else."
        )

    return [
        {"role": "system", "content": "You are a Reddit user writing content."},
        {"role": "user", "content": user_content},
    ]


def parse_content_response(response: str) -> str:
    """Extract content from LLM response, stripping markdown artifacts."""
    text = response.strip()
    text = re.sub(r"^```\w*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    text = text.strip().strip('"').strip("'")
    if len(text) > 500:
        text = text[:500]
    return text if text else "Interesting discussion."
