"""
Data loader for ToolBench dataset.
Loads queries and their available API lists to use as events and behavior lists.
"""

import json
import random
import logging
from typing import List, Dict, Tuple, Optional

logger = logging.getLogger(__name__)


def load_toolbench_queries(
    data_path: str,
    max_queries: Optional[int] = None,
    min_apis: int = 2,
    max_apis: int = 10,
    seed: int = 42,
) -> List[Dict]:
    """
    Load ToolBench query data and convert to AgentGuide format.

    Each entry becomes:
        {
            "event": user query text,
            "behavior_list": list of API names (tool_name/api_name),
            "query_id": original query ID,
        }

    Args:
        data_path: Path to ToolBench instruction JSON (e.g., G1_query.json)
        max_queries: Maximum number of queries to load (None = all)
        min_apis: Minimum number of APIs per query (filter out too-small sets)
        max_apis: Maximum number of APIs per query
        seed: Random seed for shuffling/sampling
    """
    with open(data_path) as f:
        raw = json.load(f)

    entries = []
    for item in raw:
        api_list = item.get("api_list", [])
        # Build behavior list from API names
        behaviors = []
        seen = set()
        for api in api_list:
            name = f"{api['tool_name']}/{api['api_name']}"
            if name not in seen:
                behaviors.append(name)
                seen.add(name)

        if len(behaviors) < min_apis or len(behaviors) > max_apis:
            continue

        entries.append({
            "event": item["query"],
            "behavior_list": behaviors,
            "query_id": item.get("query_id", None),
        })

    # Shuffle and sample
    rng = random.Random(seed)
    rng.shuffle(entries)

    if max_queries is not None and len(entries) > max_queries:
        entries = entries[:max_queries]

    logger.info(f"Loaded {len(entries)} ToolBench queries from {data_path}")
    return entries


def load_toolbench_eval(
    data_path: str,
    max_queries: Optional[int] = None,
    min_apis: int = 2,
    seed: int = 42,
) -> List[Dict]:
    """
    Load ToolBench eval conversation data (toolllama_G123_dfs_eval.json).
    Extracts the available tools from the system prompt and the user query.

    Each entry becomes:
        {
            "event": user query text,
            "behavior_list": list of API names extracted from system prompt,
            "entry_id": original entry ID,
        }
    """
    with open(data_path) as f:
        raw = json.load(f)

    entries = []
    for item in raw:
        conversations = item.get("conversations", [])
        if len(conversations) < 2:
            continue

        # Extract user query (first user turn)
        user_query = None
        api_names = []
        for turn in conversations:
            if turn["from"] == "user" and user_query is None:
                user_query = turn["value"].strip()
            if turn["from"] == "system":
                # Parse API names from system prompt
                import re
                api_matches = re.findall(r"'name':\s*'([^']+)'", turn["value"])
                api_names = list(dict.fromkeys(api_matches))  # deduplicate, keep order

        if not user_query or len(api_names) < min_apis:
            continue

        entries.append({
            "event": user_query,
            "behavior_list": api_names,
            "entry_id": item.get("id", None),
        })

    rng = random.Random(seed)
    rng.shuffle(entries)

    if max_queries is not None and len(entries) > max_queries:
        entries = entries[:max_queries]

    logger.info(f"Loaded {len(entries)} ToolBench eval entries from {data_path}")
    return entries
