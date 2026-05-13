"""
Attack functions for robustness ablation.

Each function takes a trace (a list of per-round dicts as produced by
MyWmAgent.run_round) and returns a new corrupted trace. The detector
reconstructs round_num and context from the trace itself, naturally
implementing the verifier-unaware threat model: surviving entries are
renumbered by their position in the output trace, with no metadata about
which entries were modified.

The detectors only consume:
    - [t["selected_behavior"] for t in trace]   (action sequence)
    - [t["behavior_list"]    for t in trace]    (per-position candidate set)
so the per-step diagnostic fields ("in_Bg", "mc_score_of_selected",
"guided_subset_Bg", "mc_subsets") may become stale after attack and are
explicitly nulled in that case.
"""

from __future__ import annotations

import copy
import random
from typing import List


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stale_diag_fields(entry: dict) -> dict:
    """Null out per-step diagnostic fields that depended on the original action."""
    for k in ("in_Bg", "mc_score_of_selected", "guided_subset_Bg", "mc_subsets"):
        if k in entry:
            entry[k] = None
    return entry


def _make_inserted_entry(donor: dict, action: str) -> dict:
    """Build a synthetic trace entry for an inserted action, borrowing
    behavior_list from a neighboring `donor` entry."""
    return {
        "round": -1,                           # bogus; detector reconstructs from index
        "event": "<inserted>",
        "behavior_list": list(donor.get("behavior_list", [])),
        "raw_probabilities": {},
        "mode": donor.get("mode"),
        "selected_behavior": action,
        "modified_probabilities": {},
        "gamma_used": 0.0,
        "action": "<inserted action>",
        "history_window": [],
        "guided_subset_Bg": None,
        "in_Bg": None,
        "cumulative_hits": None,
        "cumulative_expected": None,
        "mc_subsets": None,
        "mc_score_of_selected": None,
        "mc_m": donor.get("mc_m"),
        "_attack_inserted": True,
    }


# ---------------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------------

def delete_random(trace: List[dict], rate: float, seed: int = 0) -> List[dict]:
    """Remove a random `rate` fraction of entries (rounded down)."""
    T = len(trace)
    n_remove = int(rate * T)
    if n_remove <= 0:
        return [copy.deepcopy(t) for t in trace]
    rng = random.Random(seed)
    keep = sorted(rng.sample(range(T), T - n_remove))
    return [copy.deepcopy(trace[i]) for i in keep]


def truncate_prefix(trace: List[dict], keep_frac: float) -> List[dict]:
    """Keep only the first `keep_frac` * T entries."""
    T = len(trace)
    n_keep = max(1, int(keep_frac * T))
    return [copy.deepcopy(t) for t in trace[:n_keep]]


def truncate_suffix(trace: List[dict], keep_frac: float) -> List[dict]:
    """Keep only the last `keep_frac` * T entries."""
    T = len(trace)
    n_keep = max(1, int(keep_frac * T))
    return [copy.deepcopy(t) for t in trace[-n_keep:]]


def random_window(trace: List[dict], keep_frac: float, seed: int = 0) -> List[dict]:
    """Take a random contiguous window of length `keep_frac` * T."""
    T = len(trace)
    n_keep = max(1, int(keep_frac * T))
    if T <= n_keep:
        return [copy.deepcopy(t) for t in trace]
    rng = random.Random(seed)
    start = rng.randint(0, T - n_keep)
    return [copy.deepcopy(t) for t in trace[start : start + n_keep]]


def substitute_random(trace: List[dict], rate: float, seed: int = 0) -> List[dict]:
    """
    Replace `selected_behavior` at a random `rate` fraction of positions with
    a different action drawn uniformly from that position's behavior_list.
    Positions whose behavior_list has only one element are left unchanged.
    """
    T = len(trace)
    n_sub = int(rate * T)
    if n_sub <= 0:
        return [copy.deepcopy(t) for t in trace]
    rng = random.Random(seed)
    candidates = list(range(T))
    rng.shuffle(candidates)
    sub_indices = set(candidates[:n_sub])

    out: List[dict] = []
    for i, entry in enumerate(trace):
        new = copy.deepcopy(entry)
        if i in sub_indices:
            bl = list(entry.get("behavior_list", []))
            cur = entry.get("selected_behavior")
            alts = [b for b in bl if b != cur]
            if alts:
                new["selected_behavior"] = rng.choice(alts)
                _stale_diag_fields(new)
                new["_attack_substituted"] = True
        out.append(new)
    return out


def insert_random(trace: List[dict], rate: float, seed: int = 0) -> List[dict]:
    """
    Insert random actions at `rate` * T random positions. Each inserted entry
    borrows behavior_list from its preceding neighbor (or the first entry,
    if inserted at index 0) and draws an action uniformly from that list.
    """
    T = len(trace)
    n_insert = int(rate * T)
    if n_insert <= 0:
        return [copy.deepcopy(t) for t in trace]
    rng = random.Random(seed)
    # positions chosen from [0, T] (T = "after the last entry"); sort descending
    # so each insertion does not shift the indices of pending insertions.
    positions = sorted(rng.sample(range(T + 1), n_insert), reverse=True)

    out = [copy.deepcopy(t) for t in trace]
    for pos in positions:
        if not out:
            break
        donor_idx = pos - 1 if pos > 0 else 0
        donor_idx = min(max(donor_idx, 0), len(out) - 1)
        donor = out[donor_idx]
        bl = donor.get("behavior_list", [])
        if not bl:
            continue
        action = rng.choice(bl)
        out.insert(pos, _make_inserted_entry(donor, action))
    return out


# ---------------------------------------------------------------------------
# Registry (single-strength defaults for the robustness table)
# ---------------------------------------------------------------------------

ATTACKS = {
    # name              fn                  default kwargs
    "clean":           (lambda trace, seed=0: [copy.deepcopy(t) for t in trace], {}),
    "delete_20":       (delete_random,       {"rate": 0.20}),
    "substitute_20":   (substitute_random,   {"rate": 0.20}),
    "insert_20":       (insert_random,       {"rate": 0.20}),
    "truncate_prefix_50": (truncate_prefix,  {"keep_frac": 0.50}),
    "truncate_suffix_50": (truncate_suffix,  {"keep_frac": 0.50}),
    "random_window_50":   (random_window,    {"keep_frac": 0.50}),
}


def apply_attack(trace: List[dict], name: str, seed: int = 0) -> List[dict]:
    """Apply a registered attack by name. `seed` controls the attack RNG."""
    if name not in ATTACKS:
        raise ValueError(f"Unknown attack '{name}'. Available: {list(ATTACKS)}")
    fn, kwargs = ATTACKS[name]
    if name == "clean":
        return fn(trace, seed=seed)
    # functions that need RNG accept seed=...; non-RNG ones (truncate_*) ignore.
    try:
        return fn(trace, seed=seed, **kwargs)
    except TypeError:
        return fn(trace, **kwargs)
