"""
my_wm watermark module.

Two families of watermark encoders are provided:

1. Single-channel history-aware (BASELINE for ablation):
   - context_dependent_guided_behaviors / history_aware_selection
   - Round-indexed bias with HMAC(key, history) seed
   - compute_z_statistic / detect_watermark in this file (chain-reconstruction z-test)

2. Multi-channel sliding-window (MAIN METHOD, NeurIPS contribution):
   - multi_channel_guided_subsets: m independent guided subsets per context
   - multi_channel_selection: exp-form bias proportional to channel score s_t(b)
   - NO round-index dependence (position-agnostic by construction)
   - Detection lives in detection.py (sliding window + random-key calibration)
"""

import hmac
import hashlib
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Shared HMAC helper
# ---------------------------------------------------------------------------

def _compute_context_hash(key: int, history: Sequence[str], tag: str = "") -> int:
    """
    Compute a 64-bit integer seed from (key, history, tag).

    Uses HMAC-SHA256 keyed by `key`, with message = history joined by '|'
    optionally followed by an extra `tag` (used for channel index in
    multi-channel mode).
    """
    key_bytes = str(key).encode("utf-8")
    msg = "|".join(history).encode("utf-8")
    if tag:
        msg = msg + b"||" + tag.encode("utf-8")
    h = hmac.new(key_bytes, msg, hashlib.sha256).hexdigest()
    return int(h[:16], 16)


# ===========================================================================
# Single-channel history-aware watermark (BASELINE)
# ===========================================================================

def context_dependent_guided_behaviors(
    behavior_list: List[str],
    key: int,
    round_num: int,
    n: int,
    history: List[str],
    window_size: int = 3,
) -> List[str]:
    """
    Single-channel context-dependent guided subset (BASELINE).

    Uses round_num as part of the seed; this is the version that breaks under
    deletions and is kept here purely as a reference baseline.
    """
    n = min(n, len(behavior_list))

    if history:
        window = history[-window_size:]
        context_seed = _compute_context_hash(key, window)
        combined_seed = context_seed + round_num
    else:
        combined_seed = key + round_num

    rng = random.Random(combined_seed)
    return rng.sample(behavior_list, n)


def adaptive_gamma(
    gamma_base: float,
    round_num: int,
    cumulative_hits: int,
    cumulative_expected: float,
    alpha: float = 0.5,
    gamma_min: float = 0.3,
    gamma_max: float = 1.5,
) -> float:
    """Cumulative-deficit-driven gamma schedule (BASELINE)."""
    if round_num <= 1:
        return gamma_base

    deficit = cumulative_expected - cumulative_hits
    gamma_r = gamma_base + alpha * (deficit / round_num)
    return max(gamma_min, min(gamma_max, gamma_r))


def history_aware_selection(
    behavior_list: List[str],
    probabilities: Dict[str, float],
    key: int,
    round_num: int,
    history: List[str],
    cumulative_hits: int,
    cumulative_expected: float,
    gamma_base: float = 0.5,
    n_guide: int = 3,
    n_min: int = 2,
    gamma_min: float = 0.3,
    gamma_max: float = 1.5,
    alpha: float = 0.5,
    window_size: int = 3,
    delta: float = 0.05,
    seed_for_sample: Optional[int] = None,
) -> Tuple[str, List[str], Dict[str, float], float]:
    """Single-channel watermark-guided behavior selection (BASELINE)."""
    effective_n = max(n_guide, n_min)
    effective_n = min(effective_n, len(behavior_list))

    Bg = context_dependent_guided_behaviors(
        behavior_list, key, round_num, effective_n, history, window_size
    )

    gamma_r = adaptive_gamma(
        gamma_base, round_num, cumulative_hits, cumulative_expected,
        alpha=alpha, gamma_min=gamma_min, gamma_max=gamma_max,
    )

    modified = {}
    for b in behavior_list:
        p = probabilities.get(b, 0.0)
        if b in Bg:
            p_floor = max(p, delta)
            modified[b] = p_floor + gamma_r * p_floor
        else:
            modified[b] = p

    total = sum(modified.values())
    if total > 0:
        modified = {b: p / total for b, p in modified.items()}
    else:
        modified = {b: 1.0 / len(behavior_list) for b in behavior_list}

    behaviors = list(modified.keys())
    weights = list(modified.values())

    if seed_for_sample is not None:
        rng = random.Random(seed_for_sample + round_num * 1000)
        selected = rng.choices(behaviors, weights=weights, k=1)[0]
    else:
        selected = random.choices(behaviors, weights=weights, k=1)[0]

    return selected, Bg, modified, gamma_r


def compute_z_statistic(
    selected_behaviors: List[str],
    behavior_list: List[str],
    key: int,
    n_guide: int = 3,
    n_min: int = 2,
    window_size: int = 3,
    round_behavior_lists: Optional[List[List[str]]] = None,
) -> float:
    """Chain-reconstruction z-test for the single-channel BASELINE."""
    N = len(selected_behaviors)
    if N == 0:
        return 0.0

    X = 0
    mu_0 = 0.0
    var_0 = 0.0

    for round_idx in range(N):
        round_num = round_idx + 1
        behavior = selected_behaviors[round_idx]

        if round_behavior_lists is not None:
            bl = round_behavior_lists[round_idx]
        else:
            bl = behavior_list

        effective_n = min(max(n_guide, n_min), len(bl))
        history = selected_behaviors[:round_idx]

        Bg = context_dependent_guided_behaviors(
            bl, key, round_num, effective_n, history, window_size
        )

        if behavior in Bg:
            X += 1

        p0_r = effective_n / len(bl)
        mu_0 += p0_r
        var_0 += p0_r * (1 - p0_r)

    sigma_0 = math.sqrt(var_0) if var_0 > 0 else 0.0
    if sigma_0 == 0:
        return 0.0
    return (X - mu_0) / sigma_0


def detect_watermark(
    selected_behaviors: List[str],
    behavior_list: List[str],
    key: int,
    n_guide: int = 3,
    n_min: int = 2,
    threshold: float = 2.0,
    window_size: int = 3,
    round_behavior_lists: Optional[List[List[str]]] = None,
) -> Tuple[bool, float]:
    """BASELINE detector via z-statistic with chain reconstruction."""
    z = compute_z_statistic(
        selected_behaviors, behavior_list, key, n_guide, n_min,
        window_size=window_size,
        round_behavior_lists=round_behavior_lists,
    )
    return z > threshold, z


# ===========================================================================
# Round-indexed only watermark (E0 — Agent Guide reproduction)
# ===========================================================================

def round_indexed_guided_behaviors(
    behavior_list: List[str],
    key: int,
    round_num: int,
    n: int,
) -> List[str]:
    """
    Pure round-indexed guided subset (E0 baseline, Agent Guide reproduction).
    Seed depends ONLY on round_num — no history. This is the position-bound
    keying our method moves away from; included for ablation comparison.
    """
    n = min(n, len(behavior_list))
    rng = random.Random(key + round_num)
    return rng.sample(behavior_list, n)


def round_indexed_selection(
    behavior_list: List[str],
    probabilities: Dict[str, float],
    key: int,
    round_num: int,
    gamma: float = 0.5,
    n_guide: int = 3,
    n_min: int = 2,
    delta: float = 0.05,
    seed_for_sample: Optional[int] = None,
) -> Tuple[str, List[str], Dict[str, float], float]:
    """
    E0 (round-indexed only) selection: 1+gamma multiplicative bias on a
    round-indexed guided subset. No history conditioning.
    """
    effective_n = min(max(n_guide, n_min), len(behavior_list))
    Bg = round_indexed_guided_behaviors(behavior_list, key, round_num, effective_n)

    modified: Dict[str, float] = {}
    for b in behavior_list:
        p = probabilities.get(b, 0.0)
        if b in Bg:
            p_floor = max(p, delta)
            modified[b] = p_floor + gamma * p_floor
        else:
            modified[b] = p

    total = sum(modified.values())
    if total > 0:
        modified = {b: p / total for b, p in modified.items()}
    else:
        modified = {b: 1.0 / len(behavior_list) for b in behavior_list}

    behaviors = list(modified.keys())
    weights = [modified[b] for b in behaviors]

    if seed_for_sample is not None:
        rng = random.Random(seed_for_sample + round_num * 1000)
        selected = rng.choices(behaviors, weights=weights, k=1)[0]
    else:
        selected = random.choices(behaviors, weights=weights, k=1)[0]

    return selected, Bg, modified, gamma


def round_indexed_z_statistic(
    selected_behaviors: List[str],
    behavior_list: List[str],
    key: int,
    n_guide: int = 3,
    n_min: int = 2,
    round_behavior_lists: Optional[List[List[str]]] = None,
) -> float:
    """
    Chain z-test for E0 (round-indexed only). Reconstructs guided subsets
    using round_num = position index + 1, with NO history. Under "verifier-
    unaware" attacks the round_num is taken from the *modified* trace's
    position (so deletions/insertions misalign all subsequent positions).
    """
    N = len(selected_behaviors)
    if N == 0:
        return 0.0

    X = 0
    mu_0 = 0.0
    var_0 = 0.0
    for round_idx in range(N):
        round_num = round_idx + 1
        b = selected_behaviors[round_idx]
        bl = (
            round_behavior_lists[round_idx]
            if round_behavior_lists is not None
            else behavior_list
        )
        effective_n = min(max(n_guide, n_min), len(bl))
        Bg = round_indexed_guided_behaviors(bl, key, round_num, effective_n)
        if b in Bg:
            X += 1
        p0 = effective_n / len(bl)
        mu_0 += p0
        var_0 += p0 * (1 - p0)

    sigma = math.sqrt(var_0) if var_0 > 0 else 0.0
    return (X - mu_0) / sigma if sigma > 0 else 0.0


def detect_round_indexed(
    selected_behaviors: List[str],
    behavior_list: List[str],
    key: int,
    n_guide: int = 3,
    n_min: int = 2,
    threshold: float = 2.0,
    round_behavior_lists: Optional[List[List[str]]] = None,
) -> Tuple[bool, float]:
    """E0 detector: threshold on round-indexed z-statistic."""
    z = round_indexed_z_statistic(
        selected_behaviors, behavior_list, key, n_guide, n_min,
        round_behavior_lists=round_behavior_lists,
    )
    return z > threshold, z


def baseline_selection(
    behavior_list: List[str],
    probabilities: Dict[str, float],
    seed_for_sample: Optional[int] = None,
    round_num: int = 0,
) -> str:
    """No-watermark sampling (used as the 'no-WM' control in experiments)."""
    behaviors = list(probabilities.keys())
    weights = [probabilities.get(b, 0.0) for b in behaviors]
    total = sum(weights)
    if total > 0:
        weights = [w / total for w in weights]
    else:
        weights = [1.0 / len(behaviors)] * len(behaviors)

    if seed_for_sample is not None:
        rng = random.Random(seed_for_sample + round_num * 1000)
        return rng.choices(behaviors, weights=weights, k=1)[0]
    return random.choices(behaviors, weights=weights, k=1)[0]


# ===========================================================================
# Multi-channel sliding-window watermark (MAIN METHOD)
# ===========================================================================

def multi_channel_guided_subsets(
    behavior_list: Sequence[str],
    key: int,
    history_window: Sequence[str],
    n: int,
    m: int,
) -> List[List[str]]:
    """
    Produce m independent guided subsets B_g^{(1)}, ..., B_g^{(m)} of size n,
    seeded by HMAC(key, history_window || channel_index).

    Importantly, the seed does NOT depend on absolute position (round_num),
    so this is position-agnostic and works under arbitrary truncation /
    deletion of the trajectory's prefix.

    Returns a list of length m; each element is a list of n behaviors.
    """
    n = min(n, len(behavior_list))
    subsets: List[List[str]] = []
    bl = list(behavior_list)
    for j in range(m):
        seed = _compute_context_hash(key, history_window, tag=f"channel={j}")
        rng = random.Random(seed)
        subsets.append(rng.sample(bl, n))
    return subsets


def channel_score(behavior: str, subsets: Sequence[Sequence[str]]) -> int:
    """s_t(b) = sum_j 1[b in B_g^{(j)}]. Range: [0, m]."""
    return sum(1 for s in subsets if behavior in s)


def multi_channel_selection(
    behavior_list: Sequence[str],
    probabilities: Dict[str, float],
    key: int,
    history: Sequence[str],
    gamma: float = 0.5,
    n_guide: int = 3,
    n_min: int = 2,
    m: int = 4,
    window_size: int = 3,
    delta: float = 0.05,
    seed_for_sample: Optional[int] = None,
) -> Tuple[str, List[List[str]], Dict[str, float], int]:
    """
    Multi-channel context-conditioned watermark selection.

    Bias form (with floor-smoothing for peaky LLM distributions):
        P^{wm}(b) ∝ max(P(b), delta) * exp(gamma * s_t(b) / m)
    where s_t(b) = sum_{j=1..m} 1[b in B_g^{(j)}(c_t)].

    The floor ensures behaviors with LLM-prob ≈ 0 still participate in the
    watermark signal — without it, peaky distributions (2-3 non-zero probs)
    leave most channel hits unreachable.

    Returns:
        (selected_behavior, list_of_m_subsets, modified_probabilities, score_of_selected)
    """
    bl = list(behavior_list)
    effective_n = min(max(n_guide, n_min), len(bl))

    if len(history) >= window_size:
        ctx = list(history[-window_size:])
    else:
        ctx = ["<BOS>"] * (window_size - len(history)) + list(history)

    subsets = multi_channel_guided_subsets(bl, key, ctx, effective_n, m)

    modified: Dict[str, float] = {}
    for b in bl:
        p = max(probabilities.get(b, 0.0), delta)
        s = channel_score(b, subsets)
        modified[b] = p * math.exp(gamma * s / max(m, 1))

    total = sum(modified.values())
    if total > 0:
        modified = {b: v / total for b, v in modified.items()}
    else:
        modified = {b: 1.0 / len(bl) for b in bl}

    behaviors = list(modified.keys())
    weights = [modified[b] for b in behaviors]

    if seed_for_sample is not None:
        rng = random.Random(seed_for_sample)
        selected = rng.choices(behaviors, weights=weights, k=1)[0]
    else:
        selected = random.choices(behaviors, weights=weights, k=1)[0]

    return selected, subsets, modified, channel_score(selected, subsets)


# ===========================================================================
# −History ablation: multi-channel BUT round-indexed keying
# ===========================================================================
# Same multi-channel + exp-form bias + floor δ + random-key calibration as the
# main method, but the seed depends on round_num instead of the history window.
# This isolates the "history-conditioning" component for ablation.

def multi_channel_round_indexed_guided_subsets(
    behavior_list: Sequence[str],
    key: int,
    round_num: int,
    n: int,
    m: int,
) -> List[List[str]]:
    """Round-indexed multi-channel subsets — keys on round_num, not history."""
    n = min(n, len(behavior_list))
    bl = list(behavior_list)
    subsets: List[List[str]] = []
    for j in range(m):
        seed = _compute_context_hash(key, [str(round_num)], tag=f"channel={j}")
        rng = random.Random(seed)
        subsets.append(rng.sample(bl, n))
    return subsets


def multi_channel_round_indexed_selection(
    behavior_list: Sequence[str],
    probabilities: Dict[str, float],
    key: int,
    round_num: int,
    gamma: float = 0.5,
    n_guide: int = 3,
    n_min: int = 2,
    m: int = 4,
    delta: float = 0.05,
    seed_for_sample: Optional[int] = None,
) -> Tuple[str, List[List[str]], Dict[str, float], int]:
    """−History ablation. Mirrors multi_channel_selection but with round-indexed
    keying instead of history-conditioning."""
    bl = list(behavior_list)
    effective_n = min(max(n_guide, n_min), len(bl))

    subsets = multi_channel_round_indexed_guided_subsets(bl, key, round_num, effective_n, m)

    modified: Dict[str, float] = {}
    for b in bl:
        p = max(probabilities.get(b, 0.0), delta)
        s = channel_score(b, subsets)
        modified[b] = p * math.exp(gamma * s / max(m, 1))

    total = sum(modified.values())
    if total > 0:
        modified = {b: v / total for b, v in modified.items()}
    else:
        modified = {b: 1.0 / len(bl) for b in bl}

    behaviors = list(modified.keys())
    weights = [modified[b] for b in behaviors]

    if seed_for_sample is not None:
        rng = random.Random(seed_for_sample)
        selected = rng.choices(behaviors, weights=weights, k=1)[0]
    else:
        selected = random.choices(behaviors, weights=weights, k=1)[0]

    return selected, subsets, modified, channel_score(selected, subsets)
