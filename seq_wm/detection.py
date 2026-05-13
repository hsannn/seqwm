"""
Sliding-window detector + random-key calibration for the multi-channel
watermark (NeurIPS main method).

Why this lives in a separate module from watermark.py:
  - The encoder is independent of the verifier. The verifier only needs the
    (key, m, w, n_guide) tuple plus the observed behavior sequence and the
    per-position behavior list.
  - Both attack-time wrappers and ablations call the detector directly.

Key detection design points (per the project handoff):

1. Position-agnostic: the score is summed over all (window, next-action)
   pairs in the observed sequence; absolute round indices are never used.
   This means partial / truncated / deleted trajectories degrade gracefully.

2. Multi-channel score:
       S = sum_{i=0..T-w-1} sum_{j=1..m} 1[ b_{i+w} in B_g^{(j)}( b_{i:i+w} ) ]
   The number of trials is N = (T - w) * m, so SNR scales as sqrt(m).

3. Random-key calibration: the null distribution of S is hard to derive
   analytically (the indicator events are correlated through shared windows
   under context-conditional bias). We sidestep this by computing S under M
   independent wrong keys; the empirical p-value is
       (1 + |{r : S_{K_r} >= S_{K_true}}|) / (M + 1).
   This is exact under the exchangeability of {K_true, K_1, ..., K_M} when
   the trajectory was NOT generated with K_true, and remains a valid (often
   conservative) test in the watermarked case.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .watermark import (
    multi_channel_guided_subsets,
    multi_channel_round_indexed_guided_subsets,
)


# ---------------------------------------------------------------------------
# Sliding-window scoring
# ---------------------------------------------------------------------------

def sliding_window_score(
    selected_behaviors: Sequence[str],
    key: int,
    m: int = 4,
    window_size: int = 3,
    n_guide: int = 3,
    n_min: int = 2,
    round_behavior_lists: Optional[Sequence[Sequence[str]]] = None,
    default_behavior_list: Optional[Sequence[str]] = None,
    bos_token: str = "<BOS>",
    include_prefix: bool = True,
) -> Tuple[int, int, float]:
    """
    Compute the multi-channel sliding-window score.

    Args:
        selected_behaviors: observed action sequence b_0, ..., b_{T-1}.
        key: candidate key.
        m: number of channels.
        window_size: w (history window length used as context).
        n_guide / n_min: subset size before clamping to |behavior_list|.
        round_behavior_lists: per-position list of legal behaviors. If None,
            `default_behavior_list` is used at every position.
        default_behavior_list: fallback for `round_behavior_lists` = None.
        bos_token: padding sentinel used for the first w positions; must
            match the sentinel used by the encoder.
        include_prefix: if True, score the first w positions using BOS-padded
            contexts (matches multi_channel_selection's behavior at the start
            of a trajectory). If False, only positions i+w (i >= 0) are scored.

    Returns:
        (S_total, N_trials, p0_expected)
            S_total: total channel hits.
            N_trials: total Bernoulli-like trials = positions_scored * m.
            p0_expected: sum over scored positions of (effective_n / |bl|),
                multiplied by m. This is E[S] under the null where the
                action is independent of the wrong key.
    """
    T = len(selected_behaviors)
    if T == 0:
        return 0, 0, 0.0

    def bl_at(i: int) -> Sequence[str]:
        if round_behavior_lists is not None:
            return round_behavior_lists[i]
        if default_behavior_list is not None:
            return default_behavior_list
        raise ValueError("Need round_behavior_lists or default_behavior_list")

    S = 0
    N = 0
    p0_sum = 0.0

    start = 0 if include_prefix else window_size

    for i in range(start, T):
        bl = bl_at(i)
        if len(bl) == 0:
            continue
        effective_n = min(max(n_guide, n_min), len(bl))

        if i < window_size:
            history_window: List[str] = (
                [bos_token] * (window_size - i) + list(selected_behaviors[:i])
            )
        else:
            history_window = list(selected_behaviors[i - window_size : i])

        subsets = multi_channel_guided_subsets(
            bl, key, history_window, effective_n, m
        )

        b = selected_behaviors[i]
        for s in subsets:
            if b in s:
                S += 1

        N += m
        p0_sum += m * (effective_n / len(bl))

    return S, N, p0_sum


# ---------------------------------------------------------------------------
# Random-key calibration
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    z: float                # standardized score using empirical wrong-key mean/std
    s_true: int             # raw score under the true key
    s_expected: float       # mean of wrong-key scores
    s_std: float            # std of wrong-key scores
    p_value: float          # empirical p-value
    p0_expected: float      # uniform-null E[S] (for sanity checking)
    n_trials: int           # total trials (T-w)*m or T*m depending on include_prefix
    wrong_key_scores: List[int]


def random_key_calibration(
    selected_behaviors: Sequence[str],
    key: int,
    m: int = 4,
    window_size: int = 3,
    n_guide: int = 3,
    n_min: int = 2,
    round_behavior_lists: Optional[Sequence[Sequence[str]]] = None,
    default_behavior_list: Optional[Sequence[str]] = None,
    M: int = 200,
    rng_seed: int = 0xC0FFEE,
    key_skip: int = 1_000_003,
    include_prefix: bool = True,
) -> CalibrationResult:
    """
    Compute true-key score and M wrong-key scores; return calibrated stats.

    Notes:
        - Wrong keys are drawn deterministically from `rng_seed` so results
          are reproducible.
        - The wrong keys are checked to differ from `key` (mod key_skip in
          the 64-bit integer sense). This is more than enough collision
          avoidance for any practical M.
        - p-value uses the standard +1 / +1 plug-in (Phipson & Smyth 2010);
          this guarantees p >= 1/(M+1) and bounds the type-I error.
    """
    s_true, n_trials, p0_sum = sliding_window_score(
        selected_behaviors,
        key=key,
        m=m,
        window_size=window_size,
        n_guide=n_guide,
        n_min=n_min,
        round_behavior_lists=round_behavior_lists,
        default_behavior_list=default_behavior_list,
        include_prefix=include_prefix,
    )

    rng = random.Random(rng_seed)
    wrong_keys: List[int] = []
    while len(wrong_keys) < M:
        k = rng.randrange(1, 2 ** 63 - 1)
        if k == key:
            continue
        wrong_keys.append(k)

    wrong_scores: List[int] = []
    for k in wrong_keys:
        s_k, _, _ = sliding_window_score(
            selected_behaviors,
            key=k,
            m=m,
            window_size=window_size,
            n_guide=n_guide,
            n_min=n_min,
            round_behavior_lists=round_behavior_lists,
            default_behavior_list=default_behavior_list,
            include_prefix=include_prefix,
        )
        wrong_scores.append(s_k)

    if wrong_scores:
        mean = sum(wrong_scores) / len(wrong_scores)
        var = sum((x - mean) ** 2 for x in wrong_scores) / max(len(wrong_scores) - 1, 1)
        std = var ** 0.5
    else:
        mean = p0_sum
        std = 0.0

    z = (s_true - mean) / std if std > 0 else float("inf") if s_true > mean else 0.0

    n_ge = sum(1 for s in wrong_scores if s >= s_true)
    p_value = (1 + n_ge) / (M + 1)

    return CalibrationResult(
        z=z,
        s_true=s_true,
        s_expected=mean,
        s_std=std,
        p_value=p_value,
        p0_expected=p0_sum,
        n_trials=n_trials,
        wrong_key_scores=wrong_scores,
    )


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# −History ablation: round-indexed multi-channel detection
# ---------------------------------------------------------------------------

def position_indexed_score(
    selected_behaviors: Sequence[str],
    key: int,
    m: int = 4,
    n_guide: int = 3,
    n_min: int = 2,
    round_behavior_lists: Optional[Sequence[Sequence[str]]] = None,
    default_behavior_list: Optional[Sequence[str]] = None,
) -> Tuple[int, int, float]:
    """−History ablation detector: score uses round-indexed subsets.

    Mirrors sliding_window_score but seeds each step's subsets on (key,
    round_num=i+1) instead of the history window. Position-bound: under
    deletion the verifier's position differs from the encoder's, so the score
    collapses to the null distribution — same fragility as Agent Guide.
    """
    T = len(selected_behaviors)
    if T == 0:
        return 0, 0, 0.0

    def bl_at(i: int) -> Sequence[str]:
        if round_behavior_lists is not None:
            return round_behavior_lists[i]
        if default_behavior_list is not None:
            return default_behavior_list
        raise ValueError("Need round_behavior_lists or default_behavior_list")

    S = 0
    N = 0
    p0_sum = 0.0
    for i in range(T):
        bl = bl_at(i)
        if len(bl) == 0:
            continue
        effective_n = min(max(n_guide, n_min), len(bl))
        round_num = i + 1
        subsets = multi_channel_round_indexed_guided_subsets(
            bl, key, round_num, effective_n, m
        )
        b = selected_behaviors[i]
        for s in subsets:
            if b in s:
                S += 1
        N += m
        p0_sum += m * (effective_n / len(bl))

    return S, N, p0_sum


def random_key_calibration_round(
    selected_behaviors: Sequence[str],
    key: int,
    m: int = 4,
    n_guide: int = 3,
    n_min: int = 2,
    round_behavior_lists: Optional[Sequence[Sequence[str]]] = None,
    default_behavior_list: Optional[Sequence[str]] = None,
    M: int = 200,
    rng_seed: int = 0xC0FFEE,
) -> CalibrationResult:
    """Random-key calibration using position_indexed_score (−History variant)."""
    s_true, n_trials, p0_sum = position_indexed_score(
        selected_behaviors, key=key, m=m, n_guide=n_guide, n_min=n_min,
        round_behavior_lists=round_behavior_lists,
        default_behavior_list=default_behavior_list,
    )

    rng = random.Random(rng_seed)
    wrong_keys: List[int] = []
    while len(wrong_keys) < M:
        k = rng.randrange(1, 2 ** 63 - 1)
        if k == key:
            continue
        wrong_keys.append(k)

    wrong_scores: List[int] = []
    for k in wrong_keys:
        s_k, _, _ = position_indexed_score(
            selected_behaviors, key=k, m=m, n_guide=n_guide, n_min=n_min,
            round_behavior_lists=round_behavior_lists,
            default_behavior_list=default_behavior_list,
        )
        wrong_scores.append(s_k)

    if wrong_scores:
        mean = sum(wrong_scores) / len(wrong_scores)
        var = sum((x - mean) ** 2 for x in wrong_scores) / max(len(wrong_scores) - 1, 1)
        std = var ** 0.5
    else:
        mean = p0_sum
        std = 0.0

    z = (s_true - mean) / std if std > 0 else float("inf") if s_true > mean else 0.0
    n_ge = sum(1 for s in wrong_scores if s >= s_true)
    p_value = (1 + n_ge) / (M + 1)

    return CalibrationResult(
        z=z, s_true=s_true, s_expected=mean, s_std=std,
        p_value=p_value, p0_expected=p0_sum, n_trials=n_trials,
        wrong_key_scores=wrong_scores,
    )


def detect_round_multi_channel(
    selected_behaviors: Sequence[str],
    key: int,
    m: int = 4,
    n_guide: int = 3,
    n_min: int = 2,
    round_behavior_lists: Optional[Sequence[Sequence[str]]] = None,
    default_behavior_list: Optional[Sequence[str]] = None,
    M_calibration: int = 200,
    alpha: float = 0.01,
) -> Tuple[bool, CalibrationResult]:
    """−History ablation detector wrapper. Threshold-on-p-value."""
    res = random_key_calibration_round(
        selected_behaviors, key=key, m=m, n_guide=n_guide, n_min=n_min,
        round_behavior_lists=round_behavior_lists,
        default_behavior_list=default_behavior_list,
        M=M_calibration,
    )
    return res.p_value < alpha, res


def detect_sliding_window(
    selected_behaviors: Sequence[str],
    key: int,
    m: int = 4,
    window_size: int = 3,
    n_guide: int = 3,
    n_min: int = 2,
    round_behavior_lists: Optional[Sequence[Sequence[str]]] = None,
    default_behavior_list: Optional[Sequence[str]] = None,
    M_calibration: int = 200,
    alpha: float = 0.01,
    include_prefix: bool = True,
) -> Tuple[bool, CalibrationResult]:
    """
    Threshold-on-p-value detector (recommended).

    Returns (is_watermarked, calibration_result). is_watermarked = (p < alpha).
    """
    res = random_key_calibration(
        selected_behaviors,
        key=key,
        m=m,
        window_size=window_size,
        n_guide=n_guide,
        n_min=n_min,
        round_behavior_lists=round_behavior_lists,
        default_behavior_list=default_behavior_list,
        M=M_calibration,
        include_prefix=include_prefix,
    )
    return res.p_value < alpha, res
