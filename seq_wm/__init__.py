"""
seq_wm - Sequential Conditional Bias Watermarking for LLM Agents.

Two implementations live here:
  - Single-channel history-aware watermark (BASELINE for ablation).
  - Multi-channel sliding-window watermark (MAIN METHOD; NeurIPS).
"""

# Single-channel baseline (encoder + chain-reconstruction detector)
from .watermark import (
    context_dependent_guided_behaviors,
    adaptive_gamma,
    history_aware_selection,
    baseline_selection,
    compute_z_statistic,
    detect_watermark,
)

# Multi-channel encoder
from .watermark import (
    multi_channel_guided_subsets,
    channel_score,
    multi_channel_selection,
)

# Sliding-window detector + random-key calibration
from .detection import (
    sliding_window_score,
    random_key_calibration,
    detect_sliding_window,
    CalibrationResult,
)

from .agent import MyWmAgent
