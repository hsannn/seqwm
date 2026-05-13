#!/usr/bin/env python3
"""
S1. Synthetic sanity check — no LLM, CPU only.

Generates watermarked trajectories with uniform action probabilities,
then runs the sliding-window + random-key calibration detector.

Pass criteria:
  - Watermarked:     detection rate >= 99% at p < 0.01
  - Non-watermarked: FPR <= 5% at p < 0.01  (nominal 1%, but allow margin)

Usage:
    python experiments/sanity_s1.py
"""

from __future__ import annotations

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seq_wm.watermark import multi_channel_selection
from seq_wm.detection import detect_sliding_window

# ── Parameters (deliberately strong so detection is near-certain) ──
KEY = 2025
GAMMA = 2.0
M_CHANNELS = 8
WINDOW_SIZE = 3
N_GUIDE = 3
N_MIN = 2
DELTA = 0.2
T = 200                 # trajectory length
N_TRIALS = 50           # independent trajectories
M_CALIBRATION = 200     # wrong keys per detection call
ALPHA = 0.01            # detection threshold
K = 8                   # behavior list size

BEHAVIOR_LIST = [f"api_{i}" for i in range(K)]


def generate_watermarked_trace(seed: int):
    """Uniform probs → multi-channel encoder → action sequence."""
    import random
    rng = random.Random(seed)
    uniform = {b: 1.0 / K for b in BEHAVIOR_LIST}
    history: list[str] = []
    for _ in range(T):
        selected, _, _, _ = multi_channel_selection(
            BEHAVIOR_LIST, uniform, KEY, history,
            gamma=GAMMA, n_guide=N_GUIDE, n_min=N_MIN,
            m=M_CHANNELS, window_size=WINDOW_SIZE, delta=DELTA,
            seed_for_sample=rng.randrange(2**31),
        )
        history.append(selected)
    return history


def generate_random_trace(seed: int):
    """Uniform random actions — no watermark."""
    import random
    rng = random.Random(seed)
    return [rng.choice(BEHAVIOR_LIST) for _ in range(T)]


def detect(trace):
    is_wm, cal = detect_sliding_window(
        trace, key=KEY, m=M_CHANNELS, window_size=WINDOW_SIZE,
        n_guide=N_GUIDE, n_min=N_MIN,
        default_behavior_list=BEHAVIOR_LIST,
        M_calibration=M_CALIBRATION, alpha=ALPHA,
    )
    return is_wm, cal


def main():
    print(f"S1 Synthetic Sanity Check")
    print(f"  K={K}, T={T}, γ={GAMMA}, m={M_CHANNELS}, w={WINDOW_SIZE}, "
          f"n={N_GUIDE}, δ={DELTA}, α={ALPHA}, trials={N_TRIALS}")
    print()

    # ── Watermarked traces ──
    print("=== Watermarked traces ===")
    wm_detections = 0
    t0 = time.time()
    for i in range(N_TRIALS):
        trace = generate_watermarked_trace(seed=1000 + i)
        is_wm, cal = detect(trace)
        status = "PASS" if is_wm else "FAIL"
        print(f"  trial {i+1:3d}  S={cal.s_true:4d}  E[S]={cal.s_expected:7.1f}  "
              f"std={cal.s_std:5.1f}  z={cal.z:6.2f}  p={cal.p_value:.4f}  {status}")
        if is_wm:
            wm_detections += 1
    wm_time = time.time() - t0
    wm_rate = wm_detections / N_TRIALS

    print(f"\n  Detection rate: {wm_detections}/{N_TRIALS} = {wm_rate:.0%}")
    print(f"  Time: {wm_time:.1f}s")
    print()

    # ── Non-watermarked traces (FPR check) ──
    print("=== Non-watermarked traces (FPR check) ===")
    fp_detections = 0
    t0 = time.time()
    for i in range(N_TRIALS):
        trace = generate_random_trace(seed=9000 + i)
        is_wm, cal = detect(trace)
        status = "FP!" if is_wm else "ok"
        print(f"  trial {i+1:3d}  S={cal.s_true:4d}  E[S]={cal.s_expected:7.1f}  "
              f"std={cal.s_std:5.1f}  z={cal.z:6.2f}  p={cal.p_value:.4f}  {status}")
        if is_wm:
            fp_detections += 1
    fp_time = time.time() - t0
    fp_rate = fp_detections / N_TRIALS

    print(f"\n  False positive rate: {fp_detections}/{N_TRIALS} = {fp_rate:.0%}")
    print(f"  Time: {fp_time:.1f}s")
    print()

    # ── Verdict ──
    print("=" * 60)
    wm_ok = wm_rate >= 0.99
    fp_ok = fp_rate <= 0.05
    if wm_ok and fp_ok:
        print("SANITY PASSED: encoder↔detector pipeline is correct.")
    else:
        if not wm_ok:
            print(f"SANITY FAILED: detection rate {wm_rate:.0%} < 99%")
        if not fp_ok:
            print(f"SANITY FAILED: FPR {fp_rate:.0%} > 5%")
    print("=" * 60)

    return 0 if (wm_ok and fp_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
