"""
AgentMark watermark adapter for SequentialWM runners.

Wraps AM's `sample_behavior_differential` (encoder) and `differential_based_decoder`
+ `DeterministicRLNC` (RLNC stream) so they can be plugged into SequentialWM's
runners as `mode="agent_mark"` — same LLM, same env adapter, same trajectory
format, swap only the watermark function.

This keeps AM trajectories comparable to AG / SequentialWM ones in the unified
metric harness.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

# Make AM importable.
_AM_ROOT = "/scratch2/sunny5574/AgentMark"
if _AM_ROOT not in sys.path:
    sys.path.insert(0, _AM_ROOT)

from agentmark.core.watermark_sampler import (
    sample_behavior_differential,
    differential_based_decoder,
)
from agentmark.core.rlnc_codec import DeterministicRLNC


def build_context_for_key(history: Sequence[str], window_size: int = 3, bos: str = "<BOS>") -> str:
    """Construct AM's `context_for_key` string from our history window.

    AM joins recent responses with `||`. We mirror that, BOS-padding the
    prefix so a short trajectory still has a stable-length context.
    """
    if len(history) >= window_size:
        recent = list(history[-window_size:])
    else:
        recent = [bos] * (window_size - len(history)) + list(history)
    return "||".join(recent)


def make_rlnc_stream(payload_bits: str, stream_key: int, length: int = 8192) -> Tuple[str, DeterministicRLNC]:
    """Generate an RLNC-coded bit stream for the encoder to consume.

    Returns (stream_str_of_length, codec).  `length` bits is plenty for trajectories
    up to ~1000 steps (each step embeds 1–4 bits).
    """
    codec = DeterministicRLNC(payload_bits, stream_key=stream_key)
    bits = codec.get_stream(0, length)
    return bits, codec


def agentmark_selection(
    probabilities: Dict[str, float],
    bit_stream: str,
    bit_index: int,
    history: Sequence[str],
    round_num: int,
    window_size: int = 3,
) -> Tuple[str, List[str], int, str, int]:
    """Encoder wrapper. Returns (selected, target_bin, bits_embedded, context_used, new_bit_index)."""
    ctx = build_context_for_key(history, window_size=window_size)
    selected, target_list, bits_emb, ctx_used = sample_behavior_differential(
        probabilities=probabilities,
        bit_stream=bit_stream,
        bit_index=bit_index,
        context_for_key=ctx,
        round_num=round_num,
    )
    return selected, list(target_list), int(bits_emb), ctx_used, bit_index + int(bits_emb)


def decode_step(
    probabilities: Dict[str, float],
    selected_behavior: str,
    context_for_key: str,
    round_num: int,
) -> str:
    """Decoder wrapper. Returns the bit string this step embedded."""
    return differential_based_decoder(
        probabilities=probabilities,
        selected_behavior=selected_behavior,
        context_for_key=context_for_key,
        round_num=round_num,
    )


def decode_trajectory_brr(
    step_trace: List[dict],
    payload_bits: str,
    stream_key: int,
    window_size: int = 3,
) -> Dict[str, float]:
    """Reconstruct bit stream from trace, decode RLNC, compute BRR vs payload.

    Verifier-unaware: context, round_num, and bit_index are reconstructed from
    each surviving entry's position in the input trace. The encoding-time
    metadata fields (am_context_used / am_round_num / am_bit_index_before) are
    intentionally NOT consulted — those were written at encoding time and
    remain invariant under deletion attacks, so reading them would give the
    verifier oracle information about which entries survived.

    Each trace entry must carry: raw_probabilities, selected_behavior.
    """
    received_indices: List[int] = []
    received_bits: List[int] = []
    history: List[str] = []
    surviving_pos = 0
    cumulative_bits = 0
    for entry in step_trace:
        if entry.get("mode") != "agent_mark":
            continue
        surviving_pos += 1
        ctx = build_context_for_key(history, window_size=window_size)
        bits = decode_step(
            probabilities=entry["raw_probabilities"],
            selected_behavior=entry["selected_behavior"],
            context_for_key=ctx,
            round_num=surviving_pos,
        )
        for offset, b in enumerate(bits):
            received_indices.append(cumulative_bits + offset)
            received_bits.append(int(b))
        cumulative_bits += len(bits)
        history.append(entry["selected_behavior"])

    decoded_stream = "".join(str(b) for b in received_bits)
    codec = DeterministicRLNC(payload_bits, stream_key=stream_key)
    recovered = codec.decode(received_indices, received_bits)

    # BRR: per-bit recovery rate of payload
    payload_brr = None
    payload_match = False
    if recovered is not None:
        recovered_bits = recovered if isinstance(recovered, str) else "".join(str(b) for b in recovered)
        if len(recovered_bits) == len(payload_bits):
            payload_brr = sum(int(a == b) for a, b in zip(recovered_bits, payload_bits)) / len(payload_bits)
            payload_match = (recovered_bits == payload_bits)

    return {
        "n_received_bits": len(received_bits),
        "decoded_stream_prefix": decoded_stream[:64],
        "payload_recovered": payload_match,
        "payload_brr": payload_brr,
        "rlnc_recoverable": recovered is not None,
    }
