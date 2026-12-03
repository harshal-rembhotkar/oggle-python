"""Example: Segmenting a continuous 16 kHz mono stream into STT speech chunks.

Run: ``uv run python examples/stt_chunker.py``
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from oggle.chunker import Chunker, ChunkerConfig, Segment
from oggle.vad import SpectralVad, VadMode


def _voiced_frame(frame_idx: int, amp: float) -> NDArray[np.int16]:
    t = (frame_idx * 320 + np.arange(320, dtype=np.float64)) / 16_000.0
    v = (
        0.5 * np.sin(2.0 * math.pi * 300.0 * t)
        + 0.35 * np.sin(2.0 * math.pi * 750.0 * t)
        + 0.15 * np.sin(2.0 * math.pi * 1400.0 * t)
    )
    return (v * amp).astype(np.int16)


def main() -> None:
    cfg = ChunkerConfig(
        min_segment_ms=200,
        max_segment_ms=2_000,
        endpoint_silence_ms=300,
        pre_roll_ms=120,
        split_lookback_ms=500,
    )
    chunker = Chunker(SpectralVad(VadMode.LOW_BITRATE), cfg)
    silence = np.zeros(320, dtype=np.int16)

    def _on_segment(seg: Segment) -> None:
        print(
            f"segment #{seg.id}: {seg.start_48k // 48:4d} ms .. {seg.end_48k // 48:4d} ms "
            f"(len={seg.duration_ms:4d} ms, {seg.samples_16k.size} samples, "
            f"reason={seg.reason.value})"
        )

    for f in range(250):
        if 20 <= f < 60:
            frame = _voiced_frame(f, 7_500.0)
        elif 90 <= f < 220:
            frame = _voiced_frame(f, 500.0 if f == 175 else 7_500.0)
        else:
            frame = silence
        chunker.push_frame(frame, _on_segment)
    chunker.flush(_on_segment)
    print(f"summary: {chunker.stats}")


if __name__ == "__main__":
    main()
