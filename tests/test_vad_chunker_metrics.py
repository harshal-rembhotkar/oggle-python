"""Tests for M4 VAD, M5 Chunker, and M6 LatencyHistogram."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from oggle.chunker import Chunker, ChunkerConfig, Segment, SegmentReason
from oggle.metrics import LatencyHistogram
from oggle.rng import SimRng
from oggle.vad import EnergyVad, SpectralVad, VadGate, VadGateConfig, VadMode, VadState


class _FixedVad:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def speech_probability(self, _frame: NDArray[np.int16]) -> float:
        return self.prob

    def reset(self) -> None:
        pass


def _voiced_frame(frame_idx: int, amp: float) -> NDArray[np.int16]:
    t = (frame_idx * 320 + np.arange(320, dtype=np.float64)) / 16_000.0
    s = (
        0.45 * np.sin(2.0 * math.pi * 300.0 * t)
        + 0.35 * np.sin(2.0 * math.pi * 700.0 * t)
        + 0.20 * np.sin(2.0 * math.pi * 1400.0 * t)
    )
    return np.clip(s * amp, -32768.0, 32767.0).astype(np.int16)


def test_vad_gate_pre_roll_onset_and_hangover() -> None:
    fv = _FixedVad(0.0)
    gate = VadGate(
        fv,
        VadGateConfig(
            min_speech_frames=2,
            hangover_frames=3,
            pre_roll_frames=2,
            frame_samples=4,
        ),
    )
    for i in (1, 2, 3):
        assert gate.process(np.full(4, i, dtype=np.int16)).state == VadState.SILENCE
    fv.prob = 0.9
    assert gate.process(np.full(4, 10, dtype=np.int16)).state == VadState.SILENCE
    assert gate.process(np.full(4, 11, dtype=np.int16)).state == VadState.SPEECH_START

    drained: list[int] = []
    assert gate.drain_pre_roll(lambda f: drained.append(int(f[0]))) == 3
    assert drained == [2, 3, 10]

    fv.prob = 0.0
    for _ in range(3):
        assert gate.process(np.zeros(4, dtype=np.int16)).state == VadState.HANGOVER
    assert gate.process(np.zeros(4, dtype=np.int16)).state == VadState.SPEECH_END
    assert gate.process(np.zeros(4, dtype=np.int16)).state == VadState.SILENCE


def test_energy_and_spectral_vad_precision_recall_and_frame_zero() -> None:
    evad = EnergyVad()
    silence = np.zeros(320, dtype=np.int16)
    for _ in range(10):
        assert evad.speech_probability(silence) < 0.1
    assert evad.speech_probability(_voiced_frame(0, 5000.0)) > 0.85

    # Speech starting immediately at t=0 must be detected on frame 0.
    sv0 = SpectralVad(VadMode.LOW_BITRATE)
    assert sv0.speech_probability(_voiced_frame(0, 6000.0)) > 0.8

    # Labeled synthetic clip precision & recall > 95%.
    rng = SimRng(99)
    sv = SpectralVad(VadMode.LOW_BITRATE)
    tp = fp = fn = 0
    for f in range(170):
        is_speech = (30 <= f < 70) or (100 <= f < 140)
        noise = np.array(
            [int((rng.next_f64() * 2.0 - 1.0) * 180.0) for _ in range(320)], dtype=np.int16
        )
        frame = (
            np.clip(noise.astype(np.int32) + _voiced_frame(f, 5000.0), -32768, 32767).astype(
                np.int16
            )
            if is_speech
            else noise
        )
        pred = sv.speech_probability(frame) >= 0.5
        if is_speech and pred:
            tp += 1
        elif not is_speech and pred:
            fp += 1
        elif is_speech and not pred:
            fn += 1
    assert tp / max(1, tp + fp) > 0.95
    assert tp / max(1, tp + fn) > 0.95


def test_chunker_endpointing_and_quiet_frame_max_length_split() -> None:
    chunker = Chunker(
        SpectralVad(VadMode.LOW_BITRATE),
        ChunkerConfig(
            min_segment_ms=200,
            max_segment_ms=5_000,
            endpoint_silence_ms=200,
            pre_roll_ms=100,
        ),
    )
    silence = np.zeros(320, dtype=np.int16)
    segs: list[tuple[int, int, int, int, SegmentReason]] = []

    def _on(s: Segment) -> None:
        segs.append((s.id, s.start_48k, s.end_48k, int(s.samples_16k.size), s.reason))

    assert not chunker.in_speech
    saw_in_speech = False
    for f in range(110):
        frame = _voiced_frame(f, 7000.0) if (15 <= f < 40 or 60 <= f < 90) else silence
        chunker.push_frame(frame, _on)
        if chunker.in_speech:
            saw_in_speech = True
            assert chunker.gate.is_speech
    chunker.flush(_on)
    assert saw_in_speech
    assert not chunker.in_speech
    assert len(segs) == 2
    assert segs[0][4] == SegmentReason.ENDPOINT
    assert segs[1][4] == SegmentReason.ENDPOINT
    assert segs[0][1] < 15 * 960  # pre-roll included
    assert segs[0][3] * 3 == segs[0][2] - segs[0][1]

    # Max-length split picks quietest look-back frame (index 42) without losing samples.
    c2 = Chunker(
        EnergyVad(),
        ChunkerConfig(
            min_segment_ms=100,
            max_segment_ms=1_000,
            endpoint_silence_ms=400,
            pre_roll_ms=0,
            split_lookback_ms=300,
            min_speech_frames=1,
        ),
    )
    segs2: list[tuple[int, int, int, SegmentReason]] = []

    def _on2(s: Segment) -> None:
        segs2.append((s.start_48k, s.end_48k, int(s.samples_16k.size), s.reason))

    for _ in range(5):
        c2.push_frame(silence, _on2)
    for i in range(70):
        amp = 600.0 if i == 42 else 8000.0
        c2.push_frame(_voiced_frame(i + 5, amp), _on2)
    c2.flush(_on2)

    assert len(segs2) == 2
    assert segs2[0][3] == SegmentReason.MAX_LENGTH
    assert segs2[1][3] == SegmentReason.FLUSH
    assert segs2[0][2] == 43 * 320
    assert segs2[1][0] == segs2[0][1]
    assert segs2[0][2] + segs2[1][2] == 70 * 320


def test_latency_histogram_percentiles_and_bounds() -> None:
    h = LatencyHistogram()
    assert h.summary().count == 0 and h.percentile_us(99.0) == 0
    for v in range(1, 10_001):
        h.record_us(v)
    s = h.summary()
    assert s.count == 10_000 and s.min_us == 1 and s.max_us == 10_000
    assert abs(s.p50_us - 5_000) < 100
    assert abs(s.p95_us - 9_500) < 200
    assert abs(s.p99_us - 9_900) < 200
    assert abs(s.mean_us - 5_000.5) < 0.01

    h.reset()
    h.record_us(0)
    h.record_us(1 << 50)
    assert h.min_us == 0 and h.max_us == (1 << 50) and h.percentile_us(99.0) > 0
