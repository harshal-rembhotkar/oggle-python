"""Speech segmenter (chunker) for STT front-ends.

Consumes a continuous 16 kHz mono stream, runs :class:`VadGate` (pre-roll + hangover
endpointing), and emits borrowed :class:`Segment` views backed by a preallocated NumPy
buffer. Forced splits at ``max_segment_ms`` choose the quietest frame in a configurable
look-back window and preserve the post-cut tail seamlessly.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from oggle.audio import SampleRate
from oggle.vad import Vad, VadGate, VadGateConfig, VadState

_FRAME_MS = 20
_FRAME_SAMPLES_16K = 320
_FRAME_TICKS_48K = 960


class SegmentReason(Enum):
    """Reason a :class:`Segment` was closed and emitted."""

    ENDPOINT = "endpoint"
    MAX_LENGTH = "max_length"
    FLUSH = "flush"


@dataclass(slots=True)
class ChunkerConfig:
    """Configuration for :class:`Chunker`."""

    min_segment_ms: int = 240
    max_segment_ms: int = 15_000
    endpoint_silence_ms: int = 400
    pre_roll_ms: int = 200
    split_lookback_ms: int = 1_000
    speech_threshold: float = 0.5
    release_threshold: float = 0.35
    min_speech_frames: int = 2


@dataclass(frozen=True, slots=True)
class Segment:
    """Speech segment emitted by :class:`Chunker` (``samples_16k`` borrows segment buffer)."""

    id: int
    start_48k: int
    end_48k: int
    samples_16k: NDArray[np.int16]
    reason: SegmentReason

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_48k - self.start_48k) // 48


@dataclass(slots=True)
class ChunkerStats:
    """Counters maintained by :class:`Chunker`."""

    frames_processed: int = 0
    segments_emitted: int = 0
    endpoints: int = 0
    max_length_splits: int = 0
    short_blips_dropped: int = 0


def _compute_rms(frame: NDArray[np.int16]) -> float:
    if frame.size == 0:
        return 0.0
    f = frame.astype(np.float64)
    return math.sqrt(float(np.dot(f, f)) / float(frame.size))


class Chunker:
    """Streaming STT speech chunker backed by a preallocated NumPy segment buffer."""

    def __init__(self, vad: Vad, cfg: ChunkerConfig | None = None) -> None:
        c = cfg or ChunkerConfig()
        min_frames = max(1, (c.min_segment_ms + _FRAME_MS - 1) // _FRAME_MS)
        max_frames = max(min_frames + 1, (c.max_segment_ms + _FRAME_MS - 1) // _FRAME_MS)
        hangover_frames = (c.endpoint_silence_ms + _FRAME_MS - 1) // _FRAME_MS
        pre_roll_frames = (c.pre_roll_ms + _FRAME_MS - 1) // _FRAME_MS
        lookback_frames = min(
            max(0, max_frames - 1), (c.split_lookback_ms + _FRAME_MS - 1) // _FRAME_MS
        )

        gate_cfg = VadGateConfig(
            speech_threshold=c.speech_threshold,
            release_threshold=c.release_threshold,
            min_speech_frames=max(1, c.min_speech_frames),
            hangover_frames=hangover_frames,
            pre_roll_frames=pre_roll_frames,
            frame_samples=_FRAME_SAMPLES_16K,
        )
        self._gate = VadGate(vad, gate_cfg)
        self._min_frames = min_frames
        self._max_frames = max_frames
        self._lookback_frames = lookback_frames
        cap_frames = max_frames + pre_roll_frames + max(1, c.min_speech_frames) + 2
        self._cap_frames = cap_frames
        self._seg_buf: NDArray[np.int16] = np.zeros(cap_frames * _FRAME_SAMPLES_16K, dtype=np.int16)
        self._frame_rms: NDArray[np.float32] = np.zeros(cap_frames, dtype=np.float32)
        self._seg_frames = 0
        self._seg_start_48k = 0
        self._in_buf: NDArray[np.int16] = np.zeros(_FRAME_SAMPLES_16K, dtype=np.int16)
        self._in_fill = 0
        self._stream_pos_48k = 0
        self._next_id = 0
        self._stats = ChunkerStats()

    @property
    def stats(self) -> ChunkerStats:
        return self._stats

    @property
    def gate(self) -> VadGate:
        return self._gate

    @property
    def in_speech(self) -> bool:
        """Whether the chunker is currently inside an active speech segment."""
        return self._gate.is_speech

    def reset(self) -> None:
        self._gate.reset()
        self._seg_frames = 0
        self._seg_start_48k = 0
        self._in_fill = 0
        self._stream_pos_48k = 0
        self._next_id = 0
        self._stats = ChunkerStats()

    def push_samples(
        self,
        samples_16k: NDArray[np.int16],
        on_segment: Callable[[Segment], None],
    ) -> None:
        """Feeds arbitrary-length mono 16 kHz PCM samples, invoking ``on_segment`` per chunk."""
        off = 0
        total = samples_16k.size
        while off < total:
            take = min(_FRAME_SAMPLES_16K - self._in_fill, total - off)
            self._in_buf[self._in_fill : self._in_fill + take] = samples_16k[off : off + take]
            self._in_fill += take
            off += take
            if self._in_fill == _FRAME_SAMPLES_16K:
                self._in_fill = 0
                self.push_frame(self._in_buf, on_segment)

    def push_frame(
        self,
        frame_16k: NDArray[np.int16],
        on_segment: Callable[[Segment], None],
    ) -> None:
        """Processes exactly one 20 ms mono 16 kHz frame (320 samples)."""
        frame_start_48k = self._stream_pos_48k
        self._stream_pos_48k += _FRAME_TICKS_48K
        self._stats.frames_processed += 1

        vf = self._gate.process(frame_16k)
        if vf.state == VadState.SILENCE:
            return
        if vf.state == VadState.SPEECH_START:
            self._seg_frames = 0
            pre_count = self._gate.pre_roll_len
            self._seg_start_48k = max(0, frame_start_48k - pre_count * _FRAME_TICKS_48K)

            def _append_pre(pf: NDArray[np.int16]) -> None:
                if self._seg_frames < self._cap_frames:
                    base = self._seg_frames * _FRAME_SAMPLES_16K
                    self._seg_buf[base : base + _FRAME_SAMPLES_16K] = pf
                    self._frame_rms[self._seg_frames] = _compute_rms(pf)
                    self._seg_frames += 1

            self._gate.drain_pre_roll(_append_pre)
            self._append_frame(frame_16k)
            self._maybe_split(on_segment)
        elif vf.state in (VadState.SPEECH, VadState.HANGOVER):
            self._append_frame(frame_16k)
            self._maybe_split(on_segment)
        elif vf.state == VadState.SPEECH_END:
            self._emit_current(SegmentReason.ENDPOINT, on_segment)

    def flush(self, on_segment: Callable[[Segment], None]) -> None:
        """Pads any partial input frame and emits any in-progress speech segment."""
        if self._in_fill > 0:
            self._in_buf[self._in_fill :] = 0
            self._in_fill = 0
            self.push_frame(self._in_buf, on_segment)
        if self._seg_frames > 0:
            self._emit_current(SegmentReason.FLUSH, on_segment)

    def _append_frame(self, frame_16k: NDArray[np.int16]) -> None:
        if self._seg_frames >= self._cap_frames:
            return
        base = self._seg_frames * _FRAME_SAMPLES_16K
        n = min(frame_16k.size, _FRAME_SAMPLES_16K)
        self._seg_buf[base : base + n] = frame_16k[:n]
        if n < _FRAME_SAMPLES_16K:
            self._seg_buf[base + n : base + _FRAME_SAMPLES_16K] = 0
        self._frame_rms[self._seg_frames] = _compute_rms(
            self._seg_buf[base : base + _FRAME_SAMPLES_16K]
        )
        self._seg_frames += 1

    def _maybe_split(self, on_segment: Callable[[Segment], None]) -> None:
        if self._seg_frames < self._max_frames:
            return
        search_start = max(1, self._seg_frames - self._lookback_frames)
        best_idx = self._seg_frames - 1
        best_rms = float("inf")
        for i in range(search_start, self._seg_frames):
            r = float(self._frame_rms[i])
            if r < best_rms:
                best_rms = r
                best_idx = i

        split_frames = min(self._seg_frames, best_idx + 1)
        split_samples = split_frames * _FRAME_SAMPLES_16K
        end_48k = self._seg_start_48k + split_frames * _FRAME_TICKS_48K

        seg_id = self._next_id
        self._next_id += 1
        self._stats.segments_emitted += 1
        self._stats.max_length_splits += 1
        on_segment(
            Segment(
                id=seg_id,
                start_48k=self._seg_start_48k,
                end_48k=end_48k,
                samples_16k=self._seg_buf[:split_samples],
                reason=SegmentReason.MAX_LENGTH,
            )
        )

        rem_frames = self._seg_frames - split_frames
        if rem_frames > 0:
            rem_samples = rem_frames * _FRAME_SAMPLES_16K
            self._seg_buf[:rem_samples] = self._seg_buf[split_samples : split_samples + rem_samples]
            self._frame_rms[:rem_frames] = self._frame_rms[split_frames : split_frames + rem_frames]
        self._seg_frames = rem_frames
        self._seg_start_48k = end_48k

    def _emit_current(
        self,
        reason: SegmentReason,
        on_segment: Callable[[Segment], None],
    ) -> None:
        frames = self._seg_frames
        self._seg_frames = 0
        if frames == 0:
            return
        if frames < self._min_frames and reason == SegmentReason.ENDPOINT:
            self._stats.short_blips_dropped += 1
            return
        samples = frames * _FRAME_SAMPLES_16K
        end_48k = self._seg_start_48k + SampleRate.HZ_16000.to_48k(samples)
        seg_id = self._next_id
        self._next_id += 1
        self._stats.segments_emitted += 1
        if reason == SegmentReason.ENDPOINT:
            self._stats.endpoints += 1
        on_segment(
            Segment(
                id=seg_id,
                start_48k=self._seg_start_48k,
                end_48k=end_48k,
                samples_16k=self._seg_buf[:samples],
                reason=reason,
            )
        )
