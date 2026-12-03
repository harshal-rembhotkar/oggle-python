"""Adaptive jitter buffer: reordering, deduplication, late rejection, RFC 3550 + p95
jitter estimation, adaptive expand/shrink, and PLC / in-band FEC signaling.

Pure, deterministic (driven by caller-supplied ``now_us``), and backed by fixed
preallocated packet slots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from oggle.audio import MAX_OPUS_PACKET
from oggle.opus import packet_may_have_fec
from oggle.ring import PacketFlags

_JITTER_WINDOW = 64


@dataclass(slots=True)
class JitterConfig:
    """Configuration for :class:`JitterBuffer`."""

    frame_duration_us: int = 20_000
    min_delay_ms: int = 20
    max_delay_ms: int = 200
    initial_delay_ms: int = 40
    capacity_slots: int = 64
    jitter_multiplier: float = 3.0
    enable_fec: bool = True


class PushOutcome(Enum):
    """Result of :meth:`JitterBuffer.push`."""

    STORED = "stored"
    DUPLICATE = "duplicate"
    LATE = "late"
    TOO_FAR_AHEAD = "too_far_ahead"
    OVERSIZED = "oversized"


@dataclass(frozen=True, slots=True)
class PopBuffering:
    """Buffer is priming to its target depth; play silence without advancing sequence."""


@dataclass(frozen=True, slots=True)
class PopPacket:
    """Deliver this packet to the Opus decoder."""

    seq: int
    timestamp_48k: int
    flags: PacketFlags
    arrival_us: int
    data: memoryview


@dataclass(frozen=True, slots=True)
class PopFec:
    """``seq`` is missing, but ``seq + 1`` is buffered and may carry in-band FEC."""

    seq: int
    next_data: memoryview


@dataclass(frozen=True, slots=True)
class PopPlc:
    """``seq`` is missing and cannot be FEC-recovered; run Opus PLC."""

    seq: int


@dataclass(frozen=True, slots=True)
class PopExpand:
    """Adaptive delay expansion: insert one concealed frame without advancing sequence."""


PopAction = PopBuffering | PopPacket | PopFec | PopPlc | PopExpand


@dataclass(slots=True)
class JitterStats:
    """Counters tracked by :class:`JitterBuffer`."""

    pushed: int = 0
    stored: int = 0
    played: int = 0
    duplicates: int = 0
    late: int = 0
    overflow_drops: int = 0
    plc_frames: int = 0
    fec_frames: int = 0
    adaptive_expands: int = 0
    adaptive_drops: int = 0
    buffered_frames: int = 0
    target_depth_frames: int = 0
    jitter_us: int = 0


@dataclass(slots=True)
class _Slot:
    occupied: bool = False
    seq: int = 0
    timestamp_48k: int = 0
    arrival_us: int = 0
    flags: PacketFlags = field(default_factory=PacketFlags)
    length: int = 0
    data: bytearray = field(default_factory=lambda: bytearray(MAX_OPUS_PACKET))
    view: memoryview = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.view = memoryview(self.data)


def _seq_delta_i32(seq: int, base: int) -> int:
    d = (seq - base) & 0xFFFF_FFFF
    return d - 0x1_0000_0000 if d >= 0x8000_0000 else d


class JitterBuffer:
    """Adaptive, fixed-memory jitter buffer."""

    def __init__(self, cfg: JitterConfig | None = None) -> None:
        c = cfg or JitterConfig()
        frame_us = max(1_000, c.frame_duration_us)
        cap_in = max(16, c.capacity_slots)
        cap = 1 << (cap_in - 1).bit_length()
        min_frames = max(1, (c.min_delay_ms * 1_000 + frame_us - 1) // frame_us)
        max_frames = min(
            cap // 2, max(min_frames, (c.max_delay_ms * 1_000 + frame_us - 1) // frame_us)
        )
        init_frames = max(
            min_frames, min(max_frames, (c.initial_delay_ms * 1_000 + frame_us - 1) // frame_us)
        )

        self._cfg = JitterConfig(
            frame_duration_us=frame_us,
            min_delay_ms=c.min_delay_ms,
            max_delay_ms=c.max_delay_ms,
            initial_delay_ms=c.initial_delay_ms,
            capacity_slots=cap,
            jitter_multiplier=c.jitter_multiplier,
            enable_fec=c.enable_fec,
        )
        self._slots: list[_Slot] = [_Slot() for _ in range(cap)]
        self._mask = cap - 1
        self._min_frames = min_frames
        self._max_frames = max_frames
        self._target_frames = init_frames
        self._current_delay_frames = init_frames
        self._buffered = 0
        self._playout_seq: int | None = None
        self._buffering = True
        self._buffer_start_us = 0
        self._consecutive_plc = 0

        self._last_arrival_us: int | None = None
        self._last_ts_us: int | None = None
        self._jitter_ewma_us = 0.0
        self._jitter_window: list[int] = [0] * _JITTER_WINDOW
        self._jitter_scratch: list[int] = [0] * _JITTER_WINDOW
        self._jitter_window_pos = 0
        self._jitter_window_len = 0
        self._stats = JitterStats(target_depth_frames=init_frames)

    def stats(self) -> JitterStats:
        return JitterStats(
            pushed=self._stats.pushed,
            stored=self._stats.stored,
            played=self._stats.played,
            duplicates=self._stats.duplicates,
            late=self._stats.late,
            overflow_drops=self._stats.overflow_drops,
            plc_frames=self._stats.plc_frames,
            fec_frames=self._stats.fec_frames,
            adaptive_expands=self._stats.adaptive_expands,
            adaptive_drops=self._stats.adaptive_drops,
            buffered_frames=self._buffered,
            target_depth_frames=self._target_frames,
            jitter_us=round(self._jitter_ewma_us),
        )

    @property
    def target_depth_frames(self) -> int:
        return self._target_frames

    @property
    def buffered_frames(self) -> int:
        return self._buffered

    @property
    def playout_seq(self) -> int | None:
        return self._playout_seq

    def reset(self) -> None:
        for s in self._slots:
            s.occupied = False
        self._buffered = 0
        self._current_delay_frames = self._target_frames
        self._playout_seq = None
        self._buffering = True
        self._buffer_start_us = 0
        self._consecutive_plc = 0
        self._last_arrival_us = None
        self._last_ts_us = None
        self._jitter_ewma_us = 0.0
        self._jitter_window_pos = 0
        self._jitter_window_len = 0
        self._stats = JitterStats(target_depth_frames=self._target_frames)

    def push(
        self,
        seq: int,
        timestamp_48k: int,
        flags: PacketFlags,
        payload: bytes | bytearray | memoryview,
        now_us: int,
    ) -> PushOutcome:
        """Inserts an arriving packet at virtual/monotonic time ``now_us``."""
        self._stats.pushed += 1
        if len(payload) > MAX_OPUS_PACKET:
            return PushOutcome.OVERSIZED

        ts_us = (timestamp_48k * 1_000) // 48
        self._update_jitter(now_us, ts_us)

        seq32 = seq & 0xFFFF_FFFF
        if self._playout_seq is None:
            self._playout_seq = seq32
            self._buffering = True
            self._buffer_start_us = now_us
            self._store_slot(seq32, timestamp_48k, flags, payload, now_us)
            return PushOutcome.STORED

        delta = _seq_delta_i32(seq32, self._playout_seq)
        if delta < 0:
            if self._buffering and (-delta) < (len(self._slots) // 2):
                self._playout_seq = seq32
                self._store_slot(seq32, timestamp_48k, flags, payload, now_us)
                return PushOutcome.STORED
            self._stats.late += 1
            return PushOutcome.LATE

        if delta >= len(self._slots):
            self._stats.overflow_drops += 1
            return PushOutcome.TOO_FAR_AHEAD

        slot = self._slots[seq32 & self._mask]
        if slot.occupied and slot.seq == seq32:
            self._stats.duplicates += 1
            return PushOutcome.DUPLICATE

        self._store_slot(seq32, timestamp_48k, flags, payload, now_us)
        return PushOutcome.STORED

    def pop(self, now_us: int) -> PopAction:
        """Polls the next playout frame at time ``now_us`` (call once per 20 ms tick)."""
        if self._playout_seq is None:
            return PopBuffering()
        seq = self._playout_seq

        if self._buffering:
            target_us = self._target_frames * self._cfg.frame_duration_us
            elapsed = max(0, now_us - self._buffer_start_us)
            if self._buffered < self._target_frames and elapsed < target_us:
                return PopBuffering()
            self._buffering = False
            self._current_delay_frames = max(self._buffered, self._target_frames)

        # Adaptive shrink when backlog exceeds target + 3 frames.
        while self._buffered > self._target_frames + 3:
            s = self._slots[seq & self._mask]
            if s.occupied and s.seq == seq:
                s.occupied = False
                self._buffered -= 1
                self._stats.adaptive_drops += 1
                self._current_delay_frames = max(0, self._current_delay_frames - 1)
            seq = (seq + 1) & 0xFFFF_FFFF
            self._playout_seq = seq

        slot = self._slots[seq & self._mask]
        if slot.occupied and slot.seq == seq:
            slot.occupied = False
            self._buffered -= 1
            self._consecutive_plc = 0
            self._playout_seq = (seq + 1) & 0xFFFF_FFFF
            self._stats.played += 1
            return PopPacket(
                seq=slot.seq,
                timestamp_48k=slot.timestamp_48k,
                flags=slot.flags,
                arrival_us=slot.arrival_us,
                data=slot.view[: slot.length],
            )

        # Adaptive expansion: hold playout_seq for one tick during an underrun when target grew.
        if self._current_delay_frames < self._target_frames:
            self._current_delay_frames += 1
            self._stats.adaptive_expands += 1
            return PopExpand()

        next_seq = (seq + 1) & 0xFFFF_FFFF
        next_slot = self._slots[next_seq & self._mask]
        if self._cfg.enable_fec and next_slot.occupied and next_slot.seq == next_seq:
            next_view = next_slot.view[: next_slot.length]
            if packet_may_have_fec(next_view):
                self._consecutive_plc = 0
                self._playout_seq = next_seq
                self._stats.fec_frames += 1
                return PopFec(seq=seq, next_data=next_view)

        self._consecutive_plc += 1
        self._playout_seq = next_seq
        self._stats.plc_frames += 1
        if self._consecutive_plc >= 10 and self._buffered == 0:
            self._buffering = True
            self._buffer_start_us = now_us
        return PopPlc(seq=seq)

    def _store_slot(
        self,
        seq: int,
        timestamp_48k: int,
        flags: PacketFlags,
        payload: bytes | bytearray | memoryview,
        now_us: int,
    ) -> None:
        slot = self._slots[seq & self._mask]
        if not slot.occupied:
            self._buffered += 1
        n = len(payload)
        slot.occupied = True
        slot.seq = seq
        slot.timestamp_48k = timestamp_48k
        slot.arrival_us = now_us
        slot.flags = flags
        slot.length = n
        slot.data[:n] = payload
        self._stats.stored += 1

    def _update_jitter(self, arrival_us: int, ts_us: int) -> None:
        if self._last_arrival_us is not None and self._last_ts_us is not None:
            d_arr = arrival_us - self._last_arrival_us
            d_ts = ts_us - self._last_ts_us
            transit_diff = abs(d_arr - d_ts)
            self._jitter_ewma_us += (float(transit_diff) - self._jitter_ewma_us) / 16.0

            self._jitter_window[self._jitter_window_pos] = transit_diff
            self._jitter_window_pos = (self._jitter_window_pos + 1) % _JITTER_WINDOW
            if self._jitter_window_len < _JITTER_WINDOW:
                self._jitter_window_len += 1
            self._recompute_target()
        self._last_arrival_us = arrival_us
        self._last_ts_us = ts_us

    def _recompute_target(self) -> None:
        n = self._jitter_window_len
        if n > 0:
            sub = sorted(self._jitter_window[:n])
            p95 = sub[min((n * 95) // 100, n - 1)]
        else:
            p95 = 0
        desired_us = max(self._jitter_ewma_us * self._cfg.jitter_multiplier, float(p95))
        frames = math.ceil(desired_us / float(self._cfg.frame_duration_us))
        self._target_frames = max(self._min_frames, min(self._max_frames, frames))
