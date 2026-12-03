"""Fixed-bucket HDR-style microsecond latency histogram (p50/p95/p99/max/mean)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

_SUB_BITS = 6  # 64 linear sub-buckets per power-of-two octave
_SUB_BUCKETS = 1 << _SUB_BITS
_OCTAVES = 24  # covers up to ~16.7 seconds in microseconds
_TOTAL_BUCKETS = _OCTAVES * _SUB_BUCKETS


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Percentile summary of recorded microsecond latencies."""

    count: int = 0
    min_us: int = 0
    p50_us: int = 0
    p95_us: int = 0
    p99_us: int = 0
    max_us: int = 0
    mean_us: float = 0.0


def _value_to_bucket(v: int) -> int:
    if v < _SUB_BUCKETS:
        return max(0, v)
    msb = v.bit_length() - 1
    shift = msb - _SUB_BITS
    octave = shift + 1
    if octave >= _OCTAVES:
        return _TOTAL_BUCKETS - 1
    sub = (v >> shift) & (_SUB_BUCKETS - 1)
    return octave * _SUB_BUCKETS + sub


def _bucket_upper_us(idx: int) -> int:
    octave = idx // _SUB_BUCKETS
    sub = idx % _SUB_BUCKETS
    if octave == 0:
        return sub
    shift = octave - 1
    base = (_SUB_BUCKETS + sub) << shift
    step = 1 << shift
    return base + step - 1


class LatencyHistogram:
    """Fixed-memory microsecond latency histogram (O(1) recording, ≤1.6% error)."""

    def __init__(self) -> None:
        self._buckets: list[int] = [0] * _TOTAL_BUCKETS
        self._count = 0
        self._sum_us = 0
        self._min_us = 0
        self._max_us = 0

    def reset(self) -> None:
        self._buckets = [0] * _TOTAL_BUCKETS
        self._count = 0
        self._sum_us = 0
        self._min_us = 0
        self._max_us = 0

    def record_us(self, value_us: int) -> None:
        """Records one microsecond latency sample in O(1)."""
        v = max(0, value_us)
        self._buckets[_value_to_bucket(v)] += 1
        if self._count == 0 or v < self._min_us:
            self._min_us = v
        if v > self._max_us:
            self._max_us = v
        self._count += 1
        self._sum_us += v

    @property
    def count(self) -> int:
        return self._count

    @property
    def min_us(self) -> int:
        return 0 if self._count == 0 else self._min_us

    @property
    def max_us(self) -> int:
        return self._max_us

    @property
    def mean_us(self) -> float:
        return 0.0 if self._count == 0 else float(self._sum_us) / float(self._count)

    def percentile_us(self, pct: float) -> int:
        """Returns the latency at percentile ``pct`` in ``[0.0, 100.0]``."""
        if self._count == 0:
            return 0
        clamped = max(0.0, min(100.0, pct))
        rank = max(1, math.ceil((clamped / 100.0) * float(self._count)))
        seen = 0
        for idx, c in enumerate(self._buckets):
            if c == 0:
                continue
            seen += c
            if seen >= rank:
                return max(self._min_us, min(self._max_us, _bucket_upper_us(idx)))
        return self._max_us

    def summary(self) -> LatencySummary:
        return LatencySummary(
            count=self._count,
            min_us=self.min_us,
            p50_us=self.percentile_us(50.0),
            p95_us=self.percentile_us(95.0),
            p99_us=self.percentile_us(99.0),
            max_us=self._max_us,
            mean_us=self.mean_us,
        )


@dataclass(slots=True)
class PipelineMetrics:
    """End-to-end pipeline stage latency histograms."""

    encode: LatencyHistogram = field(default_factory=LatencyHistogram)
    decode: LatencyHistogram = field(default_factory=LatencyHistogram)
    end_to_end: LatencyHistogram = field(default_factory=LatencyHistogram)
