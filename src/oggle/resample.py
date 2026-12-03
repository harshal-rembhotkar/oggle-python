"""Rational polyphase Kaiser-windowed sinc resampler (zero phase offset, ADR-003).

Supports any integer rate pair (8/12/16/24/44.1/48 kHz). Filter taps and history are
preallocated at construction; ``process`` and ``flush`` write into caller-provided NumPy
arrays without growing internal buffers.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

_ZERO_CROSSINGS = 32
_KAISER_BETA = 8.0
_ROLLOFF = 0.90


def _bessel_i0(x: float) -> float:
    total = 1.0
    term = 1.0
    q = x * x / 4.0
    for k in range(1, 64):
        term *= q / float(k * k)
        total += term
        if term < total * 1e-17:
            break
    return total


def _design(up_l: int, down_m: int) -> tuple[int, NDArray[np.float32], int]:
    """Builds the reversed polyphase filter bank ``(k, taps[L, k], discard)``.

    Chooses ``center = discard * M`` so the group delay is an exact integer number of
    output samples (zero phase offset).
    """
    up = max(up_l, down_m)
    discard = (_ZERO_CROSSINGS * up + down_m - 1) // down_m
    center = discard * down_m
    n_proto = 2 * center + 1
    k = (n_proto + up_l - 1) // up_l
    n = k * up_l
    fc = _ROLLOFF * 0.5 / float(up)
    center_f = float(center)
    i0b = _bessel_i0(_KAISER_BETA)

    proto = np.zeros(n, dtype=np.float64)
    for r in range(n_proto):
        t = float(r) - center_f
        x = 2.0 * fc * t
        sinc = 1.0 if abs(x) < 1e-12 else math.sin(math.pi * x) / (math.pi * x)
        ratio = t / center_f
        w = _bessel_i0(_KAISER_BETA * math.sqrt(max(0.0, 1.0 - ratio * ratio))) / i0b
        proto[r] = 2.0 * fc * sinc * w

    taps = np.zeros((up_l, k), dtype=np.float32)
    for p in range(up_l):
        phase_taps = proto[p::up_l]
        s = float(phase_taps.sum())
        norm = 1.0 / s if abs(s) > 1e-12 else 0.0
        # Reverse so taps align chronologically with history [oldest .. newest].
        taps[p, :] = (phase_taps[::-1] * norm).astype(np.float32)
    return k, taps, discard


class Resampler:
    """Streaming multichannel rational polyphase resampler for interleaved ``float32``."""

    def __init__(self, from_hz: int, to_hz: int, channels: int = 1) -> None:
        if from_hz <= 0 or to_hz <= 0 or channels <= 0:
            raise ValueError("rates and channels must be > 0")
        self._from_hz = from_hz
        self._to_hz = to_hz
        self._channels = channels
        g = math.gcd(from_hz, to_hz)
        self._l = to_hz // g
        self._m = from_hz // g
        if self._l == self._m:
            self._k = 1
            self._taps = np.ones((1, 1), dtype=np.float32)
            self._discard = 0
        else:
            self._k, self._taps, self._discard = _design(self._l, self._m)

        # Doubled ring history of shape (channels, 2*k) for contiguous dot windows.
        self._hist = np.zeros((channels, 2 * self._k), dtype=np.float32)
        self._hist_pos = 0
        self._next_t = 0
        self._in_count = 0
        self._real_in = 0
        self._out_count = 0
        self._emitted = 0

    @property
    def from_hz(self) -> int:
        return self._from_hz

    @property
    def to_hz(self) -> int:
        return self._to_hz

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def max_out_per_in(self) -> int:
        """Maximum output frames produced per input frame."""
        return (self._l + self._m - 1) // self._m

    def output_len(self, n_in: int) -> int:
        """Total output frames produced by ``n_in`` input frames after :meth:`flush`."""
        return (n_in * self._l + self._m - 1) // self._m

    def reset(self) -> None:
        """Resets history and counters while keeping the designed filter bank."""
        self._hist.fill(0.0)
        self._hist_pos = 0
        self._next_t = 0
        self._in_count = 0
        self._real_in = 0
        self._out_count = 0
        self._emitted = 0

    def process(
        self,
        src: NDArray[np.float32],
        dst: NDArray[np.float32],
    ) -> tuple[int, int]:
        """Resamples interleaved ``src`` into ``dst``.

        Returns ``(input_frames_consumed, output_frames_written)``.
        """
        ch = self._channels
        in_frames = src.size // ch
        out_frames = dst.size // ch
        per_in = self.max_out_per_in

        # Fast identity path.
        if self._l == self._m:
            n = min(in_frames, out_frames)
            if n > 0:
                dst[: n * ch] = src[: n * ch]
                self._real_in += n
                self._in_count += n
                self._emitted += n
                self._out_count += n
                self._next_t += n
            return n, n

        ci = 0
        co = 0
        k = self._k
        taps_all = self._taps
        hist = self._hist
        l_up = self._l
        m_dn = self._m
        discard = self._discard

        while ci < in_frames and out_frames - co >= per_in:
            # Push one frame into doubled ring history.
            pos = self._hist_pos
            if ch == 1:
                s0 = src[ci]
                hist[0, pos] = s0
                hist[0, pos + k] = s0
            else:
                base_in = ci * ch
                for c in range(ch):
                    sc = src[base_in + c]
                    hist[c, pos] = sc
                    hist[c, pos + k] = sc
            pos += 1
            if pos == k:
                pos = 0
            self._hist_pos = pos
            self._in_count += 1
            self._real_in += 1
            ci += 1

            target = (self._real_in * l_up + m_dn - 1) // m_dn
            limit_t = self._in_count * l_up
            while self._next_t < limit_t and self._emitted < target:
                phase = self._next_t % l_up
                self._next_t += m_dn
                self._out_count += 1
                if self._out_count <= discard:
                    continue
                taps = taps_all[phase]
                if ch == 1:
                    dst[co] = np.dot(taps, hist[0, pos : pos + k])
                else:
                    base_out = co * ch
                    for c in range(ch):
                        dst[base_out + c] = np.dot(taps, hist[c, pos : pos + k])
                co += 1
                self._emitted += 1

        return ci, co

    def flush(self, dst: NDArray[np.float32]) -> int:
        """Drains filter tail by feeding zeros until total emitted == ``output_len(real_in)``."""
        if self._l == self._m:
            return 0
        ch = self._channels
        out_frames = dst.size // ch
        per_in = self.max_out_per_in
        l_up = self._l
        m_dn = self._m
        target = (self._real_in * l_up + m_dn - 1) // m_dn
        co = 0
        k = self._k
        taps_all = self._taps
        hist = self._hist
        discard = self._discard

        while self._emitted < target and out_frames - co >= per_in:
            pos = self._hist_pos
            hist[:, pos] = 0.0
            hist[:, pos + k] = 0.0
            pos += 1
            if pos == k:
                pos = 0
            self._hist_pos = pos
            self._in_count += 1

            limit_t = self._in_count * l_up
            while self._next_t < limit_t and self._emitted < target:
                phase = self._next_t % l_up
                self._next_t += m_dn
                self._out_count += 1
                if self._out_count <= discard:
                    continue
                taps = taps_all[phase]
                if ch == 1:
                    dst[co] = np.dot(taps, hist[0, pos : pos + k])
                else:
                    base_out = co * ch
                    for c in range(ch):
                        dst[base_out + c] = np.dot(taps, hist[c, pos : pos + k])
                co += 1
                self._emitted += 1
        return co
