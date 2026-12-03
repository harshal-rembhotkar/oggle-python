"""WebRTC-style 6-band RBJ biquad bandpass Voice Activity Detector (zero blind spots)."""

from __future__ import annotations

import math
from enum import Enum

import numpy as np
from numpy.typing import NDArray

_BANDS: tuple[tuple[float, float], ...] = (
    (165.0, 1.0),  # ~80..250 Hz
    (375.0, 1.5),  # ~250..500 Hz
    (750.0, 1.5),  # ~500..1000 Hz
    (1500.0, 1.5),  # ~1000..2000 Hz
    (2500.0, 2.5),  # ~2000..3000 Hz
    (3500.0, 3.5),  # ~3000..4000 Hz
)
_BAND_WEIGHTS: tuple[float, ...] = (0.16, 0.24, 0.24, 0.18, 0.12, 0.06)
_NUM_BANDS = len(_BANDS)


class VadMode(Enum):
    """Operating aggressiveness mode (mirrors WebRTC VAD modes 0..=3)."""

    QUALITY = 0
    LOW_BITRATE = 1
    AGGRESSIVE = 2
    VERY_AGGRESSIVE = 3

    @property
    def snr_midpoint_db(self) -> float:
        return (6.0, 9.0, 12.5, 16.0)[self.value]

    @property
    def min_rms(self) -> float:
        return (100.0, 150.0, 220.0, 320.0)[self.value]


class _Biquad:
    """Direct Form II Transposed 2nd-order bandpass filter (0 dB peak gain)."""

    __slots__ = ("a1", "a2", "b0", "b2", "z1", "z2")

    def __init__(self, sample_rate: float, center_hz: float, q: float) -> None:
        w0 = 2.0 * math.pi * center_hz / sample_rate
        alpha = math.sin(w0) / (2.0 * q)
        a0 = 1.0 + alpha
        self.b0 = alpha / a0
        self.b2 = -alpha / a0
        self.a1 = (-2.0 * math.cos(w0)) / a0
        self.a2 = (1.0 - alpha) / a0
        self.z1 = 0.0
        self.z2 = 0.0

    def band_energy(self, samples: list[float]) -> float:
        b0 = self.b0
        b2 = self.b2
        a1 = self.a1
        a2 = self.a2
        z1 = self.z1
        z2 = self.z2
        acc = 0.0
        for x in samples:
            y = b0 * x + z1
            z1 = -a1 * y + z2
            z2 = b2 * x - a2 * y
            acc += y * y
        self.z1 = z1
        self.z2 = z2
        return acc

    def reset(self) -> None:
        self.z1 = 0.0
        self.z2 = 0.0


class SpectralVad:
    """Multi-band spectral VAD spanning 80-4000 Hz with adaptive per-band noise floors."""

    def __init__(self, mode: VadMode = VadMode.LOW_BITRATE) -> None:
        self._mode = mode
        self._filters = [_Biquad(16_000.0, hz, q) for hz, q in _BANDS]
        floor_min = mode.min_rms * mode.min_rms * 0.05
        self._band_noise = [floor_min] * _NUM_BANDS

    @property
    def mode(self) -> VadMode:
        return self._mode

    def speech_probability(self, frame_16k: NDArray[np.int16]) -> float:
        n = frame_16k.size
        if n == 0:
            return 0.0
        inv_n = 1.0 / float(n)
        f_arr = frame_16k.astype(np.float64)
        rms = math.sqrt(float(np.dot(f_arr, f_arr)) * inv_n)
        samples: list[float] = f_arr.tolist()

        floor_min = self._mode.min_rms * self._mode.min_rms * 0.05
        band_power = [0.0] * _NUM_BANDS
        for b, filt in enumerate(self._filters):
            p = filt.band_energy(samples) * inv_n
            band_power[b] = p
            nf = self._band_noise[b]
            if p < nf:
                nf += 0.15 * (p - nf)
            elif p < nf * 3.0:
                nf += 0.01 * (p - nf)
            self._band_noise[b] = max(nf, floor_min)

        if rms < self._mode.min_rms:
            return 0.0

        weighted_snr_db = 0.0
        max_band_db = -10.0
        for b in range(_NUM_BANDS):
            snr_db = max(
                -10.0,
                min(35.0, 10.0 * math.log10((band_power[b] + 1.0) / (self._band_noise[b] + 1.0))),
            )
            weighted_snr_db += _BAND_WEIGHTS[b] * snr_db
            if snr_db > max_band_db:
                max_band_db = snr_db

        score_db = 0.55 * weighted_snr_db + 0.45 * max_band_db
        mid = self._mode.snr_midpoint_db
        return max(0.0, min(1.0, 1.0 / (1.0 + math.exp(-(score_db - mid) * 0.45))))

    def reset(self) -> None:
        for filt in self._filters:
            filt.reset()
        floor_min = self._mode.min_rms * self._mode.min_rms * 0.05
        self._band_noise = [floor_min] * _NUM_BANDS
