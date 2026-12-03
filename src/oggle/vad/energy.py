"""Adaptive noise-floor RMS + zero-crossing-rate VAD."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class EnergyVadConfig:
    """Configuration for :class:`EnergyVad`."""

    min_rms: float = 150.0
    snr_midpoint_db: float = 8.0
    slope: float = 0.6
    floor_down_alpha: float = 0.15
    floor_up_alpha: float = 0.01


class EnergyVad:
    """Lightweight energy VAD with adaptive background noise floor."""

    def __init__(self, cfg: EnergyVadConfig | None = None) -> None:
        self._cfg = cfg or EnergyVadConfig()
        self._noise_floor_rms = self._cfg.min_rms

    @property
    def noise_floor_rms(self) -> float:
        return self._noise_floor_rms

    def speech_probability(self, frame_16k: NDArray[np.int16]) -> float:
        n = frame_16k.size
        if n == 0:
            return 0.0
        f = frame_16k.astype(np.float64)
        rms = math.sqrt(float(np.dot(f, f)) / float(n))
        signs = frame_16k >= 0
        zcr_rate = float(np.count_nonzero(signs[1:] != signs[:-1])) / float(n) if n > 1 else 0.0

        if rms < self._noise_floor_rms:
            self._noise_floor_rms += self._cfg.floor_down_alpha * (rms - self._noise_floor_rms)
        elif rms < self._noise_floor_rms * 2.5:
            self._noise_floor_rms += self._cfg.floor_up_alpha * (rms - self._noise_floor_rms)
        self._noise_floor_rms = max(self._noise_floor_rms, self._cfg.min_rms)

        if rms < self._cfg.min_rms * 1.2:
            return 0.0

        snr_db = 20.0 * math.log10(rms / self._noise_floor_rms)
        prob = 1.0 / (1.0 + math.exp(-(snr_db - self._cfg.snr_midpoint_db) * self._cfg.slope))
        if not (0.005 <= zcr_rate <= 0.55):
            prob *= 0.25
        return max(0.0, min(1.0, prob))

    def reset(self) -> None:
        self._noise_floor_rms = self._cfg.min_rms
