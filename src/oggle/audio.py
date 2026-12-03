"""Core audio vocabulary: sample rates, channel layouts, frame durations, PCM conversion."""

from __future__ import annotations

from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

#: Largest Opus packet produced or accepted per frame (libopus recommendation).
MAX_OPUS_PACKET: int = 4000

#: Largest decoded frame per channel at 48 kHz (120 ms).
MAX_FRAME_SAMPLES_48K: int = 5760


class SampleRate(IntEnum):
    """Sample rates natively supported by Opus (each divides 48 kHz exactly)."""

    HZ_8000 = 8_000
    HZ_12000 = 12_000
    HZ_16000 = 16_000
    HZ_24000 = 24_000
    HZ_48000 = 48_000

    @property
    def hz(self) -> int:
        """Rate in Hz."""
        return int(self.value)

    @classmethod
    def from_hz(cls, hz: int) -> SampleRate | None:
        """Parses a rate in Hz; returns ``None`` if unsupported natively by Opus."""
        try:
            return cls(hz)
        except ValueError:
            return None

    @property
    def ticks_48k(self) -> int:
        """Number of 48 kHz ticks per sample at this rate (e.g. 6 for 8 kHz, 1 for 48 kHz)."""
        return 48_000 // self.hz

    def to_48k(self, samples: int) -> int:
        """Converts a sample count at this rate to 48 kHz ticks (exact)."""
        return samples * self.ticks_48k

    def from_48k(self, ticks_48k: int) -> int:
        """Converts 48 kHz ticks to samples at this rate (truncating)."""
        return ticks_48k // self.ticks_48k


class Channels(IntEnum):
    """Channel layout (Ogg Opus mapping family 0: mono or stereo)."""

    MONO = 1
    STEREO = 2

    @property
    def count(self) -> int:
        """Number of channels."""
        return int(self.value)

    @classmethod
    def from_count(cls, n: int) -> Channels | None:
        """Parses a channel count; returns ``None`` if not 1 or 2."""
        try:
            return cls(n)
        except ValueError:
            return None


class FrameDuration(IntEnum):
    """Opus frame duration in milliseconds (pipeline default: 20 ms)."""

    MS_10 = 10
    MS_20 = 20
    MS_40 = 40
    MS_60 = 60

    @property
    def ms(self) -> int:
        """Duration in milliseconds."""
        return int(self.value)

    def samples(self, rate: SampleRate) -> int:
        """Samples per channel in one frame at ``rate``."""
        return (rate.hz * self.ms) // 1000

    @property
    def ticks_48k(self) -> int:
        """Frame length in 48 kHz ticks."""
        return 48 * self.ms


def i16_to_f32(
    src: NDArray[np.int16],
    out: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Converts ``int16`` PCM to ``float32`` in ``[-1.0, 1.0)``.

    Pass a preallocated ``out`` array on the hot path to avoid allocations.
    """
    if out is None:
        out = np.empty(src.shape, dtype=np.float32)
    np.multiply(src, np.float32(1.0 / 32768.0), out=out, casting="unsafe")
    return out


def f32_to_i16(
    src: NDArray[np.float32],
    out: NDArray[np.int16] | None = None,
) -> NDArray[np.int16]:
    """Converts ``float32`` PCM to ``int16`` with rounding, saturation, and NaN → 0."""
    if out is None:
        out = np.empty(src.shape, dtype=np.int16)
    scaled = np.nan_to_num(src, nan=0.0, posinf=1.0, neginf=-1.0) * 32768.0
    np.rint(scaled, out=scaled)
    np.clip(scaled, -32768.0, 32767.0, out=scaled)
    np.copyto(out, scaled, casting="unsafe")
    return out
