"""Protocol-based Voice Activity Detection (VAD) with hysteresis, hangover, and pre-roll."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class Vad(Protocol):
    """Hot-path Voice Activity Detector protocol.

    Future ML backends (e.g. Silero via ONNX Runtime) implement this exact protocol.
    """

    def speech_probability(self, frame_16k: NDArray[np.int16]) -> float:
        """Evaluates one mono 16 kHz frame (standard: 20 ms = 320 samples) -> ``[0.0, 1.0]``."""
        ...

    def reset(self) -> None:
        """Resets internal adaptive detector state."""
        ...


@dataclass(slots=True)
class VadGateConfig:
    """Configuration for :class:`VadGate`."""

    speech_threshold: float = 0.5
    release_threshold: float = 0.35
    min_speech_frames: int = 2
    hangover_frames: int = 15  # 300 ms at 20 ms/frame
    pre_roll_frames: int = 10  # 200 ms at 20 ms/frame
    frame_samples: int = 320


class VadState(Enum):
    """Gate decision state after evaluating a frame."""

    SILENCE = "silence"
    SPEECH_START = "speech_start"
    SPEECH = "speech"
    HANGOVER = "hangover"
    SPEECH_END = "speech_end"

    @property
    def is_active(self) -> bool:
        return self in (VadState.SPEECH_START, VadState.SPEECH, VadState.HANGOVER)


@dataclass(frozen=True, slots=True)
class VadFrame:
    """Per-frame output of :meth:`VadGate.process`."""

    probability: float
    state: VadState


class VadGate:
    """Wraps any :class:`Vad` with onset confirmation, hysteresis, hangover, and a fixed
    preallocated pre-roll ring buffer.
    """

    def __init__(self, vad: Vad, cfg: VadGateConfig | None = None) -> None:
        c = cfg or VadGateConfig()
        frame_samples = max(1, c.frame_samples)
        min_speech = max(1, c.min_speech_frames)
        # Hold pre_roll + pending onset frames (min_speech - 1).
        ring_cap = c.pre_roll_frames + (min_speech - 1)
        self._vad = vad
        self._cfg = VadGateConfig(
            speech_threshold=c.speech_threshold,
            release_threshold=c.release_threshold,
            min_speech_frames=min_speech,
            hangover_frames=c.hangover_frames,
            pre_roll_frames=c.pre_roll_frames,
            frame_samples=frame_samples,
        )
        self._active = False
        self._onset_count = 0
        self._hangover_left = 0
        self._ring_cap = ring_cap
        self._ring: NDArray[np.int16] = np.zeros((max(1, ring_cap), frame_samples), dtype=np.int16)
        self._ring_head = 0
        self._ring_len = 0

    @property
    def vad(self) -> Vad:
        return self._vad

    @property
    def config(self) -> VadGateConfig:
        return self._cfg

    @property
    def pre_roll_len(self) -> int:
        return self._ring_len

    @property
    def is_speech(self) -> bool:
        """Whether the gate is currently latched in active speech (or hangover)."""
        return self._active

    def reset(self) -> None:
        self._vad.reset()
        self._active = False
        self._onset_count = 0
        self._hangover_left = 0
        self._ring_head = 0
        self._ring_len = 0

    def process(self, frame_16k: NDArray[np.int16]) -> VadFrame:
        """Evaluates one 16 kHz mono frame with zero buffer allocations."""
        prob = max(0.0, min(1.0, self._vad.speech_probability(frame_16k)))
        if not self._active:
            if prob >= self._cfg.speech_threshold:
                self._onset_count += 1
                if self._onset_count >= self._cfg.min_speech_frames:
                    self._active = True
                    self._hangover_left = self._cfg.hangover_frames
                    self._onset_count = 0
                    state = VadState.SPEECH_START
                else:
                    self._push_pre_roll(frame_16k)
                    state = VadState.SILENCE
            else:
                self._onset_count = 0
                self._push_pre_roll(frame_16k)
                state = VadState.SILENCE
        elif prob >= self._cfg.release_threshold:
            self._hangover_left = self._cfg.hangover_frames
            state = VadState.SPEECH
        elif self._hangover_left > 0:
            self._hangover_left -= 1
            state = VadState.HANGOVER
        else:
            self._active = False
            self._ring_len = 0
            self._ring_head = 0
            self._push_pre_roll(frame_16k)
            state = VadState.SPEECH_END

        return VadFrame(probability=prob, state=state)

    def drain_pre_roll(self, on_frame: Callable[[NDArray[np.int16]], None]) -> int:
        """Drains buffered pre-roll frames in chronological order without allocating."""
        if self._ring_cap == 0 or self._ring_len == 0:
            return 0
        count = self._ring_len
        oldest = (self._ring_head + self._ring_cap - count) % self._ring_cap
        for i in range(count):
            slot = (oldest + i) % self._ring_cap
            on_frame(self._ring[slot])
        self._ring_len = 0
        self._ring_head = 0
        return count

    def _push_pre_roll(self, frame: NDArray[np.int16]) -> None:
        if self._ring_cap == 0:
            return
        fs = self._cfg.frame_samples
        n = min(frame.size, fs)
        row = self._ring[self._ring_head]
        row[:n] = frame[:n]
        if n < fs:
            row[n:] = 0
        self._ring_head = (self._ring_head + 1) % self._ring_cap
        if self._ring_len < self._ring_cap:
            self._ring_len += 1


from oggle.vad.energy import EnergyVad, EnergyVadConfig  # noqa: E402
from oggle.vad.spectral import SpectralVad, VadMode  # noqa: E402

__all__ = [
    "EnergyVad",
    "EnergyVadConfig",
    "SpectralVad",
    "Vad",
    "VadFrame",
    "VadGate",
    "VadGateConfig",
    "VadMode",
    "VadState",
]
