"""Time sources: pure core never reads wall clock; driven by a Clock protocol."""

from __future__ import annotations

from typing import Protocol


class Clock(Protocol):
    """Monotonic microsecond clock."""

    def now_us(self) -> int:
        """Current time in microseconds since an arbitrary epoch (monotonic)."""
        ...


class VirtualClock:
    """Manually advanced clock for deterministic tests and simulations."""

    __slots__ = ("_now_us",)

    def __init__(self, start_us: int = 0) -> None:
        if start_us < 0:
            raise ValueError("start_us must be non-negative")
        self._now_us = start_us

    def now_us(self) -> int:
        """Current virtual timestamp in microseconds."""
        return self._now_us

    def advance_us(self, delta_us: int) -> None:
        """Advances the clock by ``delta_us`` (>= 0)."""
        if delta_us < 0:
            raise ValueError("delta_us must be non-negative")
        self._now_us += delta_us

    def advance_to(self, t_us: int) -> None:
        """Moves the clock to ``t_us``; ignored if ``t_us`` is in the past."""
        if t_us > self._now_us:
            self._now_us = t_us
