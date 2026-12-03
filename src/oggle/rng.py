"""Seeded, dependency-free SplitMix64 PRNG (bit-identical to Rust oggle's SimRng)."""

from __future__ import annotations

_MASK64 = (1 << 64) - 1
_INV_2_53 = 1.0 / float(1 << 53)


class SimRng:
    """SplitMix64 pseudo-random generator for replayable network/fuzz scenarios."""

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        self._state = seed & _MASK64

    def next_u64(self) -> int:
        """Next 64 random bits."""
        self._state = (self._state + 0x9E37_79B9_7F4A_7C15) & _MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def next_f64(self) -> float:
        """Uniform float in ``[0.0, 1.0)``."""
        return float(self.next_u64() >> 11) * _INV_2_53

    def range(self, lo: int, hi: int) -> int:
        """Uniform integer in ``[lo, hi)``. Returns ``lo`` if range is empty."""
        if hi <= lo:
            return lo
        span = hi - lo
        return lo + ((self.next_u64() * span) >> 64)

    def chance(self, p: float) -> bool:
        """Returns ``True`` with probability ``p``."""
        return self.next_f64() < p

    def fill_bytes(self, buf: bytearray | memoryview) -> None:
        """Fills ``buf`` with random bytes in-place."""
        n = len(buf)
        i = 0
        while i < n:
            word = self.next_u64().to_bytes(8, "little")
            take = min(8, n - i)
            buf[i : i + take] = word[:take]
            i += take
