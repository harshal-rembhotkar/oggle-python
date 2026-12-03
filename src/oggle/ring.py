"""Preallocated ring buffers for PCM samples and fixed-size PacketSlots.

Designed for real-time audio pipelines: all buffers are allocated once at construction
(power-of-two capacity), supporting zero-growth push/pop and in-place slot callbacks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from oggle.audio import MAX_OPUS_PACKET

#: Maximum payload bytes in a fixed-size PacketSlot (Opus frame + wire framing header).
MAX_SLOT_BYTES: int = MAX_OPUS_PACKET + 32

_R = TypeVar("_R")


class PacketFlags:
    """Bitflags carried on a streamed packet."""

    EOS: int = 0x01
    DTX: int = 0x02
    FEC: int = 0x04

    __slots__ = ("bits",)

    def __init__(self, bits: int = 0) -> None:
        self.bits = bits & 0xFF

    @property
    def eos(self) -> bool:
        return (self.bits & self.EOS) != 0

    @property
    def dtx(self) -> bool:
        return (self.bits & self.DTX) != 0

    @property
    def fec(self) -> bool:
        return (self.bits & self.FEC) != 0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PacketFlags):
            return self.bits == other.bits
        return NotImplemented

    def __repr__(self) -> str:
        return f"PacketFlags(0x{self.bits:02x})"


@dataclass(slots=True)
class PacketSlot:
    """Fixed-size preallocated slot for passing encoded packets without reallocating."""

    seq: int = 0
    timestamp_48k: int = 0
    time_us: int = 0
    flags: PacketFlags = field(default_factory=PacketFlags)
    length: int = 0
    data: bytearray = field(default_factory=lambda: bytearray(MAX_SLOT_BYTES))
    _view: memoryview = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._view = memoryview(self.data)

    def payload(self) -> memoryview:
        """Zero-copy ``memoryview`` of the valid payload bytes."""
        return self._view[: self.length]

    def set_payload(self, src: bytes | bytearray | memoryview) -> bool:
        """Copies ``src`` into the preallocated slot; returns ``False`` if oversized."""
        n = len(src)
        if n > MAX_SLOT_BYTES:
            return False
        self.data[:n] = src
        self.length = n
        return True


def _next_pow2(n: int) -> int:
    v = max(2, n)
    return 1 << (v - 1).bit_length()


class SampleRing:
    """Preallocated power-of-two circular buffer for ``int16`` PCM samples."""

    def __init__(self, min_capacity: int) -> None:
        cap = _next_pow2(min_capacity)
        self._buf: NDArray[np.int16] = np.zeros(cap, dtype=np.int16)
        self._cap = cap
        self._mask = cap - 1
        self._read = 0
        self._write = 0

    @property
    def capacity(self) -> int:
        return self._cap

    def __len__(self) -> int:
        return self._write - self._read

    @property
    def free(self) -> int:
        return self._cap - (self._write - self._read)

    @property
    def is_empty(self) -> bool:
        return self._write == self._read

    def reset(self) -> None:
        self._read = 0
        self._write = 0

    def push_slice(self, src: NDArray[np.int16]) -> int:
        """Copies as many samples from ``src`` as fit; returns count pushed."""
        avail = self._cap - (self._write - self._read)
        n = min(src.size, avail)
        if n == 0:
            return 0
        pos = self._write & self._mask
        first = min(n, self._cap - pos)
        self._buf[pos : pos + first] = src[:first]
        rem = n - first
        if rem > 0:
            self._buf[:rem] = src[first:n]
        self._write += n
        return n

    def pop_slice(self, dst: NDArray[np.int16]) -> int:
        """Copies up to ``dst.size`` ready samples into ``dst``; returns count popped."""
        avail = self._write - self._read
        n = min(dst.size, avail)
        if n == 0:
            return 0
        pos = self._read & self._mask
        first = min(n, self._cap - pos)
        dst[:first] = self._buf[pos : pos + first]
        rem = n - first
        if rem > 0:
            dst[first:n] = self._buf[:rem]
        self._read += n
        return n


class PacketRing:
    """Preallocated power-of-two ring of fixed-size :class:`PacketSlot` instances.

    Supports in-place mutation via :meth:`try_push_with` and conditional pop via
    :meth:`try_pop_if` (only advances ``read`` when the callback succeeds).
    """

    def __init__(self, min_capacity: int) -> None:
        cap = _next_pow2(min_capacity)
        self._slots: list[PacketSlot] = [PacketSlot() for _ in range(cap)]
        self._cap = cap
        self._mask = cap - 1
        self._read = 0
        self._write = 0
        self._closed = False

    @property
    def capacity(self) -> int:
        return self._cap

    def __len__(self) -> int:
        return self._write - self._read

    @property
    def free(self) -> int:
        return self._cap - (self._write - self._read)

    @property
    def is_empty(self) -> bool:
        return self._write == self._read

    @property
    def is_closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Marks the producer side as closed (buffered slots remain drainable)."""
        self._closed = True

    def try_push_with(self, writer: Callable[[PacketSlot], None]) -> bool:
        """Populates the next free slot in-place; returns ``False`` if full."""
        if (self._write - self._read) >= self._cap:
            return False
        slot = self._slots[self._write & self._mask]
        writer(slot)
        self._write += 1
        return True

    def try_pop_with(self, reader: Callable[[PacketSlot], _R]) -> _R | None:
        """Reads the next ready slot in-place and advances ``read``; ``None`` if empty."""
        if self._write == self._read:
            return None
        slot = self._slots[self._read & self._mask]
        res = reader(slot)
        self._read += 1
        return res

    def try_pop_if(self, reader: Callable[[PacketSlot], _R]) -> _R | None:
        """Like :meth:`try_pop_with`, but leaves the slot intact if ``reader`` raises."""
        if self._write == self._read:
            return None
        slot = self._slots[self._read & self._mask]
        res = reader(slot)
        self._read += 1
        return res
