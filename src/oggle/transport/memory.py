"""Bidirectional in-memory transport backed by preallocated PacketRings."""

from __future__ import annotations

from oggle.errors import PacketTooLargeError, TransportClosedError, TransportWouldBlockError
from oggle.ring import MAX_SLOT_BYTES, PacketRing, PacketSlot


class MemoryEndpoint:
    """One end of a :class:`MemoryTransport` pair."""

    def __init__(self, tx: PacketRing, rx: PacketRing) -> None:
        self._tx = tx
        self._rx = rx

    def close(self) -> None:
        """Signals EOF to the peer endpoint."""
        self._tx.close()

    def send(self, packet: bytes | bytearray | memoryview) -> int:
        n = len(packet)
        if n > MAX_SLOT_BYTES:
            raise PacketTooLargeError(n, MAX_SLOT_BYTES)
        if self._tx.is_closed:
            raise TransportClosedError("transport closed")

        def _write(slot: PacketSlot) -> None:
            slot.set_payload(packet)

        if not self._tx.try_push_with(_write):
            raise TransportWouldBlockError("memory transport queue full")
        return n

    def recv_into(self, buf: bytearray | memoryview) -> int | None:
        def _copy(slot: PacketSlot) -> int:
            data = slot.payload()
            if len(data) > len(buf):
                raise PacketTooLargeError(len(data), len(buf))
            buf[: len(data)] = data
            return len(data)

        got = self._rx.try_pop_if(_copy)
        if got is not None:
            return got
        if self._rx.is_closed:
            # Re-check once after observing close to prevent TOCTOU loss of final packet.
            got = self._rx.try_pop_if(_copy)
            if got is not None:
                return got
            raise TransportClosedError("transport closed")
        return None


class MemoryTransport:
    """Factory for connected bidirectional :class:`MemoryEndpoint` pairs."""

    @staticmethod
    def pair(capacity: int = 32) -> tuple[MemoryEndpoint, MemoryEndpoint]:
        a_to_b = PacketRing(capacity)
        b_to_a = PacketRing(capacity)
        return MemoryEndpoint(tx=a_to_b, rx=b_to_a), MemoryEndpoint(tx=b_to_a, rx=a_to_b)
