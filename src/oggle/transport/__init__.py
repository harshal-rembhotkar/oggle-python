"""Pluggable datagram packet transports for oggle-python."""

from __future__ import annotations

from typing import Protocol

from oggle.transport.file import FilePacketReader, FilePacketWriter, FileTransport
from oggle.transport.memory import MemoryEndpoint, MemoryTransport
from oggle.transport.udp import UdpTransport
from oggle.transport.ws import WsTransport, ws_accept_key


class Transport(Protocol):
    """Non-allocating datagram transport protocol."""

    def send(self, packet: bytes | bytearray | memoryview) -> int:
        """Sends one packet; returns byte count sent."""
        ...

    def recv_into(self, buf: bytearray | memoryview) -> int | None:
        """Polls for the next packet into ``buf``.

        Returns:
            ``int``: packet byte length written into ``buf[:n]``.
            ``None``: no packet currently available (would block).
        Raises:
            ``TransportClosedError``: peer closed or stream reached EOF.
            ``PacketTooLargeError``: packet exceeds ``len(buf)``.
        """
        ...


__all__ = [
    "FilePacketReader",
    "FilePacketWriter",
    "FileTransport",
    "MemoryEndpoint",
    "MemoryTransport",
    "Transport",
    "UdpTransport",
    "WsTransport",
    "ws_accept_key",
]
