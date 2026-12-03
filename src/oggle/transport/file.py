"""Length-prefixed timestamped packet log transport (format bit-identical to Rust oggle).

Format:
  - 8-byte header: ``b"OGPL\\x01\\x00\\x00\\x00"``
  - Repeated records: ``[len: u32 LE][timestamp_us: u64 LE][payload: len bytes]``
"""

from __future__ import annotations

import struct
from typing import BinaryIO

from oggle.errors import PacketTooLargeError, TransportClosedError, TransportError
from oggle.ring import MAX_SLOT_BYTES

_LOG_HEADER = b"OGPL\x01\x00\x00\x00"
_REC_STRUCT = struct.Struct("<IQ")


class FilePacketWriter:
    """Writes timestamped packets to a binary stream."""

    def __init__(self, sink: BinaryIO) -> None:
        self._sink = sink
        self._header_written = False

    def write_header(self) -> None:
        if not self._header_written:
            self._sink.write(_LOG_HEADER)
            self._header_written = True

    def write_packet(self, timestamp_us: int, packet: bytes | bytearray | memoryview) -> int:
        n = len(packet)
        if n > MAX_SLOT_BYTES:
            raise PacketTooLargeError(n, MAX_SLOT_BYTES)
        self.write_header()
        self._sink.write(_REC_STRUCT.pack(n, timestamp_us))
        self._sink.write(packet)
        return n

    def flush(self) -> None:
        self.write_header()
        self._sink.flush()


class FilePacketReader:
    """Reads timestamped packets from a binary stream, keeping record alignment on errors."""

    def __init__(self, source: BinaryIO) -> None:
        self._source = source
        self._header_checked = False

    def _ensure_header(self) -> None:
        if self._header_checked:
            return
        hdr = _read_exact(self._source, 8)
        if len(hdr) < 8:
            raise TransportError("truncated packet log header")
        if hdr != _LOG_HEADER:
            raise TransportError("invalid packet log magic or version")
        self._header_checked = True

    def read_packet_into(self, buf: bytearray | memoryview) -> tuple[int, int] | None:
        """Reads next ``(timestamp_us, length)`` into ``buf``, or ``None`` at clean EOF."""
        self._ensure_header()
        rec = _read_exact(self._source, 12)
        if len(rec) == 0:
            return None
        if len(rec) < 12:
            raise TransportError("truncated packet record header")
        length, ts_us = _REC_STRUCT.unpack(rec)
        if length > MAX_SLOT_BYTES:
            raise PacketTooLargeError(length, MAX_SLOT_BYTES)
        if length > len(buf):
            # Drain oversized payload so subsequent reads stay synchronized on record boundaries.
            skipped = _read_exact(self._source, length)
            if len(skipped) < length:
                raise TransportError("truncated packet payload")
            raise PacketTooLargeError(length, len(buf))
        payload = _read_exact(self._source, length)
        if len(payload) < length:
            raise TransportError("truncated packet payload")
        buf[:length] = payload
        return ts_us, length


class FileTransport:
    """Combines :class:`FilePacketReader` and :class:`FilePacketWriter` as a Transport."""

    def __init__(self, source: BinaryIO, sink: BinaryIO) -> None:
        self.reader = FilePacketReader(source)
        self.writer = FilePacketWriter(sink)

    def send(self, packet: bytes | bytearray | memoryview) -> int:
        return self.writer.write_packet(0, packet)

    def recv_into(self, buf: bytearray | memoryview) -> int | None:
        res = self.reader.read_packet_into(buf)
        if res is None:
            raise TransportClosedError("packet log reached EOF")
        _, length = res
        return length


def _read_exact(source: BinaryIO, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        data = source.read(remaining)
        if not data:
            break
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)
