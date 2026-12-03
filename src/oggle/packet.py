"""Compact 16-byte wire framing for raw Opus datagrams (bit-identical to Rust oggle).

Layout (big-endian / network byte order):
  [0..2]  magic b"OG"
  [2]     (version << 4) | (flags & 0x0F)    (version = 1)
  [3]     reserved (0)
  [4..8]  seq (u32)
  [8..16] timestamp_48k (u64)
  [16..]  raw Opus payload
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from oggle.errors import PacketError
from oggle.ring import PacketFlags

WIRE_MAGIC: bytes = b"OG"
WIRE_VERSION: int = 1
WIRE_HEADER_LEN: int = 16

_WIRE_STRUCT = struct.Struct(">2sBBIQ")


@dataclass(frozen=True, slots=True)
class PacketHeader:
    """Decoded 16-byte datagram wire header."""

    seq: int
    timestamp_48k: int
    flags: PacketFlags = field(default_factory=PacketFlags)


def encode_wire_packet_into(
    header: PacketHeader,
    payload: bytes | bytearray | memoryview,
    out: bytearray | memoryview,
) -> int:
    """Encodes ``header`` + ``payload`` into preallocated ``out``; returns total bytes."""
    need = WIRE_HEADER_LEN + len(payload)
    if len(out) < need:
        raise PacketError(f"destination buffer too small (need {need}, got {len(out)})")
    ver_flags = ((WIRE_VERSION & 0x0F) << 4) | (header.flags.bits & 0x0F)
    _WIRE_STRUCT.pack_into(
        out,
        0,
        WIRE_MAGIC,
        ver_flags,
        0,
        header.seq & 0xFFFF_FFFF,
        header.timestamp_48k & 0xFFFF_FFFF_FFFF_FFFF,
    )
    out[WIRE_HEADER_LEN:need] = payload
    return need


def decode_wire_packet(buf: bytes | bytearray | memoryview) -> tuple[PacketHeader, memoryview]:
    """Decodes a wire packet zero-copy, returning ``(header, payload_memoryview)``."""
    view = buf if isinstance(buf, memoryview) else memoryview(buf)
    if len(view) < WIRE_HEADER_LEN:
        raise PacketError(f"wire packet truncated ({len(view)} bytes)")
    magic, ver_flags, _res, seq, ts_48k = _WIRE_STRUCT.unpack_from(view, 0)
    if magic != WIRE_MAGIC:
        raise PacketError("invalid wire packet magic")
    version = ver_flags >> 4
    if version != WIRE_VERSION:
        raise PacketError(f"unsupported wire packet version {version}")
    flags = PacketFlags(ver_flags & 0x0F)
    return PacketHeader(seq=seq, timestamp_48k=ts_48k, flags=flags), view[WIRE_HEADER_LEN:]
