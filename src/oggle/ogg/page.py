"""Zero-copy RFC 3533 Ogg page parser with resynchronization and page serializer."""

from __future__ import annotations

import struct
from dataclasses import dataclass

from oggle.ogg import crc

CAPTURE: bytes = b"OggS"
HEADER_LEN: int = 27
MAX_SEGMENTS: int = 255
MAX_BODY_LEN: int = 255 * 255
MAX_PAGE_LEN: int = HEADER_LEN + MAX_SEGMENTS + MAX_BODY_LEN
GRANULE_NONE: int = (1 << 64) - 1

_CRC_OFFSET: int = 22
_ZERO_CRC: bytes = b"\x00\x00\x00\x00"
_HDR_STRUCT = struct.Struct("<4sBBqIIIB")
_HDR_UNPACK = struct.Struct("<BQIIIB")  # flags, granule (u64), serial, seq, crc, nsegs


class PageFlags:
    """Bitflag constants and helpers for Ogg page headers."""

    CONTINUED: int = 0x01
    BOS: int = 0x02
    EOS: int = 0x04

    __slots__ = ("bits",)

    def __init__(self, bits: int = 0) -> None:
        self.bits = bits & 0xFF

    @property
    def continued(self) -> bool:
        return (self.bits & self.CONTINUED) != 0

    @property
    def bos(self) -> bool:
        return (self.bits & self.BOS) != 0

    @property
    def eos(self) -> bool:
        return (self.bits & self.EOS) != 0

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PageFlags):
            return self.bits == other.bits
        return NotImplemented

    def __repr__(self) -> str:
        return f"PageFlags(0x{self.bits:02x})"


@dataclass(frozen=True, slots=True)
class PageHeader:
    """Decoded fixed 27-byte Ogg page header (CRC already verified)."""

    flags: PageFlags
    granule: int
    serial: int
    sequence: int
    crc: int


@dataclass(frozen=True, slots=True)
class Page:
    """Zero-copy CRC-verified Ogg page backed by ``memoryview`` slices."""

    header: PageHeader
    segment_table: memoryview
    body: memoryview
    total_len: int


@dataclass(frozen=True, slots=True)
class NeedMore:
    """Buffer starts with a plausible page prefix; more bytes are required."""


@dataclass(frozen=True, slots=True)
class Skip:
    """First ``count`` bytes cannot begin a valid page; discard and retry."""

    count: int


PageParse = Page | NeedMore | Skip


def _next_sync(view: memoryview, start: int) -> int:
    n = len(view)
    i = start
    while i < n:
        if view[i] == 0x4F:  # ord('O')
            rem = min(4, n - i)
            if view[i : i + rem] == CAPTURE[:rem]:
                return i
        i += 1
    return n


def parse_page(buf: bytes | bytearray | memoryview) -> PageParse:
    """Parses one Ogg page at offset 0 of ``buf`` without copying.

    Never raises on untrusted input: returns ``Page``, ``NeedMore``, or ``Skip(n)``.
    """
    view = buf if isinstance(buf, memoryview) else memoryview(buf)
    n = len(view)
    if n < 4:
        if view == CAPTURE[:n]:
            return NeedMore()
        return Skip(_next_sync(view, 1))
    if view[:4] != CAPTURE:
        return Skip(_next_sync(view, 1))
    if n < HEADER_LEN:
        return NeedMore()
    if view[4] != 0:
        return Skip(_next_sync(view, 1))

    flags_b, granule, serial, sequence, stored_crc, nsegs = _HDR_UNPACK.unpack_from(view, 5)
    table_end = HEADER_LEN + nsegs
    if n < table_end:
        return NeedMore()
    seg_table = view[HEADER_LEN:table_end]
    body_len = sum(seg_table)
    total = table_end + body_len
    if n < total:
        return NeedMore()

    c = crc.update(0, view[:_CRC_OFFSET])
    c = crc.update(c, _ZERO_CRC)
    c = crc.update(c, view[_CRC_OFFSET + 4 : total])
    if c != stored_crc:
        return Skip(_next_sync(view, 1))

    header = PageHeader(
        flags=PageFlags(flags_b),
        granule=granule,
        serial=serial,
        sequence=sequence,
        crc=stored_crc,
    )
    return Page(
        header=header,
        segment_table=seg_table,
        body=view[table_end:total],
        total_len=total,
    )


def write_page_into(
    out: bytearray,
    flags: int,
    granule: int,
    serial: int,
    sequence: int,
    segment_table: bytes | bytearray | memoryview,
    body: bytes | bytearray | memoryview,
) -> int:
    """Serializes one Ogg page into preallocated ``out`` (length >= ``MAX_PAGE_LEN``).

    Returns the exact page byte length written into ``out[:total]``. Zero reallocations.
    """
    nsegs = len(segment_table)
    body_len = len(body)
    table_end = HEADER_LEN + nsegs
    total = table_end + body_len

    struct.pack_into(
        "<4sBBQIIIB",
        out,
        0,
        CAPTURE,
        0,
        flags & 0xFF,
        granule & GRANULE_NONE,
        serial & 0xFFFF_FFFF,
        sequence & 0xFFFF_FFFF,
        0,
        nsegs,
    )
    out[HEADER_LEN:table_end] = segment_table
    out[table_end:total] = body
    c = crc.checksum(memoryview(out)[:total])
    struct.pack_into("<I", out, _CRC_OFFSET, c)
    return total
