"""Ogg page CRC-32: polynomial 0x04C11DB7, init 0, unreflected, no final XOR (RFC 3533 §6)."""

from __future__ import annotations

_POLY = 0x04C1_1DB7


def _make_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        r = i << 24
        for _ in range(8):
            r = (r << 1 ^ _POLY) & 4294967295 if r & 2147483648 else r << 1 & 4294967295
        table.append(r)
    return tuple(table)


_TABLE: tuple[int, ...] = _make_table()


def update(crc: int, data: bytes | bytearray | memoryview) -> int:
    """Continues an Ogg CRC-32 calculation over ``data``."""
    table = _TABLE
    c = crc & 0xFFFF_FFFF
    for b in data:
        c = ((c << 8) & 0xFFFF_FFFF) ^ table[((c >> 24) ^ b) & 0xFF]
    return c


def checksum(data: bytes | bytearray | memoryview) -> int:
    """Computes the Ogg CRC-32 of ``data`` from initial state 0."""
    return update(0, data)
