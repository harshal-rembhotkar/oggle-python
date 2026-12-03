"""Opus packet TOC parsing (RFC 6716 §3.1): packet duration & FEC capability without decoding."""

from __future__ import annotations

from oggle.errors import TocError

_SILK_DURATIONS = (480, 960, 1920, 2880)
_HYBRID_DURATIONS = (480, 960)
_CELT_DURATIONS = (120, 240, 480, 960)


def _frame_samples_48k(config: int) -> int:
    if config <= 11:
        return _SILK_DURATIONS[config & 3]
    if config <= 15:
        return _HYBRID_DURATIONS[config & 1]
    return _CELT_DURATIONS[config & 3]


def packet_may_have_fec(packet: bytes | bytearray | memoryview) -> bool:
    """Returns ``True`` if TOC config is SILK/Hybrid (0..=15), which can carry in-band FEC."""
    if not packet:
        return False
    return (packet[0] >> 3) <= 15


def packet_samples_48k(packet: bytes | bytearray | memoryview) -> int:
    """Total duration of an Opus packet in 48 kHz samples from its TOC byte(s)."""
    if len(packet) == 0:
        raise TocError("empty packet")
    toc = packet[0]
    per_frame = _frame_samples_48k(toc >> 3)
    code = toc & 3
    if code == 0:
        frames = 1
    elif code in (1, 2):
        frames = 2
    else:
        if len(packet) < 2:
            raise TocError("malformed frame count")
        frames = packet[1] & 0x3F
        if frames == 0:
            raise TocError("malformed frame count")
    total = per_frame * frames
    if total > 5760:
        raise TocError("packet exceeds 120 ms")
    return total
