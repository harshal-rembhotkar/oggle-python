"""RFC 3533 Ogg container: CRC-32, zero-copy page parser, push-based Demuxer, Muxer."""

from oggle.ogg.crc import checksum, update
from oggle.ogg.demux import DemuxConfig, Demuxer, DemuxStats, Packet
from oggle.ogg.mux import Muxer, PagePolicy
from oggle.ogg.page import (
    CAPTURE,
    GRANULE_NONE,
    HEADER_LEN,
    MAX_BODY_LEN,
    MAX_PAGE_LEN,
    MAX_SEGMENTS,
    NeedMore,
    Page,
    PageFlags,
    PageHeader,
    PageParse,
    Skip,
    parse_page,
)

__all__ = [
    "CAPTURE",
    "GRANULE_NONE",
    "HEADER_LEN",
    "MAX_BODY_LEN",
    "MAX_PAGE_LEN",
    "MAX_SEGMENTS",
    "DemuxConfig",
    "DemuxStats",
    "Demuxer",
    "Muxer",
    "NeedMore",
    "Packet",
    "Page",
    "PageFlags",
    "PageHeader",
    "PageParse",
    "PagePolicy",
    "Skip",
    "checksum",
    "parse_page",
    "update",
]
