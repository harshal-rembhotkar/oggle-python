"""Opus-in-Ogg encapsulation (RFC 7845): OpusHead, OpusTags, and TOC helpers."""

from oggle.opus.head import OpusHead, OpusTags
from oggle.opus.toc import packet_may_have_fec, packet_samples_48k

__all__ = [
    "OpusHead",
    "OpusTags",
    "packet_may_have_fec",
    "packet_samples_48k",
]
