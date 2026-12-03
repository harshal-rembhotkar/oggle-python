"""Typed exception hierarchy for oggle-python."""

from __future__ import annotations


class OggleError(Exception):
    """Base exception for all oggle errors."""


class OggError(OggleError):
    """Error raised by the Ogg muxer/demuxer."""


class OpusHeadError(OggleError):
    """Error parsing or validating OpusHead / OpusTags."""


class TocError(OggleError):
    """Error parsing an Opus packet TOC byte."""


class CodecError(OggleError):
    """Error raised by the Opus encoder or decoder."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class FileError(OggleError):
    """Error reading or writing an Ogg/Opus file stream."""


class PacketError(OggleError):
    """Error encoding or decoding a 16-byte datagram wire packet."""


class TransportError(OggleError):
    """Base error raised by a Transport implementation."""


class TransportWouldBlockError(TransportError):
    """Outbound queue / socket send buffer is temporarily full."""


class TransportClosedError(TransportError):
    """Peer closed the connection or packet log reached EOF."""


class PacketTooLargeError(TransportError):
    """Packet exceeds transport limit or caller receive buffer."""

    def __init__(self, length: int, maximum: int) -> None:
        super().__init__(f"packet of {length} bytes exceeds limit of {maximum}")
        self.length = length
        self.maximum = maximum
