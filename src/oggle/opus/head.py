"""RFC 7845 §5 OpusHead and OpusTags parsing and serialization."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from oggle.errors import OpusHeadError

_HEAD_MAGIC = b"OpusHead"
_TAGS_MAGIC = b"OpusTags"
_HEAD_STRUCT = struct.Struct("<8sBBHIhB")


@dataclass(slots=True)
class OpusHead:
    """Opus-in-Ogg identification header (RFC 7845 §5.1)."""

    channels: int
    pre_skip: int
    input_sample_rate: int
    version: int = 1
    output_gain_q8: int = 0
    mapping_family: int = 0
    stream_count: int = 1
    coupled_count: int = 0
    mapping: bytes = b""

    @classmethod
    def family0(cls, channels: int, pre_skip: int, input_sample_rate: int) -> OpusHead:
        """Creates a standard mono/stereo mapping-family-0 header."""
        if channels not in (1, 2):
            raise OpusHeadError("family 0 allows 1-2 channels")
        return cls(
            version=1,
            channels=channels,
            pre_skip=pre_skip,
            input_sample_rate=input_sample_rate,
            output_gain_q8=0,
            mapping_family=0,
            stream_count=1,
            coupled_count=1 if channels == 2 else 0,
            mapping=b"",
        )

    @classmethod
    def parse(cls, data: bytes | bytearray | memoryview) -> OpusHead:
        """Parses an identification header packet. Never raises raw IndexError/struct.error."""
        view = data if isinstance(data, memoryview) else memoryview(data)
        if len(view) < 8 or view[:8] != _HEAD_MAGIC:
            raise OpusHeadError("missing OpusHead magic")
        if len(view) < 19:
            raise OpusHeadError("OpusHead header truncated")

        _, version, channels, pre_skip, input_sr, gain_q8, family = _HEAD_STRUCT.unpack_from(
            view, 0
        )
        if version >= 16:
            raise OpusHeadError(f"unsupported OpusHead version {version}")
        if channels == 0:
            raise OpusHeadError("zero channels")

        if family == 0:
            if channels > 2:
                raise OpusHeadError("family 0 allows 1-2 channels")
            stream_count = 1
            coupled_count = 1 if channels == 2 else 0
            mapping = b""
        else:
            need = 21 + channels
            if len(view) < need:
                raise OpusHeadError("OpusHead mapping table truncated")
            stream_count = view[19]
            coupled_count = view[20]
            if stream_count == 0:
                raise OpusHeadError("zero streams")
            if coupled_count > stream_count or stream_count + coupled_count > 255:
                raise OpusHeadError("coupled streams exceed total")
            mapping = bytes(view[21:need])
            total = stream_count + coupled_count
            if any(m != 255 and m >= total for m in mapping):
                raise OpusHeadError("mapping index out of range")

        return cls(
            version=version,
            channels=channels,
            pre_skip=pre_skip,
            input_sample_rate=input_sr,
            output_gain_q8=gain_q8,
            mapping_family=family,
            stream_count=stream_count,
            coupled_count=coupled_count,
            mapping=mapping,
        )

    def to_bytes(self) -> bytes:
        """Serializes to an RFC 7845 OpusHead packet."""
        base = _HEAD_STRUCT.pack(
            _HEAD_MAGIC,
            self.version & 0xFF,
            self.channels & 0xFF,
            self.pre_skip & 0xFFFF,
            self.input_sample_rate & 0xFFFF_FFFF,
            self.output_gain_q8,
            self.mapping_family & 0xFF,
        )
        if self.mapping_family != 0:
            return (
                base + bytes((self.stream_count & 0xFF, self.coupled_count & 0xFF)) + self.mapping
            )
        return base


@dataclass(slots=True)
class OpusTags:
    """Opus-in-Ogg comment header (RFC 7845 §5.2)."""

    vendor: str = "oggle-python"
    comments: list[str] = field(default_factory=list)

    @classmethod
    def parse(cls, data: bytes | bytearray | memoryview) -> OpusTags:
        """Parses a comment header packet safely (bounded by input size)."""
        view = data if isinstance(data, memoryview) else memoryview(data)
        if len(view) < 8 or view[:8] != _TAGS_MAGIC:
            raise OpusHeadError("missing OpusTags magic")
        pos = 8
        vendor, pos = _read_utf8(view, pos)
        if len(view) - pos < 4:
            raise OpusHeadError("OpusTags comment count truncated")
        (count,) = struct.unpack_from("<I", view, pos)
        pos += 4
        if count > (len(view) - pos) // 4:
            raise OpusHeadError("OpusTags comments truncated")
        comments: list[str] = []
        for _ in range(count):
            c, pos = _read_utf8(view, pos)
            comments.append(c)
        return cls(vendor=vendor, comments=comments)

    def to_bytes(self) -> bytes:
        """Serializes to an RFC 7845 OpusTags packet."""
        vendor_b = self.vendor.encode("utf-8")
        parts: list[bytes] = [
            _TAGS_MAGIC,
            struct.pack("<I", len(vendor_b)),
            vendor_b,
            struct.pack("<I", len(self.comments)),
        ]
        for c in self.comments:
            cb = c.encode("utf-8")
            parts.append(struct.pack("<I", len(cb)))
            parts.append(cb)
        return b"".join(parts)


def _read_utf8(view: memoryview, pos: int) -> tuple[str, int]:
    if len(view) - pos < 4:
        raise OpusHeadError("string length truncated")
    (length,) = struct.unpack_from("<I", view, pos)
    pos += 4
    if len(view) - pos < length:
        raise OpusHeadError("string body truncated")
    try:
        s = bytes(view[pos : pos + length]).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OpusHeadError("comment is not valid UTF-8") from exc
    return s, pos + length
