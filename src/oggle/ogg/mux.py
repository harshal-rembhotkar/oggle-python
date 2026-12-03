"""Ogg muxer: packets in, RFC 3533 pages out, backed by preallocated buffers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from oggle.errors import OggError
from oggle.ogg.page import (
    GRANULE_NONE,
    MAX_BODY_LEN,
    MAX_PAGE_LEN,
    MAX_SEGMENTS,
    PageFlags,
    write_page_into,
)


class ByteSink(Protocol):
    """Minimal writable sink protocol (matches ``io.BufferedIOBase``, ``BytesIO``, etc.)."""

    def write(self, data: bytes | bytearray | memoryview, /) -> int: ...


@dataclass(frozen=True, slots=True)
class PagePolicy:
    """When to flush a page before it reaches 255 lacing segments."""

    max_packets: int = 0
    max_duration_48k: int = 48_000

    @classmethod
    def streaming(cls) -> PagePolicy:
        """One packet per page: lowest latency for live streaming."""
        return cls(max_packets=1, max_duration_48k=0)

    @classmethod
    def file(cls) -> PagePolicy:
        """About 1 second of audio per page: compact files."""
        return cls(max_packets=0, max_duration_48k=48_000)


class Muxer:
    """Ogg muxer for one logical bitstream with fixed preallocated buffers."""

    def __init__(self, serial: int, policy: PagePolicy | None = None) -> None:
        self._serial = serial & 0xFFFF_FFFF
        self._policy = policy or PagePolicy.file()
        self._sequence = 0
        self._lacing = bytearray(MAX_SEGMENTS)
        self._lacing_view = memoryview(self._lacing)
        self._nsegs = 0
        self._body = bytearray(MAX_BODY_LEN)
        self._body_view = memoryview(self._body)
        self._body_len = 0
        self._page_buf = bytearray(MAX_PAGE_LEN)
        self._page_view = memoryview(self._page_buf)
        self._page_granule = GRANULE_NONE
        self._prev_page_granule = 0
        self._packets_on_page = 0
        self._continued = False
        self._bos_pending = True
        self._eos_written = False

    @property
    def serial(self) -> int:
        return self._serial

    @property
    def pages_written(self) -> int:
        return self._sequence

    def set_policy(self, policy: PagePolicy) -> None:
        self._policy = policy

    def write_header_packet(self, data: bytes | bytearray | memoryview, sink: ByteSink) -> None:
        """Writes an Opus header packet on its own page(s) per RFC 7845 §3."""
        self.flush(sink)
        self._push(data, 0, sink)
        self.flush(sink)

    def write_packet(
        self,
        data: bytes | bytearray | memoryview,
        granule: int,
        end_of_stream: bool,
        sink: ByteSink,
    ) -> None:
        """Appends a packet ending at ``granule`` (48 kHz ticks) and flushes per policy."""
        self._push(data, granule, sink)
        if end_of_stream:
            self._write_current(PageFlags.EOS, sink)
            self._eos_written = True
            return
        p = self._policy
        by_count = p.max_packets != 0 and self._packets_on_page >= p.max_packets
        by_time = (
            p.max_duration_48k != 0
            and self._page_granule != GRANULE_NONE
            and max(0, self._page_granule - self._prev_page_granule) >= p.max_duration_48k
        )
        if by_count or by_time:
            self.flush(sink)

    def flush(self, sink: ByteSink) -> None:
        """Flushes the current page if it holds any segments."""
        if self._nsegs == 0:
            return
        self._write_current(0, sink)

    def finish(self, sink: ByteSink) -> None:
        """Writes any pending segments (or an empty EOS page) with EOS flag set."""
        if self._eos_written:
            return
        if self._page_granule == GRANULE_NONE and self._nsegs == 0:
            self._page_granule = self._prev_page_granule
        self._write_current(PageFlags.EOS, sink)
        self._eos_written = True

    def _push(self, data: bytes | bytearray | memoryview, granule: int, sink: ByteSink) -> None:
        if self._eos_written:
            raise OggError("packet written after end of stream")
        view = data if isinstance(data, memoryview) else memoryview(data)
        off = 0
        total = len(view)
        while True:
            if self._nsegs == MAX_SEGMENTS:
                self._write_current(0, sink)
                self._continued = True
            n = min(255, total - off)
            self._lacing[self._nsegs] = n
            self._nsegs += 1
            if n > 0:
                self._body[self._body_len : self._body_len + n] = view[off : off + n]
                self._body_len += n
            off += n
            if n < 255:
                break
        self._page_granule = granule
        self._packets_on_page += 1

    def _write_current(self, extra_flags: int, sink: ByteSink) -> None:
        flags = extra_flags
        if self._continued:
            flags |= PageFlags.CONTINUED
        if self._bos_pending:
            flags |= PageFlags.BOS
        granule = self._page_granule
        page_len = write_page_into(
            self._page_buf,
            flags,
            granule,
            self._serial,
            self._sequence,
            self._lacing_view[: self._nsegs],
            self._body_view[: self._body_len],
        )
        sink.write(self._page_view[:page_len])
        self._sequence = (self._sequence + 1) & 0xFFFF_FFFF
        self._bos_pending = False
        self._continued = False
        self._nsegs = 0
        self._body_len = 0
        if granule != GRANULE_NONE:
            self._prev_page_granule = granule
        self._page_granule = GRANULE_NONE
        self._packets_on_page = 0
