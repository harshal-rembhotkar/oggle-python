"""Push-based Ogg demuxer with fixed memory and back-pressure."""

from __future__ import annotations

from dataclasses import dataclass

from oggle.ogg.page import (
    GRANULE_NONE,
    HEADER_LEN,
    MAX_PAGE_LEN,
    NeedMore,
    Page,
    PageHeader,
    Skip,
    parse_page,
)


@dataclass(slots=True)
class DemuxConfig:
    """Configuration for :class:`Demuxer`."""

    max_packet_size: int = 256 * 1024
    serial: int | None = None


@dataclass(slots=True)
class DemuxStats:
    """Counters describing what the demuxer observed and repaired."""

    pages: int = 0
    packets: int = 0
    bytes_skipped: int = 0
    resyncs: int = 0
    sequence_gaps: int = 0
    pages_lost: int = 0
    partial_packets_dropped: int = 0
    oversized_packets: int = 0
    foreign_pages: int = 0


@dataclass(frozen=True, slots=True)
class Packet:
    """A demuxed packet. ``data`` is a ``memoryview`` valid until the next demuxer call."""

    data: memoryview
    granule: int | None
    last_on_page: bool
    serial: int
    page_sequence: int
    packet_no: int
    bos: bool
    eos: bool
    after_gap: bool


@dataclass(slots=True)
class _CurPage:
    length: int
    header: PageHeader
    nsegs: int
    seg_idx: int
    body_pos: int
    last_end_seg: int | None
    skip_leading: bool
    first_packet: bool


class Demuxer:
    """Push-based Ogg demuxer backed by fixed preallocated ``bytearray`` buffers.

    Single-page packets are returned zero-copy via ``memoryview``; multi-page packets
    are assembled into a fixed preallocated buffer capped by ``max_packet_size``.
    """

    def __init__(self, cfg: DemuxConfig | None = None) -> None:
        self._cfg = cfg or DemuxConfig()
        self._buf = bytearray(2 * MAX_PAGE_LEN)
        self._buf_view = memoryview(self._buf)
        self._start = 0
        self._end = 0
        self._eof = False
        self._page: _CurPage | None = None
        self._asm = bytearray(self._cfg.max_packet_size)
        self._asm_view = memoryview(self._asm)
        self._asm_len = 0
        self._asm_active = False
        self._asm_discard = False
        self._serial: int | None = self._cfg.serial
        self._expected_seq: int | None = None
        self._pending_gap = False
        self._in_skip_run = False
        self._eos_seen = False
        self._eos_granule: int | None = None
        self._packet_no = 0
        self._stats = DemuxStats()

    def feed(self, data: bytes | bytearray | memoryview) -> int:
        """Copies as many bytes of ``data`` as fit into the internal buffer."""
        dlen = len(data)
        if self._start > 0 and len(self._buf) - self._end < dlen:
            rem = self._end - self._start
            self._buf[:rem] = self._buf[self._start : self._end]
            self._start = 0
            self._end = rem
        n = min(dlen, len(self._buf) - self._end)
        if n > 0:
            self._buf[self._end : self._end + n] = data[:n]
            self._end += n
        return n

    def finish_input(self) -> None:
        """Signals EOF so trailing partial capture prefixes are skipped instead of awaited."""
        self._eof = True

    @property
    def buffered(self) -> int:
        """Unconsumed bytes currently buffered."""
        return self._end - self._start

    @property
    def stats(self) -> DemuxStats:
        """Demuxer counters."""
        return self._stats

    @property
    def serial(self) -> int | None:
        """Logical bitstream serial currently locked onto."""
        return self._serial

    @property
    def eos_seen(self) -> bool:
        """True once the current/most recent stream reached an EOS page (even empty)."""
        return self._eos_seen

    @property
    def eos_granule(self) -> int | None:
        """Granule position of the most recent EOS page, if valid."""
        return self._eos_granule

    def reset(self) -> None:
        """Resets buffer cursors and stream state while keeping preallocated buffers."""
        self._start = 0
        self._end = 0
        self._eof = False
        self._page = None
        self._asm_len = 0
        self._asm_active = False
        self._asm_discard = False
        self._serial = self._cfg.serial
        self._expected_seq = None
        self._pending_gap = False
        self._in_skip_run = False
        self._eos_seen = False
        self._eos_granule = None
        self._packet_no = 0

    def next_packet(self) -> Packet | None:
        """Returns the next complete packet, or ``None`` if more input is needed."""
        while True:
            cur = self._page
            if cur is None:
                if not self._load_page():
                    return None
                continue

            if cur.seg_idx >= cur.nsegs:
                self._release_page(cur)
                continue

            table_base = self._start + HEADER_LEN
            body_base = table_base + cur.nsegs
            span_start = cur.body_pos
            span_len = 0
            ended_at: int | None = None
            while cur.seg_idx < cur.nsegs:
                lace = self._buf[table_base + cur.seg_idx]
                span_len += lace
                cur.seg_idx += 1
                if lace < 255:
                    ended_at = cur.seg_idx - 1
                    break
            cur.body_pos += span_len
            abs_start = body_base + span_start
            abs_end = abs_start + span_len

            if ended_at is None:
                if not cur.skip_leading:
                    self._append_partial(abs_start, abs_end)
                self._release_page(cur)
                continue

            if cur.skip_leading:
                cur.skip_leading = False
                continue

            first_packet = cur.first_packet
            cur.first_packet = False
            last = ended_at == cur.last_end_seg
            header = cur.header
            if cur.seg_idx >= cur.nsegs:
                self._release_page(cur)

            if self._asm_active:
                self._append_partial(abs_start, abs_end)
                self._asm_active = False
                if self._asm_discard:
                    self._asm_discard = False
                    self._asm_len = 0
                    continue
                data_view = self._asm_view[: self._asm_len]
            elif span_len > self._cfg.max_packet_size:
                self._stats.oversized_packets += 1
                continue
            else:
                data_view = self._buf_view[abs_start:abs_end]

            self._stats.packets += 1
            packet_no = self._packet_no
            self._packet_no += 1
            granule = header.granule if (last and header.granule != GRANULE_NONE) else None
            after_gap = self._pending_gap
            self._pending_gap = False
            return Packet(
                data=data_view,
                granule=granule,
                last_on_page=last,
                serial=header.serial,
                page_sequence=header.sequence,
                packet_no=packet_no,
                bos=header.flags.bos and first_packet,
                eos=header.flags.eos and last,
                after_gap=after_gap,
            )

    def _append_partial(self, start: int, end: int) -> None:
        if not self._asm_active:
            self._asm_len = 0
            self._asm_active = True
            self._asm_discard = False
        if self._asm_discard:
            return
        frag_len = end - start
        if self._asm_len + frag_len > self._cfg.max_packet_size:
            self._stats.oversized_packets += 1
            self._asm_discard = True
            self._asm_len = 0
            return
        self._asm[self._asm_len : self._asm_len + frag_len] = self._buf_view[start:end]
        self._asm_len += frag_len

    def _release_page(self, cur: _CurPage) -> None:
        if cur.header.flags.eos:
            self._eos_seen = True
            self._eos_granule = cur.header.granule if cur.header.granule != GRANULE_NONE else None
            self._expected_seq = None
            self._serial = self._cfg.serial
        self._start += cur.length
        if self._start == self._end:
            self._start = 0
            self._end = 0
        self._page = None

    def _skip_bytes(self, n: int) -> None:
        self._start += n
        self._stats.bytes_skipped += n
        if not self._in_skip_run:
            self._in_skip_run = True
            self._stats.resyncs += 1

    def _load_page(self) -> bool:
        while True:
            res = parse_page(self._buf_view[self._start : self._end])
            if isinstance(res, NeedMore):
                if self._eof and self._start < self._end:
                    self._skip_bytes(1)
                    continue
                return False
            if isinstance(res, Skip):
                self._skip_bytes(res.count)
                continue

            assert isinstance(res, Page)
            header = res.header
            nsegs = len(res.segment_table)
            last_end_seg: int | None = None
            for i in range(nsegs - 1, -1, -1):
                if res.segment_table[i] < 255:
                    last_end_seg = i
                    break

            self._in_skip_run = False

            if self._serial is not None and self._serial != header.serial:
                self._stats.foreign_pages += 1
                self._start += res.total_len
                continue
            if self._serial is None:
                self._serial = header.serial
            self._stats.pages += 1

            if header.flags.bos:
                self._eos_seen = False
                self._eos_granule = None

            gap = False
            if self._expected_seq is not None and header.sequence != self._expected_seq:
                gap = True
                self._stats.sequence_gaps += 1
                diff = (header.sequence - self._expected_seq) & 0xFFFF_FFFF
                # Signed 32-bit wrapping delta: ignore backward/duplicate page sequences.
                if diff < 0x8000_0000:
                    self._stats.pages_lost += min(diff, 1 << 16)

            broken_cont = header.flags.continued != self._asm_active
            if gap or broken_cont:
                if self._asm_active:
                    self._asm_active = False
                    self._asm_discard = False
                    self._asm_len = 0
                    self._stats.partial_packets_dropped += 1
                if gap or self._expected_seq is not None:
                    self._pending_gap = True

            self._expected_seq = (header.sequence + 1) & 0xFFFF_FFFF
            skip_leading = header.flags.continued and not self._asm_active
            self._page = _CurPage(
                length=res.total_len,
                header=header,
                nsegs=nsegs,
                seg_idx=0,
                body_pos=0,
                last_end_seg=last_end_seg,
                skip_leading=skip_leading,
                first_packet=True,
            )
            return True
