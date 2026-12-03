"""Hypothesis property & fuzz tests: untrusted input never crashes any parser."""

from __future__ import annotations

import contextlib
import io

from hypothesis import given, settings
from hypothesis import strategies as st

from oggle.errors import OpusHeadError, PacketError, TocError
from oggle.ogg import DemuxConfig, Demuxer, Muxer, PagePolicy, parse_page
from oggle.opus import OpusHead, OpusTags, packet_samples_48k
from oggle.packet import decode_wire_packet


def _valid_seed_stream() -> bytes:
    m = Muxer(7, PagePolicy.streaming())
    sink = io.BytesIO()
    m.write_header_packet(OpusHead.family0(1, 312, 16_000).to_bytes(), sink)
    m.write_header_packet(OpusTags(vendor="oggle", comments=["A=B"]).to_bytes(), sink)
    for i in range(1, 7):
        m.write_packet(bytes([0x08, 0x01, 0x02, i]), i * 960, i == 6, sink)
    return sink.getvalue()


_SEED_STREAM = _valid_seed_stream()


def _hammer_demuxer(data: bytes, chunk: int) -> None:
    d = Demuxer(DemuxConfig(max_packet_size=8192))
    off = 0
    iters = 0
    while off < len(data):
        end = min(len(data), off + max(1, chunk))
        off += d.feed(data[off:end])
        while (p := d.next_packet()) is not None:
            for parser in (OpusHead.parse, OpusTags.parse):
                with contextlib.suppress(OpusHeadError):
                    parser(p.data)
            with contextlib.suppress(TocError):
                packet_samples_48k(p.data)
        iters += 1
        assert iters < len(data) + 64
    d.finish_input()
    while d.next_packet() is not None:
        pass


@settings(max_examples=150, deadline=None)
@given(data=st.binary(max_size=1024), chunk=st.integers(min_value=1, max_value=64))
def test_fuzz_arbitrary_bytes(data: bytes, chunk: int) -> None:
    _ = parse_page(data)
    with contextlib.suppress(OpusHeadError):
        OpusHead.parse(data)
    with contextlib.suppress(OpusHeadError):
        OpusTags.parse(data)
    with contextlib.suppress(TocError):
        packet_samples_48k(data)
    with contextlib.suppress(PacketError):
        decode_wire_packet(data)
    _hammer_demuxer(data, chunk)


@settings(max_examples=150, deadline=None)
@given(
    flips=st.lists(
        st.tuples(st.integers(min_value=0, max_value=len(_SEED_STREAM) - 1), st.integers(0, 7)),
        min_size=1,
        max_size=12,
    ),
    trunc=st.integers(min_value=0, max_value=len(_SEED_STREAM)),
    chunk=st.integers(min_value=1, max_value=64),
)
def test_fuzz_mutated_valid_stream(
    flips: list[tuple[int, int]],
    trunc: int,
    chunk: int,
) -> None:
    buf = bytearray(_SEED_STREAM)
    for idx, bit in flips:
        buf[idx] ^= 1 << bit
    _hammer_demuxer(bytes(buf[:trunc]), chunk)
