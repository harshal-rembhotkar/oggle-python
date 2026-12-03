"""Unit tests for M1 modules: audio, clock, rng, ogg, opus, codec, resample."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest

from oggle.audio import (
    MAX_OPUS_PACKET,
    Channels,
    FrameDuration,
    SampleRate,
    f32_to_i16,
    i16_to_f32,
)
from oggle.clock import VirtualClock
from oggle.codec import Decoder, Encoder, EncoderConfig, libopus_version
from oggle.errors import CodecError, OggError, OpusHeadError, TocError
from oggle.ogg import (
    GRANULE_NONE,
    DemuxConfig,
    Demuxer,
    Muxer,
    NeedMore,
    Page,
    PageFlags,
    PagePolicy,
    Skip,
    checksum,
    parse_page,
    update,
)
from oggle.ogg.page import MAX_PAGE_LEN, write_page_into
from oggle.opus import OpusHead, OpusTags, packet_may_have_fec, packet_samples_48k
from oggle.resample import Resampler
from oggle.rng import SimRng


def _make_page(
    flags: int, granule: int, seq: int, lacing: bytes, body: bytes, serial: int = 1
) -> bytes:
    buf = bytearray(MAX_PAGE_LEN)
    n = write_page_into(buf, flags, granule, serial, seq, lacing, body)
    return bytes(buf[:n])


def _collect_demux(d: Demuxer, data: bytes) -> list[tuple[bytes, int | None, bool]]:
    out: list[tuple[bytes, int | None, bool]] = []
    off = 0
    while off < len(data):
        off += d.feed(data[off:])
        while (p := d.next_packet()) is not None:
            out.append((bytes(p.data), p.granule, p.after_gap))
    d.finish_input()
    while (p := d.next_packet()) is not None:
        out.append((bytes(p.data), p.granule, p.after_gap))
    return out


def test_audio_rates_and_conversion() -> None:
    for r in SampleRate:
        assert SampleRate.from_hz(r.hz) == r
        assert r.from_48k(r.to_48k(12345)) == 12345
        assert FrameDuration.MS_20.samples(r) * r.ticks_48k == 960
    assert SampleRate.from_hz(44_100) is None

    f = np.array([2.0, -2.0, 0.5, float("nan"), -1.0], dtype=np.float32)
    i = f32_to_i16(f)
    assert i.tolist() == [32767, -32768, 16384, 0, -32768]
    back = i16_to_f32(np.array([-32768, 16384], dtype=np.int16))
    assert back.tolist() == [-1.0, 0.5]


def test_virtual_clock_monotonic() -> None:
    c = VirtualClock(100)
    c.advance_us(20_000)
    assert c.now_us() == 20_100
    c.advance_to(50)
    assert c.now_us() == 20_100
    c.advance_to(40_000)
    assert c.now_us() == 40_000


def test_sim_rng_splitmix64_vectors() -> None:
    # Exact same SplitMix64 reference vectors as Rust oggle!
    r = SimRng(0)
    assert r.next_u64() == 0xE220_A839_7B1D_CDAF
    assert r.next_u64() == 0x6E78_9E6A_A1B9_65F4
    for _ in range(1000):
        assert 5 <= r.range(5, 9) < 9
        assert 0.0 <= r.next_f64() < 1.0
    assert r.range(3, 3) == 3


def test_ogg_crc() -> None:
    assert checksum(b"123456789") == 0x89A1_897F
    assert checksum(b"") == 0
    data = bytes(((i * 7 + 3) & 0xFF) for i in range(1000))
    assert update(update(0, data[:377]), data[377:]) == checksum(data)


def test_ogg_page_parse_and_resync() -> None:
    p = _make_page(PageFlags.BOS, 0, 0, bytes([3, 0]), b"abc", serial=0xABCD)
    parsed = parse_page(p)
    assert isinstance(parsed, Page)
    assert parsed.total_len == len(p)
    assert parsed.header.serial == 0xABCD
    assert parsed.header.flags.bos
    assert bytes(parsed.segment_table) == bytes([3, 0])
    assert bytes(parsed.body) == b"abc"

    for n in range(len(p)):
        assert isinstance(parse_page(p[:n]), NeedMore)

    corrupt = bytearray(p)
    corrupt[-1] ^= 0xFF
    assert isinstance(parse_page(corrupt), Skip)

    assert parse_page(b"xxOgxOggS") == Skip(5)
    assert parse_page(b"xxOg") == Skip(2)
    assert parse_page(b"zzz") == Skip(3)


def test_ogg_demux_multipage_gaps_eos_and_duplicates() -> None:
    body = bytes([7]) * 300
    stream = _make_page(PageFlags.BOS, GRANULE_NONE, 0, bytes([255]), body[:255])
    stream += _make_page(PageFlags.CONTINUED, 99, 1, bytes([45, 2]), body[255:] + b"xy")
    d = Demuxer()
    got = _collect_demux(d, stream)
    assert len(got) == 2
    assert got[0] == (body, None, False)
    assert got[1] == (b"xy", 99, False)

    # Gap drops partial packet and sets after_gap.
    gap_stream = _make_page(PageFlags.BOS, 10, 0, bytes([1]), b"a")
    gap_stream += _make_page(0, GRANULE_NONE, 1, bytes([255]), bytes([1]) * 255)
    gap_stream += _make_page(PageFlags.CONTINUED, 30, 3, bytes([10, 1]), bytes([2]) * 11)
    d2 = Demuxer()
    got2 = _collect_demux(d2, gap_stream)
    assert len(got2) == 2
    assert got2[1] == (b"\x02", 30, True)
    assert d2.stats.sequence_gaps == 1
    assert d2.stats.pages_lost == 1
    assert d2.stats.partial_packets_dropped == 1

    # Duplicate page sequence does not inflate pages_lost.
    dup_stream = _make_page(PageFlags.BOS, 0, 0, bytes([1]), b"a")
    dup_stream += _make_page(0, 960, 1, bytes([1]), b"b")
    dup_stream += _make_page(0, 960, 1, bytes([1]), b"b")
    d3 = Demuxer()
    _collect_demux(d3, dup_stream)
    assert d3.stats.sequence_gaps == 1
    assert d3.stats.pages_lost == 0

    # Empty EOS page sets eos_seen and serial persists mid-EOS page.
    eos_stream = _make_page(PageFlags.BOS, 0, 0, bytes([1]), b"a")
    eos_stream += _make_page(PageFlags.EOS, 960, 1, bytes([1, 1]), b"bc")
    d4 = Demuxer()
    d4.feed(eos_stream)
    _ = d4.next_packet()
    p1 = d4.next_packet()
    assert p1 is not None and bytes(p1.data) == b"b"
    assert d4.serial == 1
    p2 = d4.next_packet()
    assert p2 is not None and p2.eos
    assert d4.eos_seen and d4.eos_granule == 960

    d4.reset()
    empty_eos = _make_page(PageFlags.BOS, 0, 0, bytes([1]), b"x")
    empty_eos += _make_page(PageFlags.EOS, 1920, 1, b"", b"")
    d4.feed(empty_eos)
    px = d4.next_packet()
    assert px is not None and px.packet_no == 0 and not px.eos
    assert d4.next_packet() is None
    assert d4.eos_seen and d4.eos_granule == 1920


def test_ogg_mux_roundtrip_and_policies() -> None:
    sizes = [0, 1, 254, 255, 256, 510, 65_025, 65_026, 200_000, 3]
    mux = Muxer(42, PagePolicy.file())
    sink = io.BytesIO()
    packets: list[bytes] = []
    for i, s in enumerate(sizes):
        pkt = bytes(((i * 31 + j) & 0xFF) for j in range(s))
        mux.write_packet(pkt, (i + 1) * 960, i == len(sizes) - 1, sink)
        packets.append(pkt)
    with pytest.raises(OggError):
        mux.write_packet(b"x", 0, False, sink)

    d = Demuxer(DemuxConfig(max_packet_size=256 * 1024))
    got = _collect_demux(d, sink.getvalue())
    assert [g[0] for g in got] == packets
    assert got[-1][1] == len(sizes) * 960

    # Streaming policy: 1 packet per page.
    sm = Muxer(1, PagePolicy.streaming())
    ss = io.BytesIO()
    sm.write_header_packet(b"head", ss)
    for i in range(1, 6):
        sm.write_packet(bytes([i]) * 40, i * 960, False, ss)
    assert sm.pages_written == 6
    sm.finish(ss)
    assert sm.pages_written == 7


def test_opus_headers_and_toc() -> None:
    h = OpusHead.family0(2, 312, 44_100)
    h.output_gain_q8 = -256
    b = h.to_bytes()
    assert len(b) == 19
    assert OpusHead.parse(b) == h

    h1 = OpusHead(
        channels=3,
        pre_skip=0,
        input_sample_rate=48_000,
        mapping_family=1,
        stream_count=2,
        coupled_count=1,
        mapping=bytes([0, 2, 1]),
    )
    assert OpusHead.parse(h1.to_bytes()) == h1
    with pytest.raises(OpusHeadError):
        OpusHead.parse(b"OpusHea")

    tags = OpusTags(vendor="oggle-python", comments=["TITLE=test", "ENCODER=oggle"])
    tb = tags.to_bytes()
    assert OpusTags.parse(tb) == tags
    for n in range(8, len(tb)):
        with pytest.raises(OpusHeadError):
            OpusTags.parse(tb[:n])
    evil = b"OpusTags" + (0).to_bytes(4, "little") + (0xFFFF_FFFF).to_bytes(4, "little")
    with pytest.raises(OpusHeadError):
        OpusTags.parse(evil)

    assert packet_samples_48k(bytes([1 << 3])) == 960
    assert packet_may_have_fec(bytes([1 << 3])) is True
    assert packet_samples_48k(bytes([(31 << 3) | 1])) == 1920
    assert packet_may_have_fec(bytes([(31 << 3) | 1])) is False
    with pytest.raises(TocError):
        packet_samples_48k(b"")
    with pytest.raises(TocError):
        packet_samples_48k(bytes([(3 << 3) | 3, 3]))


def test_codec_encode_decode_each_rate() -> None:
    assert libopus_version().startswith("libopus")
    for rate in (SampleRate.HZ_8000, SampleRate.HZ_16000, SampleRate.HZ_48000):
        with Encoder(EncoderConfig(sample_rate=rate)) as enc, Decoder(rate, Channels.MONO) as dec:
            n_s = FrameDuration.MS_20.samples(rate)
            assert enc.frame_len == n_s
            t = np.arange(n_s, dtype=np.float64) / float(rate.hz)
            pcm = (np.sin(2.0 * math.pi * 440.0 * t) * 8000.0).astype(np.int16)
            pkt = bytearray(MAX_OPUS_PACKET)
            n = enc.encode_into(pcm, pkt)
            assert n > 0
            assert packet_samples_48k(memoryview(pkt)[:n]) == 960
            out = np.empty(dec.max_frame_len, dtype=np.int16)
            assert dec.decode_into(memoryview(pkt)[:n], out) == n_s
            plc = np.empty(n_s, dtype=np.int16)
            assert dec.decode_into(None, plc) == n_s

            with pytest.raises(CodecError):
                enc.encode_into(np.zeros(10, dtype=np.int16), pkt)
            with pytest.raises(CodecError):
                dec.decode_into(b"\xff\xff\xff", out)


def _run_resampler(r: Resampler, src: np.ndarray, chunk: int) -> np.ndarray:
    out_chunks: list[np.ndarray] = []
    buf = np.empty(4096 * r.channels, dtype=np.float32)
    off = 0
    while off < src.size:
        end = min(src.size, off + chunk * r.channels)
        pos = off
        while pos < end:
            ci, co = r.process(src[pos:end], buf)
            pos += ci * r.channels
            if co > 0:
                out_chunks.append(buf[: co * r.channels].copy())
        off = end
    while True:
        co = r.flush(buf)
        if co == 0:
            break
        out_chunks.append(buf[: co * r.channels].copy())
    return np.concatenate(out_chunks) if out_chunks else np.empty(0, dtype=np.float32)


def test_resampler_lengths_snr_and_stopband() -> None:
    # Exact lengths across pairs.
    for f, t in [
        (48_000, 16_000),
        (16_000, 48_000),
        (8_000, 48_000),
        (44_100, 48_000),
        (16_000, 16_000),
    ]:
        r = Resampler(f, t, 1)
        for n in (0, 1, 7, 1000):
            r.reset()
            out = _run_resampler(r, np.full(n, 0.1, dtype=np.float32), 333)
            assert out.size == r.output_len(n)

    # Zero-phase-offset passband SNR > 50 dB.
    for f, t in [(48_000, 16_000), (16_000, 48_000), (8_000, 16_000)]:
        n = f // 2
        src = (0.5 * np.sin(2.0 * math.pi * 1000.0 * np.arange(n) / f)).astype(np.float32)
        out = _run_resampler(Resampler(f, t, 1), src, 160)
        ref = (0.5 * np.sin(2.0 * math.pi * 1000.0 * np.arange(out.size) / t)).astype(np.float32)
        a = out.size // 8
        b = out.size - a
        err = out[a:b] - ref[a:b]
        snr = 20.0 * math.log10(
            float(np.sqrt(np.mean(ref[a:b] ** 2))) / float(np.sqrt(np.mean(err**2)))
        )
        assert snr > 50.0, f"{f}->{t}: snr={snr:.1f} dB"

    # Stopband attenuation > 70 dB (12 kHz aliased above 8 kHz Nyquist on 48k -> 16k).
    hi = (0.5 * np.sin(2.0 * math.pi * 12_000.0 * np.arange(24_000) / 48_000)).astype(np.float32)
    out_hi = _run_resampler(Resampler(48_000, 16_000, 1), hi, 960)
    mid = out_hi[1000:-1000]
    atten = 20.0 * math.log10((0.5 / math.sqrt(2.0)) / float(np.sqrt(np.mean(mid**2))))
    assert atten > 70.0
