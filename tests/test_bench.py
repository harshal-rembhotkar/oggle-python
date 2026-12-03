"""pytest-benchmark microbenchmarks for M1 hot-path components.

Run with: ``uv run pytest tests/test_bench.py --benchmark-enable``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from oggle.audio import MAX_OPUS_PACKET, Channels, FrameDuration, SampleRate
from oggle.chunker import Chunker, ChunkerConfig
from oggle.codec import Decoder, Encoder, EncoderConfig
from oggle.jitter import JitterBuffer, JitterConfig
from oggle.metrics import LatencyHistogram
from oggle.ogg import Demuxer, Muxer, PagePolicy, checksum
from oggle.packet import PacketHeader, decode_wire_packet, encode_wire_packet_into
from oggle.resample import Resampler
from oggle.ring import MAX_SLOT_BYTES, PacketFlags, SampleRing
from oggle.vad import EnergyVad, SpectralVad, VadMode


class _NullSink:
    def write(self, data: bytes | bytearray | memoryview, /) -> int:
        return len(data)


def test_bench_ogg_crc_4kb(benchmark: Any) -> None:
    data = bytes([0x5A]) * 4096
    benchmark(checksum, data)


def test_bench_ogg_mux_streaming(benchmark: Any) -> None:
    pkt = bytes([0x33]) * 80
    mux = Muxer(1, PagePolicy.streaming())
    sink = _NullSink()
    g = [0]

    def step() -> None:
        g[0] += 960
        mux.write_packet(pkt, g[0], False, sink)

    benchmark(step)


def test_bench_ogg_demux_streaming(benchmark: Any) -> None:
    import io

    pkt = bytes([0x33]) * 80
    mux = Muxer(1, PagePolicy.streaming())
    buf = io.BytesIO()
    mux.write_packet(pkt, 960, False, buf)
    page_bytes = buf.getvalue()
    demux = Demuxer()

    def step() -> int:
        demux.reset()
        demux.feed(page_bytes)
        p = demux.next_packet()
        assert p is not None
        return len(p.data)

    benchmark(step)


def test_bench_opus_encode_16k_20ms(benchmark: Any) -> None:
    n = FrameDuration.MS_20.samples(SampleRate.HZ_16000)
    pcm = (np.sin(2.0 * math.pi * 440.0 * np.arange(n) / 16_000.0) * 10_000.0).astype(np.int16)
    enc = Encoder(EncoderConfig(sample_rate=SampleRate.HZ_16000, channels=Channels.MONO))
    pkt = bytearray(MAX_OPUS_PACKET)
    try:
        benchmark(enc.encode_into, pcm, pkt)
    finally:
        enc.close()


def test_bench_opus_decode_16k_20ms(benchmark: Any) -> None:
    n = FrameDuration.MS_20.samples(SampleRate.HZ_16000)
    pcm = (np.sin(2.0 * math.pi * 440.0 * np.arange(n) / 16_000.0) * 10_000.0).astype(np.int16)
    with Encoder(EncoderConfig(sample_rate=SampleRate.HZ_16000, channels=Channels.MONO)) as enc:
        encoded = enc.encode(pcm)
    dec = Decoder(SampleRate.HZ_16000, Channels.MONO)
    out = np.empty(dec.max_frame_len, dtype=np.int16)
    try:
        benchmark(dec.decode_into, encoded, out)
    finally:
        dec.close()


def test_bench_resample_48k_to_16k_20ms(benchmark: Any) -> None:
    src = (np.sin(np.arange(960, dtype=np.float32) * 0.05) * 0.5).astype(np.float32)
    r = Resampler(48_000, 16_000, 1)
    dst = np.empty(960, dtype=np.float32)
    benchmark(r.process, src, dst)


def test_bench_ring_and_wire(benchmark: Any) -> None:
    ring = SampleRing(1024)
    src = np.full(320, 123, dtype=np.int16)
    dst = np.empty(320, dtype=np.int16)
    payload = bytes([0x42]) * 80
    wire = bytearray(MAX_SLOT_BYTES)
    hdr = PacketHeader(1, 960, PacketFlags())

    def step() -> int:
        ring.push_slice(src)
        ring.pop_slice(dst)
        n = encode_wire_packet_into(hdr, payload, wire)
        h, p = decode_wire_packet(memoryview(wire)[:n])
        return h.seq + len(p)

    benchmark(step)


def test_bench_jitter_push_pop(benchmark: Any) -> None:
    jb = JitterBuffer(JitterConfig())
    payload = bytes([0x08]) * 80
    seq = [0]

    def step() -> None:
        s = seq[0]
        now = s * 20_000
        jb.push(s, s * 960, PacketFlags(), payload, now)
        jb.pop(now)
        seq[0] = s + 1

    benchmark(step)


def test_bench_vad_and_chunker(benchmark: Any) -> None:
    frame = (np.sin(2.0 * math.pi * 440.0 * np.arange(320) / 16_000.0) * 9000.0).astype(np.int16)
    evad = EnergyVad()
    svad = SpectralVad(VadMode.LOW_BITRATE)
    chunker = Chunker(SpectralVad(VadMode.LOW_BITRATE), ChunkerConfig())
    hist = LatencyHistogram()

    def step() -> float:
        p = evad.speech_probability(frame) + svad.speech_probability(frame)
        chunker.push_frame(frame, lambda _s: None)
        hist.record_us(250)
        return p

    benchmark(step)
