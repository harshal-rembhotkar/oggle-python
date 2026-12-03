"""Hot-path allocation discipline test using tracemalloc (ADR-005).

Verifies that steady-state per-frame operations retain 0 net bytes across repeated frames
(no growing buffers, leaked objects, or dynamic buffer reallocations).
"""

from __future__ import annotations

import gc
import tracemalloc

import numpy as np

from oggle.audio import MAX_OPUS_PACKET, Channels, FrameDuration, SampleRate
from oggle.chunker import Chunker, ChunkerConfig
from oggle.codec import Decoder, Encoder, EncoderConfig
from oggle.jitter import JitterBuffer, JitterConfig
from oggle.metrics import LatencyHistogram
from oggle.ogg import DemuxConfig, Demuxer, Muxer, PagePolicy, checksum, parse_page
from oggle.opus import packet_samples_48k
from oggle.packet import PacketHeader, decode_wire_packet, encode_wire_packet_into
from oggle.resample import Resampler
from oggle.ring import MAX_SLOT_BYTES, PacketRing, SampleRing
from oggle.stream import StreamDecoder, StreamDecoderConfig, StreamEncoder
from oggle.vad import EnergyVad, SpectralVad, VadGate, VadGateConfig, VadMode


class _FixedSink:
    """Zero-allocation writable sink backed by a preallocated bytearray."""

    __slots__ = ("_buf", "_len", "_view")

    def __init__(self, cap: int) -> None:
        self._buf = bytearray(cap)
        self._view = memoryview(self._buf)
        self._len = 0

    def reset(self) -> None:
        self._len = 0

    def write(self, data: bytes | bytearray | memoryview, /) -> int:
        n = len(data)
        self._buf[self._len : self._len + n] = data
        self._len += n
        return n

    def written(self) -> memoryview:
        return self._view[: self._len]


def test_m1_hot_path_flat_memory_growth() -> None:
    enc = Encoder(EncoderConfig(sample_rate=SampleRate.HZ_16000, channels=Channels.MONO))
    dec = Decoder(SampleRate.HZ_16000, Channels.MONO)
    mux = Muxer(1, PagePolicy.streaming())
    demux = Demuxer(DemuxConfig())
    resampler = Resampler(48_000, 16_000, 1)

    pcm_16k = np.full(FrameDuration.MS_20.samples(SampleRate.HZ_16000), 1000, dtype=np.int16)
    pcm_48k_f32 = np.full(FrameDuration.MS_20.samples(SampleRate.HZ_48000), 0.1, dtype=np.float32)
    pkt_buf = bytearray(MAX_OPUS_PACKET)
    pkt_view = memoryview(pkt_buf)
    dec_out = np.empty(dec.max_frame_len, dtype=np.int16)
    plc_out = np.empty(pcm_16k.size, dtype=np.int16)
    resamp_out = np.empty(960, dtype=np.float32)
    sink = _FixedSink(128 * 1024)

    def run_frame(i: int) -> None:
        ci, _ = resampler.process(pcm_48k_f32, resamp_out)
        assert ci == pcm_48k_f32.size
        n = enc.encode_into(pcm_16k, pkt_buf)
        assert packet_samples_48k(pkt_view[:n]) == 960
        _ = checksum(pkt_view[:n])
        sink.reset()
        mux.write_packet(pkt_view[:n], i * 960, False, sink)
        page_bytes = sink.written()
        _ = parse_page(page_bytes)
        assert demux.feed(page_bytes) == len(page_bytes)
        pkt = demux.next_packet()
        assert pkt is not None
        assert dec.decode_into(pkt.data, dec_out) == pcm_16k.size
        assert dec.decode_into(None, plc_out) == pcm_16k.size

    # Warm up caches / internal Python frames.
    for i in range(1, 11):
        run_frame(i)

    gc.collect()
    tracemalloc.start()
    before_cur, _ = tracemalloc.get_traced_memory()
    for i in range(11, 61):
        run_frame(i)
    gc.collect()
    after_cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    enc.close()
    dec.close()

    net_retained = after_cur - before_cur
    # Net retained memory must stay flat across 50 steady-state frames (< 4 KiB tolerance
    # for tracemalloc/CPython internal bookkeeping).
    assert net_retained < 4096, f"hot path retained {net_retained} bytes (peak={peak})"


def test_m2_to_m6_hot_path_flat_memory_growth() -> None:
    senc = StreamEncoder(EncoderConfig(sample_rate=SampleRate.HZ_16000, channels=Channels.MONO))
    sdec = StreamDecoder(StreamDecoderConfig())
    pkt_ring = PacketRing(8)
    pcm_ring = SampleRing(2048)
    jb = JitterBuffer(JitterConfig())
    evad = EnergyVad()
    svad = SpectralVad(VadMode.LOW_BITRATE)
    gate = VadGate(SpectralVad(VadMode.LOW_BITRATE), VadGateConfig())
    chunker = Chunker(
        EnergyVad(),
        ChunkerConfig(
            max_segment_ms=400, endpoint_silence_ms=100, pre_roll_ms=60, split_lookback_ms=100
        ),
    )
    hist = LatencyHistogram()

    silence = np.zeros(320, dtype=np.int16)
    voiced = (np.sin(np.arange(320, dtype=np.float32) * 0.25) * 7000.0).astype(np.int16)
    wire = bytearray(MAX_SLOT_BYTES)
    wire_view = memoryview(wire)
    out_pcm = np.empty(320, dtype=np.int16)

    def run_frame(i: int) -> None:
        now = i * 20_000
        frame = voiced if (i % 40) < 25 else silence
        rep = senc.push_pcm_to_ring(frame, now, pkt_ring)
        assert rep.pushed == 1

        def _pop_and_encode(slot: object) -> int:
            from oggle.ring import PacketSlot

            assert isinstance(slot, PacketSlot)
            hdr = PacketHeader(slot.seq, slot.timestamp_48k, slot.flags)
            return encode_wire_packet_into(hdr, slot.payload(), wire)

        wlen = pkt_ring.try_pop_with(_pop_and_encode)
        assert wlen is not None
        hdr, payload = decode_wire_packet(wire_view[:wlen])
        jb.push(hdr.seq, hdr.timestamp_48k, hdr.flags, payload, now)
        _ = jb.pop(now)
        sdec.decode_into_ring(hdr.seq, payload, pcm_ring)
        pcm_ring.pop_slice(out_pcm)

        _ = evad.speech_probability(frame)
        _ = svad.speech_probability(frame)
        _ = gate.process(frame)
        gate.drain_pre_roll(lambda _f: None)
        chunker.push_frame(frame, lambda _s: None)
        hist.record_us(150 + (i & 255))

    # Warm up at least one full 64-slot jitter-buffer revolution before measuring.
    for i in range(70):
        run_frame(i)

    gc.collect()
    tracemalloc.start()
    before_cur, _ = tracemalloc.get_traced_memory()
    for i in range(70, 170):
        run_frame(i)
    gc.collect()
    after_cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    senc.close()
    sdec.close()

    net_retained = after_cur - before_cur
    assert net_retained < 8192, f"M2-M6 hot path retained {net_retained} bytes (peak={peak})"
