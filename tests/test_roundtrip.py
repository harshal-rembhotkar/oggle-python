"""End-to-end Ogg/Opus file round-trip tests (8/16/48 kHz, cross-rate, PLC, end-trim)."""

from __future__ import annotations

import io
import math

import numpy as np
from numpy.typing import NDArray

from oggle.audio import Channels, SampleRate
from oggle.codec import Application, EncoderConfig
from oggle.file import OggOpusReader, OggOpusWriter, WriterConfig
from oggle.ogg import Page, PagePolicy, parse_page


def _sine_i16(
    rate: SampleRate, channels: Channels, frames: int, freq_hz: float
) -> NDArray[np.int16]:
    t = np.arange(frames, dtype=np.float64) / float(rate.hz)
    left = np.rint(np.sin(2.0 * math.pi * freq_hz * t) * 12_000.0).astype(np.int16)
    if channels == Channels.MONO:
        return left
    right = np.rint(np.sin(2.0 * math.pi * (freq_hz * 1.5) * t) * 10_000.0).astype(np.int16)
    inter = np.empty(frames * 2, dtype=np.int16)
    inter[0::2] = left
    inter[1::2] = right
    return inter


def _snr_db(ref: NDArray[np.int16], dec: NDArray[np.int16]) -> float:
    a = ref.astype(np.float64)
    b = dec.astype(np.float64)
    sig = float(np.sum(a * a))
    err = float(np.sum((a - b) ** 2))
    return 10.0 * math.log10(sig / max(err, 1e-12))


def _encode_bytes(pcm: NDArray[np.int16], cfg: WriterConfig) -> bytes:
    buf = io.BytesIO()
    with OggOpusWriter(buf, cfg) as w:
        step = 137 * 2  # always even so mono & stereo remain channel-aligned
        for off in range(0, pcm.size, step):
            w.write_i16(pcm[off : off + step])
    return buf.getvalue()


def test_roundtrip_8k_16k_48k_exact_length_and_snr() -> None:
    for rate in (SampleRate.HZ_8000, SampleRate.HZ_16000, SampleRate.HZ_48000):
        for channels in (Channels.MONO, Channels.STEREO):
            frames = (rate.hz * 6 // 10) + 73
            src = _sine_i16(rate, channels, frames, 440.0)
            cfg = WriterConfig(
                encoder=EncoderConfig(
                    sample_rate=rate,
                    channels=channels,
                    application=Application.AUDIO,
                    bitrate_bps=64_000,
                )
            )
            data = _encode_bytes(src, cfg)
            with OggOpusReader(io.BytesIO(data), rate) as r:
                assert r.channels == channels
                assert r.head.channels == channels.count
                assert r.head.pre_skip > 0
                decoded = r.read_all_i16()
            assert decoded.size == src.size
            skip = (rate.hz // 25) * channels.count
            tail = (rate.hz // 100) * channels.count
            snr = _snr_db(src[skip : src.size - tail], decoded[skip : decoded.size - tail])
            assert snr > 20.0, f"{rate} {channels}: snr={snr:.1f} dB"


def test_roundtrip_empty_and_tiny_streams() -> None:
    for frames in (0, 1, 17, 319, 320, 321):
        src = _sine_i16(SampleRate.HZ_16000, Channels.MONO, frames, 300.0)
        data = _encode_bytes(src, WriterConfig())
        with OggOpusReader(io.BytesIO(data), SampleRate.HZ_16000) as r:
            out = r.read_all_i16()
        assert out.size == src.size


def test_cross_rate_decode_scales_sample_count() -> None:
    src = _sine_i16(SampleRate.HZ_48000, Channels.MONO, 24_000, 500.0)
    data = _encode_bytes(src, WriterConfig(encoder=EncoderConfig(sample_rate=SampleRate.HZ_48000)))
    for out_rate in (SampleRate.HZ_8000, SampleRate.HZ_16000, SampleRate.HZ_48000):
        with OggOpusReader(io.BytesIO(data), out_rate) as r:
            out = r.read_all_i16()
        assert out.size == out_rate.hz // 2


def test_encoder_determinism() -> None:
    src = _sine_i16(SampleRate.HZ_16000, Channels.MONO, 8_000, 440.0)
    assert _encode_bytes(src, WriterConfig()) == _encode_bytes(src, WriterConfig())


def test_dropped_pages_plc_and_end_trim_resync() -> None:
    # 1) Streaming policy: drop 1 single-packet page in middle -> 1 PLC frame, exact total length.
    src1 = _sine_i16(SampleRate.HZ_16000, Channels.MONO, 16_000, 440.0)
    data1 = _encode_bytes(src1, WriterConfig(page_policy=PagePolicy.streaming()))
    pages1 = _split_pages(data1)
    damaged1 = b"".join(p for i, p in enumerate(pages1) if i != 10)
    with OggOpusReader(io.BytesIO(damaged1), SampleRate.HZ_16000) as r1:
        out1 = r1.read_all_i16()
        assert r1.demux_stats.sequence_gaps == 1
        assert r1.plc_frames == 1
    assert out1.size == src1.size

    # 2) File policy (~1s/page): drop page 3 of a 3.5s + 73 stream -> granule resync on page 4
    #    preserves exact 73-sample end trim on EOS page 5.
    frames2 = 16_000 * 3 + 8_073
    src2 = _sine_i16(SampleRate.HZ_16000, Channels.MONO, frames2, 440.0)
    data2 = _encode_bytes(src2, WriterConfig())
    pages2 = _split_pages(data2)
    assert len(pages2) >= 6
    damaged2 = b"".join(p for i, p in enumerate(pages2) if i != 3)
    with OggOpusReader(io.BytesIO(damaged2), SampleRate.HZ_16000) as r2:
        out2 = r2.read_all_i16()
        assert r2.demux_stats.sequence_gaps == 1
        assert r2.plc_frames == 1
    assert out2.size == frames2 - 16_000 + 320


def _split_pages(data: bytes) -> list[bytes]:
    pages: list[bytes] = []
    off = 0
    while off < len(data):
        res = parse_page(data[off:])
        assert isinstance(res, Page)
        pages.append(data[off : off + res.total_len])
        off += res.total_len
    return pages
