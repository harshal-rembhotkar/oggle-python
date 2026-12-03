"""Golden Ogg & Ogg/Opus tests (container byte-exact + codec decode SNR).

Regenerate deliberately with: ``UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py``.
"""

from __future__ import annotations

import io
import math
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from oggle.audio import Channels, SampleRate
from oggle.codec import Application, EncoderConfig
from oggle.file import OggOpusReader, OggOpusWriter, WriterConfig
from oggle.ogg import Demuxer, Muxer, PagePolicy

GOLDEN_DIR = Path(__file__).parent / "golden"


def _update_mode() -> bool:
    return os.environ.get("UPDATE_GOLDEN") in ("1", "true")


def _build_container_golden() -> bytes:
    mux = Muxer(0x0000_0001, PagePolicy.file())
    sink = io.BytesIO()
    mux.write_header_packet(b"SyntheticHead\x01\x00", sink)
    mux.write_header_packet(b"SyntheticTags\x00", sink)
    sizes = [0, 10, 255, 256, 700, 17]
    for i, sz in enumerate(sizes):
        pkt = bytes(((i * 37 + j * 11) & 0xFF) for j in range(sz))
        mux.write_packet(pkt, (i + 1) * 960, i == len(sizes) - 1, sink)
    return sink.getvalue()


def _tone_i16(rate: SampleRate, channels: Channels, frames: int) -> NDArray[np.int16]:
    t = np.arange(frames, dtype=np.float64) / float(rate.hz)
    left = np.rint(np.sin(2.0 * math.pi * 440.0 * t) * 10_000.0).astype(np.int16)
    if channels == Channels.MONO:
        return left
    right = np.rint(np.sin(2.0 * math.pi * 660.0 * t) * 8_000.0).astype(np.int16)
    inter = np.empty(frames * 2, dtype=np.int16)
    inter[0::2] = left
    inter[1::2] = right
    return inter


def _snr_db(ref: NDArray[np.int16], dec: NDArray[np.int16]) -> float:
    a = ref.astype(np.float64)
    b = dec.astype(np.float64)
    return 10.0 * math.log10(float(np.sum(a * a)) / max(float(np.sum((a - b) ** 2)), 1e-12))


def _build_opus_golden(rate: SampleRate, channels: Channels, frames: int) -> bytes:
    pcm = _tone_i16(rate, channels, frames)
    cfg = WriterConfig(
        encoder=EncoderConfig(
            sample_rate=rate,
            channels=channels,
            application=Application.AUDIO,
            bitrate_bps=48_000,
        ),
        serial=0x0661_E001,
        vendor="oggle-golden",
        comments=["TITLE=golden-tone"],
    )
    buf = io.BytesIO()
    with OggOpusWriter(buf, cfg) as w:
        w.write_i16(pcm)
    return buf.getvalue()


def test_container_golden_is_byte_exact() -> None:
    path = GOLDEN_DIR / "container_synthetic.ogg"
    generated = _build_container_golden()
    if _update_mode():
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(generated)
        return
    committed = path.read_bytes()
    assert generated == committed

    d = Demuxer()
    off = 0
    count = 0
    while off < len(committed):
        off += d.feed(committed[off:])
        while d.next_packet() is not None:
            count += 1
    assert count == 8
    assert d.stats.bytes_skipped == 0


def test_opus_golden_16k_mono() -> None:
    frames = 8_050
    path = GOLDEN_DIR / "tone_16k_mono.opus"
    if _update_mode():
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_build_opus_golden(SampleRate.HZ_16000, Channels.MONO, frames))
        return
    committed = path.read_bytes()
    with OggOpusReader(io.BytesIO(committed), SampleRate.HZ_16000) as r:
        assert r.head.channels == 1
        assert r.head.input_sample_rate == 16_000
        assert r.tags.vendor == "oggle-golden"
        assert r.tags.comments == ["TITLE=golden-tone"]
        decoded = r.read_all_i16()
        assert r.demux_stats.bytes_skipped == 0
    ref = _tone_i16(SampleRate.HZ_16000, Channels.MONO, frames)
    assert decoded.size == ref.size
    assert _snr_db(ref[640 : frames - 160], decoded[640 : frames - 160]) > 20.0


def test_opus_golden_48k_stereo() -> None:
    frames = 24_123
    path = GOLDEN_DIR / "tone_48k_stereo.opus"
    if _update_mode():
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_build_opus_golden(SampleRate.HZ_48000, Channels.STEREO, frames))
        return
    committed = path.read_bytes()
    with OggOpusReader(io.BytesIO(committed), SampleRate.HZ_48000) as r:
        assert r.head.channels == 2
        assert r.head.input_sample_rate == 48_000
        decoded = r.read_all_i16()
        assert r.demux_stats.bytes_skipped == 0
    ref = _tone_i16(SampleRate.HZ_48000, Channels.STEREO, frames)
    assert decoded.size == ref.size
    skip = 1920 * 2
    tail = 480 * 2
    assert _snr_db(ref[skip : ref.size - tail], decoded[skip : decoded.size - tail]) > 20.0
