"""Example: 48 kHz -> 16 kHz resampling, RFC 7845 Ogg/Opus round-trip, and SNR verification.

Run: ``uv run python examples/file_roundtrip.py``
"""

from __future__ import annotations

import io
import math

import numpy as np

from oggle.audio import Channels, SampleRate, f32_to_i16
from oggle.codec import Application, EncoderConfig
from oggle.file import OggOpusReader, OggOpusWriter, WriterConfig
from oggle.resample import Resampler


def main() -> None:
    src_48k = (
        0.4 * np.sin(2.0 * math.pi * 440.0 * np.arange(48_000, dtype=np.float64) / 48_000.0)
    ).astype(np.float32)

    r = Resampler(48_000, 16_000, 1)
    pcm_16k_f = np.empty(r.output_len(src_48k.size), dtype=np.float32)
    scratch = np.empty(1024, dtype=np.float32)
    pos = written = 0
    while pos < src_48k.size:
        ci, co = r.process(src_48k[pos:], scratch)
        pos += ci
        pcm_16k_f[written : written + co] = scratch[:co]
        written += co
    while (co := r.flush(scratch)) > 0:
        pcm_16k_f[written : written + co] = scratch[:co]
        written += co
    pcm_16k = f32_to_i16(pcm_16k_f[:written])

    cfg = WriterConfig(
        encoder=EncoderConfig(
            sample_rate=SampleRate.HZ_16000,
            channels=Channels.MONO,
            application=Application.AUDIO,
            bitrate_bps=32_000,
        ),
        vendor="oggle-python-example",
        comments=["TITLE=440Hz Tone"],
    )
    buf = io.BytesIO()
    with OggOpusWriter(buf, cfg) as writer:
        writer.write_i16(pcm_16k)
    ogg_bytes = buf.getvalue()

    with OggOpusReader(io.BytesIO(ogg_bytes), SampleRate.HZ_16000) as reader:
        decoded = reader.read_all_i16()
        pages = reader.demux_stats.pages
        pre_skip = reader.head.pre_skip

    skip = 640
    a = pcm_16k[skip:].astype(np.float64)
    b = decoded[skip:].astype(np.float64)
    snr_db = 10.0 * math.log10(float(np.sum(a * a)) / max(float(np.sum((a - b) ** 2)), 1e-12))
    print(
        f"encoded {pcm_16k.size} samples -> {len(ogg_bytes)} Ogg/Opus bytes "
        f"({pages} pages, pre_skip={pre_skip} ticks)"
    )
    print(
        f"decoded {decoded.size} samples (exact match: {decoded.size == pcm_16k.size}), "
        f"SNR = {snr_db:.1f} dB"
    )


if __name__ == "__main__":
    main()
