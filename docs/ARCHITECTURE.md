# Architecture (`oggle-python`)

> Status: Milestones 1 through 6 completed (full Ogg/Opus codec, polyphase resampling,
> preallocated rings & streaming, adaptive jitter buffer & seeded network sim, protocol-based
> VAD, STT chunker, HDR-style latency histograms, Memory/File/UDP/WebSocket transports, CLI,
> and examples).

## Goals

1. Low-latency voice pipeline in modern Python 3.11+: 20 ms Opus frames, RFC 7845 Ogg/Opus, 8/16/48 kHz (+44.1 kHz).
2. Wire- and format-compatible with the Rust [`oggle`](https://github.com/harshal-rembhotkar/oggle) implementation (same Ogg framing, 16-byte wire header, SplitMix64 `SimRng`, and 48 kHz granule clock).
3. Hot-path discipline: preallocated `bytearray` / `memoryview` / NumPy buffers, zero per-frame buffer growth or locks on the audio path.
4. Deterministic core: time via `Clock`/`VirtualClock`, randomness via `SimRng(seed)` so any network scenario replays identically.

## Package layout

```
oggle-python/
├── src/oggle/
│   ├── __init__.py       public exports
│   ├── errors.py         OggleError hierarchy (OggError, OpusHeadError, CodecError, FileError, ...)
│   ├── audio.py          SampleRate, Channels, FrameDuration, i16 <-> f32 helpers
│   ├── clock.py          Clock protocol + VirtualClock (µs)
│   ├── rng.py            SimRng (SplitMix64, bit-identical to Rust oggle)
│   ├── ogg/
│   │   ├── crc.py        Ogg CRC-32 (poly 0x04C11DB7, precomputed 256-entry table)
│   │   ├── page.py       zero-copy memoryview page parser with resync + page serializer
│   │   ├── demux.py      push-based Demuxer (fixed bytearray, multi-page assembly, gap detection, empty EOS)
│   │   └── mux.py        Muxer (lacing, continued packets, PagePolicy FILE/STREAMING)
│   ├── opus/
│   │   ├── head.py       OpusHead / OpusTags (RFC 7845 §5)
│   │   └── toc.py        packet_samples_48k, packet_may_have_fec (RFC 6716 §3.1)
│   ├── codec/
│   │   └── opus.py       ctypes binding to system libopus (Encoder, Decoder, PLC, FEC)
│   ├── resample.py       rational polyphase Kaiser-windowed sinc resampler (NumPy, zero phase offset)
│   ├── file.py           OggOpusWriter / OggOpusReader (pre_skip, granule resync, end trimming, PLC)
│   ├── ring.py           preallocated SampleRing & fixed-slot PacketRing/PacketSlot
│   ├── packet.py         16-byte big-endian wire header ("OG", ver/flags, seq, timestamp_48k)
│   ├── stream.py         StreamEncoder / StreamDecoder (gap PLC/FEC, TOC pre-validation)
│   ├── transport/        Transport protocol; Memory, File log, UDP, RFC 6455 WebSocket
│   ├── jitter.py         adaptive JitterBuffer (RFC 3550 EWMA + p95, PopExpand/shrink, FEC/PLC)
│   ├── sim.py            seeded NetworkSim (delay, jitter, Gilbert–Elliott loss, reorder, dup)
│   ├── vad/              Vad protocol, VadGate (hangover + pre-roll), EnergyVad, SpectralVad
│   ├── chunker.py        STT speech segmenter (endpointing, quiet-frame max-length split)
│   ├── metrics.py        HDR-style fixed-bucket LatencyHistogram (p50/p95/p99)
│   └── cli.py            `oggle` CLI: encode, decode, record, play, chunk, bench
├── examples/             standalone runnable scripts
├── tests/                unit, round-trip, golden, hypothesis fuzz, tracemalloc alloc, pytest-benchmark
└── docs/
```

Runtime dependencies are intentionally minimal: **NumPy** plus the system `libopus` shared library via stdlib `ctypes`.

## Data flow

```mermaid
flowchart LR
    subgraph Sender
        MIC["WAV / Stdin"] --> RS1["Resampler (8/16/48k)"]
        RS1 --> FR["20 ms Framer"]
        FR --> ENC["Opus Encoder (ctypes libopus)"]
        ENC --> MUX["Ogg Muxer / Wire Header"]
    end
    MUX --> TX["Transport (Memory, File, UDP, WS)"]
    TX --> DEMUX
    subgraph Receiver
        DEMUX["Ogg Demuxer"] --> JB["Jitter Buffer (M3)"]
        JB --> DEC["Opus Decoder + PLC/FEC"]
        DEC --> RS2["Resampler -> 16k"]
        RS2 --> VAD["VAD + Pre-roll/Hangover (M4)"]
        VAD --> CH["STT Chunker (M5)"]
        CH --> STT["Speech Segments"]
    end
```

## Milestone 1 design

- **Ogg (`ogg/`)**: CRC-32 with precomputed 256-entry table. `parse_page(memoryview)` is zero-copy and never raises on corrupt bytes — it returns `Page`, `NeedMore`, or `Skip(n)` to resync on `OggS`. `Demuxer` uses a fixed `2 * MAX_PAGE_LEN` `bytearray` and a preallocated packet assembly `bytearray` capped by `max_packet_size`, tracks empty EOS pages, and handles duplicate/out-of-order page sequences cleanly. `Muxer` writes into preallocated `bytearray` buffers and flushes per `PagePolicy` (`FILE` ≈ 1 s/page, `STREAMING` = 1 packet/page).
- **Opus & Codec (`opus/`, `codec/`)**: `OpusHead`/`OpusTags` parse and serialize per RFC 7845. `Encoder` and `Decoder` wrap system `libopus` via `ctypes` with `encode_into` / `decode_into` / `decode_fec_into` writing directly into preallocated NumPy/buffer objects.
- **Resampler (`resample.py`)**: Rational polyphase Kaiser-windowed sinc (`L/M`), choosing `center = discard * M` so group delay is an exact integer number of output samples (zero phase offset). Taps and doubled circular history are preallocated `np.float32` arrays.
- **File I/O (`file.py`)**: `OggOpusWriter` flushes encoder lookahead (`pre_skip`) and sets the exact RFC 7845 end-trimming EOS granule. `OggOpusReader` tracks `pre_skip` independently of granule offsets, resyncs `decoded_48k` on non-EOS page granules across gaps, applies `output_gain_q8`, and synthesizes PLC frames on sequence gaps.
