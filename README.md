# oggle-python

A real-time voice streaming pipeline in Python (mirroring the Rust [`oggle`](https://github.com/harshal-rembhotkar/oggle) architecture with full wire & Ogg/Opus compatibility): RFC 7845 Ogg/Opus codec, polyphase resampling, preallocated ring buffers, adaptive jitter buffering with PLC/FEC, protocol-based VAD, an STT speech chunker, pluggable transports, CLI tooling, and latency metrics.

## Use Cases

- **Real-Time Voice AI & STT Front-Ends**: Stream 20 ms Opus audio over WebSocket/UDP, decode with PLC/FEC, run VAD (`SpectralVad`/`EnergyVad`, or plug in Silero ONNX via the `Vad` protocol), and emit cleanly endpointed 16 kHz speech segments with pre-roll and quiet-frame max-length splitting ready for Whisper, Deepgram, or custom Python ASR pipelines.
- **Low-Latency VoIP & Mobile Audio**: Encode/decode 8/16/48 kHz voice with preallocated buffers and absorb mobile/Wi-Fi jitter, reordering, duplicates, and burst packet loss via the adaptive `JitterBuffer`.
- **Rust ↔ Python Interoperability**: Stream from a Rust `oggle` edge client over UDP, WebSocket, or Ogg/Opus directly into a Python `oggle-python` AI/STT server — identical RFC 7845 Ogg framing, 16-byte datagram wire header (`"OG"`), packet log format (`"OGPL"`), and SplitMix64 `SimRng`.
- **Offline Audio Segmentation & Transcoding**: Resample between 8/16/44.1/48 kHz with zero phase offset, convert WAV ⇄ Ogg/Opus (`oggle encode`/`decode`), or slice recordings into timestamped utterance WAV clips + JSON manifests (`oggle chunk`).
- **Deterministic Network QA & Benchmarking**: Replay delay, jitter, Gilbert–Elliott burst loss, reorder, and duplication identically from a single `u64` seed using `VirtualClock` + `NetworkSim`, and inspect p50/p95/p99 latency via `LatencyHistogram`.

## Features

- **Codec & Container (`oggle.ogg`, `oggle.opus`, `oggle.codec`)**: System `libopus` via stdlib `ctypes` (`Encoder`/`Decoder` with 20 ms frames, PLC, in-band FEC), pure-Python push-based Ogg muxer/demuxer (`memoryview` zero-copy page parsing, resync, empty EOS tracking), and RFC 7845 `OpusHead`/`OpusTags`, `pre_skip`, granule resync, and end-trimming.
- **Resampler (`oggle.resample`)**: Zero-phase-offset rational polyphase Kaiser-windowed sinc resampler in NumPy (≥ 50 dB passband SNR, ≥ 70 dB stopband attenuation).
- **Streaming & Rings (`oggle.ring`, `oggle.packet`, `oggle.stream`)**: Preallocated `SampleRing` and fixed-size `PacketRing`/`PacketSlot`, 16-byte big-endian wire framing, `StreamEncoder` & `StreamDecoder` with bounded PLC & in-band FEC.
- **Adaptive Jitter Buffer & Sim (`oggle.jitter`, `oggle.sim`)**: RFC 3550 EWMA + 64-sample p95 target depth, reordering, duplicate/late rejection, adaptive `PopExpand`/shrink, and seeded `NetworkSim`.
- **VAD & STT Chunker (`oggle.vad`, `oggle.chunker`)**: `Vad` protocol, `VadGate` (onset confirmation, hysteresis, hangover, pre-roll ring), `EnergyVad`, 6-band RBJ biquad `SpectralVad` (4 modes), and `Chunker` with quietest-frame look-back splits.
- **Transports (`oggle.transport`)**: Non-allocating `Transport` protocol with `MemoryTransport`, timestamped `FileTransport`, non-blocking `UdpTransport`, and zero-dependency RFC 6455 binary `WsTransport`.
- **Observability & CLI (`oggle.metrics`, `oggle.cli`)**: HDR-style 1536-bucket `LatencyHistogram` (p50/p95/p99) and `oggle` CLI (`encode`, `decode`, `record`, `play`, `chunk`, `bench`).

## Prerequisites

- Python 3.11+
- System `libopus` shared library (`libopus.so.0` on Linux, `libopus.dylib` on macOS, `opus.dll` on Windows; override path with `OGGLE_LIBOPUS`)
- [`uv`](https://docs.astral.sh/uv/) (or `pip install -e .`)

## Setup, Test & Benchmark

```bash
uv sync --dev
uv run pytest                                       # unit, round-trip, golden, hypothesis fuzz, tracemalloc alloc
uv run pytest tests/test_golden.py                  # golden Ogg/Opus files only
uv run pytest tests/test_bench.py --benchmark-enable  # pytest-benchmark microbenchmarks
uv run ruff check . && uv run ruff format --check .
uv run mypy src
```

## CLI Usage

```bash
# WAV <-> Ogg/Opus (auto-resamples when needed)
uv run oggle encode input.wav output.opus --rate 16000 --bitrate 24000
uv run oggle decode output.opus decoded.wav --rate 16000

# Record raw s16le stdin (or a synthetic test tone) to Ogg/Opus
uv run oggle record out.opus --rate 16000 --tone-hz 440 --duration-ms 1000

# Play (decode) to raw s16le stdout or WAV
uv run oggle play out.opus --rate 16000 --out-wav played.wav

# Segment speech into WAV clips + JSON manifest for STT
uv run oggle chunk speech.opus --out-dir ./segments --vad spectral --max-ms 15000

# End-to-end streaming benchmark with p50/p95/p99 latency reporting
uv run oggle bench --transport sim --profile mobile --frames 500 --seed 42
uv run oggle bench --transport udp --frames 500
uv run oggle bench --transport ws  --frames 500
```

## Examples

See [examples/README.md](examples/README.md):

```bash
uv run python examples/file_roundtrip.py
uv run python examples/jitter_sim.py
uv run python examples/stt_chunker.py
uv run python examples/udp_loopback.py
uv run python examples/ws_loopback.py

# AgentDuet Python SDK integration (VoiceModel + VAD/barge-in, stereo Opus call recorder, adapter tap)
uv run --extra agentduet python examples/agentduet_voice_model.py --demo
uv run --extra agentduet python examples/agentduet_call_recorder.py --demo
uv run --extra agentduet python examples/agentduet_recording_wrapper.py --demo
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/ROADMAP.md](docs/ROADMAP.md)
- [docs/DECISIONS.md](docs/DECISIONS.md)
- [CLAUDE.md](CLAUDE.md) / [AGENTS.md](AGENTS.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
