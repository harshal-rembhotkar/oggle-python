# Roadmap (`oggle-python`)

Each milestone ends with: `pytest` green, `ruff check` & `ruff format --check` clean, `mypy --strict` clean, and docs updated.

## M1 — Ogg/Opus file round-trip ✅

- [x] Project scaffold (`pyproject.toml`, `CLAUDE.md`, `AGENTS.md`, `docs/`)
- [x] `audio.py`, `clock.py`, `rng.py` (SplitMix64 bit-identical to Rust `oggle`), `errors.py`
- [x] Ogg CRC-32, zero-copy `memoryview` page parser with resync, push-based `Demuxer`, `Muxer`
- [x] `OpusHead` / `OpusTags` (RFC 7845) and TOC helpers (`packet_samples_48k`, `packet_may_have_fec`)
- [x] `ctypes` `libopus` `Encoder` / `Decoder` (20 ms frames, PLC, in-band FEC)
- [x] Zero-phase-offset polyphase Kaiser-sinc `Resampler` (8/12/16/24/48 kHz + 44.1 kHz)
- [x] `OggOpusWriter` / `OggOpusReader` (lookahead flush, `pre_skip`, granule resync, end trim, PLC)
- [x] `oggle encode` / `oggle decode` CLI (WAV ⇄ Ogg/Opus)
- [x] Tests: unit, 8/16/48 kHz round-trip SNR & alignment, golden Ogg/Opus files (byte-exact with Rust `oggle`), `hypothesis` fuzzing, `tracemalloc` hot-path allocation check, `pytest-benchmark`

## M2 — Streaming encoder/decoder, rings & transports ✅

- [x] Preallocated `SampleRing` & fixed-slot `PacketRing`/`PacketSlot` (`ring.py`)
- [x] 16-byte wire framing (`packet.py`, compatible with Rust `oggle`)
- [x] `StreamEncoder` / `StreamDecoder` with gap PLC/FEC & TOC pre-validation (`stream.py`)
- [x] `Transport` protocol + `MemoryTransport` + `FileTransport` (timestamped packet log)

## M3 — Adaptive jitter buffer & network simulator ✅

- [x] `VirtualClock`-driven `NetworkSim` (delay, jitter, Gilbert–Elliott burst loss, reorder, dup)
- [x] `JitterBuffer` (reordering, dedup, late drop, RFC 3550 EWMA + p95 window, `PopExpand`/shrink, FEC/PLC)
- [x] Deterministic seeded replay & monotonic-sequence property tests

## M4 — Trait/protocol-based VAD ✅

- [x] `Vad` protocol + `VadGate` (onset confirmation, hysteresis, hangover, fixed pre-roll ring)
- [x] `EnergyVad` (adaptive noise floor + ZCR) and 6-band RBJ biquad `SpectralVad` (4 modes)
- [x] Labeled synthetic clip precision/recall tests (>95%) and frame-0 speech detection

## M5 — STT audio chunker ✅

- [x] `Chunker` with pre-roll, endpointing, short-blip filtering, and quietest-frame look-back splits at `max_segment_ms`
- [x] Preallocated NumPy segment buffer + deterministic tests

## M6 — CLI, UDP/WebSocket transports, metrics & examples ✅

- [x] `LatencyHistogram` (1536 fixed HDR-style buckets, p50/p95/p99) & `PipelineMetrics`
- [x] Non-blocking `UdpTransport` and synchronous RFC 6455 binary `WsTransport`
- [x] `oggle record`, `oggle play`, `oggle chunk`, `oggle bench` (`sim`, `memory`, `udp`, `ws`)
- [x] Standalone `examples/` scripts, `README.md`, `tracemalloc` alloc checks, and `pytest-benchmark` suite

## Later

- Optional Silero VAD (`onnxruntime`) implementing `oggle.vad.Vad`
- Optional `sounddevice` / PortAudio live microphone/speaker backend for `record`/`play`
- Asyncio transport adapter wrapping `Transport`
