# Design Decisions (ADR Log)

Format: context → decision → consequences. Append new entries; supersede rather than edit.

## ADR-001: System `libopus` via stdlib `ctypes`

**Context.** We need full RFC 6716 Opus encode/decode with PLC and in-band FEC without
requiring a C compiler or CMake at install time. Options: `opuslib` (unmaintained),
`pyogg` (pull-only, allocates per call), `cffi` ABI/API mode, or stdlib `ctypes`.

**Decision.** Write a thin, typed `ctypes` wrapper in `oggle.codec.opus` loading the
system `libopus` shared library (`libopus.so.0` / `libopus.dylib` / `opus.dll`, overridable
via `OGGLE_LIBOPUS`).

**Consequences.** Zero build-time C toolchain required; works directly on NumPy / `ctypes`
buffers with zero copies (`encode_into` / `decode_into`). Users must have `libopus`
installed on the OS (standard on Linux/macOS package managers).

## ADR-002: Pure-Python push-based Ogg container with `memoryview`

**Context.** Existing Python Ogg wrappers are pull-based and allocate fresh `bytes` per
packet, offering no back-pressure or resync control.

**Decision.** Implement RFC 3533 CRC-32, page parsing, push-based `Demuxer`, and `Muxer`
in pure Python (`oggle.ogg`) using fixed `bytearray` buffers and `memoryview` slices,
mirroring the Rust `oggle-core::ogg` design (including empty EOS page tracking and signed
wrapping sequence-gap accounting).

**Consequences.** Zero extra dependencies, identical framing to Rust `oggle`, and hardened
against corrupt input via `hypothesis` fuzzing.

## ADR-003: Exact integer group-delay polyphase resampler in NumPy

**Context.** Voice pipelines frequently convert between 8, 16, 44.1, and 48 kHz. `scipy`
is a heavy dependency (~100 MB) and not streaming-friendly.

**Decision.** Implement a streaming rational polyphase Kaiser-windowed sinc resampler
(`oggle.resample`) using only `numpy`, choosing `center = discard * M` so group delay is
an exact integer number of output samples (zero phase offset).

**Consequences.** Tiny dependency footprint (NumPy only), deterministic output, and ≥ 50 dB
passband SNR / ≥ 70 dB stopband attenuation.

## ADR-004: Wire & PRNG compatibility with Rust `oggle`

**Context.** Users may interoperate between Rust `oggle` and `oggle-python` (e.g., Rust
edge device streaming to Python AI/STT server, or sharing test seeds and `.opus` files).

**Decision.** Keep Ogg/Opus framing (RFC 7845), 16-byte datagram wire header (`"OG"`),
packet log header (`"OGPL"`), and SplitMix64 `SimRng` bit-identical between both repos.

## ADR-005: Hot-path allocation discipline verified via `tracemalloc`

**Context.** Python cannot intercept `malloc` globally like Rust's `#[global_allocator]`,
yet per-frame buffer churn causes GC pauses in real-time voice servers.

**Decision.** Preallocate all scratch `bytearray`, `ctypes`, and NumPy buffers at object
construction and expose `*_into` APIs. `tests/test_hotpath_alloc.py` runs steady-state
loops under `tracemalloc` and asserts flat net memory growth (0 net bytes retained and
minimal transient Python wrapper overhead per frame).
