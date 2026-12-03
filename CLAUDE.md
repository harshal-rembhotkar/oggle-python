# CLAUDE.md — working conventions for `oggle-python`

`oggle-python` is the Python implementation of the `oggle` real-time voice streaming
pipeline: RFC 7845 Ogg/Opus encode/decode, polyphase resampling, preallocated ring
buffers, adaptive jitter buffer with PLC/FEC, trait/protocol-based VAD, STT chunker,
pluggable transports, CLI, and latency metrics.

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before making structural changes and
record non-obvious choices in [docs/DECISIONS.md](docs/DECISIONS.md).
[AGENTS.md](AGENTS.md) carries the same conventions for other coding agents; keep both
files in sync.

## Build, lint, test & benchmark

```bash
uv sync --dev                                    # install package + dev tools in .venv
uv run pytest                                    # unit + integration + golden + hypothesis + alloc tests
uv run pytest tests/test_golden.py               # golden Ogg/Opus tests only
UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py  # regenerate goldens (review diff!)
uv run pytest tests/test_bench.py --benchmark-enable  # pytest-benchmark suite
uv run ruff check .                              # lint
uv run ruff format --check .                     # format check
uv run mypy src                                  # strict type checking
uv run oggle --help                              # CLI
```

Runtime dependency on the OS: shared `libopus` (`libopus.so.0` on Linux, `libopus.dylib`
on macOS, `opus.dll` on Windows), loaded via `ctypes`. Override with `OGGLE_LIBOPUS=/path/to/libopus`.

## Code style

- Python 3.11+, `src/oggle/` layout, full type annotations (`mypy --strict` clean).
- `ruff` lint + format clean (100-char line length).
- **Pure, deterministic core**: `oggle` core modules never call `time.monotonic()` /
  `time.time()`, spawn threads, or touch `random`. Time comes from `Clock` (`VirtualClock`
  in tests); randomness comes from seeded `SimRng` (SplitMix64, bit-identical to Rust `oggle`).
- Errors: typed exception hierarchy rooted at `OggleError` (`OggError`, `OpusHeadError`,
  `CodecError`, `FileError`, `PacketError`, `TransportError`).
- Units go in names: `_samples`, `_ms`, `_us`, `_hz`, `_48k`.
- Granule positions and internal timestamps are always 48 kHz ticks (RFC 7845).
- Untrusted input (Ogg bytes, headers, packets) must never raise unhandled crashes (`IndexError`,
  `ValueError`, `struct.error`); return typed errors or resync cleanly.

## Real-time rule: no blocking or per-frame heap churn in the audio path

The **audio path** is everything that runs once per 20 ms frame or packet:
`Encoder.encode_into`, `Decoder.decode_into`, `Resampler.process`, `Muxer.write_packet`,
`Demuxer.feed`/`next_packet`, ring push/pop, jitter buffer `push`/`pop`, VAD `speech_probability`,
`Chunker.push_frame`, `LatencyHistogram.record_us`.

On the audio path you must NOT:
- dynamically grow buffers (`bytes` concatenation in loops, `list.append` of samples, fresh
  `bytearray`/`np.ndarray` allocations per frame);
- acquire locks, sleep, or perform blocking I/O;
- format log strings (bump integer counters instead).

Instead: preallocate `bytearray`, `memoryview`, `ctypes` buffers, and NumPy arrays at
construction, write into caller-provided buffers (`*_into` / `out` views), and keep
steady-state memory growth flat. Enforced by `tests/test_hotpath_alloc.py` using `tracemalloc`.

## Docs

Update `docs/ARCHITECTURE.md` on module changes, `docs/ROADMAP.md` as milestones land, and
append ADRs to `docs/DECISIONS.md` for non-obvious trade-offs.
