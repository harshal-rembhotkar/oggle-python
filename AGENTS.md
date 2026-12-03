# AGENTS.md — conventions for coding agents working on `oggle-python`

This file mirrors [CLAUDE.md](CLAUDE.md). If you change one, change the other.

## Project

Real-time voice streaming pipeline in Python: RFC 7845 Ogg/Opus codec (`libopus` via
`ctypes`), pure-Python Ogg mux/demux, 8/16/48 kHz polyphase resampling, preallocated ring
buffers, adaptive jitter buffer with PLC/FEC, protocol-based VAD, STT chunker, pluggable
transports, CLI, latency metrics. Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Plan: [docs/ROADMAP.md](docs/ROADMAP.md). Rationale: [docs/DECISIONS.md](docs/DECISIONS.md).

## Commands

| Task | Command |
|---|---|
| Setup env | `uv sync --dev` |
| All tests | `uv run pytest` |
| Golden tests | `uv run pytest tests/test_golden.py` |
| Regenerate goldens | `UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py` |
| Lint | `uv run ruff check .` |
| Format | `uv run ruff format .` |
| Type check | `uv run mypy src` |
| Benchmarks | `uv run pytest tests/test_bench.py --benchmark-enable` |
| CLI | `uv run oggle --help` |

Requires system `libopus` (`libopus.so.0` / `libopus.dylib` / `opus.dll`; override with
`OGGLE_LIBOPUS`).

## Rules

1. **No blocking or per-frame heap churn in the audio path.** Preallocate `bytearray`,
   `memoryview`, `ctypes`, and NumPy buffers at construction; write into caller-provided
   buffers; never lock, sleep, do blocking I/O, or format strings per frame. Enforced by
   `tests/test_hotpath_alloc.py` (`tracemalloc`) — register new hot-path APIs there.
2. **Core is pure and deterministic.** No wall clock, threads, or unseeded randomness in
   core modules. Time = `Clock` (`VirtualClock` in tests); randomness = seeded `SimRng`
   (SplitMix64). Any jitter/loss scenario must replay identically from its `u64` seed.
3. **Untrusted input never crashes.** Parsers return typed errors or resync, backed by
   `hypothesis` property/fuzz tests.
4. **Style:** Python 3.11+, `ruff` clean, `mypy --strict` clean, typed exceptions under
   `OggleError`, units in names (`_ms`, `_us`, `_hz`, `_samples`, `_48k`).
5. **Tests with every change;** regression tests for every bug fix; golden files only
   regenerated deliberately.
6. **Docs move with the code:** architecture → `ARCHITECTURE.md`; milestones → `ROADMAP.md`;
   non-obvious choices → ADR in `DECISIONS.md`.
