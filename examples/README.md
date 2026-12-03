# `oggle-python` Examples

Run any example directly from the repository root with `uv run`:

```bash
uv run python examples/file_roundtrip.py
uv run python examples/jitter_sim.py
uv run python examples/stt_chunker.py
uv run python examples/udp_loopback.py
uv run python examples/ws_loopback.py
```

| Script | Demonstrates |
|---|---|
| `file_roundtrip.py` | 48 kHz → 16 kHz polyphase resampling, RFC 7845 Ogg/Opus encode/decode (`pre_skip`, end-granule trim, SNR) |
| `jitter_sim.py` | Seeded `VirtualClock` + `NetworkSim` (choppy mobile profile) → adaptive `JitterBuffer` → `Decoder` + p50/p95/p99 `LatencyHistogram` |
| `stt_chunker.py` | Continuous 16 kHz stream with pauses + long speech → `SpectralVad` + `Chunker` (pre-roll, endpointing, quiet-frame max-length split) |
| `udp_loopback.py` | Two-thread real-time pipeline over loopback `UdpTransport` + 16-byte wire framing |
| `ws_loopback.py` | Loopback RFC 6455 binary `WsTransport` (server + client) with RTT p50/p95/p99 latency |
