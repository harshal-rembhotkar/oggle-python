# `oggle-python` Examples

Run any core example directly from the repository root with `uv run`:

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

## AgentDuet SDK Integration Examples

[AgentDuet](https://agentduet.com) handles real-time telephony & WhatsApp call routing (`VoiceAgent`, `VoiceModel`, `SessionManager`, `Call`), while `oggle` supplies local Opus/Ogg compression, VAD, instant barge-in, STT utterance chunking, and latency histograms.

Install the optional `agentduet` extra and run any example in offline `--demo` mode (no API keys needed) or `--live` mode (with `AGENTDUET_API_KEY` + `AGENTDUET_CONNECTOR_UUID`):

```bash
uv sync --extra agentduet
uv run --extra agentduet python examples/agentduet_voice_model.py --demo
uv run --extra agentduet python examples/agentduet_call_recorder.py --demo
uv run --extra agentduet python examples/agentduet_recording_wrapper.py --demo
```

| Script | Demonstrates |
|---|---|
| `agentduet_voice_model.py` | Custom `agentduet.VoiceModel` / `ModelSession` backed by `SampleRing`, `SpectralVad`, local `Interrupted` barge-in, and `Chunker` utterance endpointing |
| `agentduet_call_recorder.py` | Low-level `SessionManager` / `Call` (`call.spy()` or `call.answer()`) archiving caller (L) + callee (R) PCM streams into a single stereo RFC 7845 `.opus` file (~15× smaller than raw PCM) |
| `agentduet_recording_wrapper.py` | Zero-code-change `VoiceModel` decorator (`OggleTapModel`) wrapping any adapter (e.g. `GeminiLive`, `OpenAIRealtime`) for `.opus` call archiving, utterance clip extraction, and endpoint-to-first-audio latency metrics |
