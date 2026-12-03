"""Example: Custom AgentDuet ``VoiceModel`` backed by ``oggle`` VAD, barge-in, and STT chunking.

Bridges ``agentduet.VoiceAgent`` (phone / WhatsApp telephony transport) to any modular
STT -> LLM -> TTS pipeline using ``oggle`` for local real-time audio framing, spectral
voice activity detection, instant barge-in (``Interrupted``), utterance endpointing, and
DSP latency telemetry.

Offline demo (no credentials required):
    uv run --extra agentduet python examples/agentduet_voice_model.py --demo

Live AgentDuet connector (requires AGENTDUET_API_KEY & AGENTDUET_CONNECTOR_UUID):
    uv run --extra agentduet python examples/agentduet_voice_model.py --live
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

try:
    from agentduet import (
        AudioOut,
        Interrupted,
        ModelEvent,
        ModelSession,
        TranscriptDelta,
        Usage,
        VoiceAgent,
        VoiceModel,
    )
except ImportError as exc:
    raise SystemExit(
        'Missing optional dependency "agentduet". Install with: uv sync --extra agentduet'
    ) from exc

from oggle.chunker import Chunker, ChunkerConfig, Segment
from oggle.metrics import LatencyHistogram
from oggle.ring import SampleRing
from oggle.vad import SpectralVad, VadMode

FRAME_SAMPLES_16K = 320  # 20 ms at 16 kHz mono int16 (640 bytes)
SAMPLE_RATE_HZ = 16_000


@dataclass(slots=True)
class TurnReply:
    """Output of a pluggable STT -> LLM -> TTS turn handler."""

    user_transcript: str
    agent_transcript: str
    reply_pcm_16k: bytes
    input_tokens: int = 0
    output_tokens: int = 0


TurnHandler = Callable[[Segment], Awaitable[TurnReply]]


def _synth_tone_pcm16(freq_hz: float, duration_ms: int, amp: float = 6_000.0) -> bytes:
    n = (SAMPLE_RATE_HZ * duration_ms) // 1000
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE_HZ
    samples = (np.sin(2.0 * math.pi * freq_hz * t) * amp).astype(np.int16)
    return samples.tobytes()


async def _default_turn_handler(segment: Segment) -> TurnReply:
    """Placeholder STT -> LLM -> TTS handler (swap in Whisper/Deepgram + LLM + TTS)."""
    rms = float(np.sqrt(np.mean(segment.samples_16k.astype(np.float64) ** 2)))
    user_text = (
        f"[speech segment #{segment.id}: {segment.duration_ms} ms, "
        f"reason={segment.reason.value}, rms={rms:.0f}]"
    )
    agent_text = f"Heard {segment.duration_ms} ms of speech — ready for your next question."
    return TurnReply(
        user_transcript=user_text,
        agent_transcript=agent_text,
        reply_pcm_16k=_synth_tone_pcm16(520.0, 240),
        input_tokens=max(1, segment.duration_ms // 40),
        output_tokens=16,
    )


class OggleVoiceSession:
    """Per-call ``agentduet.ModelSession`` powered by ``oggle.SpectralVad`` + ``oggle.Chunker``.

    Inbound PCM chunks from ``VoiceAgent`` can arrive in any byte size; ``SampleRing``
    accumulates them into exact 20 ms (320-sample) 16 kHz frames with zero per-frame
    buffer churn.
    """

    def __init__(
        self,
        *,
        turn_handler: TurnHandler,
        chunker_config: ChunkerConfig,
        vad_mode: VadMode = VadMode.LOW_BITRATE,
        greeting_pcm: bytes | None = None,
    ) -> None:
        self._turn_handler = turn_handler
        self._chunker = Chunker(SpectralVad(vad_mode), chunker_config)
        self._ring = SampleRing(FRAME_SAMPLES_16K * 16)
        self._frame = np.zeros(FRAME_SAMPLES_16K, dtype=np.int16)
        self._tail_byte = b""

        self._events: asyncio.Queue[ModelEvent | None] = asyncio.Queue()
        self._tasks: set[asyncio.Task[None]] = set()
        self._agent_speaking = False
        self._closed = False

        self._usage_in = 0
        self._usage_out = 0
        self.dsp_latency_us = LatencyHistogram()
        self.barge_ins = 0

        if greeting_pcm:
            self._agent_speaking = True
            self._events.put_nowait(TranscriptDelta(text="Hello! How can I help?", role="agent"))
            self._events.put_nowait(AudioOut(pcm=greeting_pcm))

    async def push_audio(self, pcm: bytes) -> None:
        if self._closed or not pcm:
            return

        # Keep int16 alignment even if the upstream transport splits on an odd byte.
        if self._tail_byte:
            pcm = self._tail_byte + pcm
            self._tail_byte = b""
        if len(pcm) & 1:
            self._tail_byte = pcm[-1:]
            pcm = pcm[:-1]
        if not pcm:
            return

        samples = np.frombuffer(pcm, dtype="<i2")
        offset = 0
        while offset < samples.size:
            pushed = self._ring.push_slice(samples[offset:])
            offset += pushed
            while len(self._ring) >= FRAME_SAMPLES_16K:
                self._ring.pop_slice(self._frame)
                self._process_frame(self._frame)

    def _process_frame(self, frame: NDArray[np.int16]) -> None:
        t0_ns = time.perf_counter_ns()
        was_in_speech = self._chunker.in_speech
        self._chunker.push_frame(frame, self._on_segment)
        elapsed_us = (time.perf_counter_ns() - t0_ns) // 1_000
        self.dsp_latency_us.record_us(elapsed_us)

        # Instant local barge-in: as soon as VAD latches speech while the agent is talking,
        # tell AgentDuet to flush the outbound audio buffer immediately.
        if self._agent_speaking and not was_in_speech and self._chunker.in_speech:
            self._agent_speaking = False
            self.barge_ins += 1
            self._events.put_nowait(Interrupted())

    def _on_segment(self, segment: Segment) -> None:
        if self._closed:
            return
        task = asyncio.create_task(self._handle_segment(segment))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _handle_segment(self, segment: Segment) -> None:
        reply = await self._turn_handler(segment)
        if self._closed:
            return
        await self._events.put(TranscriptDelta(text=reply.user_transcript, role="user"))
        await self._events.put(TranscriptDelta(text=reply.agent_transcript, role="agent"))

        self._agent_speaking = True
        chunk_bytes = FRAME_SAMPLES_16K * 2 * 5  # 100 ms outbound chunks
        for i in range(0, len(reply.reply_pcm_16k), chunk_bytes):
            if self._closed or not self._agent_speaking:
                break
            await self._events.put(AudioOut(pcm=reply.reply_pcm_16k[i : i + chunk_bytes]))

        self._usage_in += reply.input_tokens
        self._usage_out += reply.output_tokens
        await self._events.put(
            Usage(
                total=self._usage_in + self._usage_out,
                input=self._usage_in,
                output=self._usage_out,
                detail={"utterance_ms": segment.duration_ms},
            )
        )

    async def events(self) -> AsyncIterator[ModelEvent]:
        while True:
            event = await self._events.get()
            if event is None:
                break
            yield event

    async def send_tool_result(self, call_id: str, result: dict[str, object]) -> None:
        del call_id, result

    async def close(self) -> None:
        if self._closed:
            return
        self._chunker.flush(self._on_segment)
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
        self._closed = True
        await self._events.put(None)

    @property
    def chunker_stats(self) -> object:
        return self._chunker.stats


class OggleVoiceModel:
    """Reusable ``agentduet.VoiceModel`` factory opening an :class:`OggleVoiceSession` per call."""

    def __init__(
        self,
        *,
        turn_handler: TurnHandler = _default_turn_handler,
        chunker_config: ChunkerConfig | None = None,
        vad_mode: VadMode = VadMode.LOW_BITRATE,
        greeting_pcm: bytes | None = None,
    ) -> None:
        self._turn_handler = turn_handler
        self._chunker_config = chunker_config or ChunkerConfig(
            min_segment_ms=200,
            max_segment_ms=10_000,
            endpoint_silence_ms=320,
            pre_roll_ms=120,
            split_lookback_ms=500,
        )
        self._vad_mode = vad_mode
        self._greeting_pcm = greeting_pcm

    async def open(self) -> OggleVoiceSession:
        return OggleVoiceSession(
            turn_handler=self._turn_handler,
            chunker_config=self._chunker_config,
            vad_mode=self._vad_mode,
            greeting_pcm=self._greeting_pcm,
        )


def _voiced_pcm_frame(frame_idx: int, amp: float = 7_500.0) -> bytes:
    t = (frame_idx * FRAME_SAMPLES_16K + np.arange(FRAME_SAMPLES_16K, dtype=np.float64)) / 16_000.0
    v = (
        0.5 * np.sin(2.0 * math.pi * 300.0 * t)
        + 0.35 * np.sin(2.0 * math.pi * 750.0 * t)
        + 0.15 * np.sin(2.0 * math.pi * 1400.0 * t)
    )
    return (v * amp).astype(np.int16).tobytes()


async def _run_demo() -> None:
    model = OggleVoiceModel(greeting_pcm=_synth_tone_pcm16(440.0, 200))
    assert isinstance(model, VoiceModel), "OggleVoiceModel must satisfy agentduet.VoiceModel"

    session = await model.open()
    assert isinstance(session, ModelSession), (
        "OggleVoiceSession must satisfy agentduet.ModelSession"
    )

    audio_out_bytes = 0
    interrupted_count = 0

    async def _consume_events() -> None:
        nonlocal audio_out_bytes, interrupted_count
        async for ev in session.events():
            if isinstance(ev, Interrupted):
                interrupted_count += 1
                print("  [event] Interrupted -> VoiceAgent clears outbound audio buffer")
            elif isinstance(ev, TranscriptDelta):
                print(f"  [transcript:{ev.role:5s}] {ev.text}")
            elif isinstance(ev, AudioOut):
                audio_out_bytes += len(ev.pcm)
            elif isinstance(ev, Usage):
                print(
                    f"  [usage] total={ev.total} (in={ev.input}, out={ev.output}, "
                    f"detail={ev.detail})"
                )

    consumer = asyncio.create_task(_consume_events())

    # Simulate a 3.2-second call with two spoken utterances; utterance #1 barges in on greeting.
    silence = bytes(FRAME_SAMPLES_16K * 2)
    for f in range(160):
        if 10 <= f < 45 or 85 <= f < 130:
            await session.push_audio(_voiced_pcm_frame(f))
        else:
            await session.push_audio(silence)
        await asyncio.sleep(0)

    await session.close()
    await consumer

    dsp = session.dsp_latency_us.summary()
    print(
        f"demo complete: barge_ins={interrupted_count}, outbound_pcm={audio_out_bytes} B, "
        f"chunker={session.chunker_stats}"
    )
    print(
        f"oggle per-frame VAD+Chunker latency: "
        f"p50={dsp.p50_us} us, p95={dsp.p95_us} us, p99={dsp.p99_us} us, max={dsp.max_us} us"
    )


def _run_live() -> None:
    async def on_transcript(ev: TranscriptDelta) -> None:
        print(f"[{ev.role}] {ev.text}", flush=True)

    async def on_usage(ev: Usage) -> None:
        print(f"[usage] total={ev.total} in={ev.input} out={ev.output}", flush=True)

    model = OggleVoiceModel(greeting_pcm=_synth_tone_pcm16(440.0, 160))
    # VoiceAgent defaults to 24 kHz; use 16 kHz to match oggle's native wideband Opus/VAD rate.
    agent = VoiceAgent.from_env(
        sample_rate=SAMPLE_RATE_HZ,
        on_transcript=on_transcript,
        on_usage=on_usage,
    )
    agent.run(model)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Run offline simulation (no API keys).")
    mode.add_argument("--live", action="store_true", help="Connect to AgentDuet via env vars.")
    args = parser.parse_args(argv)

    use_live = args.live or (
        not args.demo
        and bool(os.getenv("AGENTDUET_API_KEY"))
        and bool(os.getenv("AGENTDUET_CONNECTOR_UUID"))
    )
    if use_live:
        _run_live()
    else:
        asyncio.run(_run_demo())


if __name__ == "__main__":
    main(sys.argv[1:])
