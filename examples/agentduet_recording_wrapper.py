"""Example: Drop-in ``VoiceModel`` middleware that taps any AgentDuet adapter with ``oggle``.

Wraps *any* existing ``agentduet.VoiceModel`` (e.g. ``GeminiLive``, ``OpenAIRealtime``,
``GrokVoice``, ``QwenOmni``) without modifying the provider adapter:

    VoiceAgent.from_env(sample_rate=16000).run(
        OggleTapModel(
            inner=GeminiLive(instruction="You are a concise voice concierge."),
            out_dir=Path("./call_archives"),
        )
    )

For every call, ``OggleTapModel`` transparently:
1. Compresses caller and agent PCM streams into RFC 7845 ``.opus`` archives via ``OggOpusWriter``.
2. Detects caller speech endpoints with ``SpectralVad`` + ``Chunker``, saving clean per-utterance
   ``.opus`` clips (great for QA review or fine-tuning datasets).
3. Measures user-endpoint -> first-agent-audio turnaround latency via ``LatencyHistogram``.

Offline demo (no credentials required):
    uv run --extra agentduet python examples/agentduet_recording_wrapper.py --demo

Live AgentDuet + Gemini Live (requires AGENTDUET_API_KEY, AGENTDUET_CONNECTOR_UUID, GEMINI_API_KEY):
    uv run --extra agentduet python examples/agentduet_recording_wrapper.py --live
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from agentduet import (
        AudioOut,
        Interrupted,
        ModelEvent,
        ModelSession,
        TranscriptDelta,
        VoiceAgent,
        VoiceModel,
    )
except ImportError as exc:
    raise SystemExit(
        'Missing optional dependency "agentduet". Install with: uv sync --extra agentduet'
    ) from exc

from oggle.audio import Channels, FrameDuration, SampleRate
from oggle.chunker import Chunker, ChunkerConfig, Segment
from oggle.codec import Application, EncoderConfig
from oggle.file import OggOpusWriter, WriterConfig
from oggle.metrics import LatencyHistogram
from oggle.ring import SampleRing
from oggle.vad import SpectralVad, VadMode

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 320


@dataclass(slots=True)
class TapReport:
    """Telemetry and archive paths produced when a tapped call closes."""

    session_id: str
    caller_opus: Path
    agent_opus: Path
    utterance_files: list[Path]
    turnaround_us: LatencyHistogram
    caller_pcm_bytes: int
    agent_pcm_bytes: int


def _open_mono_opus(
    path: Path, *, bitrate_bps: int = 24_000, role: str
) -> tuple[object, OggOpusWriter]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fp = path.open("wb")
    cfg = WriterConfig(
        encoder=EncoderConfig(
            sample_rate=SampleRate.HZ_16000,
            channels=Channels.MONO,
            frame=FrameDuration.MS_20,
            application=Application.VOIP,
            bitrate_bps=bitrate_bps,
        ),
        serial=uuid.uuid4().int & 0xFFFFFFFF,
        vendor="oggle-python + agentduet",
        comments=[f"TRACK={role}"],
    )
    return fp, OggOpusWriter(fp, cfg)


class OggleTapSession:
    """Transparent ``agentduet.ModelSession`` wrapper that archives audio and tracks latency."""

    def __init__(
        self,
        inner: ModelSession,
        out_dir: Path,
        *,
        session_id: str,
        save_utterances: bool = True,
    ) -> None:
        self._inner = inner
        self._out_dir = out_dir
        self._session_id = session_id
        self._save_utterances = save_utterances

        self._caller_path = out_dir / f"{session_id}_caller.opus"
        self._agent_path = out_dir / f"{session_id}_agent.opus"
        self._caller_fp, self._caller_writer = _open_mono_opus(self._caller_path, role="caller")
        self._agent_fp, self._agent_writer = _open_mono_opus(self._agent_path, role="agent")

        self._ring = SampleRing(FRAME_SAMPLES * 16)
        self._frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        self._chunker = Chunker(
            SpectralVad(VadMode.LOW_BITRATE),
            ChunkerConfig(
                min_segment_ms=200,
                max_segment_ms=10_000,
                endpoint_silence_ms=300,
                pre_roll_ms=120,
                split_lookback_ms=500,
            ),
        )
        self._utterance_files: list[Path] = []
        self._last_endpoint_ns: int | None = None
        self._turnaround_us = LatencyHistogram()
        self._caller_bytes = 0
        self._agent_bytes = 0
        self._closed = False
        self.report: TapReport | None = None

    async def push_audio(self, pcm: bytes) -> None:
        if pcm:
            self._caller_bytes += len(pcm)
            n = len(pcm) & ~1
            if n:
                samples = np.frombuffer(pcm[:n], dtype="<i2")
                self._caller_writer.write_i16(samples)
                offset = 0
                while offset < samples.size:
                    pushed = self._ring.push_slice(samples[offset:])
                    offset += pushed
                    while len(self._ring) >= FRAME_SAMPLES:
                        self._ring.pop_slice(self._frame)
                        self._chunker.push_frame(self._frame, self._on_utterance)
        await self._inner.push_audio(pcm)

    def _on_utterance(self, segment: Segment) -> None:
        self._last_endpoint_ns = time.perf_counter_ns()
        if not self._save_utterances:
            return
        utt_path = self._out_dir / f"{self._session_id}_utt_{segment.id:03d}.opus"
        fp, writer = _open_mono_opus(utt_path, role=f"caller-utterance-{segment.id}")
        try:
            writer.write_i16(segment.samples_16k)
            writer.finish()
        finally:
            fp.close()  # type: ignore[attr-defined]
        self._utterance_files.append(utt_path)

    async def events(self) -> AsyncIterator[ModelEvent]:
        async for ev in self._inner.events():
            if isinstance(ev, AudioOut) and ev.pcm:
                if self._last_endpoint_ns is not None:
                    elapsed_us = (time.perf_counter_ns() - self._last_endpoint_ns) // 1_000
                    self._turnaround_us.record_us(elapsed_us)
                    self._last_endpoint_ns = None
                self._agent_bytes += len(ev.pcm)
                n = len(ev.pcm) & ~1
                if n:
                    self._agent_writer.write_i16(np.frombuffer(ev.pcm[:n], dtype="<i2"))
            elif isinstance(ev, Interrupted):
                self._last_endpoint_ns = None
            yield ev

    async def send_tool_result(self, call_id: str, result: dict[str, object]) -> None:
        await self._inner.send_tool_result(call_id, result)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._inner.close()
        finally:
            self._chunker.flush(self._on_utterance)
            self._caller_writer.finish()
            self._agent_writer.finish()
            self._caller_fp.close()  # type: ignore[attr-defined]
            self._agent_fp.close()  # type: ignore[attr-defined]
            self.report = TapReport(
                session_id=self._session_id,
                caller_opus=self._caller_path,
                agent_opus=self._agent_path,
                utterance_files=list(self._utterance_files),
                turnaround_us=self._turnaround_us,
                caller_pcm_bytes=self._caller_bytes,
                agent_pcm_bytes=self._agent_bytes,
            )


class OggleTapModel:
    """``agentduet.VoiceModel`` decorator wrapping any provider adapter with ``oggle`` archiving."""

    def __init__(
        self,
        inner: VoiceModel,
        out_dir: Path,
        *,
        save_utterances: bool = True,
    ) -> None:
        self._inner = inner
        self._out_dir = out_dir
        self._save_utterances = save_utterances
        self.sessions: list[OggleTapSession] = []

    async def open(self) -> OggleTapSession:
        inner_session = await self._inner.open()
        session = OggleTapSession(
            inner_session,
            self._out_dir,
            session_id=uuid.uuid4().hex[:8],
            save_utterances=self._save_utterances,
        )
        self.sessions.append(session)
        return session


# --- Offline mock provider adapter (stand-in for GeminiLive / OpenAIRealtime) ---


class _MockRealtimeSession:
    """Simulates a cloud speech-to-speech model replying 35 ms after caller silence."""

    def __init__(self) -> None:
        self._events: asyncio.Queue[ModelEvent | None] = asyncio.Queue()
        self._tasks: set[asyncio.Task[None]] = set()
        self._silent_frames = 0
        self._saw_speech = False
        self._turn = 0

    async def push_audio(self, pcm: bytes) -> None:
        samples = np.frombuffer(pcm, dtype="<i2")
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
        if rms > 500.0:
            self._saw_speech = True
            self._silent_frames = 0
        elif self._saw_speech:
            self._silent_frames += 1
            if self._silent_frames == 16:  # ~320 ms pause -> simulate cloud response
                self._saw_speech = False
                self._turn += 1
                task = asyncio.create_task(self._emit_reply(self._turn))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    async def _emit_reply(self, turn: int) -> None:
        await asyncio.sleep(0.035)  # ~35 ms simulated cloud TTFB
        await self._events.put(TranscriptDelta(text=f"Mock cloud reply #{turn}", role="agent"))
        t = np.arange(SAMPLE_RATE_HZ // 3, dtype=np.float64) / SAMPLE_RATE_HZ
        reply_pcm = (
            (np.sin(2.0 * math.pi * (480.0 + turn * 80.0) * t) * 6_500.0).astype(np.int16).tobytes()
        )
        await self._events.put(AudioOut(pcm=reply_pcm))

    async def events(self) -> AsyncIterator[ModelEvent]:
        while True:
            ev = await self._events.get()
            if ev is None:
                break
            yield ev

    async def send_tool_result(self, call_id: str, result: dict[str, object]) -> None:
        del call_id, result

    async def close(self) -> None:
        await self._events.put(None)


class _MockRealtimeModel:
    async def open(self) -> _MockRealtimeSession:
        return _MockRealtimeSession()


def _voiced_pcm_frame(frame_idx: int) -> bytes:
    t = (frame_idx * FRAME_SAMPLES + np.arange(FRAME_SAMPLES, dtype=np.float64)) / SAMPLE_RATE_HZ
    v = (
        0.5 * np.sin(2.0 * math.pi * 300.0 * t)
        + 0.35 * np.sin(2.0 * math.pi * 750.0 * t)
        + 0.15 * np.sin(2.0 * math.pi * 1400.0 * t)
    )
    return (v * 7_500.0).astype(np.int16).tobytes()


async def _run_demo(out_dir: Path | None) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        target_dir = out_dir or Path(tmp)
        model = OggleTapModel(inner=_MockRealtimeModel(), out_dir=target_dir)
        assert isinstance(model, VoiceModel)

        session = await model.open()
        assert isinstance(session, ModelSession)

        async def _consume() -> None:
            async for ev in session.events():
                if isinstance(ev, TranscriptDelta):
                    print(f"  [{ev.role}] {ev.text}")

        consumer = asyncio.create_task(_consume())
        silence = bytes(FRAME_SAMPLES * 2)
        for f in range(160):
            if 10 <= f < 45 or 85 <= f < 120:
                await session.push_audio(_voiced_pcm_frame(f))
            else:
                await session.push_audio(silence)
            await asyncio.sleep(0.002)

        await asyncio.sleep(0.06)  # let final mock cloud reply arrive
        await session.close()
        await consumer

        report = session.report
        assert report is not None
        caller_sz = report.caller_opus.stat().st_size
        agent_sz = report.agent_opus.stat().st_size
        lat = report.turnaround_us.summary()
        print(
            f"caller archive: {report.caller_pcm_bytes:,} B PCM -> {caller_sz:,} B Opus "
            f"({report.caller_pcm_bytes / max(1, caller_sz):.1f}x smaller)"
        )
        print(
            f"agent  archive: {report.agent_pcm_bytes:,} B PCM -> {agent_sz:,} B Opus "
            f"({report.agent_pcm_bytes / max(1, agent_sz):.1f}x smaller)"
        )
        print(f"extracted caller utterances: {len(report.utterance_files)} .opus clips")
        print(
            f"endpoint -> first-agent-audio turnaround: "
            f"count={lat.count}, p50={lat.p50_us / 1000:.1f} ms, "
            f"p95={lat.p95_us / 1000:.1f} ms, max={lat.max_us / 1000:.1f} ms"
        )


def _run_live(out_dir: Path) -> None:
    try:
        from agentduet_adapters.gemini import GeminiLive  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            'Live wrapper demo uses GeminiLive. Install with: pip install "agentduet[adapters]"'
        ) from exc

    inner = GeminiLive(instruction="You are a warm, concise voice concierge.")
    wrapped = OggleTapModel(inner=inner, out_dir=out_dir)
    VoiceAgent.from_env(sample_rate=SAMPLE_RATE_HZ).run(wrapped)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Run offline mock-adapter demo.")
    mode.add_argument("--live", action="store_true", help="Wrap GeminiLive on live AgentDuet.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for .opus archives (temp dir in --demo if omitted).",
    )
    args = parser.parse_args(argv)

    use_live = args.live or (
        not args.demo
        and bool(os.getenv("AGENTDUET_API_KEY"))
        and bool(os.getenv("AGENTDUET_CONNECTOR_UUID"))
        and bool(os.getenv("GEMINI_API_KEY"))
    )
    if use_live:
        _run_live(args.out_dir or Path("call_archives"))
    else:
        asyncio.run(_run_demo(args.out_dir))


if __name__ == "__main__":
    main(sys.argv[1:])
