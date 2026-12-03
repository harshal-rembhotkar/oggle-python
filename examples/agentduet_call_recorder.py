"""Example: Real-time dual-track Ogg/Opus call archiver using AgentDuet ``SessionManager``.

Uses AgentDuet's low-level ``SessionManager`` / ``Call`` API (``call.caller.audio_stream()``
and ``call.callee.audio_stream()``) to compress live 16 kHz phone or WhatsApp calls into a
single playable stereo RFC 7845 ``.opus`` archive (Left = caller, Right = callee) via
``oggle.OggOpusWriter`` — cutting storage by ~15x compared to raw 16-bit PCM with no
external ``ffmpeg`` process.

Offline demo (no credentials required):
    uv run --extra agentduet python examples/agentduet_call_recorder.py --demo

Live AgentDuet connector (requires AGENTDUET_API_KEY & AGENTDUET_CONNECTOR_UUID):
    uv run --extra agentduet python examples/agentduet_call_recorder.py --live --out-dir recordings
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
        Call,
        CallAudioConfig,
        InboundCallMode,
        IncomingCallNotification,
        SessionManager,
        SessionManagerConfig,
        TriggerConditionsBuilder,
    )
except ImportError as exc:
    raise SystemExit(
        'Missing optional dependency "agentduet". Install with: uv sync --extra agentduet'
    ) from exc

from oggle.audio import Channels, FrameDuration, SampleRate
from oggle.codec import Application, EncoderConfig
from oggle.file import OggOpusReader, OggOpusWriter, WriterConfig
from oggle.metrics import LatencyHistogram
from oggle.ring import SampleRing

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 320  # 20 ms per channel at 16 kHz


@dataclass(slots=True)
class RecordingSummary:
    """Stats reported when a dual-track call recording finishes."""

    path: Path
    raw_pcm_bytes: int
    opus_bytes: int
    frames_written: int
    encode_latency_us: LatencyHistogram

    @property
    def compression_ratio(self) -> float:
        return self.raw_pcm_bytes / max(1, self.opus_bytes)


class DualTrackOpusRecorder:
    """Pairs asynchronous caller (L) and callee (R) PCM streams into a stereo ``.opus`` file."""

    def __init__(
        self,
        out_path: Path,
        *,
        bitrate_bps: int = 32_000,
        call_id: str = "demo",
        caller: str = "caller",
        callee: str = "callee",
    ) -> None:
        self._path = out_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self._path.open("wb")
        cfg = WriterConfig(
            encoder=EncoderConfig(
                sample_rate=SampleRate.HZ_16000,
                channels=Channels.STEREO,
                frame=FrameDuration.MS_20,
                application=Application.VOIP,
                bitrate_bps=bitrate_bps,
            ),
            serial=uuid.uuid4().int & 0xFFFFFFFF,
            vendor="oggle-python + agentduet",
            comments=[
                f"CALL_ID={call_id}",
                f"CALLER={caller}",
                f"CALLEE={callee}",
                "CHANNEL_MAP=L:caller,R:callee",
            ],
        )
        self._writer = OggOpusWriter(self._fp, cfg)
        self._left_ring = SampleRing(FRAME_SAMPLES * 32)
        self._right_ring = SampleRing(FRAME_SAMPLES * 32)
        self._left_tail = b""
        self._right_tail = b""

        self._left_frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        self._right_frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        self._stereo_frame = np.zeros(FRAME_SAMPLES * 2, dtype=np.int16)

        self._raw_pcm_bytes = 0
        self._frames_written = 0
        self._encode_us = LatencyHistogram()
        self._closed = False

    def push_caller(self, pcm: bytes) -> None:
        self._push_track(pcm, is_left=True)

    def push_callee(self, pcm: bytes) -> None:
        self._push_track(pcm, is_left=False)

    def _push_track(self, pcm: bytes, *, is_left: bool) -> None:
        if self._closed or not pcm:
            return
        self._raw_pcm_bytes += len(pcm)
        tail = self._left_tail if is_left else self._right_tail
        if tail:
            pcm = tail + pcm
        if len(pcm) & 1:
            new_tail = pcm[-1:]
            pcm = pcm[:-1]
        else:
            new_tail = b""
        if is_left:
            self._left_tail = new_tail
            ring = self._left_ring
        else:
            self._right_tail = new_tail
            ring = self._right_ring
        if not pcm:
            return

        samples = np.frombuffer(pcm, dtype="<i2")
        offset = 0
        while offset < samples.size:
            pushed = ring.push_slice(samples[offset:])
            offset += pushed
            self._drain_paired_frames()
            if pushed == 0:
                # One party went silent while the other kept sending; pad the quiet track
                # with zeros for one frame so the ring never stalls.
                self._write_one_frame(allow_partial=True)

    def _drain_paired_frames(self) -> None:
        while len(self._left_ring) >= FRAME_SAMPLES and len(self._right_ring) >= FRAME_SAMPLES:
            self._write_one_frame(allow_partial=False)

    def _write_one_frame(self, *, allow_partial: bool) -> None:
        self._left_frame.fill(0)
        self._right_frame.fill(0)
        n_l = self._left_ring.pop_slice(self._left_frame)
        n_r = self._right_ring.pop_slice(self._right_frame)
        if not allow_partial and n_l == 0 and n_r == 0:
            return
        self._stereo_frame[0::2] = self._left_frame
        self._stereo_frame[1::2] = self._right_frame

        t0_ns = time.perf_counter_ns()
        self._writer.write_i16(self._stereo_frame)
        self._encode_us.record_us((time.perf_counter_ns() - t0_ns) // 1_000)
        self._frames_written += 1

    def finish(self) -> RecordingSummary:
        if not self._closed:
            while not self._left_ring.is_empty or not self._right_ring.is_empty:
                self._write_one_frame(allow_partial=True)
            self._writer.finish()
            self._fp.close()
            self._closed = True
        return RecordingSummary(
            path=self._path,
            raw_pcm_bytes=self._raw_pcm_bytes,
            opus_bytes=self._path.stat().st_size,
            frames_written=self._frames_written,
            encode_latency_us=self._encode_us,
        )


async def record_streams(
    caller_stream: AsyncIterator[bytes],
    callee_stream: AsyncIterator[bytes],
    recorder: DualTrackOpusRecorder,
) -> RecordingSummary:
    """Drains caller and callee async PCM iterators concurrently into ``recorder``."""

    async def _pump_caller() -> None:
        async for chunk in caller_stream:
            recorder.push_caller(chunk)

    async def _pump_callee() -> None:
        async for chunk in callee_stream:
            recorder.push_callee(chunk)

    try:
        await asyncio.gather(_pump_caller(), _pump_callee())
    finally:
        summary = recorder.finish()
    return summary


async def _handle_live_call(
    sm: SessionManager,
    noti: IncomingCallNotification,
    out_dir: Path,
    *,
    spy_mode: bool,
) -> None:
    session = await sm.open_session(uuid.uuid4().hex, noti.subscriber)
    call: Call = await session.process_call(noti)
    out_path = out_dir / f"{call.id}.opus"
    recorder = DualTrackOpusRecorder(
        out_path,
        call_id=call.id,
        caller=call.caller.value,
        callee=call.callee.value,
    )

    done = asyncio.Event()

    async def _on_hangup(*_args: object) -> None:
        done.set()

    call.on_hangup(_on_hangup)

    try:
        result = await (call.spy() if spy_mode else call.answer())
        if not result:
            print(f"[call {call.id}] failed to attach: {result}", flush=True)
            recorder.finish()
            return
        print(
            f"[call {call.id}] recording {'(spy)' if spy_mode else '(answered)'} -> {out_path}",
            flush=True,
        )
        summary = await record_streams(
            call.caller.audio_stream(),
            call.callee.audio_stream(),
            recorder,
        )
        lat = summary.encode_latency_us.summary()
        print(
            f"[call {call.id}] archived {summary.opus_bytes} B "
            f"({summary.compression_ratio:.1f}x smaller than {summary.raw_pcm_bytes} B PCM, "
            f"encode p50={lat.p50_us} us p99={lat.p99_us} us)",
            flush=True,
        )
    finally:
        await call.close()


async def _run_live(out_dir: Path, *, spy_mode: bool) -> None:
    config = SessionManagerConfig.create(
        api_key=os.environ["AGENTDUET_API_KEY"],
        connector_uuid=os.environ["AGENTDUET_CONNECTOR_UUID"],
        base_url=os.getenv("AGENTDUET_BASE_URL"),
        call_audio=CallAudioConfig(sample_rate=SAMPLE_RATE_HZ),
    )
    async with SessionManager(config) as sm:
        print(f"AgentDuet SessionManager connected ({sm.id}); archiving to {out_dir}", flush=True)
        active_tasks: set[asyncio.Task[None]] = set()

        @sm.on_incoming_call
        async def _on_call(noti: IncomingCallNotification) -> None:
            # Always spawn a task per call so AgentDuet's event bus never blocks.
            task = asyncio.create_task(_handle_live_call(sm, noti, out_dir, spy_mode=spy_mode))
            active_tasks.add(task)
            task.add_done_callback(active_tasks.discard)

        await sm.setup_trigger_conditions(
            TriggerConditionsBuilder().inbound_call(InboundCallMode.ALL).build()
        )
        await sm.run_forever()


async def _synthetic_party_stream(
    freq_hz: float,
    total_samples: int,
    chunk_samples: int,
    *,
    active_range: tuple[int, int],
) -> AsyncIterator[bytes]:
    t = np.arange(total_samples, dtype=np.float64) / SAMPLE_RATE_HZ
    signal = np.zeros(total_samples, dtype=np.int16)
    lo, hi = active_range
    signal[lo:hi] = (np.sin(2.0 * math.pi * freq_hz * t[lo:hi]) * 9_000.0).astype(np.int16)
    for start in range(0, total_samples, chunk_samples):
        yield signal[start : start + chunk_samples].tobytes()
        await asyncio.sleep(0)


async def _run_demo(out_path: Path | None) -> None:
    total_samples = SAMPLE_RATE_HZ * 3  # 3-second dual-track call
    with tempfile.TemporaryDirectory() as tmp:
        target = out_path or (Path(tmp) / "demo_call_stereo.opus")
        recorder = DualTrackOpusRecorder(
            target,
            call_id="demo-001",
            caller="+15550001111",
            callee="+15550002222",
        )
        # Deliberately staggered chunk sizes (20 ms caller vs 30 ms callee) to test ring pairing.
        summary = await record_streams(
            _synthetic_party_stream(340.0, total_samples, 320, active_range=(0, 28_800)),
            _synthetic_party_stream(620.0, total_samples, 480, active_range=(19_200, 48_000)),
            recorder,
        )

        # Decode the written .opus archive back to verify stereo integrity.
        with target.open("rb") as fp, OggOpusReader(fp, output_rate=SampleRate.HZ_16000) as reader:
            decoded = reader.read_all_i16()
            channels = reader.channels.count

        left = decoded[0::2].astype(np.float64)
        right = decoded[1::2].astype(np.float64)
        lat = summary.encode_latency_us.summary()
        print(
            f"recorded stereo .opus ({channels}ch, {decoded.size // channels} samples/ch): "
            f"{summary.raw_pcm_bytes:,} B raw PCM -> {summary.opus_bytes:,} B Opus "
            f"({summary.compression_ratio:.1f}x smaller)"
        )
        print(
            f"channel RMS check: L(caller)={np.sqrt(np.mean(left**2)):.0f}, "
            f"R(callee)={np.sqrt(np.mean(right**2)):.0f}"
        )
        print(
            f"oggle Opus encode latency per 20 ms stereo frame: "
            f"p50={lat.p50_us} us, p95={lat.p95_us} us, p99={lat.p99_us} us, max={lat.max_us} us"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Run offline dual-track recording demo.")
    mode.add_argument("--live", action="store_true", help="Connect to AgentDuet via env vars.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("recordings"),
        help="Output directory for live recordings (default: ./recordings).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to keep the demo .opus output file.",
    )
    parser.add_argument(
        "--answer",
        action="store_true",
        help="In live mode, answer calls instead of attaching via call.spy().",
    )
    args = parser.parse_args(argv)

    use_live = args.live or (
        not args.demo
        and bool(os.getenv("AGENTDUET_API_KEY"))
        and bool(os.getenv("AGENTDUET_CONNECTOR_UUID"))
    )
    if use_live:
        asyncio.run(_run_live(args.out_dir, spy_mode=not args.answer))
    else:
        asyncio.run(_run_demo(args.out))


if __name__ == "__main__":
    main(sys.argv[1:])
