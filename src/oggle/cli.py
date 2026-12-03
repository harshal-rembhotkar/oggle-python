"""`oggle` CLI: `encode`, `decode`, `record`, `play`, `chunk`, and `bench`."""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from oggle.audio import Channels, FrameDuration, SampleRate, f32_to_i16, i16_to_f32
from oggle.chunker import Chunker, ChunkerConfig, Segment
from oggle.clock import VirtualClock
from oggle.codec import Decoder, EncoderConfig
from oggle.errors import TransportWouldBlockError
from oggle.file import OggOpusReader, OggOpusWriter, WriterConfig
from oggle.jitter import (
    JitterBuffer,
    JitterConfig,
    PopBuffering,
    PopExpand,
    PopFec,
    PopPacket,
    PopPlc,
)
from oggle.metrics import LatencySummary, PipelineMetrics
from oggle.ogg import PagePolicy
from oggle.packet import decode_wire_packet, encode_wire_packet_into
from oggle.resample import Resampler
from oggle.ring import MAX_SLOT_BYTES
from oggle.sim import NetProfile, NetworkSim
from oggle.stream import EncodedPacket, StreamEncoder
from oggle.transport import MemoryTransport, Transport, UdpTransport, WsTransport
from oggle.vad import EnergyVad, SpectralVad, Vad, VadMode


def _parse_rate(hz: int) -> SampleRate:
    rate = SampleRate.from_hz(hz)
    if rate is None:
        raise SystemExit(
            f"unsupported Opus sample rate {hz} Hz (use 8000, 12000, 16000, 24000, or 48000)"
        )
    return rate


def _read_wav_i16(path: Path) -> tuple[NDArray[np.int16], int, Channels]:
    with wave.open(str(path), "rb") as wf:
        ch_n = wf.getnchannels()
        width = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if width != 2:
        raise SystemExit(f"unsupported WAV sample width {width * 8}-bit (expected 16-bit PCM)")
    channels = Channels.from_count(ch_n)
    if channels is None:
        raise SystemExit(f"unsupported channel count {ch_n} (expected 1 or 2)")
    pcm = np.frombuffer(raw, dtype="<i2").copy()
    return pcm, sr, channels


def _write_wav_i16(path: Path, pcm: NDArray[np.int16], rate_hz: int, channels: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate_hz)
        wf.writeframes(np.ascontiguousarray(pcm, dtype="<i2").tobytes())


def _downmix_mono(pcm: NDArray[np.int16], channels: int) -> NDArray[np.int16]:
    if channels <= 1:
        return pcm
    reshaped = pcm.reshape(-1, channels).astype(np.int32)
    return (reshaped.sum(axis=1) // channels).astype(np.int16)


def _resample_i16(
    src: NDArray[np.int16],
    from_hz: int,
    to_hz: int,
    channels: int,
) -> NDArray[np.int16]:
    in_f = i16_to_f32(src)
    r = Resampler(from_hz, to_hz, channels)
    out_frames = r.output_len(src.size // channels)
    out_f = np.empty(out_frames * channels, dtype=np.float32)
    scratch = np.empty(4096 * channels, dtype=np.float32)
    pos = 0
    written = 0
    while pos < in_f.size:
        ci, co = r.process(in_f[pos:], scratch)
        pos += ci * channels
        n_s = co * channels
        out_f[written : written + n_s] = scratch[:n_s]
        written += n_s
    while True:
        co = r.flush(scratch)
        if co == 0:
            break
        n_s = co * channels
        out_f[written : written + n_s] = scratch[:n_s]
        written += n_s
    return f32_to_i16(out_f[:written])


def _load_mono_16k(path: Path) -> NDArray[np.int16]:
    if path.suffix.lower() == ".wav":
        pcm, sr, channels = _read_wav_i16(path)
        mono = _downmix_mono(pcm, channels.count)
        return _resample_i16(mono, sr, 16_000, 1) if sr != 16_000 else mono
    with path.open("rb") as fp, OggOpusReader(fp, SampleRate.HZ_16000) as reader:
        pcm = reader.read_all_i16()
        return _downmix_mono(pcm, reader.channels.count)


def _synth_speech_frame(frame_idx: int) -> NDArray[np.int16]:
    if (frame_idx % 65) >= 40:
        return np.zeros(320, dtype=np.int16)
    t = (frame_idx * 320 + np.arange(320, dtype=np.float64)) / 16_000.0
    v = 0.5 * np.sin(2.0 * math.pi * 300.0 * t) + 0.3 * np.sin(2.0 * math.pi * 800.0 * t)
    return (v * 7_000.0).astype(np.int16)


def _cmd_encode(args: argparse.Namespace) -> int:
    pcm, in_rate, channels = _read_wav_i16(Path(args.input))
    target_rate = (
        _parse_rate(args.rate)
        if args.rate is not None
        else (SampleRate.from_hz(in_rate) or SampleRate.HZ_48000)
    )
    if in_rate != target_rate.hz:
        pcm = _resample_i16(pcm, in_rate, target_rate.hz, channels.count)

    cfg = WriterConfig(
        encoder=EncoderConfig(
            sample_rate=target_rate,
            channels=channels,
            bitrate_bps=args.bitrate,
        ),
        page_policy=PagePolicy.streaming() if args.streaming else PagePolicy.file(),
        input_sample_rate_hz=in_rate,
    )
    out_path = Path(args.output)
    with out_path.open("wb") as fp, OggOpusWriter(fp, cfg) as writer:
        writer.write_i16(pcm)

    secs = (pcm.size // channels.count) / float(target_rate.hz)
    print(
        f"encoded {secs:.2f}s ({target_rate.hz} Hz, {channels.count} ch, {args.bitrate} bps)"
        f" -> {out_path}",
        file=sys.stderr,
    )
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    rate = _parse_rate(args.rate)
    in_path = Path(args.input)
    out_path = Path(args.output)
    with in_path.open("rb") as fp, OggOpusReader(fp, rate) as reader:
        pcm = reader.read_all_i16()
        ch = reader.channels.count
        stats = reader.demux_stats
        plc = reader.plc_frames

    _write_wav_i16(out_path, pcm, rate.hz, ch)
    secs = (pcm.size // ch) / float(rate.hz)
    print(
        f"decoded {secs:.2f}s ({rate.hz} Hz, {ch} ch, {stats.pages} pages, "
        f"{stats.packets} packets, {plc} PLC) -> {out_path}",
        file=sys.stderr,
    )
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    rate = _parse_rate(args.rate)
    channels = Channels.from_count(args.channels)
    if channels is None:
        raise SystemExit(f"unsupported channel count {args.channels} (use 1 or 2)")
    out_path = Path(args.output)
    cfg = WriterConfig(
        encoder=EncoderConfig(sample_rate=rate, channels=channels, bitrate_bps=args.bitrate),
        page_policy=PagePolicy.streaming(),
        input_sample_rate_hz=rate.hz,
    )
    frame_samples = FrameDuration.MS_20.samples(rate)
    max_per_ch = (args.duration_ms * rate.hz) // 1000 if args.duration_ms is not None else None
    total_per_ch = 0

    with out_path.open("wb") as fp, OggOpusWriter(fp, cfg) as writer:
        if args.tone_hz is not None:
            target = max_per_ch if max_per_ch is not None else rate.hz
            while total_per_ch < target:
                n = min(frame_samples, target - total_per_ch)
                t = (total_per_ch + np.arange(n, dtype=np.float64)) / float(rate.hz)
                mono = (np.sin(2.0 * math.pi * args.tone_hz * t) * 10_000.0).astype(np.int16)
                pcm = np.repeat(mono, channels.count) if channels.count > 1 else mono
                writer.write_i16(pcm)
                total_per_ch += n
        else:
            stdin = sys.stdin.buffer
            frame_bytes = frame_samples * channels.count * 2
            while max_per_ch is None or total_per_ch < max_per_ch:
                raw = stdin.read(frame_bytes)
                if not raw:
                    break
                usable = (len(raw) // (channels.count * 2)) * (channels.count * 2)
                if usable == 0:
                    continue
                pcm = np.frombuffer(raw[:usable], dtype="<i2")
                writer.write_i16(pcm)
                total_per_ch += pcm.size // channels.count

    print(
        f"recorded {total_per_ch / float(rate.hz):.2f}s ({rate.hz} Hz, {channels.count} ch)"
        f" -> {out_path}",
        file=sys.stderr,
    )
    return 0


def _cmd_play(args: argparse.Namespace) -> int:
    rate = _parse_rate(args.rate)
    in_path = Path(args.input)
    with in_path.open("rb") as fp, OggOpusReader(fp, rate) as reader:
        ch = reader.channels.count
        frame_len = FrameDuration.MS_20.samples(rate) * ch
        buf = np.empty(frame_len, dtype=np.int16)
        total_samples = 0
        if args.out_wav is not None:
            chunks: list[NDArray[np.int16]] = []
            while True:
                n = reader.read_i16_into(buf)
                if n == 0:
                    break
                chunks.append(buf[:n].copy())
                total_samples += n
                if args.realtime:
                    time.sleep(0.02)
            all_pcm = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int16)
            _write_wav_i16(Path(args.out_wav), all_pcm, rate.hz, ch)
        else:
            stdout = sys.stdout.buffer
            while True:
                n = reader.read_i16_into(buf)
                if n == 0:
                    break
                stdout.write(np.ascontiguousarray(buf[:n], dtype="<i2").tobytes())
                total_samples += n
                if args.realtime:
                    time.sleep(0.02)
            stdout.flush()
        plc = reader.plc_frames

    print(
        f"played {(total_samples // ch) / float(rate.hz):.2f}s ({rate.hz} Hz, {ch} ch, {plc} PLC)",
        file=sys.stderr,
    )
    return 0


def _cmd_chunk(args: argparse.Namespace) -> int:
    mono_16k = _load_mono_16k(Path(args.input))
    out_dir = Path(args.out_dir) if args.out_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    vad: Vad = SpectralVad(VadMode.LOW_BITRATE) if args.vad == "spectral" else EnergyVad()
    cfg = ChunkerConfig(
        min_segment_ms=args.min_ms,
        max_segment_ms=args.max_ms,
        endpoint_silence_ms=args.endpoint_ms,
        pre_roll_ms=args.pre_roll_ms,
    )
    chunker = Chunker(vad, cfg)
    manifest: list[dict[str, object]] = []

    def _on_seg(seg: Segment) -> None:
        entry: dict[str, object] = {
            "id": seg.id,
            "start_ms": seg.start_48k // 48,
            "end_ms": seg.end_48k // 48,
            "duration_ms": seg.duration_ms,
            "samples": int(seg.samples_16k.size),
            "reason": seg.reason.value,
        }
        if out_dir is not None:
            p = out_dir / f"seg_{seg.id:04d}.wav"
            _write_wav_i16(p, seg.samples_16k, 16_000, 1)
            entry["file"] = str(p)
        manifest.append(entry)

    chunker.push_samples(mono_16k, _on_seg)
    chunker.flush(_on_seg)

    print(
        f"chunked {mono_16k.size / 16_000.0:.2f}s -> {chunker.stats.segments_emitted} segments "
        f"({chunker.stats.endpoints} endpoints, {chunker.stats.max_length_splits} max-len splits)",
        file=sys.stderr,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _print_latency(name: str, s: LatencySummary) -> None:
    print(
        f"{name:10}: count={s.count:4d} min={s.min_us:6d}us p50={s.p50_us:6d}us "
        f"p95={s.p95_us:6d}us p99={s.p99_us:6d}us max={s.max_us:6d}us mean={s.mean_us:.1f}us"
    )


def _bench_sim(frames: int, seed: int, profile: NetProfile, metrics: PipelineMetrics) -> None:
    clock = VirtualClock(0)
    sim = NetworkSim(seed, profile)
    enc = StreamEncoder(
        EncoderConfig(
            sample_rate=SampleRate.HZ_16000,
            channels=Channels.MONO,
            inband_fec=True,
            packet_loss_perc=10,
        )
    )
    jb = JitterBuffer(JitterConfig())
    dec = Decoder(SampleRate.HZ_16000, Channels.MONO)
    chunker = Chunker(SpectralVad(VadMode.LOW_BITRATE), ChunkerConfig())
    pcm_scratch = np.empty(dec.max_frame_len, dtype=np.int16)
    send_times = [0] * frames

    try:
        for tick in range(frames + 20):
            now = clock.now_us()
            if tick < frames:
                frame = _synth_speech_frame(tick)
                send_times[tick] = now
                t0 = time.perf_counter_ns()

                def _send(pkt: EncodedPacket, now_ts: int = now) -> None:
                    sim.send(
                        now_ts,
                        pkt.header.seq,
                        pkt.header.timestamp_48k,
                        pkt.header.flags,
                        pkt.data,
                    )

                enc.push_pcm(frame, _send)
                metrics.encode.record_us((time.perf_counter_ns() - t0) // 1_000)

            sim.deliver(
                now,
                lambda p: jb.push(p.seq, p.timestamp_48k, p.flags, p.payload, p.deliver_at_us),
            )
            t_dec = time.perf_counter_ns()
            act = jb.pop(now)
            produced = 0
            if isinstance(act, PopBuffering):
                produced = 0
            elif isinstance(act, PopPacket):
                if act.seq < len(send_times):
                    metrics.end_to_end.record_us(max(0, now - send_times[act.seq]))
                produced = dec.decode_into(act.data, pcm_scratch)
            elif isinstance(act, PopFec):
                produced = dec.decode_fec_into(act.next_data, pcm_scratch[:320])
            elif isinstance(act, (PopPlc, PopExpand)):
                produced = dec.decode_into(None, pcm_scratch[:320])

            if produced > 0:
                metrics.decode.record_us((time.perf_counter_ns() - t_dec) // 1_000)
                chunker.push_samples(pcm_scratch[:produced], lambda _seg: None)
            clock.advance_us(20_000)
        chunker.flush(lambda _seg: None)
    finally:
        enc.close()
        dec.close()

    jst = jb.stats()
    print(
        f"sim(seed={seed}): sent={sim.stats.sent} played={jst.played} plc={jst.plc_frames} "
        f"fec={jst.fec_frames} dup={jst.duplicates} late={jst.late} "
        f"target_depth={jst.target_depth_frames}f segments={chunker.stats.segments_emitted}"
    )


def _bench_live_transport(
    label: str,
    frames: int,
    tx: Transport,
    rx: Transport,
    metrics: PipelineMetrics,
) -> None:
    enc = StreamEncoder(EncoderConfig())
    dec = Decoder(SampleRate.HZ_16000, Channels.MONO)
    wire = bytearray(MAX_SLOT_BYTES)
    wire_view = memoryview(wire)
    recv_buf = bytearray(MAX_SLOT_BYTES)
    recv_view = memoryview(recv_buf)
    pcm_scratch = np.empty(dec.max_frame_len, dtype=np.int16)

    try:
        for i in range(frames):
            frame = _synth_speech_frame(i)
            t_start = time.perf_counter_ns()
            wire_len = 0

            def _encode_wire(pkt: EncodedPacket) -> None:
                nonlocal wire_len
                wire_len = encode_wire_packet_into(pkt.header, pkt.data, wire)

            enc.push_pcm(frame, _encode_wire)
            metrics.encode.record_us((time.perf_counter_ns() - t_start) // 1_000)

            while True:
                try:
                    tx.send(wire_view[:wire_len])
                    break
                except TransportWouldBlockError:
                    time.sleep(0.0001)

            while True:
                n = rx.recv_into(recv_buf)
                if n is not None:
                    break
                time.sleep(0.0001)

            t_dec = time.perf_counter_ns()
            _hdr, payload = decode_wire_packet(recv_view[:n])
            dec.decode_into(payload, pcm_scratch)
            metrics.decode.record_us((time.perf_counter_ns() - t_dec) // 1_000)
            metrics.end_to_end.record_us((time.perf_counter_ns() - t_start) // 1_000)
    finally:
        enc.close()
        dec.close()

    print(f"transport({label}): frames={frames}")


def _cmd_bench(args: argparse.Namespace) -> int:
    metrics = PipelineMetrics()
    if args.transport == "sim":
        profile = NetProfile.clean() if args.profile == "clean" else NetProfile.choppy_mobile()
        _bench_sim(args.frames, args.seed, profile, metrics)
    elif args.transport == "memory":
        a, b = MemoryTransport.pair(64)
        _bench_live_transport("memory", args.frames, a, b, metrics)
    elif args.transport == "udp":
        s1 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s1.bind(("127.0.0.1", 0))
        s2.bind(("127.0.0.1", 0))
        a_addr = s1.getsockname()
        b_addr = s2.getsockname()
        s1.close()
        s2.close()
        with (
            UdpTransport.connect(a_addr, b_addr) as ua,
            UdpTransport.connect(b_addr, a_addr) as ub,
        ):
            _bench_live_transport("udp", args.frames, ua, ub, metrics)
    elif args.transport == "ws":
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        addr = listener.getsockname()
        srv_box: list[WsTransport] = []

        def _accept() -> None:
            conn, _ = listener.accept()
            srv_box.append(WsTransport.accept(conn))

        t = threading.Thread(target=_accept)
        t.start()
        try:
            with WsTransport.connect(addr, "/bench") as client:
                t.join()
                with srv_box[0] as server:
                    _bench_live_transport("ws", args.frames, client, server, metrics)
        finally:
            listener.close()

    _print_latency("encode", metrics.encode.summary())
    _print_latency("decode", metrics.decode.summary())
    _print_latency("end_to_end", metrics.end_to_end.summary())
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="oggle",
        description="Real-time Ogg/Opus voice streaming pipeline (Python)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_enc = sub.add_parser("encode", help="Encode a 16-bit WAV file to Ogg/Opus")
    p_enc.add_argument("input", help="Input WAV path")
    p_enc.add_argument("output", help="Output Ogg/Opus path")
    p_enc.add_argument("--rate", type=int, default=None, help="Target Opus sample rate (Hz)")
    p_enc.add_argument("--bitrate", type=int, default=24_000, help="Target bitrate (bps)")
    p_enc.add_argument("--streaming", action="store_true", help="1 packet per Ogg page")

    p_dec = sub.add_parser("decode", help="Decode an Ogg/Opus file to 16-bit WAV")
    p_dec.add_argument("input", help="Input Ogg/Opus path")
    p_dec.add_argument("output", help="Output WAV path")
    p_dec.add_argument("--rate", type=int, default=48_000, help="Output sample rate (Hz)")

    p_rec = sub.add_parser("record", help="Record raw s16le stdin (or --tone-hz) into Ogg/Opus")
    p_rec.add_argument("output", help="Output Ogg/Opus path")
    p_rec.add_argument("--rate", type=int, default=16_000, help="Sample rate (Hz)")
    p_rec.add_argument("--channels", type=int, default=1, help="Channel count (1 or 2)")
    p_rec.add_argument("--bitrate", type=int, default=24_000, help="Target bitrate (bps)")
    p_rec.add_argument("--duration-ms", type=int, default=None, help="Duration limit (ms)")
    p_rec.add_argument("--tone-hz", type=float, default=None, help="Synthetic sine tone (Hz)")

    p_play = sub.add_parser("play", help="Decode Ogg/Opus to s16le stdout (or --out-wav)")
    p_play.add_argument("input", help="Input Ogg/Opus path")
    p_play.add_argument("--rate", type=int, default=16_000, help="Output sample rate (Hz)")
    p_play.add_argument("--out-wav", default=None, help="Write WAV instead of stdout")
    p_play.add_argument("--realtime", action="store_true", help="Pace output at 20 ms/frame")

    p_chunk = sub.add_parser("chunk", help="Segment Ogg/Opus or WAV into speech chunks for STT")
    p_chunk.add_argument("input", help="Input .opus/.ogg or .wav path")
    p_chunk.add_argument("--out-dir", default=None, help="Directory for seg_XXXX.wav files")
    p_chunk.add_argument(
        "--vad", choices=("spectral", "energy"), default="spectral", help="VAD backend"
    )
    p_chunk.add_argument("--max-ms", type=int, default=15_000, help="Max segment length (ms)")
    p_chunk.add_argument("--min-ms", type=int, default=240, help="Min segment length (ms)")
    p_chunk.add_argument("--endpoint-ms", type=int, default=400, help="Endpoint silence (ms)")
    p_chunk.add_argument("--pre-roll-ms", type=int, default=200, help="Pre-roll window (ms)")

    p_bench = sub.add_parser("bench", help="Run end-to-end streaming benchmark (p50/p95/p99)")
    p_bench.add_argument(
        "--transport", choices=("sim", "memory", "udp", "ws"), default="sim", help="Transport"
    )
    p_bench.add_argument("--frames", type=int, default=500, help="Number of 20 ms frames")
    p_bench.add_argument("--seed", type=int, default=42, help="Seed for sim transport")
    p_bench.add_argument(
        "--profile", choices=("clean", "mobile"), default="mobile", help="Sim network profile"
    )

    args = parser.parse_args(argv)
    handlers = {
        "encode": _cmd_encode,
        "decode": _cmd_decode,
        "record": _cmd_record,
        "play": _cmd_play,
        "chunk": _cmd_chunk,
        "bench": _cmd_bench,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
