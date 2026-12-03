"""Example: Seeded choppy mobile network simulation -> JitterBuffer -> Decoder + LatencyHistogram.

Run: ``uv run python examples/jitter_sim.py``
"""

from __future__ import annotations

import math

import numpy as np

from oggle.audio import Channels, SampleRate
from oggle.clock import VirtualClock
from oggle.codec import Decoder, EncoderConfig
from oggle.jitter import (
    JitterBuffer,
    JitterConfig,
    PopBuffering,
    PopExpand,
    PopFec,
    PopPacket,
    PopPlc,
)
from oggle.metrics import LatencyHistogram
from oggle.sim import NetProfile, NetworkSim
from oggle.stream import EncodedPacket, StreamEncoder


def main() -> None:
    seed = 42
    frames = 250  # 5 seconds at 20 ms/frame

    clock = VirtualClock(0)
    sim = NetworkSim(seed, NetProfile.choppy_mobile())
    jb = JitterBuffer(JitterConfig())
    e2e = LatencyHistogram()
    sent_at = [0] * frames

    with (
        StreamEncoder(
            EncoderConfig(
                sample_rate=SampleRate.HZ_16000,
                channels=Channels.MONO,
                inband_fec=True,
                packet_loss_perc=10,
            )
        ) as enc,
        Decoder(SampleRate.HZ_16000, Channels.MONO) as dec,
    ):
        pcm_out = np.empty(dec.max_frame_len, dtype=np.int16)
        for tick in range(frames + 15):
            now = clock.now_us()
            if tick < frames:
                t = (tick * 320 + np.arange(320, dtype=np.float64)) / 16_000.0
                frame = (np.sin(2.0 * math.pi * 350.0 * t) * 8_000.0).astype(np.int16)
                sent_at[tick] = now

                def _send(pkt: EncodedPacket, ts: int = now) -> None:
                    sim.send(
                        ts, pkt.header.seq, pkt.header.timestamp_48k, pkt.header.flags, pkt.data
                    )

                enc.push_pcm(frame, _send)

            sim.deliver(
                now,
                lambda p: jb.push(p.seq, p.timestamp_48k, p.flags, p.payload, p.deliver_at_us),
            )
            act = jb.pop(now)
            if isinstance(act, PopBuffering):
                pass
            elif isinstance(act, PopPacket):
                e2e.record_us(max(0, now - sent_at[act.seq]))
                dec.decode_into(act.data, pcm_out)
            elif isinstance(act, PopFec):
                dec.decode_fec_into(act.next_data, pcm_out[:320])
            elif isinstance(act, (PopPlc, PopExpand)):
                dec.decode_into(None, pcm_out[:320])
            clock.advance_us(20_000)

    st = jb.stats()
    lat = e2e.summary()
    print(f"network (seed={seed}): {sim.stats}")
    print(
        f"jitter buffer: played={st.played} fec={st.fec_frames} plc={st.plc_frames} "
        f"expands={st.adaptive_expands} dup={st.duplicates} late={st.late} "
        f"target_depth={st.target_depth_frames} frames ({st.target_depth_frames * 20} ms)"
    )
    print(
        f"end-to-end latency: p50={lat.p50_us // 1000} ms, p95={lat.p95_us // 1000} ms, "
        f"p99={lat.p99_us // 1000} ms, max={lat.max_us // 1000} ms"
    )


if __name__ == "__main__":
    main()
