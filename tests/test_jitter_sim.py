"""Seeded VirtualClock jitter / burst-loss / reorder / duplicate scenario tests."""

from __future__ import annotations

import itertools
import math

import numpy as np

from oggle.audio import Channels, SampleRate
from oggle.clock import VirtualClock
from oggle.codec import Decoder, EncoderConfig
from oggle.jitter import (
    JitterBuffer,
    JitterConfig,
    JitterStats,
    PopBuffering,
    PopExpand,
    PopFec,
    PopPacket,
    PopPlc,
    PushOutcome,
)
from oggle.ring import PacketFlags
from oggle.sim import NetProfile, NetworkSim
from oggle.stream import EncodedPacket, StreamEncoder


def test_jitter_reorders_dedups_late_and_fec_plc() -> None:
    jb = JitterBuffer(JitterConfig(initial_delay_ms=40, min_delay_ms=20, max_delay_ms=200))
    assert jb.push(1, 960, PacketFlags(), bytes([0x08, 1]), 20_000) == PushOutcome.STORED
    assert jb.push(0, 0, PacketFlags(), bytes([0x08, 0]), 25_000) == PushOutcome.STORED
    assert jb.push(1, 960, PacketFlags(), bytes([0x08, 1]), 26_000) == PushOutcome.DUPLICATE
    assert jb.push(2, 1920, PacketFlags(), bytes([0x08, 2]), 40_000) == PushOutcome.STORED

    seqs: list[int] = []
    for tick in range(3):
        act = jb.pop(40_000 + tick * 20_000)
        assert isinstance(act, PopPacket)
        assert act.data[1] == act.seq
        seqs.append(act.seq)
    assert seqs == [0, 1, 2]
    assert jb.push(0, 0, PacketFlags(), bytes([0x08, 0]), 100_000) == PushOutcome.LATE
    assert jb.stats().duplicates == 1 and jb.stats().late == 1

    jb2 = JitterBuffer(JitterConfig(initial_delay_ms=20, min_delay_ms=20))
    jb2.push(0, 0, PacketFlags(), bytes([0x08, 0]), 0)
    jb2.push(2, 1920, PacketFlags(), bytes([0x08, 2]), 40_000)
    assert isinstance(jb2.pop(20_000), PopPacket)
    a1 = jb2.pop(40_000)
    assert isinstance(a1, PopFec) and a1.seq == 1
    assert isinstance(jb2.pop(60_000), PopPacket)
    a3 = jb2.pop(80_000)
    assert isinstance(a3, PopPlc) and a3.seq == 3


def _run_scenario(
    seed: int, profile: NetProfile, frames: int
) -> tuple[list[int], bytes, JitterStats]:
    clock = VirtualClock(0)
    sim = NetworkSim(seed, profile)
    jb = JitterBuffer(JitterConfig())
    played_seqs: list[int] = []
    pcm_chunks: list[bytes] = []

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
        scratch = np.empty(dec.max_frame_len, dtype=np.int16)
        for tick in range(frames + 15):
            now = clock.now_us()
            if tick < frames:
                t = (tick * 320 + np.arange(320, dtype=np.float64)) / 16_000.0
                frame = (np.sin(2.0 * math.pi * 440.0 * t) * 9_000.0).astype(np.int16)

                def _send(pkt: EncodedPacket, now_ts: int = now) -> None:
                    sim.send(
                        now_ts,
                        pkt.header.seq,
                        pkt.header.timestamp_48k,
                        pkt.header.flags,
                        pkt.data,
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
                played_seqs.append(act.seq)
                n = dec.decode_into(act.data, scratch)
                pcm_chunks.append(scratch[:n].tobytes())
            elif isinstance(act, PopFec):
                played_seqs.append(act.seq)
                n = dec.decode_fec_into(act.next_data, scratch[:320])
                pcm_chunks.append(scratch[:n].tobytes())
            elif isinstance(act, PopPlc):
                played_seqs.append(act.seq)
                n = dec.decode_into(None, scratch[:320])
                pcm_chunks.append(scratch[:n].tobytes())
            elif isinstance(act, PopExpand):
                n = dec.decode_into(None, scratch[:320])
                pcm_chunks.append(scratch[:n].tobytes())
            clock.advance_us(20_000)

    return played_seqs, b"".join(pcm_chunks), jb.stats()


def test_clean_link_delivers_all_frames_without_plc() -> None:
    seqs, pcm, st = _run_scenario(1, NetProfile.clean(), 100)
    assert st.played == 100
    assert st.duplicates == 0 and st.late == 0
    assert all(b == a + 1 for a, b in itertools.pairwise(seqs))
    assert len(pcm) >= 100 * 320 * 2


def test_choppy_mobile_replays_bit_exact_and_monotonic() -> None:
    for seed in (7, 42, 999, 2026):
        seqs_a, pcm_a, st_a = _run_scenario(seed, NetProfile.choppy_mobile(), 200)
        seqs_b, pcm_b, st_b = _run_scenario(seed, NetProfile.choppy_mobile(), 200)
        assert seqs_a == seqs_b
        assert pcm_a == pcm_b
        assert st_a == st_b
        assert all(b > a for a, b in itertools.pairwise(seqs_a))
        assert st_a.target_depth_frames >= 2
        assert st_a.played > 150
