"""Deterministic, seeded virtual-time network simulator (bit-identical PRNG to Rust oggle)."""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass

from oggle.ring import PacketFlags
from oggle.rng import SimRng


@dataclass(frozen=True, slots=True)
class NetProfile:
    """Network impairment profile."""

    base_delay_us: int = 20_000
    jitter_us: int = 10_000
    loss_rate: float = 0.0
    burst_loss_p: float = 0.0
    burst_recover_q: float = 0.5
    reorder_prob: float = 0.0
    reorder_extra_delay_us: int = 35_000
    dup_prob: float = 0.0
    dup_extra_delay_us: int = 5_000

    @classmethod
    def clean(cls) -> NetProfile:
        """LAN-like link (10 ms base, 2 ms jitter, 0% loss)."""
        return cls(base_delay_us=10_000, jitter_us=2_000)

    @classmethod
    def choppy_mobile(cls) -> NetProfile:
        """Challenging Wi-Fi/cellular link (30 ms base, 40 ms jitter, burst loss, reorder, dup)."""
        return cls(
            base_delay_us=30_000,
            jitter_us=40_000,
            loss_rate=0.0,
            burst_loss_p=0.04,
            burst_recover_q=0.45,
            reorder_prob=0.10,
            reorder_extra_delay_us=45_000,
            dup_prob=0.03,
            dup_extra_delay_us=12_000,
        )


@dataclass(frozen=True, slots=True)
class SimPacket:
    """Packet delivered by :class:`NetworkSim`."""

    seq: int
    timestamp_48k: int
    flags: PacketFlags
    sent_us: int
    deliver_at_us: int
    payload: bytes


@dataclass(slots=True)
class SimStats:
    """Counters recorded by :class:`NetworkSim`."""

    sent: int = 0
    delivered: int = 0
    dropped: int = 0
    reordered: int = 0
    duplicated: int = 0


class NetworkSim:
    """Seeded virtual-time network simulator."""

    def __init__(self, seed: int, profile: NetProfile | None = None) -> None:
        self._rng = SimRng(seed)
        self._profile = profile or NetProfile()
        self._in_burst_loss = False
        self._next_order_id = 0
        self._queue: list[tuple[int, int, SimPacket]] = []
        self._stats = SimStats()

    @property
    def stats(self) -> SimStats:
        return self._stats

    @property
    def in_flight(self) -> int:
        return len(self._queue)

    def send(
        self,
        now_us: int,
        seq: int,
        timestamp_48k: int,
        flags: PacketFlags,
        payload: bytes | bytearray | memoryview,
    ) -> None:
        """Submits a packet at virtual time ``now_us``."""
        self._stats.sent += 1
        if self._should_drop():
            self._stats.dropped += 1
            return

        delay = self._profile.base_delay_us + self._rng.range(0, self._profile.jitter_us + 1)
        if self._profile.reorder_prob > 0.0 and self._rng.chance(self._profile.reorder_prob):
            delay += self._profile.reorder_extra_delay_us
            self._stats.reordered += 1

        deliver_at = now_us + delay
        raw = bytes(payload)
        self._enqueue(
            SimPacket(
                seq=seq,
                timestamp_48k=timestamp_48k,
                flags=flags,
                sent_us=now_us,
                deliver_at_us=deliver_at,
                payload=raw,
            )
        )

        if self._profile.dup_prob > 0.0 and self._rng.chance(self._profile.dup_prob):
            self._stats.duplicated += 1
            dup_at = deliver_at + self._profile.dup_extra_delay_us
            self._enqueue(
                SimPacket(
                    seq=seq,
                    timestamp_48k=timestamp_48k,
                    flags=flags,
                    sent_us=now_us,
                    deliver_at_us=dup_at,
                    payload=raw,
                )
            )

    def deliver(self, now_us: int, on_packet: Callable[[SimPacket], object]) -> None:
        """Delivers all packets scheduled for ``<= now_us`` in arrival order."""
        while self._queue and self._queue[0][0] <= now_us:
            _, _, pkt = heapq.heappop(self._queue)
            self._stats.delivered += 1
            on_packet(pkt)

    def _enqueue(self, pkt: SimPacket) -> None:
        oid = self._next_order_id
        self._next_order_id += 1
        heapq.heappush(self._queue, (pkt.deliver_at_us, oid, pkt))

    def _should_drop(self) -> bool:
        if self._profile.burst_loss_p > 0.0:
            if self._in_burst_loss:
                if self._rng.chance(self._profile.burst_recover_q):
                    self._in_burst_loss = False
            elif self._rng.chance(self._profile.burst_loss_p):
                self._in_burst_loss = True
            return self._in_burst_loss
        return self._profile.loss_rate > 0.0 and self._rng.chance(self._profile.loss_rate)
