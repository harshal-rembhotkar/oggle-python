"""Frame-at-a-time streaming Opus encoder and decoder with gap PLC & in-band FEC."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType

import numpy as np
from numpy.typing import NDArray

from oggle.audio import MAX_OPUS_PACKET, Channels, FrameDuration, SampleRate
from oggle.codec import Decoder, Encoder, EncoderConfig
from oggle.codec.opus import OPUS_INVALID_PACKET
from oggle.errors import CodecError, TocError
from oggle.opus import packet_may_have_fec, packet_samples_48k
from oggle.packet import PacketHeader
from oggle.ring import PacketFlags, PacketRing, SampleRing


@dataclass(frozen=True, slots=True)
class EncodedPacket:
    """Borrowed packet emitted by :class:`StreamEncoder` (valid during callback)."""

    header: PacketHeader
    data: memoryview


@dataclass(slots=True)
class StreamEncodeReport:
    """Summary returned by :meth:`StreamEncoder.push_pcm_to_ring`."""

    pushed: int = 0
    dropped_full: int = 0


class StreamEncoder:
    """Accepts arbitrary channel-aligned PCM chunks and emits sequenced 20 ms Opus packets."""

    def __init__(self, cfg: EncoderConfig | None = None) -> None:
        self._cfg = cfg or EncoderConfig()
        self._encoder = Encoder(self._cfg)
        self._channels = self._cfg.channels.count
        self._frame_len = self._encoder.frame_len
        self._frame_ticks_48k = self._cfg.frame.ticks_48k
        self._frame_buf: NDArray[np.int16] = np.zeros(self._frame_len, dtype=np.int16)
        self._frame_fill = 0
        self._pkt_buf = bytearray(MAX_OPUS_PACKET)
        self._pkt_view = memoryview(self._pkt_buf)
        self._next_seq = 0
        self._next_timestamp_48k = 0
        self._inband_fec = self._cfg.inband_fec

    @property
    def config(self) -> EncoderConfig:
        return self._cfg

    @property
    def frame_len(self) -> int:
        return self._frame_len

    @property
    def pre_skip_48k(self) -> int:
        return self._encoder.pre_skip_48k

    @property
    def next_seq(self) -> int:
        return self._next_seq

    @property
    def next_timestamp_48k(self) -> int:
        return self._next_timestamp_48k

    def reset(self) -> None:
        self._encoder.reset()
        self._frame_fill = 0
        self._next_seq = 0
        self._next_timestamp_48k = 0

    def push_pcm(
        self,
        pcm: NDArray[np.int16],
        on_packet: Callable[[EncodedPacket], None],
    ) -> int:
        """Feeds interleaved ``int16`` PCM of any aligned length; calls ``on_packet`` per frame."""
        if pcm.size % self._channels != 0:
            raise CodecError(
                f"PCM length {pcm.size} is not a multiple of {self._channels} channels"
            )
        off = 0
        total = pcm.size
        emitted = 0
        frame_len = self._frame_len
        while off < total:
            take = min(frame_len - self._frame_fill, total - off)
            self._frame_buf[self._frame_fill : self._frame_fill + take] = pcm[off : off + take]
            self._frame_fill += take
            off += take
            if self._frame_fill == frame_len:
                on_packet(self._encode_buffered(eos=False))
                emitted += 1
        return emitted

    def push_pcm_to_ring(
        self,
        pcm: NDArray[np.int16],
        time_us: int,
        ring: PacketRing,
    ) -> StreamEncodeReport:
        """Feeds PCM and writes encoded packets directly into a preallocated :class:`PacketRing`."""
        report = StreamEncodeReport()

        def _sink(pkt: EncodedPacket) -> None:
            def _write(slot: object) -> None:
                # Typed inline to avoid extra wrapper overhead.
                from oggle.ring import PacketSlot

                assert isinstance(slot, PacketSlot)
                slot.seq = pkt.header.seq
                slot.timestamp_48k = pkt.header.timestamp_48k
                slot.time_us = time_us
                slot.flags = pkt.header.flags
                slot.set_payload(pkt.data)

            if ring.try_push_with(_write):
                report.pushed += 1
            else:
                report.dropped_full += 1

        self.push_pcm(pcm, _sink)
        return report

    def flush_eos(self, on_packet: Callable[[EncodedPacket], None]) -> bool:
        """Zero-pads any partial frame, encodes with ``PacketFlags.EOS``, and emits it."""
        if self._frame_fill == 0:
            return False
        self._frame_buf[self._frame_fill :] = 0
        on_packet(self._encode_buffered(eos=True))
        return True

    def _encode_buffered(self, eos: bool) -> EncodedPacket:
        n = self._encoder.encode_into(self._frame_buf, self._pkt_buf)
        self._frame_fill = 0
        seq = self._next_seq
        ts = self._next_timestamp_48k
        self._next_seq = (self._next_seq + 1) & 0xFFFF_FFFF
        self._next_timestamp_48k += self._frame_ticks_48k
        flags = 0
        if eos:
            flags |= PacketFlags.EOS
        if self._inband_fec:
            flags |= PacketFlags.FEC
        return EncodedPacket(
            header=PacketHeader(seq=seq, timestamp_48k=ts, flags=PacketFlags(flags)),
            data=self._pkt_view[:n],
        )

    def close(self) -> None:
        self._encoder.close()

    def __enter__(self) -> StreamEncoder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(slots=True)
class StreamDecoderConfig:
    """Configuration for :class:`StreamDecoder`."""

    sample_rate: SampleRate = SampleRate.HZ_16000
    channels: Channels = Channels.MONO
    frame: FrameDuration = FrameDuration.MS_20
    max_plc_burst: int = 5
    use_inband_fec: bool = True


@dataclass(slots=True)
class StreamDecodeStats:
    """Counters maintained by :class:`StreamDecoder`."""

    packets_decoded: int = 0
    plc_frames: int = 0
    fec_frames: int = 0
    dropped_late_or_dup: int = 0
    dropped_ring_samples: int = 0


def _seq_delta_i32(seq: int, expected: int) -> int:
    d = (seq - expected) & 0xFFFF_FFFF
    return d - 0x1_0000_0000 if d >= 0x8000_0000 else d


class StreamDecoder:
    """Packet-at-a-time streaming Opus decoder with gap concealment (PLC / FEC)."""

    def __init__(self, cfg: StreamDecoderConfig | None = None) -> None:
        self._cfg = cfg or StreamDecoderConfig()
        self._decoder = Decoder(self._cfg.sample_rate, self._cfg.channels)
        self._ch = self._cfg.channels.count
        self._plc_len = self._cfg.frame.samples(self._cfg.sample_rate) * self._ch
        max_len = max(self._decoder.max_frame_len, self._plc_len)
        self._pcm_buf: NDArray[np.int16] = np.zeros(max_len, dtype=np.int16)
        self._expected_seq: int | None = None
        self._stats = StreamDecodeStats()

    @property
    def config(self) -> StreamDecoderConfig:
        return self._cfg

    @property
    def stats(self) -> StreamDecodeStats:
        return self._stats

    @property
    def expected_seq(self) -> int | None:
        return self._expected_seq

    def reset(self) -> None:
        self._decoder.reset()
        self._expected_seq = None
        self._stats = StreamDecodeStats()

    def decode_with_gap(
        self,
        seq: int,
        payload: bytes | bytearray | memoryview,
        on_pcm: Callable[[NDArray[np.int16]], None],
    ) -> int:
        """Decodes packet ``seq``, synthesizing bounded PLC/FEC for missing gaps first."""
        try:
            packet_samples_48k(payload)
        except TocError as exc:
            raise CodecError("invalid Opus packet TOC", code=OPUS_INVALID_PACKET) from exc

        total = 0
        if self._expected_seq is not None:
            delta = _seq_delta_i32(seq, self._expected_seq)
            if delta < 0:
                self._stats.dropped_late_or_dup += 1
                return 0
            if delta > 0:
                missing = min(delta, self._cfg.max_plc_burst)
                try_fec = self._cfg.use_inband_fec and missing > 0 and packet_may_have_fec(payload)
                plc_count = missing - 1 if try_fec else missing
                cur_seq = (seq - missing) & 0xFFFF_FFFF
                for _ in range(plc_count):
                    n = self._decoder.decode_into(None, self._pcm_buf[: self._plc_len])
                    samples = n * self._ch
                    on_pcm(self._pcm_buf[:samples])
                    total += samples
                    self._stats.plc_frames += 1
                    cur_seq = (cur_seq + 1) & 0xFFFF_FFFF
                    self._expected_seq = cur_seq
                if try_fec:
                    n = self._decoder.decode_fec_into(payload, self._pcm_buf[: self._plc_len])
                    samples = n * self._ch
                    on_pcm(self._pcm_buf[:samples])
                    total += samples
                    self._stats.fec_frames += 1
                    cur_seq = (cur_seq + 1) & 0xFFFF_FFFF
                    self._expected_seq = cur_seq

        n = self._decoder.decode_into(payload, self._pcm_buf)
        samples = n * self._ch
        on_pcm(self._pcm_buf[:samples])
        total += samples
        self._stats.packets_decoded += 1
        self._expected_seq = (seq + 1) & 0xFFFF_FFFF
        return total

    def conceal_one(self, on_pcm: Callable[[NDArray[np.int16]], None]) -> int:
        """Synthesizes one 20 ms PLC frame and advances ``expected_seq``."""
        n = self._decoder.decode_into(None, self._pcm_buf[: self._plc_len])
        samples = n * self._ch
        on_pcm(self._pcm_buf[:samples])
        self._stats.plc_frames += 1
        if self._expected_seq is not None:
            self._expected_seq = (self._expected_seq + 1) & 0xFFFF_FFFF
        return samples

    def decode_into_ring(
        self,
        seq: int,
        payload: bytes | bytearray | memoryview,
        pcm_ring: SampleRing,
    ) -> int:
        """Decodes packet ``seq`` (with gap PLC/FEC) directly into a :class:`SampleRing`."""
        pushed_total = 0

        def _sink(frame: NDArray[np.int16]) -> None:
            nonlocal pushed_total
            n = pcm_ring.push_slice(frame)
            pushed_total += n
            self._stats.dropped_ring_samples += frame.size - n

        self.decode_with_gap(seq, payload, _sink)
        return pushed_total

    def close(self) -> None:
        self._decoder.close()

    def __enter__(self) -> StreamDecoder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
