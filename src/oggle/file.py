"""High-level RFC 7845 Ogg/Opus file writer and reader.

Handles 20 ms framing, OpusHead/OpusTags headers, encoder lookahead flush (`pre_skip`),
48 kHz granule positions, granule resync across page gaps, end-of-stream trimming, and PLC.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import TracebackType
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from oggle.audio import MAX_OPUS_PACKET, Channels, FrameDuration, SampleRate
from oggle.codec import Decoder, Encoder, EncoderConfig
from oggle.errors import FileError, OggError
from oggle.ogg import DemuxConfig, Demuxer, DemuxStats, Muxer, PagePolicy
from oggle.opus import OpusHead, OpusTags


@dataclass(slots=True)
class WriterConfig:
    """Configuration for :class:`OggOpusWriter`."""

    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    serial: int = 1
    page_policy: PagePolicy = field(default_factory=PagePolicy.file)
    input_sample_rate_hz: int | None = None
    vendor: str = "oggle-python"
    comments: list[str] = field(default_factory=list)


class OggOpusWriter:
    """Writes interleaved ``int16`` PCM into an RFC 7845 Ogg/Opus stream."""

    def __init__(self, sink: BinaryIO, cfg: WriterConfig | None = None) -> None:
        self._cfg = cfg or WriterConfig()
        self._sink = sink
        self._encoder = Encoder(self._cfg.encoder)
        self._muxer = Muxer(self._cfg.serial, self._cfg.page_policy)
        self._rate = self._cfg.encoder.sample_rate
        self._channels = self._cfg.encoder.channels.count
        self._pre_skip_48k = self._encoder.pre_skip_48k
        self._frame_len = self._encoder.frame_len
        self._frame_samples = self._frame_len // self._channels
        self._frame_ticks_48k = self._cfg.encoder.frame.ticks_48k

        head = OpusHead.family0(
            channels=self._channels,
            pre_skip=self._pre_skip_48k,
            input_sample_rate=self._cfg.input_sample_rate_hz or self._rate.hz,
        )
        tags = OpusTags(vendor=self._cfg.vendor, comments=list(self._cfg.comments))
        self._muxer.write_header_packet(head.to_bytes(), self._sink)
        self._muxer.write_header_packet(tags.to_bytes(), self._sink)

        self._frame_buf: NDArray[np.int16] = np.zeros(self._frame_len, dtype=np.int16)
        self._frame_fill = 0
        self._pkt_buf = bytearray(MAX_OPUS_PACKET)
        self._pkt_view = memoryview(self._pkt_buf)
        self._samples_in_per_ch = 0
        self._frames_encoded = 0
        self._finished = False

    @property
    def pre_skip_48k(self) -> int:
        """Lookahead written as ``OpusHead.pre_skip`` (48 kHz ticks)."""
        return self._pre_skip_48k

    def write_i16(self, pcm: NDArray[np.int16]) -> None:
        """Writes interleaved ``int16`` PCM samples."""
        if self._finished:
            raise OggError("packet written after end of stream")
        flat = np.ascontiguousarray(pcm, dtype=np.int16).ravel()
        if flat.size % self._channels != 0:
            raise FileError(
                f"PCM length {flat.size} is not a multiple of {self._channels} channels"
            )
        self._samples_in_per_ch += flat.size // self._channels
        off = 0
        total = flat.size
        frame_len = self._frame_len
        while off < total:
            take = min(frame_len - self._frame_fill, total - off)
            self._frame_buf[self._frame_fill : self._frame_fill + take] = flat[off : off + take]
            self._frame_fill += take
            off += take
            if self._frame_fill == frame_len:
                self._encode_current(granule_override=None, eos=False)

    def finish(self) -> None:
        """Flushes encoder lookahead, pads the last frame, writes EOS granule, and flushes."""
        if self._finished:
            return
        lookahead = self._encoder.lookahead
        total_to_feed = self._samples_in_per_ch + lookahead
        frames_needed = max(1, (total_to_feed + self._frame_samples - 1) // self._frame_samples)
        target_granule = self._pre_skip_48k + self._rate.to_48k(self._samples_in_per_ch)

        if self._frames_encoded >= frames_needed:
            self._muxer.finish(self._sink)
        else:
            while self._frames_encoded < frames_needed:
                if self._frame_fill < self._frame_len:
                    self._frame_buf[self._frame_fill :] = 0
                    self._frame_fill = self._frame_len
                is_last = self._frames_encoded + 1 == frames_needed
                self._encode_current(
                    granule_override=target_granule if is_last else None,
                    eos=is_last,
                )
        self._sink.flush()
        self._finished = True
        self._encoder.close()

    def _encode_current(self, granule_override: int | None, eos: bool) -> None:
        n = self._encoder.encode_into(self._frame_buf, self._pkt_buf)
        self._frames_encoded += 1
        self._frame_fill = 0
        granule = (
            granule_override
            if granule_override is not None
            else self._frames_encoded * self._frame_ticks_48k
        )
        self._muxer.write_packet(self._pkt_view[:n], granule, eos, self._sink)

    def __enter__(self) -> OggOpusWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.finish()
        else:
            self._encoder.close()


@dataclass(slots=True)
class _OwnedPacket:
    data: bytes
    granule: int | None
    eos: bool
    after_gap: bool


class OggOpusReader:
    """Reads an RFC 7845 Ogg/Opus stream into interleaved ``int16`` PCM.

    Applies ``OpusHead.pre_skip``, ``output_gain_q8``, granule resync across gaps,
    EOS end-trimming, and 20 ms PLC frames on page sequence gaps.
    """

    def __init__(
        self,
        source: BinaryIO,
        output_rate: SampleRate = SampleRate.HZ_48000,
    ) -> None:
        self._source = source
        self._output_rate = output_rate
        self._demux = Demuxer(DemuxConfig())
        self._io_buf = bytearray()
        self._io_pos = 0
        self._eof = False

        head_pkt = self._next_raw_packet()
        if head_pkt is None:
            raise FileError("stream ended before OpusHead")
        head = OpusHead.parse(head_pkt.data)
        if head.mapping_family != 0:
            raise FileError(
                f"unsupported channel mapping family {head.mapping_family} ({head.channels} ch)"
            )
        channels = Channels.from_count(head.channels)
        if channels is None:
            raise FileError(
                f"unsupported channel mapping family {head.mapping_family} ({head.channels} ch)"
            )

        tags_pkt = self._next_raw_packet()
        if tags_pkt is None:
            raise FileError("stream ended before OpusTags")
        tags = OpusTags.parse(tags_pkt.data)

        decoder = Decoder(output_rate, channels)
        if head.output_gain_q8 != 0:
            decoder.set_gain_q8(head.output_gain_q8)

        plc_len = FrameDuration.MS_20.samples(output_rate) * channels.count
        max_len = decoder.max_frame_len

        self._head = head
        self._tags = tags
        self._channels = channels
        self._decoder = decoder
        self._pcm_buf: NDArray[np.int16] = np.zeros(plc_len + max_len, dtype=np.int16)
        self._pcm_pos = 0
        self._pcm_end = 0
        self._decoded_48k = 0
        self._pre_skip_remaining_48k = head.pre_skip
        self._plc_frames = 0
        self._stream_ended = False

    @property
    def head(self) -> OpusHead:
        return self._head

    @property
    def tags(self) -> OpusTags:
        return self._tags

    @property
    def output_rate(self) -> SampleRate:
        return self._output_rate

    @property
    def channels(self) -> Channels:
        return self._channels

    @property
    def demux_stats(self) -> DemuxStats:
        return self._demux.stats

    @property
    def plc_frames(self) -> int:
        return self._plc_frames

    def read_i16_into(self, out: NDArray[np.int16]) -> int:
        """Reads decoded interleaved ``int16`` samples into ``out``; returns count written."""
        ch = self._channels.count
        usable = (out.size // ch) * ch
        if usable == 0:
            return 0
        written = 0
        while written < usable:
            if self._pcm_pos == self._pcm_end and not self._decode_next_packet():
                break
            avail = self._pcm_end - self._pcm_pos
            take = min(avail, usable - written)
            out[written : written + take] = self._pcm_buf[self._pcm_pos : self._pcm_pos + take]
            self._pcm_pos += take
            written += take
        return written

    def read_all_i16(self) -> NDArray[np.int16]:
        """Decodes the entire stream into a single ``int16`` NumPy array."""
        chunks: list[NDArray[np.int16]] = []
        buf = np.empty(4096, dtype=np.int16)
        while True:
            n = self.read_i16_into(buf)
            if n == 0:
                break
            chunks.append(buf[:n].copy())
        if not chunks:
            return np.empty(0, dtype=np.int16)
        return np.concatenate(chunks)

    def close(self) -> None:
        self._decoder.close()

    def __enter__(self) -> OggOpusReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _decode_next_packet(self) -> bool:
        ch = self._channels.count
        while True:
            if self._stream_ended:
                return False
            pkt = self._next_raw_packet()
            if pkt is None:
                self._stream_ended = True
                return False

            produced_per_ch = 0
            if pkt.after_gap:
                plc_samples = FrameDuration.MS_20.samples(self._output_rate)
                n_plc = self._decoder.decode_into(None, self._pcm_buf[: plc_samples * ch])
                produced_per_ch += n_plc
                self._plc_frames += 1

            start = produced_per_ch * ch
            max_len = self._decoder.max_frame_len
            n_dec = self._decoder.decode_into(pkt.data, self._pcm_buf[start : start + max_len])
            produced_per_ch += n_dec

            pkt_48k = self._output_rate.to_48k(produced_per_ch)
            span_end_48k = self._decoded_48k + pkt_48k

            # Pre-skip tracked independently of granule offsets (RFC 7845 §4.2).
            skip_48k = min(self._pre_skip_remaining_48k, pkt_48k)
            self._pre_skip_remaining_48k -= skip_48k
            skip_per_ch = self._output_rate.from_48k(skip_48k)

            end_per_ch = produced_per_ch
            if pkt.eos:
                self._stream_ended = True
                self._decoded_48k = span_end_48k
                if pkt.granule is not None and pkt.granule < span_end_48k:
                    excess_48k = span_end_48k - pkt.granule
                    trim_per_ch = self._output_rate.from_48k(excess_48k)
                    end_per_ch = max(0, end_per_ch - trim_per_ch)
            else:
                # Resync on every non-EOS page granule for gaps & non-zero start granules.
                self._decoded_48k = pkt.granule if pkt.granule is not None else span_end_48k

            if end_per_ch > skip_per_ch:
                self._pcm_pos = skip_per_ch * ch
                self._pcm_end = end_per_ch * ch
                return True

    def _next_raw_packet(self) -> _OwnedPacket | None:
        while True:
            p = self._demux.next_packet()
            if p is not None:
                return _OwnedPacket(
                    data=bytes(p.data),
                    granule=p.granule,
                    eos=p.eos,
                    after_gap=p.after_gap,
                )
            if self._io_pos < len(self._io_buf):
                n = self._demux.feed(memoryview(self._io_buf)[self._io_pos :])
                self._io_pos += n
                if n > 0:
                    continue
            if self._eof:
                return None
            chunk = self._source.read(8192)
            if not chunk:
                self._eof = True
                self._demux.finish_input()
            else:
                self._io_buf = bytearray(chunk)
                self._io_pos = 0
