"""Tests for M2 & M6 transports: rings, wire framing, StreamEncoder/Decoder, Memory/File/UDP/WS."""

from __future__ import annotations

import io
import math
import socket
import threading
import time

import numpy as np
import pytest
from numpy.typing import NDArray

from oggle.audio import Channels, SampleRate
from oggle.codec import Application, EncoderConfig
from oggle.errors import (
    CodecError,
    PacketError,
    PacketTooLargeError,
    TransportClosedError,
    TransportWouldBlockError,
)
from oggle.ogg import Demuxer, Muxer, PagePolicy
from oggle.opus import OpusHead, OpusTags
from oggle.packet import WIRE_HEADER_LEN, PacketHeader, decode_wire_packet, encode_wire_packet_into
from oggle.ring import MAX_SLOT_BYTES, PacketFlags, PacketRing, PacketSlot, SampleRing
from oggle.stream import EncodedPacket, StreamDecoder, StreamDecoderConfig, StreamEncoder
from oggle.transport import (
    FilePacketReader,
    FilePacketWriter,
    FileTransport,
    MemoryTransport,
    UdpTransport,
    WsTransport,
    ws_accept_key,
)


def _sine(rate: SampleRate, n: int) -> NDArray[np.int16]:
    t = np.arange(n, dtype=np.float64) / float(rate.hz)
    return (np.sin(2.0 * math.pi * 440.0 * t) * 10_000.0).astype(np.int16)


def test_sample_ring_and_packet_ring() -> None:
    sr = SampleRing(4)
    assert sr.capacity == 4 and sr.is_empty
    for r in range(6):
        base = r * 10
        assert sr.push_slice(np.array([base, base + 1, base + 2], dtype=np.int16)) == 3
        assert sr.free == 1
        assert sr.push_slice(np.array([base + 3, base + 4], dtype=np.int16)) == 1
        out = np.empty(2, dtype=np.int16)
        assert sr.pop_slice(out) == 2 and out.tolist() == [base, base + 1]
        assert sr.pop_slice(out) == 2 and out.tolist() == [base + 2, base + 3]
        assert sr.is_empty

    pr = PacketRing(4)

    def _w(slot: PacketSlot) -> None:
        slot.seq = 42
        slot.timestamp_48k = 960 * 42
        assert slot.set_payload(b"hello-opus")

    assert pr.try_push_with(_w)
    with pytest.raises(RuntimeError):
        pr.try_pop_if(lambda _s: (_ for _ in ()).throw(RuntimeError("keep")))
    assert len(pr) == 1
    got = pr.try_pop_with(lambda s: (s.seq, s.timestamp_48k, bytes(s.payload())))
    assert got == (42, 960 * 42, b"hello-opus")


def test_wire_packet_roundtrip_and_validation() -> None:
    hdr = PacketHeader(
        seq=12_345,
        timestamp_48k=960 * 12_345,
        flags=PacketFlags(PacketFlags.FEC | PacketFlags.EOS),
    )
    buf = bytearray(64)
    n = encode_wire_packet_into(hdr, b"opus-frame", buf)
    assert n == WIRE_HEADER_LEN + 10
    got_hdr, payload = decode_wire_packet(memoryview(buf)[:n])
    assert got_hdr == hdr
    assert bytes(payload) == b"opus-frame"

    with pytest.raises(PacketError):
        decode_wire_packet(b"\x00" * 15)
    with pytest.raises(PacketError):
        decode_wire_packet(b"XX" + b"\x00" * 18)
    with pytest.raises(PacketError):
        decode_wire_packet(b"OG\x20" + b"\x00" * 17)
    with pytest.raises(PacketError):
        encode_wire_packet_into(hdr, b"abc", bytearray(10))


def test_stream_encoder_decoder_loss_fec_and_celt() -> None:
    cfg = EncoderConfig(
        sample_rate=SampleRate.HZ_16000,
        channels=Channels.MONO,
        inband_fec=True,
        packet_loss_perc=10,
    )
    src = _sine(SampleRate.HZ_16000, 320 * 10 + 100)
    packets: list[tuple[PacketHeader, bytes]] = []
    with StreamEncoder(cfg) as enc, StreamDecoder(StreamDecoderConfig()) as dec:
        for off in range(0, src.size, 113):
            enc.push_pcm(src[off : off + 113], lambda p: packets.append((p.header, bytes(p.data))))
        assert enc.flush_eos(lambda p: packets.append((p.header, bytes(p.data))))
        assert len(packets) == 11 and packets[-1][0].flags.eos

        decoded: list[NDArray[np.int16]] = []
        for i, (hdr, data) in enumerate(packets):
            if i == 4:
                continue  # lost -> triggers FEC on packet 5
            dec.decode_with_gap(hdr.seq, data, lambda f: decoded.append(f.copy()))
            if i == 2:
                dec.decode_with_gap(hdr.seq, data, lambda f: decoded.append(f.copy()))
        assert sum(c.size for c in decoded) == 11 * 320
        assert dec.stats.packets_decoded == 10
        assert dec.stats.fec_frames == 1
        assert dec.stats.plc_frames == 0
        assert dec.stats.dropped_late_or_dup == 1

    # Corrupt packet after gap does not advance seq; CELT-only skips FEC.
    with (
        StreamEncoder(EncoderConfig(application=Application.LOW_DELAY)) as celt_enc,
        StreamDecoder(StreamDecoderConfig()) as dec2,
    ):
        pkts2: list[tuple[int, bytes]] = []
        celt_enc.push_pcm(
            _sine(SampleRate.HZ_16000, 320 * 4),
            lambda p: pkts2.append((p.header.seq, bytes(p.data))),
        )
        dec2.decode_with_gap(pkts2[0][0], pkts2[0][1], lambda _: None)
        with pytest.raises(CodecError):
            dec2.decode_with_gap(2, b"", lambda _: None)
        assert dec2.expected_seq == 1 and dec2.stats.plc_frames == 0
        dec2.decode_with_gap(pkts2[2][0], pkts2[2][1], lambda _: None)
        assert dec2.stats.fec_frames == 0 and dec2.stats.plc_frames == 1


def test_live_ogg_streaming_one_packet_per_page() -> None:
    enc_cfg = EncoderConfig(
        sample_rate=SampleRate.HZ_16000,
        channels=Channels.MONO,
        application=Application.AUDIO,
        bitrate_bps=32_000,
    )
    mux = Muxer(0x0042, PagePolicy.streaming())
    demux = Demuxer()
    wire = io.BytesIO()
    src = _sine(SampleRate.HZ_16000, 320 * 25)
    decoded_samples = 0
    seen_headers = 0
    audio_seq = 0

    with StreamEncoder(enc_cfg) as enc, StreamDecoder(StreamDecoderConfig()) as dec:
        mux.write_header_packet(OpusHead.family0(1, enc.pre_skip_48k, 16_000).to_bytes(), wire)
        mux.write_header_packet(OpusTags(vendor="oggle-stream").to_bytes(), wire)

        for off in range(0, src.size, 97):
            enc.push_pcm(
                src[off : off + 97],
                lambda pkt: mux.write_packet(pkt.data, pkt.header.timestamp_48k + 960, False, wire),
            )
            raw = wire.getvalue()
            wire.seek(0)
            wire.truncate(0)
            pos = 0
            while pos < len(raw):
                pos += demux.feed(raw[pos : pos + 13])
                while (op := demux.next_packet()) is not None:
                    if seen_headers == 0:
                        assert OpusHead.parse(op.data).channels == 1
                        seen_headers += 1
                    elif seen_headers == 1:
                        assert OpusTags.parse(op.data).vendor == "oggle-stream"
                        seen_headers += 1
                    else:
                        decoded_samples += dec.decode_with_gap(audio_seq, op.data, lambda _: None)
                        audio_seq += 1

        assert seen_headers == 2
        assert audio_seq == 25
        assert decoded_samples == src.size
        assert demux.stats.bytes_skipped == 0


def test_memory_and_file_transports() -> None:
    a, b = MemoryTransport.pair(4)
    a.send(b"hello-world")
    with pytest.raises(PacketTooLargeError):
        b.recv_into(bytearray(4))
    big = bytearray(32)
    assert b.recv_into(big) == 11 and bytes(big[:11]) == b"hello-world"
    a.send(b"last")
    a.close()
    assert b.recv_into(big) == 4 and bytes(big[:4]) == b"last"
    with pytest.raises(TransportClosedError):
        b.recv_into(big)

    # FilePacketWriter / Reader + oversized record stays in sync.
    sink = io.BytesIO()
    fw = FilePacketWriter(sink)
    fw.write_packet(1_000, b"too-long-payload")
    fw.write_packet(21_000, b"ok")
    fw.flush()
    fr = FilePacketReader(io.BytesIO(sink.getvalue()))
    small = bytearray(4)
    with pytest.raises(PacketTooLargeError):
        fr.read_packet_into(small)
    assert fr.read_packet_into(small) == (21_000, 2)
    assert bytes(small[:2]) == b"ok"
    assert fr.read_packet_into(small) is None

    ft = FileTransport(io.BytesIO(sink.getvalue()), io.BytesIO())
    assert ft.recv_into(big) == 16
    assert ft.recv_into(big) == 2
    with pytest.raises(TransportClosedError):
        ft.recv_into(big)


def test_udp_and_ws_loopback_transports() -> None:
    # RFC 6455 §1.3 test vector.
    assert ws_accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="

    # UDP loopback.
    s1 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s1.bind(("127.0.0.1", 0))
    s2.bind(("127.0.0.1", 0))
    a_addr, b_addr = s1.getsockname(), s2.getsockname()
    s1.close()
    s2.close()
    with UdpTransport.connect(a_addr, b_addr) as ua, UdpTransport.connect(b_addr, a_addr) as ub:
        ua.send(b"hello-udp")
        buf = bytearray(64)
        got = None
        for _ in range(50):
            n = ub.recv_into(buf)
            if n is not None:
                got = bytes(buf[:n])
                break
            time.sleep(0.001)
        assert got == b"hello-udp"

    # WebSocket loopback with extended 16-bit payload length (>= 126 bytes).
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    addr = listener.getsockname()
    srv_msgs: list[bytes] = []

    def _srv() -> None:
        conn, _ = listener.accept()
        with WsTransport.accept(conn) as ws:
            rb = bytearray(512)
            while len(srv_msgs) < 2:
                n = ws.recv_into(rb)
                if n is not None:
                    srv_msgs.append(bytes(rb[:n]))
                    ws.send(memoryview(rb)[:n])
                else:
                    time.sleep(0.001)

    t = threading.Thread(target=_srv)
    t.start()
    try:
        with WsTransport.connect(addr, "/audio") as client:
            m1 = b"short-frame"
            m2 = bytes([0x5A]) * 300
            client.send(m1)
            client.send(m2)
            rb = bytearray(512)
            echoed: list[bytes] = []
            while len(echoed) < 2:
                n = client.recv_into(rb)
                if n is not None:
                    echoed.append(bytes(rb[:n]))
                else:
                    time.sleep(0.001)
        t.join()
    finally:
        listener.close()
    assert srv_msgs == [m1, m2]
    assert echoed == [m1, m2]


def test_stream_over_memory_transport_threads() -> None:
    tx_ep, rx_ep = MemoryTransport.pair(16)
    src = _sine(SampleRate.HZ_16000, 320 * 20)

    def _sender() -> None:
        wire = bytearray(MAX_SLOT_BYTES)
        wire_view = memoryview(wire)
        with StreamEncoder(EncoderConfig()) as enc:

            def _send(pkt: EncodedPacket) -> None:
                n = encode_wire_packet_into(pkt.header, pkt.data, wire)
                while True:
                    try:
                        tx_ep.send(wire_view[:n])
                        break
                    except TransportWouldBlockError:
                        time.sleep(0.0001)

            enc.push_pcm(src, _send)
        tx_ep.close()

    t = threading.Thread(target=_sender)
    t.start()
    rb = bytearray(MAX_SLOT_BYTES)
    rb_view = memoryview(rb)
    total = 0
    with StreamDecoder(StreamDecoderConfig()) as dec:
        while True:
            try:
                n = rx_ep.recv_into(rb)
            except TransportClosedError:
                break
            if n is None:
                time.sleep(0.0001)
                continue
            hdr, payload = decode_wire_packet(rb_view[:n])
            total += dec.decode_with_gap(hdr.seq, payload, lambda _: None)
        assert dec.stats.packets_decoded == 20
    t.join()
    assert total == 320 * 20
