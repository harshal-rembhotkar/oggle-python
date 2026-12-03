"""Example: Two-thread voice streaming over loopback UDP with 16-byte wire framing.

Run: ``uv run python examples/udp_loopback.py``
"""

from __future__ import annotations

import math
import socket
import threading
import time

import numpy as np

from oggle.audio import Channels, SampleRate
from oggle.codec import EncoderConfig
from oggle.errors import TransportWouldBlockError
from oggle.packet import decode_wire_packet, encode_wire_packet_into
from oggle.ring import MAX_SLOT_BYTES
from oggle.stream import EncodedPacket, StreamDecoder, StreamDecoderConfig, StreamEncoder
from oggle.transport import UdpTransport


def main() -> None:
    s1 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s1.bind(("127.0.0.1", 0))
    s2.bind(("127.0.0.1", 0))
    tx_addr, rx_addr = s1.getsockname(), s2.getsockname()
    s1.close()
    s2.close()

    frames = 50
    with UdpTransport.connect(tx_addr, rx_addr) as tx, UdpTransport.connect(rx_addr, tx_addr) as rx:

        def _sender() -> None:
            wire = bytearray(MAX_SLOT_BYTES)
            wire_view = memoryview(wire)
            with StreamEncoder(
                EncoderConfig(sample_rate=SampleRate.HZ_16000, channels=Channels.MONO)
            ) as enc:

                def _send(pkt: EncodedPacket) -> None:
                    n = encode_wire_packet_into(pkt.header, pkt.data, wire)
                    while True:
                        try:
                            tx.send(wire_view[:n])
                            break
                        except TransportWouldBlockError:
                            time.sleep(0.0001)

                for i in range(frames):
                    t = (i * 320 + np.arange(320, dtype=np.float64)) / 16_000.0
                    pcm = (np.sin(2.0 * math.pi * 440.0 * t) * 9_000.0).astype(np.int16)
                    enc.push_pcm(pcm, _send)

        t = threading.Thread(target=_sender)
        t.start()

        recv_buf = bytearray(MAX_SLOT_BYTES)
        recv_view = memoryview(recv_buf)
        total_samples = 0
        with StreamDecoder(StreamDecoderConfig()) as dec:
            while dec.stats.packets_decoded < frames:
                n = rx.recv_into(recv_buf)
                if n is None:
                    time.sleep(0.0001)
                    continue
                hdr, payload = decode_wire_packet(recv_view[:n])
                total_samples += dec.decode_with_gap(hdr.seq, payload, lambda _: None)
            stats = dec.stats
        t.join()

    print(
        f"UDP loopback ({tx_addr} -> {rx_addr}): decoded {stats.packets_decoded} packets "
        f"({total_samples} samples, {stats.plc_frames} PLC)"
    )


if __name__ == "__main__":
    main()
