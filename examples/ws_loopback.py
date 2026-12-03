"""Example: Loopback RFC 6455 binary WebSocket voice streaming with RTT latency histogram.

Run: ``uv run python examples/ws_loopback.py``
"""

from __future__ import annotations

import math
import socket
import threading
import time

import numpy as np

from oggle.audio import Channels, SampleRate
from oggle.codec import Decoder, EncoderConfig
from oggle.errors import TransportWouldBlockError
from oggle.metrics import LatencyHistogram
from oggle.packet import decode_wire_packet, encode_wire_packet_into
from oggle.ring import MAX_SLOT_BYTES
from oggle.stream import EncodedPacket, StreamEncoder
from oggle.transport import WsTransport


def main() -> None:
    frames = 60
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    addr = listener.getsockname()
    decoded_box = [0]

    def _server() -> None:
        conn, _ = listener.accept()
        with WsTransport.accept(conn) as ws, Decoder(SampleRate.HZ_16000, Channels.MONO) as dec:
            rb = bytearray(MAX_SLOT_BYTES)
            rb_view = memoryview(rb)
            pcm = np.empty(dec.max_frame_len, dtype=np.int16)
            count = 0
            while count < frames:
                n = ws.recv_into(rb)
                if n is None:
                    time.sleep(0.0001)
                    continue
                _hdr, payload = decode_wire_packet(rb_view[:n])
                dec.decode_into(payload, pcm)
                ws.send(b"ack!")
                count += 1
            decoded_box[0] = count

    t = threading.Thread(target=_server)
    t.start()

    rtt_hist = LatencyHistogram()
    wire = bytearray(MAX_SLOT_BYTES)
    wire_view = memoryview(wire)
    ack = bytearray(16)
    try:
        with WsTransport.connect(addr, "/stream") as client, StreamEncoder(EncoderConfig()) as enc:
            for i in range(frames):
                ts = (i * 320 + np.arange(320, dtype=np.float64)) / 16_000.0
                frame = (np.sin(2.0 * math.pi * 520.0 * ts) * 8_000.0).astype(np.int16)
                t0 = time.perf_counter_ns()
                wire_len = 0

                def _enc(pkt: EncodedPacket) -> None:
                    nonlocal wire_len
                    wire_len = encode_wire_packet_into(pkt.header, pkt.data, wire)

                enc.push_pcm(frame, _enc)
                while True:
                    try:
                        client.send(wire_view[:wire_len])
                        break
                    except TransportWouldBlockError:
                        time.sleep(0.0001)
                while client.recv_into(ack) is None:
                    time.sleep(0.0001)
                rtt_hist.record_us((time.perf_counter_ns() - t0) // 1_000)
        t.join()
    finally:
        listener.close()

    s = rtt_hist.summary()
    print(
        f"WebSocket loopback ({addr}): server decoded {decoded_box[0]} frames | "
        f"RTT p50={s.p50_us}us p95={s.p95_us}us p99={s.p99_us}us max={s.max_us}us"
    )


if __name__ == "__main__":
    main()
