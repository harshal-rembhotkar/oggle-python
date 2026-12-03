"""Synchronous, zero-dependency RFC 6455 binary WebSocket transport over TCP.

Supports both client (``connect``) and server (``accept``) handshakes, binary frames
(opcode 0x2), client masking, ping/pong, close handling, and preallocated framing buffers.
"""

from __future__ import annotations

import base64
import hashlib
import socket
import struct
import time
from types import TracebackType

from oggle.errors import (
    PacketTooLargeError,
    TransportClosedError,
    TransportError,
    TransportWouldBlockError,
)
from oggle.ring import MAX_SLOT_BYTES
from oggle.rng import SimRng

_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_OP_BINARY = 0x2
_OP_CLOSE = 0x8
_OP_PING = 0x9
_OP_PONG = 0xA


def ws_accept_key(client_key: str) -> str:
    """Computes RFC 6455 §1.3 ``Sec-WebSocket-Accept`` header value."""
    digest = hashlib.sha1(client_key.encode("ascii") + _WS_GUID).digest()
    return base64.b64encode(digest).decode("ascii")


def _read_http_headers(sock: socket.socket) -> tuple[str, bytes]:
    buf = bytearray()
    while True:
        chunk = sock.recv(512)
        if not chunk:
            raise TransportClosedError("peer closed during WebSocket handshake")
        buf.extend(chunk)
        idx = buf.find(b"\r\n\r\n")
        if idx != -1:
            hdr_end = idx + 4
            try:
                hdr = bytes(buf[:hdr_end]).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise TransportError("non-UTF-8 HTTP header") from exc
            return hdr, bytes(buf[hdr_end:])
        if len(buf) > 8192:
            raise TransportError("HTTP header too large")


def _find_header(headers: str, name_lower: str) -> str | None:
    for line in headers.splitlines()[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            if k.strip().lower() == name_lower:
                return v.strip()
    return None


class WsTransport:
    """Synchronous RFC 6455 binary WebSocket transport over TCP."""

    def __init__(self, sock: socket.socket, is_client: bool, leftover: bytes = b"") -> None:
        self._sock = sock
        self._is_client = is_client
        self._rng = SimRng(0x5753_0001)
        self._tx_buf = bytearray(MAX_SLOT_BYTES + 16)
        self._tx_view = memoryview(self._tx_buf)
        cap = (MAX_SLOT_BYTES + 64) * 2
        self._rx_buf = bytearray(cap)
        self._rx_view = memoryview(self._rx_buf)
        n = min(len(leftover), cap)
        if n > 0:
            self._rx_buf[:n] = leftover[:n]
        self._rx_pos = 0
        self._rx_end = n
        self._closed = False

    @classmethod
    def connect(cls, addr: tuple[str, int], path: str = "/ws") -> WsTransport:
        """Connects to a WebSocket server and completes the RFC 6455 client handshake."""
        sock = socket.create_connection(addr)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            key = "dGhlIHNhbXBsZSBub25jZQ=="
            expected = ws_accept_key(key)
            req = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {addr[0]}:{addr[1]}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            )
            sock.sendall(req.encode("ascii"))
            hdr, leftover = _read_http_headers(sock)
            if not hdr.startswith("HTTP/1.1 101"):
                raise TransportError("WebSocket handshake rejected")
            accept = _find_header(hdr, "sec-websocket-accept")
            if accept != expected:
                raise TransportError("invalid Sec-WebSocket-Accept")
            sock.setblocking(False)
        except Exception:
            sock.close()
            raise
        return cls(sock, is_client=True, leftover=leftover)

    @classmethod
    def accept(cls, sock: socket.socket) -> WsTransport:
        """Completes the RFC 6455 server handshake on an accepted TCP socket."""
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            hdr, leftover = _read_http_headers(sock)
            key = _find_header(hdr, "sec-websocket-key")
            if key is None:
                raise TransportError("missing Sec-WebSocket-Key")
            accept = ws_accept_key(key)
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            )
            sock.sendall(resp.encode("ascii"))
            sock.setblocking(False)
        except Exception:
            sock.close()
            raise
        return cls(sock, is_client=False, leftover=leftover)

    def send(self, packet: bytes | bytearray | memoryview) -> int:
        return self._send_frame(_OP_BINARY, packet)

    def _send_frame(self, opcode: int, payload: bytes | bytearray | memoryview) -> int:
        if self._closed:
            raise TransportClosedError("WebSocket closed")
        plen = len(payload)
        if plen > MAX_SLOT_BYTES:
            raise PacketTooLargeError(plen, MAX_SLOT_BYTES)

        pos = 0
        self._tx_buf[pos] = 0x80 | (opcode & 0x0F)
        pos += 1
        mask_bit = 0x80 if self._is_client else 0x00
        if plen < 126:
            self._tx_buf[pos] = mask_bit | plen
            pos += 1
        else:
            self._tx_buf[pos] = mask_bit | 126
            pos += 1
            struct.pack_into(">H", self._tx_buf, pos, plen)
            pos += 2

        if self._is_client:
            mask_u32 = self._rng.next_u64() & 0xFFFF_FFFF
            mask = mask_u32.to_bytes(4, "little")
            self._tx_buf[pos : pos + 4] = mask
            pos += 4
            for i in range(plen):
                self._tx_buf[pos + i] = payload[i] ^ mask[i & 3]
        else:
            self._tx_buf[pos : pos + plen] = payload
        pos += plen

        written = 0
        while written < pos:
            try:
                n = self._sock.send(self._tx_view[written:pos])
            except BlockingIOError as exc:
                if written == 0:
                    raise TransportWouldBlockError("WebSocket send would block") from exc
                time.sleep(0.0001)
                continue
            except OSError as exc:
                self._closed = True
                raise TransportError(f"WebSocket send error: {exc}") from exc
            if n == 0:
                self._closed = True
                raise TransportClosedError("WebSocket closed")
            written += n
        return plen

    def _fill_rx(self) -> bool:
        if self._rx_pos > 0 and len(self._rx_buf) - self._rx_end < MAX_SLOT_BYTES:
            rem = self._rx_end - self._rx_pos
            self._rx_buf[:rem] = self._rx_buf[self._rx_pos : self._rx_end]
            self._rx_pos = 0
            self._rx_end = rem
        if self._rx_end == len(self._rx_buf):
            return False
        try:
            n = self._sock.recv_into(self._rx_view[self._rx_end :])
        except BlockingIOError:
            return False
        except OSError as exc:
            self._closed = True
            raise TransportError(f"WebSocket recv error: {exc}") from exc
        if n == 0:
            self._closed = True
            raise TransportClosedError("WebSocket peer closed")
        self._rx_end += n
        return True

    def recv_into(self, buf: bytearray | memoryview) -> int | None:
        while True:
            if self._closed and self._rx_pos == self._rx_end:
                raise TransportClosedError("WebSocket closed")
            avail = self._rx_end - self._rx_pos
            if avail >= 2:
                b0 = self._rx_buf[self._rx_pos]
                b1 = self._rx_buf[self._rx_pos + 1]
                opcode = b0 & 0x0F
                masked = (b1 & 0x80) != 0
                len_code = b1 & 0x7F
                if len_code <= 125:
                    hdr_len, payload_len = 2, len_code
                elif len_code == 126:
                    if avail < 4:
                        if not self._fill_rx():
                            return None
                        continue
                    hdr_len = 4
                    (payload_len,) = struct.unpack_from(">H", self._rx_buf, self._rx_pos + 2)
                else:
                    if avail < 10:
                        if not self._fill_rx():
                            return None
                        continue
                    hdr_len = 10
                    (payload_len,) = struct.unpack_from(">Q", self._rx_buf, self._rx_pos + 2)

                if payload_len > MAX_SLOT_BYTES:
                    raise PacketTooLargeError(payload_len, MAX_SLOT_BYTES)

                mask_len = 4 if masked else 0
                total = hdr_len + mask_len + payload_len
                if avail < total:
                    if not self._fill_rx():
                        return None
                    continue

                mask = (
                    self._rx_buf[self._rx_pos + hdr_len : self._rx_pos + hdr_len + 4]
                    if masked
                    else b"\x00\x00\x00\x00"
                )
                data_start = self._rx_pos + hdr_len + mask_len

                if opcode == _OP_CLOSE:
                    self._rx_pos += total
                    self._closed = True
                    raise TransportClosedError("WebSocket received close frame")
                if opcode == _OP_PING:
                    pong = bytearray(min(128, payload_len))
                    for i in range(len(pong)):
                        pong[i] = self._rx_buf[data_start + i] ^ (mask[i & 3] if masked else 0)
                    self._rx_pos += total
                    self._send_frame(_OP_PONG, pong)
                    continue
                if opcode == _OP_PONG:
                    self._rx_pos += total
                    continue

                if payload_len > len(buf):
                    # Leave frame intact in rx_buf so caller can retry with a larger buffer.
                    raise PacketTooLargeError(payload_len, len(buf))
                if masked:
                    for i in range(payload_len):
                        buf[i] = self._rx_buf[data_start + i] ^ mask[i & 3]
                else:
                    buf[:payload_len] = self._rx_view[data_start : data_start + payload_len]
                self._rx_pos += total
                if self._rx_pos == self._rx_end:
                    self._rx_pos = 0
                    self._rx_end = 0
                return payload_len

            if not self._fill_rx():
                return None

    def close(self) -> None:
        self._closed = True
        self._sock.close()

    def __enter__(self) -> WsTransport:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
