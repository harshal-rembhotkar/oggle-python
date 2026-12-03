"""Non-blocking connected UDP datagram transport."""

from __future__ import annotations

import errno
import socket
from types import TracebackType

from oggle.errors import TransportClosedError, TransportError, TransportWouldBlockError


class UdpTransport:
    """Non-blocking UDP datagram transport writing directly into caller buffers."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._local_addr: tuple[str, int] = sock.getsockname()
        self._peer_addr: tuple[str, int] = sock.getpeername()

    @classmethod
    def connect(cls, local: tuple[str, int], peer: tuple[str, int]) -> UdpTransport:
        """Binds to ``local`` and connects to ``peer`` in non-blocking mode."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(local)
            sock.connect(peer)
            sock.setblocking(False)
        except OSError as exc:
            sock.close()
            raise TransportError(f"UDP connect failed: {exc}") from exc
        return cls(sock)

    @property
    def local_addr(self) -> tuple[str, int]:
        return self._local_addr

    @property
    def peer_addr(self) -> tuple[str, int]:
        return self._peer_addr

    def send(self, packet: bytes | bytearray | memoryview) -> int:
        try:
            return self._sock.send(packet)
        except BlockingIOError as exc:
            raise TransportWouldBlockError("UDP send buffer full") from exc
        except OSError as exc:
            raise TransportError(f"UDP send error: {exc}") from exc

    def recv_into(self, buf: bytearray | memoryview) -> int | None:
        try:
            return self._sock.recv_into(buf)
        except BlockingIOError:
            return None
        except OSError as exc:
            if exc.errno == errno.ECONNREFUSED:
                raise TransportClosedError("UDP peer refused connection") from exc
            raise TransportError(f"UDP recv error: {exc}") from exc

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> UdpTransport:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
