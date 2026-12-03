"""Safe, zero-copy-into-buffer ctypes wrapper around system libopus (ADR-001)."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from dataclasses import dataclass
from enum import IntEnum
from types import TracebackType

import numpy as np
from numpy.typing import NDArray

from oggle.audio import MAX_FRAME_SAMPLES_48K, MAX_OPUS_PACKET, Channels, FrameDuration, SampleRate
from oggle.errors import CodecError

# libopus error codes
OPUS_OK = 0
OPUS_BAD_ARG = -1
OPUS_BUFFER_TOO_SMALL = -2
OPUS_INTERNAL_ERROR = -3
OPUS_INVALID_PACKET = -4
OPUS_UNIMPLEMENTED = -5
OPUS_INVALID_STATE = -6
OPUS_ALLOC_FAIL = -7

# libopus CTL request IDs
OPUS_SET_BITRATE_REQUEST = 4002
OPUS_SET_VBR_REQUEST = 4006
OPUS_SET_COMPLEXITY_REQUEST = 4010
OPUS_SET_INBAND_FEC_REQUEST = 4012
OPUS_SET_PACKET_LOSS_PERC_REQUEST = 4014
OPUS_SET_DTX_REQUEST = 4016
OPUS_SET_SIGNAL_REQUEST = 4024
OPUS_GET_LOOKAHEAD_REQUEST = 4027
OPUS_RESET_STATE = 4028
OPUS_SET_GAIN_REQUEST = 4034

OPUS_AUTO = -1000
OPUS_SIGNAL_VOICE = 3001

_ERROR_NAMES: dict[int, str] = {
    OPUS_BAD_ARG: "bad argument",
    OPUS_BUFFER_TOO_SMALL: "buffer too small",
    OPUS_INTERNAL_ERROR: "internal error",
    OPUS_INVALID_PACKET: "invalid packet",
    OPUS_UNIMPLEMENTED: "unimplemented",
    OPUS_INVALID_STATE: "invalid state",
    OPUS_ALLOC_FAIL: "allocation failed",
}


class Application(IntEnum):
    """Opus encoder application mode."""

    VOIP = 2048
    AUDIO = 2049
    LOW_DELAY = 2051


@dataclass(slots=True)
class EncoderConfig:
    """Configuration for :class:`Encoder`."""

    sample_rate: SampleRate = SampleRate.HZ_16000
    channels: Channels = Channels.MONO
    application: Application = Application.VOIP
    bitrate_bps: int | None = 24_000
    complexity: int = 5
    frame: FrameDuration = FrameDuration.MS_20
    vbr: bool = True
    inband_fec: bool = False
    packet_loss_perc: int = 0
    dtx: bool = False


_LIB: ctypes.CDLL | None = None


def _load_libopus() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    candidates: list[str] = []
    env_path = os.environ.get("OGGLE_LIBOPUS")
    if env_path:
        candidates.append(env_path)
    found = ctypes.util.find_library("opus")
    if found:
        candidates.append(found)
    candidates.extend(
        [
            "libopus.so.0",
            "libopus.so",
            "libopus.0.dylib",
            "libopus.dylib",
            "opus.dll",
            "libopus-0.dll",
        ]
    )

    last_err: OSError | None = None
    lib: ctypes.CDLL | None = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError as exc:
            last_err = exc

    if lib is None:
        raise CodecError(
            f"failed to load system libopus (tried {candidates}): {last_err}"
        ) from last_err

    # Configure non-variadic function signatures strictly.
    lib.opus_get_version_string.argtypes = []
    lib.opus_get_version_string.restype = ctypes.c_char_p

    lib.opus_encoder_create.argtypes = [
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.opus_encoder_create.restype = ctypes.c_void_p

    lib.opus_encoder_destroy.argtypes = [ctypes.c_void_p]
    lib.opus_encoder_destroy.restype = None

    lib.opus_encode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.opus_encode.restype = ctypes.c_int32

    lib.opus_encode_float.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.opus_encode_float.restype = ctypes.c_int32

    # Variadic CTLs: set restype only (ctypes passes explicit c_int / byref arguments).
    lib.opus_encoder_ctl.restype = ctypes.c_int

    lib.opus_decoder_create.argtypes = [
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.opus_decoder_create.restype = ctypes.c_void_p

    lib.opus_decoder_destroy.argtypes = [ctypes.c_void_p]
    lib.opus_decoder_destroy.restype = None

    lib.opus_decode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.opus_decode.restype = ctypes.c_int

    lib.opus_decode_float.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.opus_decode_float.restype = ctypes.c_int

    lib.opus_decoder_ctl.restype = ctypes.c_int

    _LIB = lib
    return lib


def _check(ret: int) -> int:
    if ret < 0:
        name = _ERROR_NAMES.get(ret, "unknown error")
        raise CodecError(f"libopus error {ret}: {name}", code=ret)
    return ret


def _writable_ptr(buf: bytearray | memoryview) -> tuple[ctypes.c_void_p, int, object]:
    """Returns ``(ptr, len, keepalive)`` for a writable buffer without creating array types."""
    n = len(buf)
    if n == 0:
        return ctypes.c_void_p(0), 0, None
    first = ctypes.c_ubyte.from_buffer(buf)
    return ctypes.c_void_p(ctypes.addressof(first)), n, first


def _readonly_ptr(buf: bytes | bytearray | memoryview) -> tuple[ctypes.c_void_p, int, object]:
    """Returns ``(ptr, len, keepalive)`` for a packet buffer without NUL truncation."""
    n = len(buf)
    if n == 0:
        return ctypes.c_void_p(0), 0, None
    if isinstance(buf, bytes):
        return ctypes.c_void_p(ctypes.cast(ctypes.c_char_p(buf), ctypes.c_void_p).value), n, buf
    if isinstance(buf, bytearray):
        first = ctypes.c_ubyte.from_buffer(buf)
        return ctypes.c_void_p(ctypes.addressof(first)), n, first
    if not buf.readonly and buf.c_contiguous:
        first = ctypes.c_ubyte.from_buffer(buf)
        return ctypes.c_void_p(ctypes.addressof(first)), n, first
    raw = bytes(buf)
    return ctypes.c_void_p(ctypes.cast(ctypes.c_char_p(raw), ctypes.c_void_p).value), n, raw


def libopus_version() -> str:
    """Returns the loaded libopus version string (e.g. ``'libopus 1.6.1'``)."""
    lib = _load_libopus()
    raw: bytes = lib.opus_get_version_string()
    return raw.decode("utf-8", errors="replace")


class Encoder:
    """Opus encoder producing one packet per frame with zero-copy buffer output."""

    def __init__(self, cfg: EncoderConfig | None = None) -> None:
        self._cfg = cfg or EncoderConfig()
        if not 0 <= self._cfg.complexity <= 10:
            raise CodecError("complexity must be 0..=10")
        if not 0 <= self._cfg.packet_loss_perc <= 100:
            raise CodecError("packet_loss_perc must be 0..=100")

        self._lib = _load_libopus()
        err = ctypes.c_int(0)
        st = self._lib.opus_encoder_create(
            self._cfg.sample_rate.hz,
            self._cfg.channels.count,
            int(self._cfg.application),
            ctypes.byref(err),
        )
        _check(err.value)
        if not st:
            raise CodecError("opus_encoder_create returned NULL", code=OPUS_ALLOC_FAIL)
        self._st: int | None = int(st)
        self._samples_per_ch = self._cfg.frame.samples(self._cfg.sample_rate)
        self._frame_len = self._samples_per_ch * self._cfg.channels.count
        self._scratch = bytearray(MAX_OPUS_PACKET)

        bitrate = OPUS_AUTO if self._cfg.bitrate_bps is None else int(self._cfg.bitrate_bps)
        self._ctl_set(OPUS_SET_BITRATE_REQUEST, bitrate)
        self._ctl_set(OPUS_SET_COMPLEXITY_REQUEST, self._cfg.complexity)
        self._ctl_set(OPUS_SET_VBR_REQUEST, int(self._cfg.vbr))
        self._ctl_set(OPUS_SET_INBAND_FEC_REQUEST, int(self._cfg.inband_fec))
        self._ctl_set(OPUS_SET_PACKET_LOSS_PERC_REQUEST, self._cfg.packet_loss_perc)
        self._ctl_set(OPUS_SET_DTX_REQUEST, int(self._cfg.dtx))
        if self._cfg.application == Application.VOIP:
            self._ctl_set(OPUS_SET_SIGNAL_REQUEST, OPUS_SIGNAL_VOICE)

        la = ctypes.c_int(0)
        _check(
            self._lib.opus_encoder_ctl(
                ctypes.c_void_p(self._st),
                ctypes.c_int(OPUS_GET_LOOKAHEAD_REQUEST),
                ctypes.byref(la),
            )
        )
        self._lookahead = max(0, la.value)

    def _ensure_open(self) -> ctypes.c_void_p:
        if self._st is None:
            raise CodecError("encoder is closed", code=OPUS_INVALID_STATE)
        return ctypes.c_void_p(self._st)

    def _ctl_set(self, request: int, value: int) -> None:
        st = self._ensure_open()
        _check(self._lib.opus_encoder_ctl(st, ctypes.c_int(request), ctypes.c_int(value)))

    @property
    def config(self) -> EncoderConfig:
        return self._cfg

    @property
    def frame_len(self) -> int:
        """Interleaved samples per frame (``samples_per_channel * channels``)."""
        return self._frame_len

    @property
    def lookahead(self) -> int:
        """Encoder lookahead in samples at the encoder sample rate."""
        return self._lookahead

    @property
    def pre_skip_48k(self) -> int:
        """Lookahead in 48 kHz ticks (``OpusHead.pre_skip``)."""
        return min(0xFFFF, self._lookahead * self._cfg.sample_rate.ticks_48k)

    def set_bitrate(self, bps: int) -> None:
        """Updates target bitrate in bits/sec."""
        self._ctl_set(OPUS_SET_BITRATE_REQUEST, bps)
        self._cfg.bitrate_bps = bps

    def set_packet_loss_perc(self, perc: int) -> None:
        """Updates expected packet loss percentage (0..=100)."""
        if not 0 <= perc <= 100:
            raise CodecError("packet_loss_perc must be 0..=100")
        self._ctl_set(OPUS_SET_PACKET_LOSS_PERC_REQUEST, perc)
        self._cfg.packet_loss_perc = perc

    def reset(self) -> None:
        """Resets internal encoder state, keeping configuration."""
        st = self._ensure_open()
        _check(self._lib.opus_encoder_ctl(st, ctypes.c_int(OPUS_RESET_STATE)))

    def encode_into(self, pcm: NDArray[np.int16], out: bytearray | memoryview) -> int:
        """Encodes one contiguous ``int16`` frame into ``out``; returns bytes written."""
        st = self._ensure_open()
        if pcm.dtype != np.int16 or not pcm.flags.c_contiguous:
            raise CodecError("pcm must be a C-contiguous int16 NumPy array")
        if pcm.size != self._frame_len:
            raise CodecError(f"expected {self._frame_len} interleaved samples, got {pcm.size}")
        out_ptr, max_bytes, _keep = _writable_ptr(out)
        if max_bytes == 0:
            raise CodecError("output buffer too small", code=OPUS_BUFFER_TOO_SMALL)
        n = self._lib.opus_encode(
            st,
            ctypes.c_void_p(pcm.ctypes.data),
            self._samples_per_ch,
            out_ptr,
            max_bytes,
        )
        return _check(int(n))

    def encode_f32_into(self, pcm: NDArray[np.float32], out: bytearray | memoryview) -> int:
        """Encodes one contiguous ``float32`` frame (nominal ±1.0) into ``out``."""
        st = self._ensure_open()
        if pcm.dtype != np.float32 or not pcm.flags.c_contiguous:
            raise CodecError("pcm must be a C-contiguous float32 NumPy array")
        if pcm.size != self._frame_len:
            raise CodecError(f"expected {self._frame_len} interleaved samples, got {pcm.size}")
        out_ptr, max_bytes, _keep = _writable_ptr(out)
        if max_bytes == 0:
            raise CodecError("output buffer too small", code=OPUS_BUFFER_TOO_SMALL)
        n = self._lib.opus_encode_float(
            st,
            ctypes.c_void_p(pcm.ctypes.data),
            self._samples_per_ch,
            out_ptr,
            max_bytes,
        )
        return _check(int(n))

    def encode(self, pcm: NDArray[np.int16]) -> bytes:
        """Convenience wrapper returning a fresh ``bytes`` packet (allocates)."""
        n = self.encode_into(pcm, self._scratch)
        return bytes(self._scratch[:n])

    def close(self) -> None:
        if self._st is not None:
            self._lib.opus_encoder_destroy(ctypes.c_void_p(self._st))
            self._st = None

    def __enter__(self) -> Encoder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Decoder:
    """Opus decoder with PLC and in-band FEC entry points."""

    def __init__(
        self,
        sample_rate: SampleRate = SampleRate.HZ_16000,
        channels: Channels = Channels.MONO,
    ) -> None:
        self._sample_rate = sample_rate
        self._channels = channels
        self._lib = _load_libopus()
        err = ctypes.c_int(0)
        st = self._lib.opus_decoder_create(sample_rate.hz, channels.count, ctypes.byref(err))
        _check(err.value)
        if not st:
            raise CodecError("opus_decoder_create returned NULL", code=OPUS_ALLOC_FAIL)
        self._st: int | None = int(st)

    def _ensure_open(self) -> ctypes.c_void_p:
        if self._st is None:
            raise CodecError("decoder is closed", code=OPUS_INVALID_STATE)
        return ctypes.c_void_p(self._st)

    @property
    def sample_rate(self) -> SampleRate:
        return self._sample_rate

    @property
    def channels(self) -> Channels:
        return self._channels

    @property
    def max_frame_len(self) -> int:
        """Interleaved buffer capacity able to hold any Opus packet (120 ms)."""
        return (MAX_FRAME_SAMPLES_48K // self._sample_rate.ticks_48k) * self._channels.count

    def set_gain_q8(self, gain_q8: int) -> None:
        """Sets output gain in Q7.8 dB (e.g. ``OpusHead.output_gain_q8``)."""
        st = self._ensure_open()
        _check(
            self._lib.opus_decoder_ctl(
                st, ctypes.c_int(OPUS_SET_GAIN_REQUEST), ctypes.c_int(gain_q8)
            )
        )

    def reset(self) -> None:
        """Resets internal decoder state."""
        st = self._ensure_open()
        _check(self._lib.opus_decoder_ctl(st, ctypes.c_int(OPUS_RESET_STATE)))

    def decode_into(
        self,
        packet: bytes | bytearray | memoryview | None,
        out: NDArray[np.int16],
    ) -> int:
        """Decodes ``packet`` into ``out`` (or runs PLC when ``packet`` is ``None``).

        Returns samples per channel written into ``out``.
        """
        st = self._ensure_open()
        if out.dtype != np.int16 or not out.flags.c_contiguous:
            raise CodecError("out must be a C-contiguous int16 NumPy array")
        frames = out.size // self._channels.count
        if frames == 0:
            raise CodecError("output buffer too small", code=OPUS_BUFFER_TOO_SMALL)
        if packet is None:
            ptr, plen, _keep = ctypes.c_void_p(0), 0, None
        else:
            ptr, plen, _keep = _readonly_ptr(packet)
        n = self._lib.opus_decode(st, ptr, plen, ctypes.c_void_p(out.ctypes.data), frames, 0)
        return _check(int(n))

    def decode_f32_into(
        self,
        packet: bytes | bytearray | memoryview | None,
        out: NDArray[np.float32],
    ) -> int:
        """``float32`` variant of :meth:`decode_into`."""
        st = self._ensure_open()
        if out.dtype != np.float32 or not out.flags.c_contiguous:
            raise CodecError("out must be a C-contiguous float32 NumPy array")
        frames = out.size // self._channels.count
        if frames == 0:
            raise CodecError("output buffer too small", code=OPUS_BUFFER_TOO_SMALL)
        if packet is None:
            ptr, plen, _keep = ctypes.c_void_p(0), 0, None
        else:
            ptr, plen, _keep = _readonly_ptr(packet)
        n = self._lib.opus_decode_float(st, ptr, plen, ctypes.c_void_p(out.ctypes.data), frames, 0)
        return _check(int(n))

    def decode_fec_into(
        self,
        next_packet: bytes | bytearray | memoryview,
        out: NDArray[np.int16],
    ) -> int:
        """Recovers the lost frame preceding ``next_packet`` from its in-band FEC data."""
        st = self._ensure_open()
        if out.dtype != np.int16 or not out.flags.c_contiguous:
            raise CodecError("out must be a C-contiguous int16 NumPy array")
        frames = out.size // self._channels.count
        if frames == 0:
            raise CodecError("output buffer too small", code=OPUS_BUFFER_TOO_SMALL)
        ptr, plen, _keep = _readonly_ptr(next_packet)
        n = self._lib.opus_decode(st, ptr, plen, ctypes.c_void_p(out.ctypes.data), frames, 1)
        return _check(int(n))

    def close(self) -> None:
        if self._st is not None:
            self._lib.opus_decoder_destroy(ctypes.c_void_p(self._st))
            self._st = None

    def __enter__(self) -> Decoder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
