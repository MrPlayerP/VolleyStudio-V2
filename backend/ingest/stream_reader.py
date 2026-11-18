"""Unified PyAV frame reader for local video files and live SRT/RTMP streams.

File mode decodes synchronously in the caller's thread and never drops frames, so
``frame_idx`` / ``timestamp_s`` are fully deterministic. Live mode decodes on a daemon
producer thread into a bounded :class:`FrameRingBuffer` that drops the oldest frame when
the consumer falls behind (latency over completeness); ``frame_idx`` still counts every
decoded frame so gaps reveal drops.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from types import TracebackType
from typing import Self
from urllib.parse import urlparse

import av

from backend.schemas.telemetry import StreamInfo, VideoFrame

LIVE_SCHEMES: frozenset[str] = frozenset({"srt", "rtmp", "rtmps", "rtsp", "udp", "tcp"})


class FrameRingBuffer[T]:
    """Bounded thread-safe FIFO that drops the oldest item when full."""

    def __init__(self, maxlen: int) -> None:
        if maxlen < 1:
            raise ValueError("maxlen must be >= 1")
        self._buf: deque[T] = deque()
        self._maxlen = maxlen
        self._cond = threading.Condition()
        self._closed = False
        self._dropped = 0

    def put(self, item: T) -> None:
        with self._cond:
            if self._closed:
                return
            if len(self._buf) >= self._maxlen:
                self._buf.popleft()
                self._dropped += 1
            self._buf.append(item)
            self._cond.notify()

    def get(self, timeout: float | None = None) -> T | None:
        """Return the oldest item, or ``None`` on timeout or once closed and drained.

        A closed, empty buffer returns ``None`` immediately without waiting.
        """
        with self._cond:
            self._cond.wait_for(lambda: len(self._buf) > 0 or self._closed, timeout=timeout)
            if self._buf:
                return self._buf.popleft()
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def dropped(self) -> int:
        with self._cond:
            return self._dropped

    def __len__(self) -> int:
        with self._cond:
            return len(self._buf)


def is_live_source(source: str | Path) -> bool:
    return urlparse(str(source)).scheme.lower() in LIVE_SCHEMES


class StreamReader:
    """Iterate :class:`VideoFrame` objects from a video file or a live stream.

    Usage::

        with StreamReader("data/golden_rally.mp4") as reader:
            for frame in reader:
                ...
    """

    def __init__(
        self,
        source: str | Path,
        *,
        live: bool | None = None,
        buffer_size: int = 64,
        max_frames: int | None = None,
        open_options: dict[str, str] | None = None,
        read_timeout_s: float = 10.0,
    ) -> None:
        self.source = str(source)
        self.live = is_live_source(source) if live is None else live
        self.max_frames = max_frames
        self.read_timeout_s = read_timeout_s
        self._open_options = open_options or {}
        self._buffer: FrameRingBuffer[VideoFrame] = FrameRingBuffer(buffer_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._producer_error: BaseException | None = None
        self._container: av.container.InputContainer | None = None
        self._info: StreamInfo | None = None
        self._iterated = False
        self._open()

    # ------------------------------------------------------------------ lifecycle
    def _open(self) -> None:
        if not self.live and not Path(self.source).exists():
            raise FileNotFoundError(self.source)
        self._container = av.open(self.source, mode="r", options=self._open_options)
        if not self._container.streams.video:
            self._container.close()
            raise ValueError(f"No video stream in {self.source}")
        stream = self._container.streams.video[0]
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate) if stream.average_rate else None
        tb = float(stream.time_base) if stream.time_base else None
        self._info = StreamInfo(
            source=self.source,
            is_live=self.live,
            width=stream.codec_context.width,
            height=stream.codec_context.height,
            fps=fps,
            time_base=tb,
            n_frames=(stream.frames or None) if not self.live else None,
        )

    @property
    def info(self) -> StreamInfo:
        assert self._info is not None
        return self._info

    @property
    def dropped_frames(self) -> int:
        return self._buffer.dropped

    def close(self) -> None:
        self._stop.set()
        self._buffer.close()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._container is not None:
            self._container.close()
            self._container = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------------ decoding
    def _decode(self) -> Iterator[VideoFrame]:
        """Decode frames sequentially, yielding deterministic indices and timestamps."""
        assert self._container is not None
        stream = self._container.streams.video[0]
        time_base: Fraction | None = stream.time_base
        fps = self.info.fps
        first_pts: int | None = None
        for idx, frame in enumerate(self._container.decode(stream)):
            if self._stop.is_set():
                return
            if self.max_frames is not None and idx >= self.max_frames:
                return
            pts = frame.pts
            if pts is not None and time_base is not None:
                if first_pts is None:
                    first_pts = pts
                ts = max(0.0, float((pts - first_pts) * time_base))
            elif fps:
                ts = idx / fps
            else:
                ts = 0.0
            yield VideoFrame(
                frame_idx=idx,
                timestamp_s=ts,
                image=frame.to_ndarray(format="bgr24"),
                pts=pts,
            )

    def _produce(self) -> None:
        try:
            for vf in self._decode():
                self._buffer.put(vf)
        except BaseException as exc:  # noqa: BLE001 - re-raised in consumer thread
            self._producer_error = exc
        finally:
            self._buffer.close()

    def __iter__(self) -> Iterator[VideoFrame]:
        if self._iterated:
            raise RuntimeError("StreamReader can only be iterated once; open a new reader.")
        self._iterated = True
        if not self.live:
            yield from self._decode()
            return

        self._thread = threading.Thread(target=self._produce, name="StreamReader", daemon=True)
        self._thread.start()
        while True:
            item = self._buffer.get(timeout=self.read_timeout_s)
            if item is None:
                if self._producer_error is not None:
                    raise self._producer_error
                if self._buffer.closed:
                    return
                raise TimeoutError(
                    f"No frame received from {self.source} within {self.read_timeout_s}s"
                )
            yield item


def read_first_frame(source: str | Path) -> VideoFrame:
    """Convenience helper returning frame 0 of a file/stream."""
    with StreamReader(source, max_frames=1) as reader:
        for frame in reader:
            return frame
    raise ValueError(f"No frames decoded from {source}")
