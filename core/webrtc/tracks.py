# core/webrtc/tracks.py
from __future__ import annotations
import asyncio
import logging
import time
from typing import Callable, Optional

from aiortc import VideoStreamTrack
from av import VideoFrame

def now_ms() -> int:
    return int(time.time() * 1000)

class MetaVideoTrack(VideoStreamTrack):
    """
    Wrap a source VideoStreamTrack. For each outgoing frame, emit FrameMeta via callback.

    - pts here is a monotonic counter (NOT the RTP/AV pts). This is sufficient for M0.
    - callback must be non-blocking; we schedule it on event loop to avoid slowing down track.
    """
    kind = "video"

    def __init__(
        self,
        source: VideoStreamTrack,
        *,
        session_id: str,
        logger: logging.Logger,
        on_frame_meta: Callable[[int, int], None],
        pts_start: int = 0,
    ):
        super().__init__()
        self._source = source
        self._session_id = session_id
        self._logger = logger
        self._on_frame_meta = on_frame_meta
        self._pts = pts_start

    async def recv(self) -> VideoFrame:
        frame = await self._source.recv()
        self._pts += 1
        ts = now_ms()
        try:
            # Keep it fast; callback should schedule real send
            self._on_frame_meta(self._pts, ts)
        except Exception as e:
            self._logger.exception("on_frame_meta failed", exc_info=e)
        return frame
