# core/runtime/runner.py
from __future__ import annotations
import asyncio
import time
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, Tuple

def now_ms() -> int:
    return int(time.time() * 1000)

@dataclass
class FramePacket:
    pts: int
    ts_sender_ms: int
    frame: Any              # av.VideoFrame or numpy or whatever
    ts_recv_ms: int         # B 接收到帧的时间（近似）

@dataclass
class InferOutput:
    pts: int
    ts_sender_ms: int
    ts_infer_ms: int
    infer_ms: int
    dets: list

class LatestFrameRunner:
    """
    Real-time runner with latest-frame-wins + infer_fps throttle.

    - push() overwrites the latest slot, never unbounded queue.
    - loop() pulls latest at most max_infer_fps and calls infer_fn.
    """
    def __init__(
        self,
        *,
        logger: logging.Logger,
        max_infer_fps: float = 10.0,
        infer_fn: Callable[[FramePacket], Awaitable[InferOutput]],
    ):
        self.logger = logger
        self.max_infer_fps = float(max_infer_fps)
        self.infer_fn = infer_fn

        self._latest: Optional[FramePacket] = None
        self._new_event = asyncio.Event()
        self._lock = asyncio.Lock()

        # metrics
        self.pushed = 0
        self.processed = 0
        self.dropped = 0
        self.last_infer_ms = 0
        self.last_pts: Optional[int] = None

        # throttle
        self._min_interval = 0.0 if self.max_infer_fps <= 0 else (1.0 / self.max_infer_fps)
        self._last_run_t = 0.0

        self._stop = False

    async def push(self, pkt: FramePacket) -> None:
        """
        Overwrite latest. If overwritten before being processed => drop count.
        """
        async with self._lock:
            self.pushed += 1
            if self._latest is not None:
                # old latest is being replaced before processing
                self.dropped += 1
            self._latest = pkt
            self.last_pts = pkt.pts
            self._new_event.set()

    async def pop_latest(self) -> Optional[FramePacket]:
        async with self._lock:
            pkt = self._latest
            self._latest = None
            self._new_event.clear()
            return pkt

    async def stop(self) -> None:
        self._stop = True
        self._new_event.set()

    async def loop(self, *, report_every_s: float = 2.0) -> None:
        """
        Main loop: wait for new frames, throttle, infer, output via callback (handled outside).
        """
        next_report = time.time() + report_every_s

        while not self._stop:
            # wait for at least one frame
            await self._new_event.wait()
            if self._stop:
                break

            # throttle by max_infer_fps
            if self._min_interval > 0:
                now = time.time()
                dt = now - self._last_run_t
                if dt < self._min_interval:
                    await asyncio.sleep(self._min_interval - dt)

            pkt = await self.pop_latest()
            if pkt is None:
                continue

            t0 = now_ms()
            out = await self.infer_fn(pkt)
            t1 = now_ms()

            self.processed += 1
            self.last_infer_ms = int(t1 - t0)
            self._last_run_t = time.time()

            # periodic report
            if time.time() >= next_report:
                # inferred fps approx in this window is not tracked precisely; processed delta is enough for M1
                self.logger.info(
                    f"runner metrics: pushed={self.pushed} processed={self.processed} "
                    f"dropped={self.dropped} drop_ratio={self.dropped/max(1,self.pushed):.3f} "
                    f"last_pts={self.last_pts} last_infer_ms={self.last_infer_ms}"
                )
                next_report = time.time() + report_every_s

            # yield result to caller via a hook by storing
            # We return via a queue-free callback pattern: caller wraps infer_fn to send result.
            # (out is already computed; caller can send it inside infer_fn or wrap loop)
