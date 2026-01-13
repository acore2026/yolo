# core/runtime/runner.py
from __future__ import annotations
import asyncio
import time
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

def now_ms() -> int:
    return int(time.time() * 1000)

@dataclass
class FramePacket:
    pts: int
    ts_sender_ms: int
    frame: Any              # av.VideoFrame or numpy or whatever
    ts_recv_ms: int         # B-side receive timestamp (approx)

@dataclass
class InferOutput:
    pts: int
    ts_sender_ms: int
    ts_infer_ms: int
    infer_ms: int
    dets: list

class TokenBucket:
    """
    Token bucket rate limiter.

    - rate: tokens per second (max_infer_fps)
    - capacity: max tokens to accumulate (burst control). Default 1.0 means no burst.
    """
    def __init__(self, *, rate: float, capacity: float = 1.0):
        self.rate = max(0.0, float(rate))
        self.capacity = max(0.0, float(capacity))
        self.tokens = self.capacity
        self.last_t = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        dt = now - self.last_t
        self.last_t = now
        if self.rate <= 0.0 or self.capacity <= 0.0:
            self.tokens = self.capacity
            return
        self.tokens = min(self.capacity, self.tokens + dt * self.rate)

    def can_take(self, n: float = 1.0) -> bool:
        self._refill()
        return self.tokens >= n

    def take(self, n: float = 1.0) -> bool:
        self._refill()
        if self.tokens >= n:
            self.tokens -= n
            return True
        return False

    def time_to_next(self, n: float = 1.0) -> float:
        """
        Seconds until at least n tokens are available.
        """
        self._refill()
        if self.tokens >= n:
            return 0.0
        if self.rate <= 0.0:
            return 0.0
        return (n - self.tokens) / self.rate


class LatestFrameRunner:
    """
    Real-time runner with latest-frame-wins + token-bucket infer_fps throttle.

    Properties:
    - push() overwrites latest slot, never unbounded queue.
    - loop() only processes when rate limiter allows (token available).
    - if new frames arrive while throttled, they keep overwriting latest (drop old).
    """
    def __init__(
        self,
        *,
        logger: logging.Logger,
        max_infer_fps: float = 10.0,
        infer_fn: Callable[[FramePacket], Awaitable[InferOutput]],
        burst: float = 1.0,  # <=1 means essentially no burst; set >1 to allow short bursts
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

        # token bucket
        # capacity=burst tokens; typical: 1.0 for strict rate, 2-3 for small burst tolerance
        self._tb = TokenBucket(rate=self.max_infer_fps, capacity=float(burst))

        self._stop = False

    async def push(self, pkt: FramePacket) -> None:
        """
        Overwrite latest. If overwritten before being processed => drop count.
        """
        async with self._lock:
            self.pushed += 1
            if self._latest is not None:
                self.dropped += 1
            self._latest = pkt
            self.last_pts = pkt.pts
            self._new_event.set()

    async def pop_latest(self) -> Optional[FramePacket]:
        async with self._lock:
            pkt = self._latest
            self._latest = None
            # Note: we clear event here, but if a new push happens after pop,
            # push() will set it again.
            self._new_event.clear()
            return pkt

    async def stop(self) -> None:
        self._stop = True
        self._new_event.set()

    async def loop(self, *, report_every_s: float = 2.0) -> None:
        """
        Main loop:
        - Wait for frames
        - Wait for token availability (precise)
        - Process latest frame
        """
        next_report = time.time() + report_every_s

        while not self._stop:
            # Wait until at least one frame is available
            await self._new_event.wait()
            if self._stop:
                break

            # Throttle: wait until a token is available
            if self.max_infer_fps > 0:
                # Busy-wait is avoided: compute exact sleep until next token
                while not self._tb.take(1.0):
                    if self._stop:
                        break
                    wait_s = self._tb.time_to_next(1.0)
                    # Defensive clamp: never sleep negative / too tiny loops
                    await asyncio.sleep(max(0.001, wait_s))
                if self._stop:
                    break

            pkt = await self.pop_latest()
            if pkt is None:
                continue

            t0 = now_ms()
            _ = await self.infer_fn(pkt)
            t1 = now_ms()

            self.processed += 1
            self.last_infer_ms = int(t1 - t0)

            if time.time() >= next_report:
                self.logger.info(
                    f"runner metrics: pushed={self.pushed} processed={self.processed} "
                    f"dropped={self.dropped} drop_ratio={self.dropped/max(1,self.pushed):.3f} "
                    f"last_pts={self.last_pts} last_infer_ms={self.last_infer_ms} "
                    f"max_infer_fps={self.max_infer_fps:.2f}"
                )
                next_report = time.time() + report_every_s
