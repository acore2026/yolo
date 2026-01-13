# core/metrics/rate.py
from __future__ import annotations
import time
from collections import deque
from typing import Deque, Optional, Tuple

class RateMeter:
    """
    Sliding-window event rate meter (events per second).
    Store timestamps of events, compute rate over recent window.
    """
    def __init__(self, window_s: float = 5.0):
        self.window_s = float(window_s)
        self.ts: Deque[float] = deque()

    def tick(self, t: Optional[float] = None) -> None:
        now = time.time() if t is None else float(t)
        self.ts.append(now)
        self._gc(now)

    def rate(self) -> float:
        now = time.time()
        self._gc(now)
        if len(self.ts) <= 1:
            return 0.0
        span = self.ts[-1] - self.ts[0]
        if span <= 1e-6:
            return 0.0
        return (len(self.ts) - 1) / span

    def _gc(self, now: float) -> None:
        cutoff = now - self.window_s
        while self.ts and self.ts[0] < cutoff:
            self.ts.popleft()
