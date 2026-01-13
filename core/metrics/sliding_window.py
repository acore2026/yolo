# core/metrics/sliding_window.py
from __future__ import annotations
from collections import deque
from typing import Deque, List

class SlidingWindow:
    def __init__(self, maxlen: int = 300):
        self.buf: Deque[float] = deque(maxlen=maxlen)

    def add(self, v: float) -> None:
        self.buf.append(float(v))

    def _pct(self, p: int) -> float:
        if not self.buf:
            return 0.0
        arr: List[float] = sorted(self.buf)
        k = int((p / 100.0) * (len(arr) - 1))
        return arr[k]

    def p50(self) -> float: return self._pct(50)
    def p95(self) -> float: return self._pct(95)
    def p99(self) -> float: return self._pct(99)

    def min(self) -> float: return min(self.buf) if self.buf else 0.0
    def max(self) -> float: return max(self.buf) if self.buf else 0.0

    def __len__(self) -> int:
        return len(self.buf)
