# core/metrics/e2e.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from core.metrics.sliding_window import SlidingWindow
from core.metrics.rate import RateMeter

@dataclass
class LatencySnapshot:
    det_rx: int
    det_rx_fps: float
    e2e_p50: float
    e2e_p95: float
    e2e_p99: float
    up_infer_p50: float
    down_p50: float
    samples: int
    pts_last: Optional[int]
    pts_gap_cnt: int

class E2ELatencyStats:
    """
    A-side latency stats.
    - e2e_ms is strong-trust (A_now - ts_sender_ms)
    - up_infer_ms / down_ms are approx (cross-clock) but useful for debugging.
    """
    def __init__(self, *, win_size: int = 300, rate_window_s: float = 5.0):
        self.det_rx = 0
        self.det_rx_rate = RateMeter(window_s=rate_window_s)

        self.e2e_ms = SlidingWindow(maxlen=win_size)
        self.up_infer_ms = SlidingWindow(maxlen=win_size)
        self.down_ms = SlidingWindow(maxlen=win_size)

        self.pts_last: Optional[int] = None
        self.pts_gap_cnt = 0

    def on_det_result(self, *, pts: int, ts_sender_ms: int, ts_infer_ms: int, a_now_ms: int) -> None:
        self.det_rx += 1
        self.det_rx_rate.tick()

        # strong-trust
        self.e2e_ms.add(a_now_ms - ts_sender_ms)

        # approx splits (cross-clock)
        if ts_infer_ms > 0 and ts_sender_ms > 0:
            self.up_infer_ms.add(ts_infer_ms - ts_sender_ms)
            self.down_ms.add(a_now_ms - ts_infer_ms)

        # pts gap inference (optional)
        if self.pts_last is not None and pts > self.pts_last + 1:
            self.pts_gap_cnt += (pts - self.pts_last - 1)
        self.pts_last = pts

    def snapshot(self) -> LatencySnapshot:
        return LatencySnapshot(
            det_rx=self.det_rx,
            det_rx_fps=self.det_rx_rate.rate(),
            e2e_p50=self.e2e_ms.p50(),
            e2e_p95=self.e2e_ms.p95(),
            e2e_p99=self.e2e_ms.p99(),
            up_infer_p50=self.up_infer_ms.p50(),
            down_p50=self.down_ms.p50(),
            samples=len(self.e2e_ms),
            pts_last=self.pts_last,
            pts_gap_cnt=self.pts_gap_cnt,
        )
