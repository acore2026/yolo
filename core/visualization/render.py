# core/visualization/render.py
from __future__ import annotations

import time
from dataclasses import dataclass
from collections import deque
from typing import Deque, Dict, List, Any, Optional, Tuple

import cv2
import numpy as np

from core.visualization.annotate import draw_dets_bgr, draw_pts


@dataclass
class FrameItem:
    pts: int
    ts_sender_ms: int
    ts_enqueue_ms: int  # A 端入队时间
    bgr: np.ndarray


class DetCache:
    """
    det_cache[pts] = dets, with TTL to prevent memory leak.
    """
    def __init__(self, ttl_s: float = 5.0, max_items: int = 5000):
        self.ttl_s = float(ttl_s)
        self.max_items = int(max_items)
        self._store: Dict[int, Tuple[float, List[Dict[str, Any]]]] = {}

    def put(self, pts: int, dets: List[Dict[str, Any]]) -> None:
        self._store[int(pts)] = (time.time(), dets)
        if len(self._store) > self.max_items:
            self._gc(force=True)

    def get(self, pts: int) -> Optional[List[Dict[str, Any]]]:
        v = self._store.get(int(pts))
        if not v:
            return None
        ts, dets = v
        if time.time() - ts > self.ttl_s:
            self._store.pop(int(pts), None)
            return None
        return dets

    def _gc(self, force: bool = False) -> None:
        now = time.time()
        # TTL gc
        keys = list(self._store.keys())
        for k in keys:
            ts, _ = self._store[k]
            if force or (now - ts > self.ttl_s):
                self._store.pop(k, None)


class DelayRenderer:
    """
    Buffer frames and render after a fixed delay so that det_result can catch up.
    """
    def __init__(
        self,
        det_cache: DetCache,
        *,
        window_name: str = "A-Preview",
        display_delay_ms: int = 300,
        max_queue: int = 300,
        score_thres: float = 0.25,
    ):
        self.det_cache = det_cache
        self.window_name = window_name
        self.display_delay_ms = int(display_delay_ms)
        self.max_queue = int(max_queue)
        self.score_thres = float(score_thres)
        self.q: Deque[FrameItem] = deque()

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

    def push_frame(self, pts: int, ts_sender_ms: int, bgr: np.ndarray) -> None:
        if bgr is None:
            return
        item = FrameItem(
            pts=int(pts),
            ts_sender_ms=int(ts_sender_ms),
            ts_enqueue_ms=int(time.time() * 1000),
            bgr=bgr,
        )
        self.q.append(item)
        while len(self.q) > self.max_queue:
            self.q.popleft()

    def step(self) -> None:
        """
        Render frames whose enqueue time is older than delay.
        Call this in an asyncio loop with small sleep.
        """
        now_ms = int(time.time() * 1000)
        if not self.q:
            return

        # Display as many frames as possible that satisfy delay constraint
        while self.q:
            head = self.q[0]
            if now_ms - head.ts_enqueue_ms < self.display_delay_ms:
                break
            self.q.popleft()

            dets = self.det_cache.get(head.pts) or []
            out = draw_dets_bgr(head.bgr, dets, score_thres=self.score_thres, show_label=True)
            out = draw_pts(out, head.pts)

            cv2.imshow(self.window_name, out)
            # 1ms wait for GUI event
            cv2.waitKey(1)
