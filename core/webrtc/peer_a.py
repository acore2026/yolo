# core/webrtc/peer_a.py
from __future__ import annotations
import asyncio
import logging
import time
from typing import Optional

import aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaPlayer

from core.logging.tracing import bind_logger
from core.metrics.sliding_window import SlidingWindow
from core.proto.codec import dumps, loads
from core.proto.messages import DetResult, FrameMeta
from core.runtime.lifecycle import Lifecycle
from core.webrtc.tracks import MetaVideoTrack
from core.metrics.e2e import E2ELatencyStats
from core.visualization.render import DetCache, DelayRenderer

def now_ms() -> int:
    return int(time.time() * 1000)

class PeerA:
    def __init__(
        self,
        *,
        session_id: str,
        logger: logging.Logger,
        lifecycle: Lifecycle,
        signaling_url: str,
        video_path: str,
        meta_every_n: int = 1,
    ):
        self.session_id = session_id
        self.logger = logger
        self.lc = lifecycle
        self.signaling_url = signaling_url
        self.video_path = video_path
        self.meta_every_n = max(1, int(meta_every_n))

        self.pc = RTCPeerConnection()
        self.dc = self.pc.createDataChannel("meta")

        # e2e stats on A
        # NEW: unified stats for M3
        self._stats = E2ELatencyStats(win_size=300, rate_window_s=5.0)
        self._e2e_win = SlidingWindow(maxlen=300)
        self._det_rx = 0

        self._last_det_ts_s: float = time.time()   # 最近一次收到 det_result 的时间（秒）
        self._no_det_timeout_s: float = 10.0       # 超时时间（可后续接入 config）

        # For meta send throttling
        self._meta_counter = 0

        self._wire_events()

        # media
        self.player = MediaPlayer(video_path)
        if self.player.video is None:
            raise RuntimeError(f"no video track in file: {video_path}")

        # Wrap track so each outgoing frame emits FrameMeta
        wrapped = MetaVideoTrack(
            self.player.video,
            session_id=session_id,
            logger=logger,
            on_frame_meta=self._on_frame_meta,
        )
        self.pc.addTrack(wrapped)

    def _wire_events(self) -> None:
        @self.pc.on("connectionstatechange")
        async def on_conn_state():
            with bind_logger(self.logger, session_id=self.session_id, task="pc.state"):
                self.logger.info(f"pc connectionState={self.pc.connectionState}")
            if self.pc.connectionState in ("failed", "closed", "disconnected"):
                await self.close()
                await self.lc.shutdown(timeout_s=3.0)

        @self.dc.on("open")
        def on_open():
            with bind_logger(self.logger, session_id=self.session_id, task="dc.open"):
                self.logger.info("datachannel open")

        @self.dc.on("message")
        def on_message(message):
            try:
                if isinstance(message, bytes):
                    message = message.decode("utf-8", errors="ignore")
                d = loads(message)
                if d.get("type") != "det_result":
                    return
                det = DetResult.from_dict(d)

                # NEW: update watchdog timestamp (received det_result)
                self._last_det_ts_s = time.time()

                a_now = now_ms()
                self._stats.on_det_result(
                    pts=det.pts,
                    ts_sender_ms=det.ts_sender_ms,
                    ts_infer_ms=det.ts_infer_ms,
                    a_now_ms=a_now,
                )

                # low-frequency debug for correlation
                if self._stats.det_rx % 50 == 0:
                    with bind_logger(self.logger, session_id=self.session_id, task="det.rx"):
                        self.logger.debug(f"det_result rx pts={det.pts} note={det.note} ts_infer_ms={det.ts_infer_ms}")
            except Exception as e:
                with bind_logger(self.logger, session_id=self.session_id, task="dc.msg.err"):
                    self.logger.exception("dc message parse failed", exc_info=e)

    def _on_frame_meta(self, pts: int, ts_sender_ms: int) -> None:
        """
        Called in outgoing track recv() hot path. Must be non-blocking.
        """
        self._meta_counter += 1
        if (self._meta_counter % self.meta_every_n) != 0:
            return
        if self.dc.readyState != "open":
            return

        fm = FrameMeta(v=1, type="frame_meta", session_id=self.session_id, pts=pts, ts_sender_ms=ts_sender_ms).to_dict()
        try:
            self.dc.send(dumps(fm))
        except Exception as e:
            with bind_logger(self.logger, session_id=self.session_id, task="meta.send.err"):
                self.logger.exception("meta send failed", exc_info=e)

    async def connect(self) -> None:
        """
        Create offer -> POST /offer -> setRemoteDescription(answer)
        """
        offer = await self.pc.createOffer()
        await self.pc.setLocalDescription(offer)

        req = {
            "session_id": self.session_id,
            "sdp": self.pc.localDescription.sdp,
            "type": self.pc.localDescription.type,
        }

        with bind_logger(self.logger, session_id=self.session_id, task="signaling"):
            self.logger.info(f"posting offer to {self.signaling_url}")

        async with aiohttp.ClientSession() as sess:
            async with sess.post(self.signaling_url, json=req, timeout=aiohttp.ClientTimeout(total=20)) as resp:
                data = await resp.json()

        answer = RTCSessionDescription(sdp=data["sdp"], type=data["type"])
        await self.pc.setRemoteDescription(answer)

        with bind_logger(self.logger, session_id=self.session_id, task="signaling"):
            self.logger.info("answer setRemoteDescription done")

        # Start reporter loop
        self.lc.create_task(self._reporter_loop(), name="a.reporter")

    async def _reporter_loop(self) -> None:
        while True:
            await asyncio.sleep(2.0)

            # NEW: no-det watchdog
            if time.time() - self._last_det_ts_s > self._no_det_timeout_s:
                with bind_logger(self.logger, session_id=self.session_id, task="metrics"):
                    self.logger.warning(f"no det_result for {self._no_det_timeout_s:.0f}s, auto shutdown")
                await self.close()
                # lifecycle on PeerA may be stored as self.lc or self.lifecycle
                await self.lc.shutdown(timeout_s=3.0)
                return

            s = self._stats.snapshot()
            with bind_logger(self.logger, session_id=self.session_id, task="metrics"):
                # e2e: strong-trust; split: approx
                self.logger.info(
                    "m3 "
                    f"det_rx={s.det_rx} det_rx_fps={s.det_rx_fps:.2f} "
                    f"e2e_ms(p50/p95/p99)={s.e2e_p50:.1f}/{s.e2e_p95:.1f}/{s.e2e_p99:.1f} "
                    f"up+infer_ms_p50~={s.up_infer_p50:.1f} down_ms_p50~={s.down_p50:.1f} "
                    f"samples={s.samples} pts_last={s.pts_last} pts_gap_cnt={s.pts_gap_cnt}"
                )

    async def close(self) -> None:
        with bind_logger(self.logger, session_id=self.session_id, task="close"):
            self.logger.info("closing peer")

        try:
            await self.pc.close()
        except Exception:
            pass
        try:
            await self.player.stop()
        except Exception:
            pass
