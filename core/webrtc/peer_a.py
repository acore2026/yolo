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
        self._e2e_win = SlidingWindow(maxlen=300)
        self._det_rx = 0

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
                self._det_rx += 1
                e2e = now_ms() - det.ts_sender_ms
                self._e2e_win.add(e2e)

                # reduce log volume
                if self._det_rx % 20 == 0:
                    with bind_logger(self.logger, session_id=self.session_id, task="det.rx"):
                        self.logger.debug(f"det_rx={self._det_rx} last_e2e_ms={e2e}")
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
            with bind_logger(self.logger, session_id=self.session_id, task="metrics"):
                self.logger.info(
                    f"det_rx={self._det_rx} e2e_ms_p50={self._e2e_win.p50():.1f} e2e_ms_p95={self._e2e_win.p95():.1f} samples={len(self._e2e_win)}"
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
