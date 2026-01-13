# core/webrtc/peer_b.py
from __future__ import annotations
import asyncio
import logging
import time
from typing import Dict, Optional, Tuple

from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaBlackhole

from core.metrics.sliding_window import SlidingWindow
from core.proto.codec import dumps, loads
from core.proto.messages import FrameMeta, DetResult
from core.runtime.lifecycle import Lifecycle
from core.logging.tracing import bind_logger

def now_ms() -> int:
    return int(time.time() * 1000)

class PeerB:
    def __init__(self, *, session_id: str, logger: logging.Logger, lifecycle: Lifecycle):
        self.session_id = session_id
        self.logger = logger
        self.lc = lifecycle

        self.pc = RTCPeerConnection()
        self._dc = None

        # pts -> ts_sender_ms mapping
        self._meta_map: Dict[int, int] = {}

        # recv stats
        self._fps_win = SlidingWindow(maxlen=200)
        self._last_shape: Optional[Tuple[int, int]] = None
        self._last_recv_t: Optional[float] = None

        # blackhole to consume audio if ever appears
        self._sink = MediaBlackhole()

        self._wire_events()

    def _wire_events(self) -> None:
        @self.pc.on("connectionstatechange")
        async def on_conn_state():
            with bind_logger(self.logger, session_id=self.session_id, task="pc.state"):
                self.logger.info(f"pc connectionState={self.pc.connectionState}")
            if self.pc.connectionState in ("failed", "closed", "disconnected"):
                await self.close()

        @self.pc.on("datachannel")
        def on_datachannel(channel):
            self._dc = channel
            with bind_logger(self.logger, session_id=self.session_id, task="dc.open"):
                self.logger.info(f"datachannel created: label={channel.label}")

            @channel.on("message")
            def on_message(message):
                # aiortc may deliver str or bytes
                try:
                    if isinstance(message, bytes):
                        message = message.decode("utf-8", errors="ignore")
                    d = loads(message)
                    if d.get("type") == "frame_meta":
                        fm = FrameMeta.from_dict(d)
                        self._meta_map[fm.pts] = fm.ts_sender_ms
                        # loopback immediately
                        self._send_loopback(fm.pts, fm.ts_sender_ms)
                    else:
                        with bind_logger(self.logger, session_id=self.session_id, task="dc.msg"):
                            self.logger.debug(f"ignore msg type={d.get('type')}")
                except Exception as e:
                    with bind_logger(self.logger, session_id=self.session_id, task="dc.msg.err"):
                        self.logger.exception("dc message parse failed", exc_info=e)

        @self.pc.on("track")
        def on_track(track):
            with bind_logger(self.logger, session_id=self.session_id, task="on_track"):
                self.logger.info(f"track received kind={track.kind}")

            if track.kind == "video":
                # Start a consumer loop to drive track.recv() so we can measure recv_fps/shape.
                self.lc.create_task(self._consume_video(track), name="b.consume_video")
            else:
                # consume non-video to avoid backpressure
                self._sink.addTrack(track)

    def _send_loopback(self, pts: int, ts_sender_ms: int) -> None:
        if self._dc is None:
            return
        if self._dc.readyState != "open":
            return
        payload = DetResult.loopback(
            session_id=self.session_id,
            pts=pts,
            ts_sender_ms=ts_sender_ms,
            ts_infer_ms=now_ms(),
        ).to_dict()
        try:
            self._dc.send(dumps(payload))
        except Exception as e:
            with bind_logger(self.logger, session_id=self.session_id, task="dc.send.err"):
                self.logger.exception("dc send failed", exc_info=e)

    async def _consume_video(self, track) -> None:
        """
        M0: consume frames only for stats/logging. No inference here.
        """
        with bind_logger(self.logger, session_id=self.session_id, task="recv_loop"):
            self.logger.info("video recv loop started")

        while True:
            frame = await track.recv()
            h = int(frame.height)
            w = int(frame.width)
            self._last_shape = (w, h)

            t = time.time()
            if self._last_recv_t is not None:
                dt = t - self._last_recv_t
                if dt > 0:
                    fps = 1.0 / dt
                    self._fps_win.add(fps)
            self._last_recv_t = t

            # reduce log volume: print every ~1s
            if int(t) % 1 == 0:
                with bind_logger(self.logger, session_id=self.session_id, task="recv_stats"):
                    self.logger.debug(
                        f"recv_fps~{self._fps_win.p50():.2f} last_shape={w}x{h} meta_cache={len(self._meta_map)}"
                    )

    async def accept_offer(self, offer_sdp: str, offer_type: str) -> RTCSessionDescription:
        offer = RTCSessionDescription(sdp=offer_sdp, type=offer_type)
        await self.pc.setRemoteDescription(offer)

        answer = await self.pc.createAnswer()
        await self.pc.setLocalDescription(answer)

        with bind_logger(self.logger, session_id=self.session_id, task="signaling"):
            self.logger.info("answer created and setLocalDescription")

        return self.pc.localDescription

    async def close(self) -> None:
        with bind_logger(self.logger, session_id=self.session_id, task="close"):
            self.logger.info("closing peer")

        try:
            await self._sink.stop()
        except Exception:
            pass
        try:
            await self.pc.close()
        except Exception:
            pass
