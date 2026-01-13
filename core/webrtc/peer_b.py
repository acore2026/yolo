# core/webrtc/peer_b.py
from __future__ import annotations
import asyncio
import logging
import time
from typing import Dict, Optional, Tuple

from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaBlackhole
from aiortc.mediastreams import MediaStreamError

from core.metrics.sliding_window import SlidingWindow
from core.proto.codec import dumps, loads
from core.proto.messages import FrameMeta, DetResult
from core.runtime.lifecycle import Lifecycle
from core.logging.tracing import bind_logger

from core.runtime.runner import LatestFrameRunner, FramePacket, InferOutput, now_ms  # NEW

class PeerB:
    def __init__(self, *, session_id: str, logger: logging.Logger, lifecycle: Lifecycle, max_infer_fps: float = 10.0, burst: float = 1.0):
        self.session_id = session_id
        self.logger = logger
        self.lc = lifecycle
        self.max_infer_fps = max_infer_fps
        self.burst = burst

        self.pc = RTCPeerConnection()
        self._dc = None

        self._meta_map: Dict[int, int] = {}

        self._fps_win = SlidingWindow(maxlen=200)
        self._last_shape: Optional[Tuple[int, int]] = None
        self._last_recv_t: Optional[float] = None

        self._sink = MediaBlackhole()

        # NEW: runner
        self._runner: Optional[LatestFrameRunner] = None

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
                try:
                    if isinstance(message, bytes):
                        message = message.decode("utf-8", errors="ignore")
                    d = loads(message)
                    if d.get("type") == "frame_meta":
                        fm = FrameMeta.from_dict(d)
                        self._meta_map[fm.pts] = fm.ts_sender_ms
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
                # Start runner (once)
                if self._runner is None:
                    self._runner = LatestFrameRunner(
                        logger=self.logger,
                        max_infer_fps=self.max_infer_fps,
                        infer_fn=self._infer_and_send,   # infer_fn 内部直接发送
                        burst=2,
                    )
                    self.lc.create_task(self._runner.loop(report_every_s=2.0), name="b.runner.loop")
                    with bind_logger(self.logger, session_id=self.session_id, task="runner"):
                        self.logger.info(f"runner started max_infer_fps={self.max_infer_fps}")

                # Consume frames -> push into runner
                self.lc.create_task(self._consume_video(track), name="b.consume_video")
            else:
                self._sink.addTrack(track)

    async def _infer_and_send(self, pkt: FramePacket) -> InferOutput:
        """
        M1 占位推理：sleep 模拟 infer cost。
        M2 时把这里替换成 TensorRT detector.infer(frame)->dets
        """
        # simulate compute
        await asyncio.sleep(0.02)  # 20ms inference placeholder

        ts_infer = now_ms()
        det = DetResult(
            v=1,
            type="det_result",
            session_id=self.session_id,
            pts=pkt.pts,
            ts_sender_ms=pkt.ts_sender_ms,
            ts_infer_ms=ts_infer,
            infer_ms=0,
            dets=[],          # M1 不做检测，先闭环调度/延迟
            note="m1_runner",
        )

        # send over DC
        if self._dc is not None and self._dc.readyState == "open":
            try:
                self._dc.send(dumps(det.to_dict()))
            except Exception as e:
                with bind_logger(self.logger, session_id=self.session_id, task="dc.send.err"):
                    self.logger.exception("dc send failed", exc_info=e)

        return InferOutput(
            pts=pkt.pts,
            ts_sender_ms=pkt.ts_sender_ms,
            ts_infer_ms=ts_infer,
            infer_ms=0,
            dets=[],
        )

    async def _consume_video(self, track) -> None:
        """
        M1: consume frames for stats AND push into latest-frame runner.
        """
        with bind_logger(self.logger, session_id=self.session_id, task="recv_loop"):
            self.logger.info("video recv loop started")

        # local pts for frames (decoupled from meta pts in M0; in M1 we bind to meta via ts_sender_ms lookup)
        local_pts = 0

        try:
            while True:
                frame = await track.recv()
                local_pts += 1

                h = int(frame.height)
                w = int(frame.width)
                self._last_shape = (w, h)

                t = time.time()
                if self._last_recv_t is not None:
                    dt = t - self._last_recv_t
                    if dt > 0:
                        self._fps_win.add(1.0 / dt)
                self._last_recv_t = t

                # IMPORTANT: choose pts for mapping.
                # Here we prefer using local_pts and lookup ts_sender_ms by same pts if possible.
                # In M0/M1 we assume A meta pts matches A track pts counter (MetaVideoTrack emits pts counter).
                pts = local_pts
                ts_sender_ms = self._meta_map.get(pts, 0)  # 0 means meta not arrived yet

                if self._runner is not None:
                    pkt = FramePacket(
                        pts=pts,
                        ts_sender_ms=ts_sender_ms,
                        frame=frame,
                        ts_recv_ms=now_ms(),
                    )
                    await self._runner.push(pkt)

                # reduce log volume
                if int(t) % 1 == 0:
                    with bind_logger(self.logger, session_id=self.session_id, task="recv_stats"):
                        self.logger.debug(
                            f"recv_fps~{self._fps_win.p50():.2f} last_shape={w}x{h} "
                            f"meta_cache={len(self._meta_map)} runner_last_pts={getattr(self._runner,'last_pts',None)}"
                        )
        except MediaStreamError:
            # Expected when sender stops / disconnects / end-of-stream
            with bind_logger(self.logger, session_id=self.session_id, task="recv_loop"):
                self.logger.info("video track ended (MediaStreamError), stopping consume loop")
            # Optional: close peer to release resources
            await self.close()

        except asyncio.CancelledError:
            with bind_logger(self.logger, session_id=self.session_id, task="recv_loop"):
                self.logger.info("consume loop cancelled")
            raise

        except Exception as e:
            with bind_logger(self.logger, session_id=self.session_id, task="recv_loop.err"):
                self.logger.exception("consume loop unexpected error", exc_info=e)
            # Optional: close on unexpected errors
            await self.close()
            raise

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

        if self._runner is not None:
            await self._runner.stop()

        try:
            await self._sink.stop()
        except Exception:
            pass
        try:
            await self.pc.close()
        except Exception:
            pass
