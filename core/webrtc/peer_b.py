# core/webrtc/peer_b.py
"""
PeerB: WebRTC视频接收端和推理服务器

功能：
1. 接收WebRTC视频帧，立即放入队列（接收与处理解耦）
2. 独立的推理任务从队列取帧，调用ONNX模型推理
3. 将检测结果发送回Sender
4. 记录接收、处理、发送的日志
"""

from __future__ import annotations
import asyncio
import logging
import time
from typing import Optional, Any, Tuple
from dataclasses import dataclass
import cv2
import numpy as np

from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration
from aiortc.contrib.media import MediaBlackhole
from aiortc.mediastreams import MediaStreamError

from core.proto.codec import dumps, loads
from core.runtime.runner import LatestFrameRunner, FramePacket, InferOutput


def now_ms() -> int:
    """获取当前时间戳（毫秒）"""
    return int(time.time() * 1000)


@dataclass
class FrameItem:
    """帧队列项"""
    pts: int
    frame: Any  # VideoFrame
    recv_time: float


class PeerB:
    """WebRTC视频接收端和推理服务器"""
    
    def __init__(
        self,
        *,
        session_id: str,
        logger: logging.Logger,
        detector: Any = None,
        max_queue_size: int = 1000,
        max_infer_fps: float = 8.0,
        burst: float = 1.0,
        # Batch inference parameters
        enable_batch: bool = False,
        batch_threshold: int = 3,
        max_batch_size: int = 8,
        min_batch_size: int = 2,
        single_threshold: int = 1,
        batch_timeout_ms: int = 50,
        drop_ratio_threshold: float = 0.1,
        infer_ms_threshold: int = 200,
        # Resize parameters (resize是必选的)
        resize_target_size: Tuple[int, int] = (640, 640),
        resize_keep_aspect_ratio: bool = True,
        **kwargs
    ):
        ice_servers = kwargs.get("ice_servers")
        self.session_id = session_id
        self.logger = logger
        self.detector = detector
        self.max_queue_size = max_queue_size

        # Resize配置（resize是必选的）
        self.resize_target_size = resize_target_size
        self.resize_keep_aspect_ratio = resize_keep_aspect_ratio
        
        # WebRTC
        self.pc = RTCPeerConnection(configuration=RTCConfiguration(ice_servers))
        self._datachannel: Optional[Any] = None
        self._sink = MediaBlackhole()
        
        # 使用LatestFrameRunner替代简单队列（支持batch处理）
        self._runner = LatestFrameRunner(
            logger=logger,
            max_infer_fps=max_infer_fps,
            infer_fn=self._infer_frame,  # 推理函数（single模式和batch fallback使用）
            burst=burst,
            buffer_size=max_queue_size,
            enable_batch=enable_batch,
            batch_threshold=batch_threshold,
            max_batch_size=max_batch_size,
            min_batch_size=min_batch_size,
            single_threshold=single_threshold,
            batch_timeout_ms=batch_timeout_ms,
            drop_ratio_threshold=drop_ratio_threshold,
            infer_ms_threshold=infer_ms_threshold,
        )
        
        # 统计
        self._frames_received = 0
        self._frames_processed = 0
        self._dets_sent = 0
        self._frames_dropped = 0
        
        # 状态
        self._running = True
        self._video_ended = False
        self._processing_task: Optional[asyncio.Task] = None
        self._eos_received = False
        self._expected_total_frames = 0
        
        # 时间
        self._start_time = time.time()
        
        # 设置事件处理
        self._setup_events()
        
        batch_info = f" | batch={'enabled' if enable_batch else 'disabled'}"
        resize_info = f" | resize={resize_target_size[0]}x{resize_target_size[1]}"
        self.logger.info(f"[INIT] PeerB初始化 | session={session_id} | queue_size={max_queue_size}{batch_info}{resize_info}")

        # 用于存储各项平均耗时
        self.stats = {
            "preprocess": 0,
            "inference": 0,
            "postprocess": 0,
            "total": 0
        }
    
    def _setup_events(self) -> None:
        """设置WebRTC事件处理"""
        
        @self.pc.on("connectionstatechange")
        async def on_connection_state():
            state = self.pc.connectionState
            self.logger.info(f"[WEBRTC] 连接状态: {state}")
            
            if state in ("failed", "closed"):
                self._running = False
        
        @self.pc.on("datachannel")
        def on_datachannel(channel):
            self._datachannel = channel
            self.logger.info(f"[DC] 数据通道建立: {channel.label}")

            @channel.on("message")
            def on_message(message):
                asyncio.create_task(self._handle_message(message))

        @self.pc.on("track")
        def on_track(track):
            self.logger.info(f"[TRACK] 接收到轨道: {track.kind}")
            # self._start_time = time.time()

            if track.kind == "video":
                # 启动帧接收任务（只负责接收，不处理）
                asyncio.create_task(self._receive_frames(track))

                # 启动帧处理任务（独立的推理任务）
                self._processing_task = asyncio.create_task(self._process_frames())
            else:
                self._sink.addTrack(track)

    async def _handle_message(self, message) -> None:
        """
        处理接收到的消息
        为什么 _handle_message 里的更新能影响 infer:
        在 Python 中，对象是引用传递的。  STATE["detector"] 在内存中只有一个实例。
        PeerB 在初始化时执行了 self.detector = detector，实际上是让 self.detector 指向了内存中那个唯一的 detector 实例。
        更新动作：_handle_message 修改的是那个唯一实例内部的属性（比如 self.model_classes 或 self.embeddings）
        推理动作：_infer_frame 任务一直在循环运行。在下一轮循环开始，它执行 self.detector.infer(frame) 时，读取的自然就是刚刚被修改过的内部属性。
        """
        try:
            if isinstance(message, bytes):
                message = message.decode("utf-8")

            data = loads(message)
            msg_type = data.get("type")

            if msg_type == "eos":
                await self._handle_eos(data)
            elif msg_type == "update_prompts":   # 新增：处理动态更新
                new_prompts = data.get("prompts")
                if new_prompts and self.detector:
                    self.logger.info(f"[DC] 收到动态更新指令: {new_prompts}")
                    # 实时更新全局/实例 detector 的参数
                    # YOLO-World 会在这里重新提取文本特征向量
                    new_prompts = [p.strip() for p in new_prompts.split(",") if p.strip()]
                    self.detector.update_text_prompts(new_prompts)
            else:
                self.logger.debug(f"[DC] 未知消息类型: {msg_type}")

        except Exception as e:
            self.logger.exception(f"[DC] 消息处理失败: {e}")

    async def _handle_eos(self, data: dict) -> None:
        """处理EOS（End-of-Stream）信号"""
        total_frames = data.get("total_frames", 0)
        max_pts = data.get("max_pts", -1)

        self._eos_received = True
        self._expected_total_frames = total_frames

        self.logger.info(
            f"[EOS] 收到EOS信号 | "
            f"期望总帧数: {total_frames} | "
            f"最大PTS: {max_pts}"
        )

        # 如果处理任务已经完成，立即发送EOS_ACK
        if not self._running and self._processing_task and self._processing_task.done():
            await self._send_eos_ack()

    async def _send_eos_ack(self) -> None:
        """发送EOS_ACK确认"""
        if self._datachannel is None or self._datachannel.readyState != "open":
            self.logger.warning("[EOS_ACK] 数据通道不可用")
            return

        # 使用现有的_complete方法，但修改消息类型
        await self._send_complete()

    # async def _send_complete(self) -> None:
    #     def on_track(track):
    #         self.logger.info(f"[TRACK] 接收到轨道: {track.kind}")
    #
    #         if track.kind == "video":
    #             # 启动帧接收任务（只负责接收，不处理）
    #             asyncio.create_task(self._receive_frames(track))
    #
    #             # 启动帧处理任务（独立的推理任务）
    #             self._processing_task = asyncio.create_task(self._process_frames())
    #         else:
    #             self._sink.addTrack(track)
    
    async def _process_and_push_frame(self, frame: Any, pts: int, ts_recv: int) -> None:
        """
        处理帧（resize）并推送到runner
        这个函数在独立的异步任务中执行，不会阻塞接收循环
        """
        packet = FramePacket(
                    pts=pts,
                    ts_sender_ms=ts_recv,  # 使用接收时间作为发送时间戳
                    frame=frame,
                    ts_recv_ms=ts_recv,
                )
        await self._runner.push(packet)

    async def _receive_frames(self, track) -> None:
        """接收视频帧（只负责接收，推送到LatestFrameRunner）"""
        self.logger.info("[RECV] 帧接收任务启动")
        pts = 0
        
        try:
            while self._running:
                try:
                    frame = await asyncio.wait_for(track.recv(), timeout=1)
                    self._frames_received += 1

                    # 创建异步任务处理resize和推送，完全解耦接收循环
                    # 接收循环只负责接收原始帧，不进行任何图像处理
                    asyncio.create_task(self._process_and_push_frame(
                        frame, pts, now_ms()
                    ))
                    pts += 1
                    
                    # 日志
                    if self._frames_received % 10 == 0:
                        self.logger.info(
                            f"[RECV] 已接收 {self._frames_received} 帧 | "
                            f"Buffer: {self._runner._frame_queue.qsize()}"
                        )
                
                except asyncio.TimeoutError:
                    # 10秒没有新帧，检查是否应该结束
                    if self._frames_received > 0:
                        self.logger.info("[RECV] 10秒无新帧，视频流结束")
                        self._video_ended = True
                        break
                    continue
                    
                except MediaStreamError:
                    self.logger.info("[RECV] 视频流结束 (MediaStreamError)")
                    self._video_ended = True
                    break
        
        except Exception as e:
            self.logger.exception(f"[RECV] 帧接收异常: {e}")
        
        finally:
            self._video_ended = True
            # 如果收到过EOS，发送最终确认
            if self._eos_received:
                await self._send_eos_ack()

            # 停止runner（避免batch收集超时）
            try:
                await self._runner.stop()
            except Exception as e:
                self.logger.debug(f"[RECV] 停止runner时出错（可忽略）: {e}")
            self.logger.info(
                f"[RECV] 帧接收完成 | 总接收: {self._frames_received}"
            )
    
    async def _infer_frame(self, packet: FramePacket) -> InferOutput:
        """推理函数（LatestFrameRunner调用）"""
        pts = packet.pts
        frame = packet.frame

        # 记录TTFT第一阶段：webrtc连接完成到收到第一帧的时间
        if pts == 0:
            ttft1 = time.time() - self._start_time
            self.logger.info(f"[PROC] webrtc连接完成（TTFT-1) | : {ttft1:.2f}s")
        
        detections = []
        timers = {}    # 记录从detector获取的耗时信息，包括具体的前处理、推理、后处理耗时，以及上述过程总耗时
        infer_ms = 0   # 记录单次detector推理总耗时（毫秒）= timers中的总耗时（理论上）
        ts_infer = now_ms()
        
        if self.detector is not None:
            try:
                start_time = now_ms()
                detections, timers = self.detector.infer(frame)
                infer_ms = now_ms() - start_time
                
            except Exception as e:
                self.logger.exception(f"[INFER] 推理失败 PTS={pts}: {e}")
        
        # 序列化检测结果
        dets_data = []
        for det in detections:
            dets_data.append({
                "cls_id": det.cls_id,
                "score": float(det.score),
                "xyxy": [float(v) for v in det.xyxy],
                "label": det.label,
            })

        # 累加统计数据
        self.stats["preprocess"] += timers["preprocess"]
        self.stats["inference"] += timers["inference"]
        self.stats["postprocess"] += timers["postprocess"]
        self.stats["total"] += timers["total"]
        
        # 发送检测结果（异步发送，不阻塞推理）
        ttft1 = ttft1 if pts == 0 else None  # 非第一帧传None
        asyncio.create_task(self._send_det_result(pts, dets_data, infer_ms, ttft1))
        
        # 注意：不在这里统计_frames_processed，因为LatestFrameRunner会统一统计
        # 包括batch模式下的所有处理帧数
        
        # 返回InferOutput
        return InferOutput(
            pts=pts,
            ts_sender_ms=packet.ts_sender_ms,
            ts_infer_ms=ts_infer,
            infer_ms=infer_ms,
            dets=dets_data,
        )
    
    async def _process_frames(self) -> None:
        """处理帧（使用LatestFrameRunner的loop）"""
        self.logger.info("[PROC] 帧处理任务启动")
        
        try:
            # 使用LatestFrameRunner的loop进行推理
            await self._runner.loop(report_every_s=2.0)
        except Exception as e:
            self.logger.exception(f"[PROC] 帧处理异常: {e}")
        
        finally:
            # 使用runner的统计信息（包括batch模式）
            total_processed = self._runner.total_processed
            self.logger.info(f"[PROC] 帧处理完成 | 总处理: {total_processed}")
            
            # 发送完成信号
            await self._send_complete()
    
    async def _send_det_result(self, pts: int, dets: list, infer_ms: int, ttft1: float) -> None:
        """发送检测结果"""
        if self._datachannel is None or self._datachannel.readyState != "open":
            return

        # 记录TTFT第二阶段：收到第一帧到第一帧处理完成的时间
        if pts == 0:
            ttft = time.time() - self._start_time
            ttft2 = ttft - ttft1
            self.logger.info(f"[PROC] 第1帧处理完成（TTFT-2） | : {ttft2:.2f}s")
            self.logger.info(f"[PROC] 第1帧处理完成（TTFT） | : {ttft:.2f}s")

        result = {
            "v": 1,
            "type": "det_result",
            "session_id": self.session_id,
            "pts": pts,
            "dets": dets,
            "infer_ms": infer_ms,
            "ts_ms": now_ms(),
        }
        try:
            self._datachannel.send(dumps(result))
            self._dets_sent += 1
        except Exception as e:
            self.logger.warning(f"[SEND] 发送检测结果失败: {e}")
    
    async def _handle_eos(self, data: dict) -> None:
        """处理EOS（End-of-Stream）信号"""
        total_frames = data.get("total_frames", 0)
        max_pts = data.get("max_pts", -1)

        self._eos_received = True
        self._expected_total_frames = total_frames

        self.logger.info(
            f"[EOS] 收到EOS信号 | "
            f"期望总帧数: {total_frames} | "
            f"最大PTS: {max_pts}"
        )

        # 如果处理任务已经完成，立即发送EOS_ACK
        if not self._running and self._processing_task and self._processing_task.done():
            await self._send_eos_ack()

    async def _send_eos_ack(self) -> None:
        """发送EOS_ACK确认"""
        if self._datachannel is None or self._datachannel.readyState != "open":
            self.logger.warning("[EOS_ACK] 数据通道不可用")
            return

        # 使用现有的_complete方法，但修改消息类型
        await self._send_complete()

    async def _send_complete(self) -> None:
        """发送处理完成信号"""
        if self._datachannel is None or self._datachannel.readyState != "open":
            self.logger.warning("[SEND] 无法发送完成信号：数据通道不可用")
            return
        
        processing_time_s = time.time() - self._start_time
        processing_time_ms = int(processing_time_s * 1000)
        
        # 使用runner的统计信息
        total_processed = self._runner.total_processed
        total_dropped = self._runner.total_dropped
        total_frames_received = self._frames_received
        
        # 计算FPS（E2E耗时 / 总接收帧数）
        fps = total_frames_received / processing_time_s if processing_time_s > 0 else 0.0
        
        # 检查是否使用了batch模式
        used_batch_mode = self._runner.batch_count > 0
        batch_mode_str = " | batch模式" if used_batch_mode else ""
        
        # 根据是否收到EOS决定消息类型
        if self._eos_received:
            msg_type = "eos_ack"
            complete_msg = {
                "v": 1,
                "type": "eos_ack",
                "session_id": self.session_id,
                "total_frames_received": total_frames_received,
                "total_frames_processed": total_processed,
                "total_dets_sent": self._dets_sent,
                "frames_dropped": total_dropped,
                "processing_time_ms": processing_time_ms,
                "expected_total_frames": self._expected_total_frames,
                "max_pts_processed": self._runner.last_pts if hasattr(self._runner, 'last_pts') else -1,
            }
        else:
            msg_type = "processing_complete"
            complete_msg = {
                "v": 1,
                "type": "processing_complete",
                "session_id": self.session_id,
                "total_frames_received": total_frames_received,
                "total_frames_processed": total_processed,
                "total_dets_sent": self._dets_sent,
                "frames_dropped": total_dropped,
                "processing_time_ms": processing_time_ms,
            }
        
        try:
            self._datachannel.send(dumps(complete_msg))
            self.logger.info(
                f"[{complete_msg['type'].upper()}] 发送完成信号 | "
                f"接收: {total_frames_received} | "
                f"处理: {total_processed} | "
                f"发送: {self._dets_sent} | "
                f"丢弃: {total_dropped} | "
                f"耗时: {processing_time_s:.2f}s | "
                f"FPS: {fps:.2f}{batch_mode_str}"
            )

            # 计算前处理、推理、后处理各阶段平均耗时
            avg = {k: v / total_frames_received for k, v in self.stats.items()}
            self.logger.info(
                f"[{complete_msg['type'].upper()}] 性能报表 | "
                f"平均单帧预处理耗时: {avg['preprocess']:.2f} ms | "
                f"平均单帧纯推理耗时: {avg['inference']:.2f} ms | "
                f"平均单帧后处理耗时: {avg['postprocess']:.2f} ms | "
                f"平均单帧处理总耗时: {avg['total']:.2f} ms (约 {1000 / avg['total']:.1f} FPS)"
            )
        except Exception as e:
            self.logger.error(f"[SEND] 发送完成信号失败: {e}")
    
    async def accept_offer(self, offer_sdp: str, offer_type: str) -> RTCSessionDescription:
        """接受WebRTC offer并返回answer"""
        offer = RTCSessionDescription(sdp=offer_sdp, type=offer_type)
        await self.pc.setRemoteDescription(offer)
        
        answer = await self.pc.createAnswer()
        await self.pc.setLocalDescription(answer)
        
        self.logger.info("[SIGNALING] WebRTC answer创建完成")
        
        return self.pc.localDescription
    
    async def close(self) -> None:
        """关闭连接"""
        self._running = False
        
        # 等待处理任务完成
        if self._processing_task is not None:
            try:
                await asyncio.wait_for(self._processing_task, timeout=0.1)
            except asyncio.TimeoutError:
                self.logger.warning("[CLOSE] 处理任务超时")
        
        # 输出最终统计（使用runner的统计信息）
        total_processed = self._runner.processed if hasattr(self, '_runner') else 0
        self.logger.info(
            f"[FINAL] 最终统计 | "
            f"接收: {self._frames_received} 帧 | "
            f"处理: {total_processed} 帧 | "
            f"发送: {self._dets_sent} 检测 | "
            f"丢弃: {self._frames_dropped} 帧"
        )
        
        # 关闭WebRTC
        try:
            await self.pc.close()
        except Exception as e:
            self.logger.debug(f"WebRTC关闭错误: {e}")
        
        # 关闭媒体sink
        try:
            await self._sink.stop()
        except Exception as e:
            self.logger.debug(f"媒体sink关闭错误: {e}")
