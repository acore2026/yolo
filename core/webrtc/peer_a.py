# core/webrtc/peer_a.py
"""
PeerA: WebRTC视频发送端

功能：
1. 读取视频文件，通过WebRTC发送给Server
2. 缓存发送的帧，用于后续绘制检测结果
3. 接收Server返回的检测结果
4. 根据PTS将检测框绘制到对应帧上，输出带注释的视频
"""

from __future__ import annotations
import asyncio
import logging
import time
import os
import cv2
import numpy as np
from typing import Optional, Dict, List, Any
from collections import OrderedDict

import aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack, RTCConfiguration
from aiortc.contrib.media import MediaPlayer

from core.proto.codec import dumps, loads

import aioconsole


def now_ms() -> int:
    """获取当前时间戳（毫秒）"""
    return int(time.time() * 1000)


class FrameCache:
    """帧缓存，用于存储发送的帧以便后续绘制检测结果"""
    
    def __init__(self, max_size: int = 300):
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._max_size = max_size
    
    def put(self, pts: int, frame_bgr: np.ndarray) -> None:
        """缓存帧"""
        if len(self._cache) >= self._max_size:
            # 移除最旧的帧
            self._cache.popitem(last=False)
        self._cache[pts] = frame_bgr
    
    def get(self, pts: int) -> Optional[np.ndarray]:
        """获取帧"""
        return self._cache.get(pts)
    
    def pop(self, pts: int) -> Optional[np.ndarray]:
        """取出并删除帧"""
        return self._cache.pop(pts, None)
    
    def __len__(self) -> int:
        return len(self._cache)


class SenderVideoTrack(VideoStreamTrack):
    """自定义视频轨道，用于发送视频帧并缓存"""
    
    def __init__(
        self,
        source: VideoStreamTrack,
        frame_cache: FrameCache,
        logger: logging.Logger,
        on_frame_sent: callable,
        on_frame_read: callable,  # 新增：每帧读取回调（用于写入输出视频）
        target_fps: float = 4.0,  # 目标帧率（默认4fps匹配CPU推理速度）
    ):
        super().__init__()
        self._source = source
        self._frame_cache = frame_cache
        self._logger = logger
        self._on_frame_sent = on_frame_sent
        self._on_frame_read = on_frame_read
        self._pts = 0
        
        # 帧率控制
        self._target_fps = target_fps
        self._frame_interval = 1.0 / target_fps  # 每帧间隔时间
        self._last_frame_time = 0.0
    
    async def recv(self):
        frame = await self._source.recv()
        current_pts = self._pts
        self._pts += 1
        
        # 帧率控制：确保不超过目标帧率
        current_time = time.time()
        elapsed = current_time - self._last_frame_time
        if elapsed < self._frame_interval:
            sleep_time = self._frame_interval - elapsed
            await asyncio.sleep(sleep_time)
        self._last_frame_time = time.time()
        
        # 转换为BGR格式
        frame_bgr = frame.to_ndarray(format='bgr24')
        
        # 缓存帧（用于后续绘制检测框）
        self._frame_cache.put(current_pts, frame_bgr.copy())
        
        # 每帧都回调写入输出视频（保证时长一致）
        self._on_frame_read(current_pts, frame_bgr)
        
        # 通知发送回调
        self._on_frame_sent(current_pts, frame.width, frame.height)
        
        return frame


class PeerA:
    """WebRTC视频发送端"""
    
    def __init__(
        self,
        *,
        session_id: str,
        logger: logging.Logger,
        signaling_url: str,
        video_path: str,
        output_path: str = "output/annotated.mp4",
        realtime_display: bool,  # 是否需要实时显示
        display_queue,
        init_prompts: str,
        **kwargs
    ):
        self.session_id = session_id
        self.logger = logger
        self.signaling_url = signaling_url
        self.video_path = video_path
        self.output_path = output_path

        # 实时显示选项
        self.realtime_display = realtime_display
        self.display_queue = display_queue
        self._running = True

        # 从配置读取ICE服务器设置
        ice_servers = kwargs.get('ice_servers', [])
        self.logger.info(f"[INIT] 使用ICE服务器配置: {ice_servers}")

        # WebRTC
        config = RTCConfiguration(iceServers=ice_servers)
        self.pc = RTCPeerConnection(configuration=config)
        self.dc = self.pc.createDataChannel("data")
        
        # 帧缓存
        self._frame_cache = FrameCache(max_size=500)
        
        # 检测结果缓存（收到后存入，匹配写入后pop）
        self._det_cache: Dict[int, List[dict]] = {}
        
        # 帧缓存（读取后存入，写入后pop）
        self._pending_frames: Dict[int, np.ndarray] = {}
        self._next_write_pts = 0  # 下一个要写入的PTS（保证顺序）
        self._total_frames = 0
        
        # 视频写入器
        self._video_writer: Optional[cv2.VideoWriter] = None
        self._video_fps = 24.0
        self._video_size = (0, 0)
        
        # 统计
        self._frames_sent = 0
        self._frames_written = 0  # 写入输出视频的帧数
        self._dets_received = 0
        self._frames_drawn = 0
        self._max_pts_sent = -1
        self._max_pts_received = -1
        
        # 状态
        self._running = True
        self._send_complete = False
        self._processing_complete = False
        self._eos_sent = False
        self._eos_ack_received = False
        
        # 媒体播放器
        self.player = MediaPlayer(video_path)
        if self.player.video is None:
            raise RuntimeError(f"无法打开视频文件: {video_path}")
        
        # 发送帧率控制（降低发送速度以匹配Server处理能力）
        self._target_fps = kwargs.get('target_fps', 8.0)  # 默认8fps
        
        # 创建发送轨道
        self._sender_track = SenderVideoTrack(
            source=self.player.video,
            frame_cache=self._frame_cache,
            logger=logger,
            on_frame_sent=self._on_frame_sent,
            on_frame_read=self._on_frame_read,  # 每帧读取回调
            target_fps=self._target_fps,
        )
        self.pc.addTrack(self._sender_track)
        
        self.logger.info(f"[INIT] 目标发送帧率: {self._target_fps} fps")
        
        # 设置事件处理
        self._setup_events()
        
        self.logger.info(f"[INIT] PeerA初始化 | session={session_id} | video={video_path}")

        # 客户端传入初始化检测类型
        self.init_prompts = init_prompts

    def _on_frame_read(self, pts: int, frame_bgr: np.ndarray) -> None:
        """每帧读取回调 - 缓存帧，尝试实时写入"""
        # 初始化视频写入器
        if self._video_writer is None:
            height, width = frame_bgr.shape[:2]
            self._video_size = (width, height)
            self._init_video_writer(width, height)
        
        # 缓存帧（等待对应的检测结果）
        self._pending_frames[pts] = frame_bgr.copy()
        self._total_frames = max(self._total_frames, pts + 1)
        
        # 尝试按顺序写入
        self._try_write_sequential()
    
    def _try_write_sequential(self) -> None:
        """尝试按顺序写入帧（实时显示/写入，写完就pop）"""
        while True:
            pts = self._next_write_pts
            
            # 检查帧是否已到达
            if pts not in self._pending_frames:
                break
            
            # 检查检测结果是否已到达（或者发送完成后不等待）
            has_det = pts in self._det_cache
            if not has_det and not self._send_complete:
                # 还在发送中，等待检测结果
                break
            
            # 取出帧和检测结果（pop）
            frame_bgr = self._pending_frames.pop(pts)
            dets = self._det_cache.pop(pts, [])
            
            # 绘制检测框
            if dets:
                frame_bgr = self._draw_dets_on_frame(frame_bgr, dets)
                self._frames_drawn += 1

            # 实时显示（如果启用）
            if self.realtime_display and self.display_queue:
                render_frame = frame_bgr.copy()
                try:
                    if self.display_queue.full():
                        self.display_queue.get_nowait()
                    self.display_queue.put_nowait(render_frame)
                except:
                    pass
            
            # 写入视频
            if self._video_writer is not None:
                self._video_writer.write(frame_bgr)
                self._frames_written += 1
            
            self._next_write_pts += 1

            if self._send_complete:
                time.sleep(0.01)
            
            # 日志
            if self._frames_written % 30 == 0:
                self.logger.info(
                    f"[WRITE] 实时写入 {self._frames_written} 帧 | "
                    f"绘制检测框: {self._frames_drawn} | "
                    f"待写入: {len(self._pending_frames)}"
                )
    
    def _flush_remaining_frames(self) -> None:
        """写入所有剩余帧（关闭时调用）"""
        # 发送完成后，强制写入所有剩余帧（即使没有检测结果）
        remaining_pts = sorted(self._pending_frames.keys())
        
        for pts in remaining_pts:
            frame_bgr = self._pending_frames.pop(pts)
            dets = self._det_cache.pop(pts, [])
            
            if dets:
                frame_bgr = self._draw_dets_on_frame(frame_bgr, dets)
                self._frames_drawn += 1
            
            if self._video_writer is not None:
                self._video_writer.write(frame_bgr)
                self._frames_written += 1
        
        if remaining_pts:
            self.logger.info(f"[WRITE] 写入剩余 {len(remaining_pts)} 帧")
    
    def _draw_dets_on_frame(self, frame_bgr: np.ndarray, dets: List[dict]) -> np.ndarray:
        """在帧上绘制检测框"""
        for det in dets:
            xyxy = det.get("xyxy", [])
            if len(xyxy) == 4:
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                label = det.get("label", "")
                score = det.get("score", 0.0)
                
                # 绘制边界框
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # 绘制标签
                text = f"{label}: {score:.2f}" if label else f"{score:.2f}"
                cv2.putText(frame_bgr, text, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return frame_bgr
    
    def _on_frame_sent(self, pts: int, width: int, height: int) -> None:
        """帧发送回调"""
        self._frames_sent += 1
        self._max_pts_sent = max(self._max_pts_sent, pts)
        
        # 日志
        if self._frames_sent % 30 == 0:
            self.logger.info(f"[SEND] 已发送 {self._frames_sent} 帧 | PTS={pts}")
    
    def _setup_events(self) -> None:
        """设置WebRTC事件处理"""

        @self.pc.on("icegatheringstatechange")
        async def on_ice_gathering_state():
            state = self.pc.iceGatheringState
            self.logger.info(f"[ICE] 收集状态: {state}")
            if hasattr(self, '_ice_gathering_done') and state == "complete":
                self._ice_gathering_done.set()

        @self.pc.on("connectionstatechange")
        async def on_connection_state():
            state = self.pc.connectionState
            self.logger.info(f"[WEBRTC] 连接状态: {state}")

            if state == "connected":
                asyncio.create_task(self._monitor_loop())
                # 启动终端监听循环！
                asyncio.create_task(self._terminal_input_loop())
            elif state in ("failed", "closed"):
                self._running = False
        
        @self.dc.on("open")
        def on_dc_open():
            self.logger.info("[DC] 数据通道已打开")
        
        @self.dc.on("message")
        def on_dc_message(message):
            asyncio.create_task(self._handle_message(message))

    async def _terminal_input_loop(self):
        """异步监听终端输入，实现实时交互"""
        self.logger.info("终端交互已就绪：请输入新的检测类别（如: person, car）并回车")

        while self._running:
            try:
                # 非阻塞式获取终端输入
                user_input = await aioconsole.ainput(">>> [输入新Prompt]: ")
                new_prompts = user_input.strip()

                if not new_prompts:
                    continue

                if new_prompts.lower() in ['exit', 'quit']:
                    self.logger.info("用户请求关闭...")
                    await self.close()
                    break

                # 调用你之前的 DataChannel 发送逻辑
                await self._send_update_text_prompts(new_prompts)

            except Exception as e:
                self.logger.error(f"终端输入处理失败: {e}")
    
    async def _handle_message(self, message) -> None:
        """处理接收到的消息"""
        try:
            if isinstance(message, bytes):
                message = message.decode("utf-8")
            
            data = loads(message)
            msg_type = data.get("type")
            
            if msg_type == "det_result":
                await self._handle_det_result(data)
            elif msg_type == "processing_complete":
                await self._handle_complete(data)
            elif msg_type == "eos_ack":
                await self._handle_eos_ack(data)
            else:
                self.logger.debug(f"[DC] 未知消息类型: {msg_type}")
        
        except Exception as e:
            self.logger.exception(f"[DC] 消息处理失败: {e}")
    
    async def _handle_det_result(self, data: dict) -> None:
        """处理检测结果 - 收到后尝试实时写入对应帧"""
        pts = data.get("pts", -1)
        dets = data.get("dets", [])
        
        self._dets_received += 1
        self._max_pts_received = max(self._max_pts_received, pts)
        
        # 缓存检测结果
        self._det_cache[pts] = dets  # 即使为空也缓存，表示这个pts已处理
        
        # 尝试实时写入（匹配后会pop）
        self._try_write_sequential()
        
        # 日志
        if self._dets_received % 30 == 0:
            self.logger.info(
                f"[RECV] 已接收 {self._dets_received} 个检测结果 | "
                f"PTS={pts} | 检测数={len(dets)} | "
                f"已写入: {self._frames_written}"
            )

    def _init_video_writer(self, width: int, height: int) -> None:
        """初始化视频写入器"""
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self._video_writer = cv2.VideoWriter(
            self.output_path, fourcc, self._video_fps, (width, height)
        )
        self.logger.info(f"[VIDEO] 视频写入器初始化 | {width}x{height} | {self.output_path}")
    
    async def _handle_complete(self, data: dict) -> None:
        """处理完成信号"""
        self._processing_complete = True

        total_processed = data.get("total_frames_processed", 0)
        total_received = data.get("total_frames_received", 0)

        self.logger.info(
            f"[COMPLETE] 收到完成信号 | "
            f"Server处理: {total_processed} 帧 | "
            f"Server接收: {total_received} 帧"
        )

    async def _handle_eos_ack(self, data: dict) -> None:
        """处理EOS_ACK信号"""
        self._eos_ack_received = True

        total_processed = data.get("total_frames_processed", 0)
        total_received = data.get("total_frames_received", 0)
        max_pts_processed = data.get("max_pts_processed", -1)

        self.logger.info(
            f"[EOS_ACK] 收到EOS确认 | "
            f"Server处理: {total_processed} 帧 | "
            f"Server接收: {total_received} 帧 | "
            f"最大PTS: {max_pts_processed}"
        )
    
    async def _send_eos(self) -> None:
        """发送EOS（End-of-Stream）信号"""
        if self.dc.readyState != "open":
            self.logger.warning("[EOS] 数据通道未打开，无法发送EOS")
            return

        eos_msg = {
            "v": 1,
            "type": "eos",
            "session_id": self.session_id,
            "total_frames": self._frames_sent,
            "max_pts": self._max_pts_sent,
            "ts_ms": now_ms(),
        }

        try:
            self.dc.send(dumps(eos_msg))
            self.logger.info(f"[EOS] 发送EOS信号 | 总帧数: {self._frames_sent}")
        except Exception as e:
            self.logger.error(f"[EOS] 发送EOS失败: {e}")

    async def _send_update_text_prompts(self, new_prompts: str) -> None:
        """由外部触发，通过 DataChannel 实时更新服务端参数"""
        if self.dc.readyState != "open":
            self.logger.warning("[EOS] 数据通道未打开，无法发送EOS")
            return

        update_msg = {
            "type": "update_prompts",  # 与初始化类型区分
            "prompts": new_prompts,
            "timestamp": time.time()
        }
        print("_send_update_text_prompts")

        try:
            self.dc.send(dumps(update_msg))
            print("dc.send(dumps(update_msg))")
            self.logger.info(f"[UPDATE] 更新检测类别: {new_prompts}")
        except Exception as e:
            self.logger.error(f"[UPDATE] 发送UPDATE失败: {e}")

    async def _monitor_loop(self) -> None:
        """监控循环"""
        self.logger.info("[MONITOR] 监控任务启动")

        last_pts = -1
        stable_count = 0
        wait_timeout = 0
        max_wait = 20  # 最长等待2分钟
        
        while self._running:
            await asyncio.sleep(1.0)
            
            # 检测发送完成
            if self._max_pts_sent == last_pts and self._max_pts_sent >= 0:
                stable_count += 1
                if stable_count >= 3 and not self._send_complete:
                    self._send_complete = True
                    self.logger.info(
                        f"[SEND] 发送完成 | 总帧数: {self._frames_sent} | 最大PTS: {self._max_pts_sent}"
                    )
                    # 发送完成后，尝试写入剩余帧
                    self._try_write_sequential()
            else:
                stable_count = 0
                last_pts = self._max_pts_sent
            
            # 发送完成后发送心跳保持连接活跃（避免ICE consent超时）
            if self._send_complete and not self._processing_complete:
                try:
                    if self.dc.readyState == "open":
                        heartbeat = dumps({"type": "heartbeat", "ts": now_ms()})
                        self.dc.send(heartbeat)
                except Exception:
                    pass
            
            # 检查是否收到处理完成信号 + EOS_ACK
            if self._processing_complete and self._eos_ack_received:
                self.logger.info("[MONITOR] 收到处理完成 + EOS_ACK，准备关闭")
                await asyncio.sleep(2.0)  # 给最后的消息一些时间
                break

            # 发送完成后等待检测结果
            if self._send_complete and not self._eos_sent:
                # 发送EOS信号，告知总帧数
                await self._send_eos()
                self._eos_sent = True
                self.logger.info(f"[EOS] 已发送EOS信号 | 总帧数: {self._frames_sent} | 最大PTS: {self._max_pts_sent}")

            # 发送完成后等待检测结果（兼容旧的处理完成信号）
            if self._send_complete:
                wait_timeout += 1

                # 每10秒报告等待状态
                if wait_timeout % 10 == 0:
                    self.logger.info(
                        f"[WAIT] 等待检测结果 | "
                        f"已发送: {self._frames_sent} | "
                        f"已接收: {self._dets_received} | "
                        f"已写入: {self._frames_written} | "
                        f"EOS_ACK: {'✓' if self._eos_ack_received else '✗'} | "
                        f"等待: {wait_timeout}s"
                    )

                # 检查是否收到EOS_ACK（优先）
                if self._eos_ack_received:
                    self.logger.info("[MONITOR] 收到EOS_ACK，确认所有帧已处理")
                    await asyncio.sleep(1.0)
                    break

                # 后备：检查是否所有检测结果已接收（兼容性）
                if self._dets_received >= self._frames_sent:
                    self.logger.info("[MONITOR] 所有检测结果已接收（后备模式）")
                    await asyncio.sleep(1.0)
                    break

                # 超时保护
                if wait_timeout >= max_wait:
                    self.logger.warning(f"[TIMEOUT] 等待超时 {max_wait}s，强制关闭")
                    break
        
        await self.close()

    async def connect(self) -> None:
        """建立WebRTC连接"""
        self.logger.info(f"[CONNECT] 连接到信令服务器: {self.signaling_url}")

        # 创建ICE收集完成事件
        self._ice_gathering_done = asyncio.Event()

        # 创建offer
        offer = await self.pc.createOffer()
        await self.pc.setLocalDescription(offer)

        # 等待ICE候选收集完成（最多等待5秒）
        try:
            await asyncio.wait_for(self._ice_gathering_done.wait(), timeout=5.0)
            self.logger.info("[ICE] ICE候选收集完成")
        except asyncio.TimeoutError:
            self.logger.warning("[ICE] ICE候选收集超时，继续发送offer")

        # 发送到信令服务器
        import time
        http_start = time.time()
        self.logger.info("[HTTP] 准备发送offer到信令服务器")
        request_data = {
            "session_id": self.session_id,
            "init_prompts": self.init_prompts,
            "sdp": self.pc.localDescription.sdp,
            "type": self.pc.localDescription.type,
        }
        
        self.logger.info("[HTTP] 发送HTTP请求到信令服务器")
        async with aiohttp.ClientSession() as session:
            timeout = aiohttp.ClientTimeout(total=30)
            async with session.post(self.signaling_url, json=request_data, timeout=timeout) as resp:
                self.logger.info(f"[HTTP] 收到信令服务器响应: {resp.status}")
                if resp.status != 200:
                    raise RuntimeError(f"信令服务器错误: {resp.status}")

                response_data = await resp.json()
        http_end = time.time()
        self.logger.info(f"[HTTP] HTTP请求完成，耗时: {http_end - http_start:.2f}s，准备设置远程描述")
        
        # 设置远程描述
        answer = RTCSessionDescription(
            sdp=response_data["sdp"],
            type=response_data["type"]
        )
        await self.pc.setRemoteDescription(answer)
        
        self.logger.info("[CONNECT] WebRTC连接建立成功")
    
    async def close(self) -> None:
        """关闭连接"""
        # 防止重复关闭
        if hasattr(self, '_closed') and self._closed:
            return
        self._closed = True
        self._running = False
        
        # 写入所有剩余帧（实时写入可能还有未写完的）
        self._flush_remaining_frames()
        
        # 关闭视频写入器
        if self._video_writer is not None:
            self._video_writer.release()
            self.logger.info(f"[VIDEO] 视频已保存: {self.output_path}")
        
        # 输出最终统计
        self.logger.info(
            f"[FINAL] 最终统计 | "
            f"发送: {self._frames_sent} 帧 | "
            f"写入: {self._frames_written} 帧 | "
            f"接收检测: {self._dets_received} | "
            f"绘制检测框: {self._frames_drawn} 帧"
        )
        
        # 关闭WebRTC
        try:
            await self.pc.close()
        except Exception as e:
            self.logger.debug(f"WebRTC关闭错误: {e}")
