# core/webrtc/tracks.py
from __future__ import annotations
import asyncio
import logging
import time
from typing import Callable, Optional, Dict, List

from aiortc import VideoStreamTrack
from av import VideoFrame

from inference.common.types import Det

def now_ms() -> int:
    return int(time.time() * 1000)

class MetaVideoTrack(VideoStreamTrack):
    """
    Wrap a source VideoStreamTrack. For each outgoing frame, emit FrameMeta via callback.

    - pts here is a monotonic counter (NOT the RTP/AV pts). This is sufficient for M0.
    - callback must be non-blocking; we schedule it on event loop to avoid slowing down track.
    """
    kind = "video"

    def __init__(
        self,
        source: VideoStreamTrack,
        *,
        session_id: str,
        logger: logging.Logger,
        on_frame_meta: Callable[[int, int], None],
        pts_start: int = 0,
    ):
        super().__init__()
        self._source = source
        self._session_id = session_id
        self._logger = logger
        self._on_frame_meta = on_frame_meta
        self._pts = pts_start

    async def recv(self) -> VideoFrame:
        try:
            frame = await self._source.recv()
            print(self._pts)
            await asyncio.sleep(0.01)
        except Exception as e:
            # 视频结束或出错，通知回调
            self._logger.debug(f"Video source ended or error: {e}")
            raise
        # 关键：使用计数器，而不是frame.pts（frame.pts可能是视频文件的原始PTS值）
        # 确保pts从0开始，每帧+1，与接收端保持一致
        self._pts += 1
        ts = now_ms()
        try:
            # Keep it fast; callback should schedule real send
            self._on_frame_meta(self._pts, ts)
        except Exception as e:
            self._logger.exception("on_frame_meta failed", exc_info=e)
        return frame


class AnnotatedVideoTrack(VideoStreamTrack):
    """
    带检测框标注的视频轨道
    根据帧序号（pts）添加检测框
    
    关键：pts必须与发送端的pts同步
    - A端发送视频时，MetaVideoTrack的pts从0开始递增
    - B端返回的检测结果包含pts
    - 本地播放时，AnnotatedVideoTrack的pts也必须从0开始，确保匹配
    """
    kind = "video"
    
    def __init__(
        self,
        source: VideoStreamTrack,
        *,
        session_id: str,
        logger: logging.Logger,
        detection_drawer,
        detections_cache: Dict[int, List[Det]],  # pts -> detections映射
        pts_start: int = 0,  # pts起始值，必须与发送端一致
    ):
        super().__init__()
        self._source = source
        self._session_id = session_id
        self._logger = logger
        self._drawer = detection_drawer
        self._detections_cache = detections_cache
        self._pts = pts_start  # 从pts_start开始，确保与发送端同步
    
    async def recv(self) -> VideoFrame:
        frame = await self._source.recv()
        # 关键：使用计数器，而不是frame.pts（frame.pts可能是视频文件的原始PTS值）
        # 确保pts从pts_start开始，每帧+1，与发送端保持一致
        self._pts += 1
        
        # 查找当前帧的检测结果
        # 注意：这里使用精确匹配，如果检测结果还没到达，会使用空列表
        detections = self._detections_cache.get(self._pts, [])
        
        # 如果检测结果还没到达，尝试查找附近的pts（允许±2的偏差，处理网络延迟）
        if not detections:
            for offset in [1, 2, -1, -2]:
                candidate_pts = self._pts + offset
                if candidate_pts in self._detections_cache:
                    detections = self._detections_cache[candidate_pts]
                    if self._pts % 100 == 0:  # 每100帧记录一次
                        self._logger.debug(
                            f"Using detection from pts={candidate_pts} for current pts={self._pts} "
                            f"(offset={offset})"
                        )
                    break
        
        # 如果有检测结果，绘制到帧上
        if detections:
            try:
                frame = self._drawer.draw_detections(frame, detections)
            except Exception as e:
                self._logger.exception(f"Failed to draw detections for pts={self._pts}", exc_info=e)
        
        return frame