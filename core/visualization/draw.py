# core/visualization/draw.py
"""
可视化工具 - 在视频帧上绘制检测框
Visualization utilities - Draw detection boxes on video frames
"""
from __future__ import annotations
import logging
from typing import List, Optional, Tuple, Dict
import numpy as np
import cv2
from av import VideoFrame

from inference.common.types import Det

logger = logging.getLogger(__name__)


class DetectionDrawer:
    """检测框绘制器"""
    
    def __init__(
        self,
        box_thickness: int = 2,
        font_scale: float = 0.6,
        font_thickness: int = 1,
        color_map: Optional[Dict[int, Tuple[int, int, int]]] = None,
    ):
        """
        初始化绘制器
        
        Args:
            box_thickness: 检测框线宽
            font_scale: 字体大小
            font_thickness: 字体粗细
            color_map: 类别颜色映射
        """
        self.box_thickness = box_thickness
        self.font_scale = font_scale
        self.font_thickness = font_thickness
        self.color_map = color_map or {}
        
        # 默认颜色列表（BGR格式）
        self.default_colors = [
            (0, 255, 0),    # 绿色
            (255, 0, 0),    # 蓝色
            (0, 0, 255),    # 红色
            (255, 255, 0),  # 青色
            (255, 0, 255),  # 洋红
            (0, 255, 255),  # 黄色
        ]
    
    def get_color(self, cls_id: int) -> Tuple[int, int, int]:
        """获取类别颜色"""
        if cls_id in self.color_map:
            return self.color_map[cls_id]
        return self.default_colors[cls_id % len(self.default_colors)]
    
    def draw_detections(
        self,
        frame: VideoFrame,
        detections: List[Det],
    ) -> VideoFrame:
        """
        在视频帧上绘制检测框
        
        Args:
            frame: 原始视频帧
            detections: 检测结果列表
            
        Returns:
            绘制后的视频帧
        """
        # 转换为numpy数组 (H, W, C) BGR格式
        img = frame.to_ndarray(format='bgr24')
        
        # 绘制每个检测框
        for det in detections:
            x1, y1, x2, y2 = det.xyxy
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # 获取颜色
            color = self.get_color(det.cls_id)
            
            # 绘制边界框
            cv2.rectangle(img, (x1, y1), (x2, y2), color, self.box_thickness)
            
            # 绘制标签和分数
            if det.label:
                label_text = f"{det.label}: {det.score:.2f}"
            else:
                label_text = f"cls_{det.cls_id}: {det.score:.2f}"
            
            # 计算文本大小
            (text_width, text_height), baseline = cv2.getTextSize(
                label_text,
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                self.font_thickness,
            )
            
            # 绘制文本背景
            cv2.rectangle(
                img,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width, y1),
                color,
                -1,
            )
            
            # 绘制文本
            cv2.putText(
                img,
                label_text,
                (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                (255, 255, 255),  # 白色文本
                self.font_thickness,
                cv2.LINE_AA,
            )
        
        # 转换回VideoFrame
        new_frame = VideoFrame.from_ndarray(img, format='bgr24')
        new_frame.pts = frame.pts
        new_frame.time_base = frame.time_base
        return new_frame