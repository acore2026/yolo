# inference/common/types.py
"""
公共类型定义
Common type definitions
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np


@dataclass
class Det:
    """检测结果"""
    cls_id: int  # 类别ID
    score: float  # 置信度
    xyxy: Tuple[float, float, float, float]  # 边界框 [x1, y1, x2, y2]
    label: Optional[str] = None  # 类别标签（可选）


@dataclass
class Shape:
    """图像尺寸"""
    width: int
    height: int
    
    @property
    def wh(self) -> Tuple[int, int]:
        return (self.width, self.height)
    
    @property
    def hw(self) -> Tuple[int, int]:
        return (self.height, self.width)


@dataclass
class ModelIO:
    """模型输入输出"""
    input_shape: Shape  # 模型输入尺寸
    output_shapes: List[Tuple[int, ...]]  # 输出形状列表
    num_classes: int  # 类别数量