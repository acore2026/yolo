# inference/common/preprocess.py
"""
图像预处理 - 与后端无关
Image preprocessing - backend agnostic
"""
from __future__ import annotations
import numpy as np
from typing import Tuple
from av import VideoFrame
import cv2  # 提前导入，避免每次调用时导入

from inference.common.types import Shape


def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = True,
    scaleFill: bool = False,
    scaleup: bool = True,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Letterbox resize - 保持宽高比的缩放
    
    Returns:
        img: 处理后的图像
        ratio: 缩放比例
        (dw, dh): 填充偏移
    """
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better test mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, 32), np.mod(dh, 32)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return img, r, (dw, dh)


def preprocess_frame(
    frame: VideoFrame,
    input_size: Tuple[int, int] = (640, 640),
    normalize: bool = True,
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """
    预处理视频帧
    
    Args:
        frame: av.VideoFrame对象
        input_size: 模型输入尺寸 (width, height)
        normalize: 是否归一化到[0, 1]
        
    Returns:
        preprocessed: 预处理后的图像数组 (1, 3, H, W)
        scale: 缩放比例
        (pad_w, pad_h): 填充偏移
    """
    # 转换为numpy数组 (H, W, C) RGB
    img = frame.to_ndarray(format='rgb24')
    
    # Letterbox resize
    img_resized, scale, (pad_w, pad_h) = letterbox(img, new_shape=input_size)
    
    # HWC -> CHW，同时转换为float32（如果normalize）
    # 优化：合并转置和类型转换，减少内存分配
    if normalize:
        # 直接转置并归一化，避免中间数组
        img_transposed = img_resized.transpose(2, 0, 1).astype(np.float32) / 255.0
    else:
        img_transposed = img_resized.transpose(2, 0, 1)
    
    # 添加batch维度: (1, 3, H, W)
    # 优化：使用reshape而不是expand_dims，更高效
    img_batch = img_transposed[np.newaxis, :]
    
    return img_batch, scale, (pad_w, pad_h)