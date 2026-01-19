# inference/common/postprocess.py
"""
后处理 - NMS和阈值过滤
Postprocessing - NMS and threshold filtering
"""
from __future__ import annotations
import numpy as np
from typing import List, Tuple, Optional

from inference.common.types import Det, Shape


def xywh2xyxy(x: np.ndarray) -> np.ndarray:
    """Convert boxes from [x, y, w, h] to [x1, y1, x2, y2]"""
    # 优化：使用视图而不是复制，减少内存分配
    # 注意：由于需要修改，仍然需要复制，但可以优化计算
    y = np.empty_like(x)
    half_w = x[:, 2] * 0.5
    half_h = x[:, 3] * 0.5
    y[:, 0] = x[:, 0] - half_w  # x1
    y[:, 1] = x[:, 1] - half_h  # y1
    y[:, 2] = x[:, 0] + half_w  # x2
    y[:, 3] = x[:, 1] + half_h  # y2
    return y


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> np.ndarray:
    """
    Non-Maximum Suppression
    
    Args:
        boxes: (N, 4) array of boxes in xyxy format
        scores: (N,) array of scores
        iou_threshold: IoU threshold
        
    Returns:
        keep: indices of boxes to keep
    """
    if len(boxes) == 0:
        return np.array([], dtype=np.int32)
    
    # 按分数降序排序
    order = scores.argsort()[::-1]
    keep = []
    
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        
        if len(order) == 1:
            break
        
        # 计算IoU
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_others = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (area_i + area_others - inter + 1e-7)
        
        # 保留IoU小于阈值的框
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return np.array(keep, dtype=np.int32)


def postprocess_detections(
    outputs: np.ndarray,
    original_shape: Shape,
    input_shape: Tuple[int, int],
    scale: float,
    pad: Tuple[float, float],
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.45,
    labels: Optional[List[str]] = None,
) -> List[Det]:
    """
    后处理检测结果
    
    Args:
        outputs: 模型输出，可能是多种格式：
            - (1, num_detections, 4+1+num_classes) - 标准YOLO格式
            - (num_detections, 4+1+num_classes) - 无batch维度
            - (1, 4+num_classes, num_detections) - 转置格式
        original_shape: 原始图像尺寸
        input_shape: 模型输入尺寸 (width, height)
        scale: 缩放比例
        pad: 填充偏移 (pad_w, pad_h)
        conf_threshold: 置信度阈值
        iou_threshold: NMS IoU阈值
        labels: 类别标签列表（可选）
        
    Returns:
        detections: 检测结果列表
    """
    if len(outputs.shape) == 3:
        outputs = outputs[0]  # 移除batch维度
    
    # 处理转置格式 (4+num_classes, num_detections) -> (num_detections, 4+num_classes)
    if outputs.shape[0] < outputs.shape[1] and outputs.shape[0] >= 4:
        outputs = outputs.T
    
    if outputs.shape[1] < 5:
        return []
    
    # 提取boxes和scores
    boxes = outputs[:, :4]  # xywh格式
    scores = outputs[:, 4:]  # objectness + class scores 或只有 class scores
    
    # YOLO格式判断：如果有objectness列，第一列是objectness，后面是class scores
    # YOLO-World格式：可能没有objectness，直接是class scores
    if scores.shape[1] > 1:
        # 检查是否有objectness列（通常objectness值在0-1之间，而class scores可能更大）
        # 简单判断：如果第一列的最大值接近1，可能是objectness
        first_col_max = np.max(scores[:, 0]) if len(scores) > 0 else 0
        if first_col_max <= 1.1:  # 可能是objectness
            # 标准YOLO格式：objectness + class scores
            class_scores = np.max(scores[:, 1:], axis=1)
            class_ids = np.argmax(scores[:, 1:], axis=1)
            final_scores = scores[:, 0] * class_scores
        else:
            # YOLO-World格式：直接是class scores
            class_scores = np.max(scores, axis=1)
            class_ids = np.argmax(scores, axis=1)
            final_scores = class_scores
    else:
        # 只有一列，可能是objectness或单一类别分数
        final_scores = scores[:, 0]
        class_ids = np.zeros(len(scores), dtype=np.int32)
    
    # 过滤低置信度
    mask = final_scores >= conf_threshold
    boxes = boxes[mask]
    scores = final_scores[mask]
    class_ids = class_ids[mask]
    
    if len(boxes) == 0:
        return []
    
    # 转换为xyxy格式
    boxes_xyxy = xywh2xyxy(boxes)
    
    # 缩放回原始尺寸
    # 优化：合并缩放和裁剪操作，减少数组访问
    scale_inv = 1.0 / scale
    pad_w, pad_h = pad
    boxes_xyxy[:, 0] = np.clip((boxes_xyxy[:, 0] - pad_w) * scale_inv, 0, original_shape.width)
    boxes_xyxy[:, 1] = np.clip((boxes_xyxy[:, 1] - pad_h) * scale_inv, 0, original_shape.height)
    boxes_xyxy[:, 2] = np.clip((boxes_xyxy[:, 2] - pad_w) * scale_inv, 0, original_shape.width)
    boxes_xyxy[:, 3] = np.clip((boxes_xyxy[:, 3] - pad_h) * scale_inv, 0, original_shape.height)
    
    # NMS
    keep = nms(boxes_xyxy, scores, iou_threshold)
    
    # 构建检测结果
    # 优化：使用列表推导式，减少函数调用开销
    if labels:
        detections = [
            Det(
                cls_id=int(class_ids[idx]),
                score=float(scores[idx]),
                xyxy=tuple(boxes_xyxy[idx].tolist()),
                label=labels[class_ids[idx]] if class_ids[idx] < len(labels) else None,
            )
            for idx in keep
        ]
    else:
        detections = [
            Det(
                cls_id=int(class_ids[idx]),
                score=float(scores[idx]),
                xyxy=tuple(boxes_xyxy[idx].tolist()),
                label=None,
            )
            for idx in keep
        ]
    
    return detections