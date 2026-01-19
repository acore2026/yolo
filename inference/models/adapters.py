# inference/models/adapters.py
"""
模型适配器 - 处理不同模型格式的差异
Model adapters - Handle differences between model formats
"""
from __future__ import annotations
import logging
from typing import List, Optional, Tuple, Any
import numpy as np

from inference.common.types import Shape

logger = logging.getLogger(__name__)


class YOLOAdapter:
    """YOLO模型适配器，支持YOLO-World等变体"""
    
    def __init__(
        self,
        model_type: str = "yolo_world",
        text_prompts: Optional[List[str]] = None,
    ):
        """
        初始化适配器
        
        Args:
            model_type: 模型类型 ("yolo_world", "yolov8", "yolov11")
            text_prompts: YOLO-World文本提示列表
        """
        self.model_type = model_type
        self.text_prompts = text_prompts or []
        
        if model_type == "yolo_world" and text_prompts:
            logger.info(f"YOLO-World adapter initialized with {len(text_prompts)} text prompts")
            for i, prompt in enumerate(text_prompts):
                logger.info(f"  Prompt {i}: {prompt}")
    
    def process_outputs(
        self,
        outputs: Any,
        original_shape: Shape,
    ) -> np.ndarray:
        """
        处理模型输出，转换为统一格式
        
        Args:
            outputs: 模型原始输出
            original_shape: 原始图像尺寸
            
        Returns:
            处理后的输出数组 (num_detections, 85) 格式
        """
        if isinstance(outputs, list):
            # 通常YOLO输出是列表，取第一个元素
            output = outputs[0]
        else:
            output = outputs
        
        if not isinstance(output, np.ndarray):
            output = np.array(output)
        
        # YOLO-World输出格式可能是 (1, num_detections, 85) 或 (num_detections, 85)
        if len(output.shape) == 3:
            output = output[0]  # 移除batch维度
        
        # 确保输出格式正确: (num_detections, features)
        # features = 4 (xywh) + 1 (objectness) + num_classes
        if len(output.shape) != 2:
            logger.warning(f"Unexpected output shape: {output.shape}, reshaping...")
            # 尝试重塑
            if output.size > 0:
                # 假设是扁平化的输出，需要重塑
                # 这里需要根据实际模型输出调整
                num_detections = output.size // (4 + 1 + len(self.text_prompts) if self.text_prompts else 80)
                if num_detections > 0:
                    feature_dim = output.size // num_detections
                    output = output.reshape(num_detections, feature_dim)
                else:
                    # 空输出
                    return np.zeros((0, 85), dtype=np.float32)
        
        return output
    
    def get_num_classes(self) -> int:
        """获取类别数量"""
        if self.model_type == "yolo_world" and self.text_prompts:
            return len(self.text_prompts)
        # 默认COCO 80类
        return 80