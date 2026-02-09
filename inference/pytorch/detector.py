# inference/pytorch/detector.py
"""
PyTorch/Ultralytics推理后端
直接使用.pt模型权重进行推理
PyTorch/Ultralytics inference backend
Direct inference using .pt model weights
"""
from __future__ import annotations
import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from av import VideoFrame

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    YOLO = None

from inference.common.types import Det, Shape
from inference.common.preprocess import preprocess_frame
from inference.common.postprocess import postprocess_detections
from inference.models.adapters import YOLOAdapter
import threading

logger = logging.getLogger(__name__)


class PyTorchDetector:
    """PyTorch/Ultralytics检测器（直接使用.pt模型）"""
    
    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        input_size: Tuple[int, int] = (640, 640),
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        text_prompts: Optional[List[str]] = None,
        labels: Optional[List[str]] = None,
    ):
        """
        初始化PyTorch检测器
        
        Args:
            model_path: .pt模型文件路径
            device: 运行设备 ("cpu" 或 "cuda")
            input_size: 输入尺寸 (width, height)
            conf_threshold: 置信度阈值
            iou_threshold: NMS IoU阈值
            text_prompts: YOLO-World文本提示（如果模型支持）
            labels: 类别标签列表
        """
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError(
                "ultralytics not installed. Install with: pip install ultralytics"
            )
        
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.text_prompts = text_prompts or []
        self.labels = labels or []
        self._lock = threading.Lock()  # 初始化一个互斥锁
        
        # 确定设备
        if device == "cuda":
            try:
                import torch
                if torch.cuda.is_available():
                    self.device = "cuda"
                    logger.info("Using CUDA device")
                else:
                    logger.warning("CUDA not available, falling back to CPU")
                    self.device = "cpu"
            except ImportError:
                logger.warning("PyTorch not available, using CPU")
                self.device = "cpu"
        else:
            self.device = "cpu"
        
        # 加载Ultralytics模型
        logger.info(f"Loading PyTorch/Ultralytics model: {model_path}")
        try:
            self.model = YOLO(str(self.model_path))
            # 设置设备
            if self.device == "cuda":
                self.model.to(self.device)
            logger.info(f"Model loaded successfully, device={self.device}")
        except Exception as e:
            logger.exception(f"Failed to load model: {e}")
            raise
        
        # 检查模型类型（YOLO-World需要特殊处理）
        self.is_yolo_world = "world" in str(self.model_path).lower() or len(self.text_prompts) > 0
        
        if self.is_yolo_world and self.text_prompts:
            # 设置YOLO-World的文本提示
            try:
                # YOLO-World模型支持set_classes方法
                if hasattr(self.model, 'set_classes'):
                    self.model.set_classes(self.text_prompts)
                    logger.info(f"YOLO-World classes set: {self.text_prompts}")
                else:
                    logger.warning("Model does not support set_classes, text prompts may not work")
            except Exception as e:
                logger.warning(f"Failed to set YOLO-World classes: {e}")
        
        # 创建适配器（用于处理YOLO-World等特殊模型）
        self.adapter = YOLOAdapter(
            model_type="yolo_world" if self.is_yolo_world else "yolov8",
            text_prompts=self.text_prompts,
        )
        
        # 获取模型的实际模型对象（用于forward）
        # Ultralytics YOLO包装了模型，需要访问内部的model属性
        if hasattr(self.model, 'model'):
            self.model_core = self.model.model
        else:
            self.model_core = self.model
        
        logger.info(f"PyTorch detector initialized: device={self.device}, input_size={input_size}")
    
    def update_text_prompts(self, new_prompts: List[str]):
        """
        动态更新文本提示

        Args：
            new_prompts: 新的文本提示列表
        """
        if new_prompts is None or not isinstance(new_prompts, list):
            raise ValueError("Text prompts must be a non-empty list")

        with self._lock:
            logger.info(f"--- 正在动态切换检测类别为: {new_prompts} ---")
            self.text_prompts = new_prompts

            # 更新适配器
            self.adapter = YOLOAdapter(
                model_type="yolo_world" if self.is_yolo_world else "yolov8",
                text_prompts=self.text_prompts,
            )
            logger.info(f"更新适配器为新的检测类别：{self.text_prompts}")

            # 如果是YOLO-world模型，需要更新模型内部状态
            if self.is_yolo_world:
                self._update_yolo_world_model(new_prompts)
            logger.info(f"--- 检测类别切换完成，下一帧生效 ---")

    def _update_yolo_world_model(self, new_prompts: List[str]):
        """
        内部方法：更新YOLO-World模型的内部状态

        Args:
            new_prompts: 新的文本提示列表
        """
        try:
            if hasattr(self.model, 'set_classes'):
                self.model.set_classes(new_prompts)
                logger.info(f"YOLO-World 模型内部提示词更新为: {new_prompts}")
            else:
                logger.warning("Model does not support set_classes, text prompts may not work")
        except Exception as e:
            logger.error(f"更新 YOLO-World 模型提示词失败: {e}")
            raise

    def infer(self, frame: VideoFrame) -> Tuple[List[Det], dict]:
        """
        对单帧进行推理
        使用common中的预处理和后处理函数，与ONNX/TensorRT后端保持一致
        
        Args:
            frame: 视频帧
            
        Returns:
            检测结果列表
        """
        import torch

        with self._lock:
            start_time = time.perf_counter()

            # 预处理（使用common中的函数）
            preprocess_start = time.perf_counter()
            original_shape = Shape(width=frame.width, height=frame.height)
            preprocessed, scale, pad = preprocess_frame(
                frame,
                input_size=self.input_size,
                normalize=True,
            )
            # 转换为PyTorch tensor
            # preprocessed shape: (1, 3, H, W) float32 [0, 1]
            # 转换为tensor并移动到设备
            input_tensor = torch.from_numpy(preprocessed).to(self.device)
            preprocess_time = (time.perf_counter() - preprocess_start) * 1000

            # 推理（使用模型的forward方法）
            # 注意：Ultralytics模型的forward返回原始输出，需要后处理
            inference_start = time.perf_counter()
            with torch.no_grad():
                outputs = self.model_core(input_tensor)
            inference_time = (time.perf_counter() - inference_start) * 1000

            # 将输出转换为numpy数组
            postprocess_start = time.perf_counter()
            if isinstance(outputs, (list, tuple)):
                # 多输出模型，取第一个
                outputs_np = outputs[0].cpu().numpy()
            else:
                outputs_np = outputs.cpu().numpy()

            # 适配器处理（处理YOLO-World等特殊格式）
            outputs_np = self.adapter.process_outputs(outputs_np, original_shape)

            # 后处理（使用common中的函数）
            detections = postprocess_detections(
                outputs=outputs_np,
                original_shape=original_shape,
                input_shape=self.input_size,
                scale=scale,
                pad=pad,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
                labels=self.text_prompts,
            )
            postprocess_time = (time.perf_counter() - postprocess_start) * 1000
            total_time = (time.perf_counter() - start_time) * 1000

            latency = {
                "preprocess": preprocess_time,
                "inference": inference_time,
                "postprocess": postprocess_time,
                "total": total_time
            }

            return detections, latency
    
    def infer_batch(self, frames: List[VideoFrame]) -> List[List[Det]]:
        """
        批量推理多帧
        
        Args:
            frames: 视频帧列表
            
        Returns:
            每帧的检测结果列表
        """
        import torch
        
        if len(frames) == 0:
            return []
        
        # 批量预处理
        preprocessed_batch = []
        original_shapes = []
        scales = []
        pads = []
        
        for frame in frames:
            original_shape = Shape(width=frame.width, height=frame.height)
            preprocessed, scale, pad = preprocess_frame(
                frame,
                input_size=self.input_size,
                normalize=True,
            )
            preprocessed_batch.append(preprocessed)
            original_shapes.append(original_shape)
            scales.append(scale)
            pads.append(pad)
        
        # 合并batch
        # preprocessed_batch中每个元素是 (1, 3, H, W)
        # 需要合并成 (batch_size, 3, H, W)
        batch_list = [p[0] for p in preprocessed_batch]  # 每个是 (3, H, W)
        batch_array = np.stack(batch_list, axis=0)  # (batch_size, 3, H, W)
        # 转换为tensor
        input_tensor = torch.from_numpy(batch_array).to(self.device)
        
        # 批量推理
        with torch.no_grad():
            outputs = self.model_core(input_tensor)
        
        # 处理输出
        if isinstance(outputs, (list, tuple)):
            outputs_np = outputs[0].cpu().numpy()
        else:
            outputs_np = outputs.cpu().numpy()
        
        # 处理每帧的输出
        batch_results = []
        for i, (original_shape, scale, pad) in enumerate(zip(original_shapes, scales, pads)):
            # 提取当前帧的输出
            frame_output = outputs_np[i] if len(outputs_np.shape) > 1 else outputs_np
            
            # 适配器处理
            frame_output = self.adapter.process_outputs(frame_output, original_shape)
            
            # 后处理
            detections = postprocess_detections(
                outputs=frame_output,
                original_shape=original_shape,
                input_shape=self.input_size,
                scale=scale,
                pad=pad,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
                labels=self.text_prompts,
            )
            batch_results.append(detections)
        
        return batch_results
    
    def warmup(self, iterations: int = 1) -> None:
        """
        模型预热：使用dummy输入运行推理，预热PyTorch模型
        
        Args:
            iterations: 预热迭代次数
        """
        import time
        import torch
        
        logger.info(f"Warming up PyTorch model ({iterations} iterations)...")
        start_time = time.time()
        
        # 生成dummy输入 (1, 3, H, W)
        dummy_input = np.zeros((1, 3, self.input_size[1], self.input_size[0]), dtype=np.float32)
        dummy_tensor = torch.from_numpy(dummy_input).to(self.device)
        
        for i in range(iterations):
            try:
                # 运行推理
                with torch.no_grad():
                    _ = self.model_core(dummy_tensor)
            except Exception as e:
                logger.warning(f"Warmup iteration {i+1} failed: {e}")
        
        elapsed = time.time() - start_time
        logger.info(f"PyTorch model warmup completed in {elapsed:.2f}s")