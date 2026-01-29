# inference/onnx/detector.py
"""
ONNX Runtime推理后端
ONNX Runtime inference backend
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from av import VideoFrame

try:
    import onnxruntime as ort
except ImportError:
    ort = None

from inference.common.types import Det, Shape
from inference.common.preprocess import preprocess_frame
from inference.common.postprocess import postprocess_detections
from inference.models.adapters import YOLOAdapter
import time

logger = logging.getLogger(__name__)


class ONNXDetector:
    """ONNX Runtime检测器"""
    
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
        初始化ONNX检测器
        
        Args:
            model_path: ONNX模型路径
            device: 运行设备 ("cpu" 或 "cuda")
            input_size: 输入尺寸 (width, height)
            conf_threshold: 置信度阈值
            iou_threshold: NMS IoU阈值
            text_prompts: YOLO-World文本提示（如果模型支持）
            labels: 类别标签列表
        """
        if ort is None:
            raise ImportError("onnxruntime not installed. Install with: pip install onnxruntime")
        
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.text_prompts = text_prompts or []
        self.labels = labels or []
        
        # 配置ONNX Runtime providers
        providers = []
        if device == "cuda":
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers.append("CUDAExecutionProvider")
                logger.info("Using CUDA execution provider")
            else:
                logger.warning("CUDA not available, falling back to CPU")
                providers.append("CPUExecutionProvider")
        else:
            providers.append("CPUExecutionProvider")
        
        # 创建推理会话
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        logger.info(f"Loading ONNX model: {model_path}")
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=providers,
        )
        
        # 获取输入输出信息
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        logger.info(f"Model input: {self.input_name}, shape: {input_shape}")
        
        # 创建适配器（用于处理YOLO-World等特殊模型）
        self.adapter = YOLOAdapter(
            model_type="yolo_world",
            text_prompts=self.text_prompts,
        )
        
        logger.info(f"ONNX detector initialized: device={device}, input_size={input_size}")

        self.frame_count = 0  # 用于计数处理的帧数
        # 用于存储各项平均耗时
        self.stats = {
            "preprocess": 0,
            "inference": 0,
            "postprocess": 0,
            "total": 0
        }
    
    def infer(self, frame: VideoFrame) -> List[Det]:
        """
        对单帧进行推理
        
        Args:
            frame: 视频帧
            
        Returns:
            检测结果列表
        """
        start_time = time.perf_counter()
        # 预处理
        preprocess_start = time.perf_counter()
        original_shape = Shape(width=frame.width, height=frame.height)
        # print(f"input shape: {self.input_size}")
        preprocessed, scale, pad = preprocess_frame(
            frame,
            input_size=self.input_size,
            normalize=True,
        )
        preprocess_time = (time.perf_counter() - preprocess_start) * 1000
        # print(f"shape after preprocesse: {preprocessed.shape}")
        
        # 推理
        inference_start = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: preprocessed})
        inference_time = (time.perf_counter() - inference_start) * 1000
        
        # 适配器处理（处理YOLO-World等特殊格式）
        postprocess_start = time.perf_counter()
        outputs = self.adapter.process_outputs(outputs, original_shape)
        
        # 后处理
        detections = postprocess_detections(
            outputs=outputs[0] if isinstance(outputs, list) else outputs,
            original_shape=original_shape,
            input_shape=self.input_size,
            scale=scale,
            pad=pad,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            labels=self.labels,
        )

        postprocess_time = (time.perf_counter() - postprocess_start) * 1000
        total_time = (time.perf_counter() - start_time) * 1000

        # 累加统计数据
        self.frame_count += 1
        self.stats["preprocess"] += preprocess_time
        self.stats["inference"] += inference_time
        self.stats["postprocess"] += postprocess_time
        self.stats["total"] += total_time

        # 每 50 次打印一次平均报表
        if self.frame_count % 50 == 0:
            avg = {k: v / 50 for k, v in self.stats.items()}
            logger.info(
                f"\n--- 性能报表 (第 {self.frame_count} 帧) ---\n"
                f"预处理耗时: {avg['preprocess']:.2f} ms\n"
                f"纯推理耗时: {avg['inference']:.2f} ms\n"
                f"后处理耗时: {avg['postprocess']:.2f} ms\n"
                f"---------------------------\n"
                f"单帧处理总耗时: {avg['total']:.2f} ms (约 {1000 / avg['total']:.1f} FPS)\n"
            )
            # 重置统计
            self.stats = {k: 0 for k in self.stats}
        
        return detections
    
    def infer_batch(self, frames: List[VideoFrame]) -> List[List[Det]]:
        """
        批量推理多帧
        
        Args:
            frames: 视频帧列表
            
        Returns:
            每帧的检测结果列表
        """
        if len(frames) == 0:
            return []
        
        # 批量预处理
        preprocessed_batch = []
        original_shapes = []
        scales = []
        pads = []

        print("----------调用infer_batch---------")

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
        
        # 合并batch维度
        # preprocessed_batch中每个元素是 (1, 3, H, W)
        # 需要合并成 (batch_size, 3, H, W)
        # 注意：preprocess_frame返回的是 (1, 3, H, W)，需要去掉第一个维度
        batch_list = [p[0] for p in preprocessed_batch]  # 每个是 (3, H, W)
        batch_array = np.stack(batch_list, axis=0)  # (batch_size, 3, H, W)
        # ONNX模型期望输入是 (batch, channels, height, width)
        
        # 批量推理
        outputs = self.session.run(None, {self.input_name: batch_array})
        
        # 处理每帧的输出
        batch_results = []
        for i, (original_shape, scale, pad) in enumerate(zip(original_shapes, scales, pads)):
            # 提取当前帧的输出
            if isinstance(outputs, list):
                frame_output = outputs[0][i] if len(outputs[0].shape) > 1 else outputs[0]
            else:
                frame_output = outputs[i] if len(outputs.shape) > 1 else outputs
            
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
                labels=self.labels,
            )
            batch_results.append(detections)
        
        return batch_results
    
    def warmup(self, iterations: int = 1) -> None:
        """
        模型预热：使用dummy输入运行推理，预热模型
        
        Args:
            iterations: 预热迭代次数
        """
        import time
        logger.info(f"Warming up ONNX model ({iterations} iterations)...")
        start_time = time.time()
        
        # 生成dummy输入 (1, 3, H, W)
        dummy_input = np.zeros((1, 3, self.input_size[0], self.input_size[1]), dtype=np.float32)
        
        for i in range(iterations):
            try:
                # 运行推理
                _ = self.session.run(None, {self.input_name: dummy_input})
            except Exception as e:
                logger.warning(f"Warmup iteration {i+1} failed: {e}")
        
        elapsed = time.time() - start_time
        logger.info(f"Model warmup completed in {elapsed:.2f}s")