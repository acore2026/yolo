# inference/trt/detector.py
"""
TensorRT推理后端
TensorRT inference backend
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from av import VideoFrame

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError:
    trt = None
    cuda = None

from inference.common.types import Det, Shape
from inference.common.preprocess import preprocess_frame
from inference.common.postprocess import postprocess_detections
from inference.models.adapters import YOLOAdapter


logger = logging.getLogger(__name__)


class TensorRTDetector:
    """TensorRT检测器"""
    
    def __init__(
        self,
        engine_path: str,
        input_size: Tuple[int, int] = (640, 640),
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        text_prompts: Optional[List[str]] = None,
        labels: Optional[List[str]] = None,
    ):
        """
        初始化TensorRT检测器
        
        Args:
            engine_path: TensorRT引擎文件路径
            input_size: 输入尺寸 (width, height)
            conf_threshold: 置信度阈值
            iou_threshold: NMS IoU阈值
            text_prompts: YOLO-World文本提示（如果模型支持）
            labels: 类别标签列表
        """
        if trt is None:
            raise ImportError("TensorRT not installed. Install TensorRT and pycuda.")
        
        self.engine_path = Path(engine_path)
        if not self.engine_path.exists():
            raise FileNotFoundError(f"Engine file not found: {engine_path}")
        
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.text_prompts = text_prompts or []
        self.labels = labels or []
        
        # 加载TensorRT引擎
        logger.info(f"Loading TensorRT engine: {engine_path}")
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        
        with open(self.engine_path, 'rb') as f:
            engine_data = f.read()
        
        self.engine = self.runtime.deserialize_cuda_engine(engine_data)
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine")
        
        self.context = self.engine.create_execution_context()
        
        # 分配GPU内存
        self.inputs, self.outputs, self.bindings, self.stream = self._allocate_buffers()
        
        # 创建适配器
        self.adapter = YOLOAdapter(
            model_type="yolo_world",
            text_prompts=self.text_prompts,
        )
        
        logger.info(f"TensorRT detector initialized: input_size={input_size}")
    
    def _allocate_buffers(self):
        """分配GPU内存缓冲区"""
        inputs = []
        outputs = []
        bindings = []
        stream = cuda.Stream()
        
        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding)) * self.engine.max_batch_size
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            
            # 分配主机和设备内存
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            bindings.append(int(device_mem))
            
            if self.engine.binding_is_input(binding):
                inputs.append({'host': host_mem, 'device': device_mem})
            else:
                outputs.append({'host': host_mem, 'device': device_mem})
        
        return inputs, outputs, bindings, stream
    
    def infer(self, frame: VideoFrame) -> List[Det]:
        """
        对单帧进行推理
        
        Args:
            frame: 视频帧
            
        Returns:
            检测结果列表
        """
        # 预处理
        original_shape = Shape(width=frame.width, height=frame.height)
        preprocessed, scale, pad = preprocess_frame(
            frame,
            input_size=self.input_size,
            normalize=True,
        )
        
        # 优化：直接使用preprocessed的ravel视图，避免不必要的复制
        # 复制输入数据到GPU（使用contiguous确保内存连续）
        preprocessed_flat = np.ascontiguousarray(preprocessed.ravel(), dtype=np.float32)
        np.copyto(self.inputs[0]['host'], preprocessed_flat)
        
        # 异步推理
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        
        # 复制输出数据回CPU（异步）
        outputs = []
        for output in self.outputs:
            cuda.memcpy_dtoh_async(output['host'], output['device'], self.stream)
            outputs.append(output['host'])
        
        self.stream.synchronize()
        
        # 优化：预先计算输出形状，避免重复遍历
        # 重塑输出形状（在初始化时缓存，避免每次计算）
        if not hasattr(self, '_output_shapes'):
            self._output_shapes = []
            for i, binding in enumerate(self.engine):
                if not self.engine.binding_is_input(binding):
                    shape = tuple(self.context.get_binding_shape(i))
                    self._output_shapes.append(shape)
        
        # 重塑输出数组
        reshaped_outputs = []
        for i, output in enumerate(outputs):
            if i < len(self._output_shapes):
                reshaped_outputs.append(output.reshape(self._output_shapes[i]))
        
        # 适配器处理
        outputs = self.adapter.process_outputs(reshaped_outputs, original_shape)
        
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
        
        return detections
    
    def infer_batch(self, frames: List[VideoFrame]) -> List[List[Det]]:
        """
        批量推理多帧
        
        注意：TensorRT的batch推理需要模型支持动态batch或固定batch
        这里实现一个简化版本，逐个处理但复用GPU内存
        
        Args:
            frames: 视频帧列表
            
        Returns:
            每帧的检测结果列表
        """
        if len(frames) == 0:
            return []
        
        # TensorRT的batch推理比较复杂，这里使用逐个处理的方式
        # 但保持接口一致性，便于未来优化
        batch_results = []
        for frame in frames:
            detections = self.infer(frame)
            batch_results.append(detections)
        
        return batch_results
    
    def warmup(self, iterations: int = 1) -> None:
        """
        模型预热：使用dummy输入运行推理，预热TensorRT引擎
        
        Args:
            iterations: 预热迭代次数
        """
        import time
        logger.info(f"Warming up TensorRT engine ({iterations} iterations)...")
        start_time = time.time()
        
        # 生成dummy输入 (1, 3, H, W)
        dummy_input = np.zeros((1, 3, self.input_size[1], self.input_size[0]), dtype=np.float32)
        dummy_input_flat = np.ascontiguousarray(dummy_input.ravel(), dtype=np.float32)
        
        for i in range(iterations):
            try:
                # 复制输入到GPU
                np.copyto(self.inputs[0]['host'], dummy_input_flat)
                cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)
                
                # 执行推理
                self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
                
                # 同步
                self.stream.synchronize()
            except Exception as e:
                logger.warning(f"Warmup iteration {i+1} failed: {e}")
        
        elapsed = time.time() - start_time
        logger.info(f"TensorRT engine warmup completed in {elapsed:.2f}s")