# core/health/check.py
"""
健康检查工具
Health check utilities
"""
from __future__ import annotations
import logging
from typing import Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


def check_model_file(model_path: str) -> tuple[bool, str]:
    """
    检查模型文件是否存在
    
    Returns:
        (is_valid, error_message)
    """
    path = Path(model_path)
    if not path.exists():
        return False, f"Model file not found: {model_path}"
    if not path.is_file():
        return False, f"Model path is not a file: {model_path}"
    return True, ""


def check_inference_backend(backend: str, device: str = "cpu") -> tuple[bool, str]:
    """
    检查推理后端是否可用
    
    Returns:
        (is_available, error_message)
    """
    if backend == "onnx":
        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
            if device == "cuda" and "CUDAExecutionProvider" not in providers:
                return False, "CUDA execution provider not available for ONNX Runtime"
            return True, ""
        except ImportError:
            return False, "onnxruntime not installed"
    
    elif backend == "tensorrt":
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            return True, ""
        except ImportError as e:
            return False, f"TensorRT dependencies not installed: {e}"
    
    elif backend in ("pytorch", "ultralytics"):
        try:
            from ultralytics import YOLO
            if device == "cuda":
                try:
                    import torch
                    if not torch.cuda.is_available():
                        return False, "CUDA not available for PyTorch"
                except ImportError:
                    return False, "PyTorch not installed (required for CUDA)"
            return True, ""
        except ImportError as e:
            return False, f"Ultralytics not installed: {e}"
    
    return False, f"Unknown backend: {backend}"


def check_video_file(video_path: str) -> tuple[bool, str]:
    """
    检查视频文件是否存在
    
    Returns:
        (is_valid, error_message)
    """
    path = Path(video_path)
    if not path.exists():
        return False, f"Video file not found: {video_path}"
    if not path.is_file():
        return False, f"Video path is not a file: {video_path}"
    
    # 尝试检查是否是有效的视频文件
    try:
        import av
        container = av.open(str(path))
        if len(container.streams.video) == 0:
            return False, f"No video stream found in: {video_path}"
        container.close()
        return True, ""
    except Exception as e:
        return False, f"Failed to open video file: {e}"


def validate_config(config: Dict[str, Any]) -> tuple[bool, list[str]]:
    """
    验证配置文件的完整性和有效性
    
    Returns:
        (is_valid, error_messages)
    """
    errors = []
    
    # 检查设备类型
    device_type = config.get("device", {}).get("type")
    if device_type not in ("sender", "server"):
        errors.append(f"Invalid device type: {device_type}")
    
    # 如果是服务器，检查推理配置
    if device_type == "server":
        backend = config.get("inference", {}).get("backend")
        device = config.get("inference", {}).get("device", "cpu")
        model_path = config.get("inference", {}).get("model_path")
        
        if not model_path:
            errors.append("Model path not specified in inference config")
        else:
            is_valid, msg = check_model_file(model_path)
            if not is_valid:
                errors.append(msg)
        
        if backend:
            is_available, msg = check_inference_backend(backend, device)
            if not is_available:
                errors.append(msg)
    
    # 如果是发送端，检查视频文件
    if device_type == "sender":
        video_path = config.get("video", {}).get("input_path")
        if video_path:
            is_valid, msg = check_video_file(video_path)
            if not is_valid:
                errors.append(msg)
    
    return len(errors) == 0, errors