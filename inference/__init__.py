# inference/__init__.py
"""推理模块"""
from inference.common.types import Det, ModelIO, Shape
from inference.common.preprocess import preprocess_frame
from inference.common.postprocess import postprocess_detections

__all__ = [
    'Det',
    'ModelIO',
    'Shape',
    'preprocess_frame',
    'postprocess_detections',
]