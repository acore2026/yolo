# core/config/schema.py
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, ConfigDict, field_validator


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json: bool = False


class AVideoConfig(BaseModel):
    """
    A 端发送侧：视频源与发送策略
    """
    model_config = ConfigDict(extra="forbid")

    video_path: str = Field(..., description="input video file path")
    loop: bool = True
    send_fps: float = Field(0.0, description="0 means native fps; otherwise cap")
    meta_every_n: int = Field(1, ge=1)
    bitrate_kbps: int = Field(0, ge=0, description="0 means default/auto")
    no_det_timeout_s: float = Field(10.0, gt=0, description="A watchdog: auto shutdown if no det_result")


class BInferConfig(BaseModel):
    """
    B 端推理侧：调度与推理 profile（M2 可先空着 providers/model）
    """
    model_config = ConfigDict(extra="forbid")

    max_infer_fps: float = Field(10.0, ge=0, description="0 means no throttle")
    burst: float = Field(1.0, gt=0, description="token bucket capacity")
    report_every_s: float = Field(2.0, gt=0)

    # M2 相关（你可以先留着，后续接入 TRT/ORT）
    backend: Literal["mock", "onnx", "tensorrt"] = "mock"
    model_path: Optional[str] = None

    conf_thres: float = Field(0.25, ge=0, le=1)
    iou_thres: float = Field(0.45, ge=0, le=1)
    input_size: int = Field(640, gt=0)

    # 允许为空：你要求 labels_path 可空
    labels_path: Optional[str] = None

    @field_validator("model_path")
    @classmethod
    def validate_model_path(cls, v, info):
        backend = info.data.get("backend", "mock")
        if backend in ("onnx", "tensorrt") and not v:
            raise ValueError("model_path is required when backend is onnx/tensorrt")
        return v


class AppConfigA(BaseModel):
    """
    A 端入口配置：signaling + logging + video
    """
    model_config = ConfigDict(extra="forbid")

    signaling_url: str
    session_id: Optional[str] = None
    logging: LoggingConfig = LoggingConfig()
    video: AVideoConfig


class AppConfigB(BaseModel):
    """
    B 端入口配置：server + logging + infer
    """
    model_config = ConfigDict(extra="forbid")

    host: str = "0.0.0.0"
    port: int = Field(8000, ge=1, le=65535)
    logging: LoggingConfig = LoggingConfig()
    infer: BInferConfig = BInferConfig()
