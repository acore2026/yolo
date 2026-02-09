# apps/device_b_server.py
"""
设备B服务端启动脚本

功能：
1. 启动信令服务器，接收WebRTC连接
2. 接收视频帧，使用ONNX模型推理
3. 将检测结果发送回Sender
"""

from __future__ import annotations
import argparse
import logging
import uuid
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

from core.config.loader import load_config
from core.logging.setup import setup_logger, configure_root_logger
from core.webrtc.peer_b import PeerB

app = FastAPI()

# 全局状态
STATE = {
    "logger": None,
    "config": None,
    "detector": None,
    "peers": {},  # session_id -> peer
}


class OfferRequest(BaseModel):
    session_id: str
    init_prompts: Optional[str] = None
    sdp: str
    type: str


class AnswerResponse(BaseModel):
    sdp: str
    type: str


def create_detector(config, logger):
    """根据配置创建ONNX推理后端"""
    backend = config.get("inference.backend", "onnx")
    device = config.get("inference.device", "cpu")
    model_path = config.get("inference.model_path")
    # 使用resize.target_size作为模型输入尺寸
    resize_config = config.get("inference.resize", {})
    input_size = tuple(resize_config.get("target_size", [640, 640]))
    conf_threshold = config.get("inference.confidence_threshold", 0.5)
    iou_threshold = config.get("inference.iou_threshold", 0.45)
    text_prompts = config.get("inference.text_prompts", [])
    
    if not model_path:
        logger.warning("[DETECTOR] 未指定模型路径，推理功能禁用")
        return None
    
    try:
        if backend == "onnx":
            from inference.onnx.detector import ONNXDetector
            detector = ONNXDetector(
                model_path=model_path,
                device=device,
                input_size=input_size,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                text_prompts=text_prompts,
                labels=text_prompts,
            )
            logger.info(f"[DETECTOR] ONNX检测器创建成功 | model={model_path} | device={device}")
        
        elif backend == "pytorch":
            from inference.pytorch.detector import PyTorchDetector
            detector = PyTorchDetector(
                model_path=model_path,
                device=device,
                input_size=input_size,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                text_prompts=text_prompts,
                labels=text_prompts,
            )
            logger.info(f"[DETECTOR] PyTorch检测器创建成功 | model={model_path} | device={device}")

        elif backend == "tensorrt":
            from inference.trt.detector import TensorRTDetector
            detector = TensorRTDetector(
                engine_path=model_path,
                input_size=input_size,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                text_prompts=text_prompts,
                labels=text_prompts,
            )
            logger.info(f"[DETECTOR] TensorRT检测器创建成功 | model={model_path}")
        
        else:
            logger.warning(f"[DETECTOR] 未知后端: {backend}，推理功能禁用")
            return None
        
        # 模型预热
        warmup_enabled = config.get("inference.warmup.enabled", True)
        if detector is not None and warmup_enabled:
            try:
                if hasattr(detector, 'warmup'):
                    detector.warmup(iterations=1)
                    logger.info("[DETECTOR] 模型预热完成")
            except Exception as e:
                logger.warning(f"[DETECTOR] 模型预热失败（非致命）: {e}")
        
        return detector
    
    except Exception as e:
        logger.exception(f"[DETECTOR] 创建检测器失败: {e}")
        return None


@app.post("/offer", response_model=AnswerResponse)
async def handle_offer(req: OfferRequest):
    """处理WebRTC offer请求"""
    import time
    start_time = time.time()

    logger = STATE["logger"]
    config = STATE["config"]
    detector = STATE["detector"]

    session_id = req.session_id or uuid.uuid4().hex[:8]
    init_prompts = req.init_prompts
    max_queue_size = config.get("performance.buffer_size", 1000)
    
    # Batch inference配置
    batch_config = config.get("inference.batch", {})
    enable_batch = batch_config.get("enabled", False)
    max_infer_fps = config.get("webrtc.max_infer_fps", 8.0)
    burst = config.get("webrtc.burst", 1.0)
    ice_servers = config.get("webrtc.ice_servers", [])

    # Resize配置（resize是必选的）
    resize_config = config.get("inference.resize", {})
    resize_target_size = tuple(resize_config.get("target_size", [640, 640]))
    resize_keep_aspect_ratio = resize_config.get("keep_aspect_ratio", True)
    
    logger.info(f"[OFFER] 收到连接请求 | session={session_id}")
    # 初始更新检测类别
    if init_prompts:
        logger.info(f"[OFFER] 初始检测类别: {init_prompts}")
        init_prompts = [p.strip() for p in init_prompts.split(",") if p.strip()]
        detector.update_text_prompts(init_prompts)

    # 创建PeerB
    peer = PeerB(
        session_id=session_id,
        logger=logger,
        detector=detector,
        max_queue_size=max_queue_size,
        max_infer_fps=max_infer_fps,
        burst=burst,
        enable_batch=enable_batch,
        batch_threshold=batch_config.get("threshold", 3),
        max_batch_size=batch_config.get("max_batch_size", 8),
        min_batch_size=batch_config.get("min_batch_size", 2),
        single_threshold=batch_config.get("single_threshold", 1),
        batch_timeout_ms=batch_config.get("batch_timeout_ms", 50),
        drop_ratio_threshold=batch_config.get("drop_ratio_threshold", 0.1),
        infer_ms_threshold=batch_config.get("infer_ms_threshold", 200),
        resize_target_size=resize_target_size,
        resize_keep_aspect_ratio=resize_keep_aspect_ratio,
        ice_servers=ice_servers,
    )
    
    # 保存到状态
    STATE["peers"][session_id] = peer
    
    # 处理offer并返回answer
    answer = await peer.accept_offer(req.sdp, req.type)

    end_time = time.time()
    logger.info(f"[SIGNALING] offer处理完成，耗时: {end_time - start_time:.2f}s")

    return AnswerResponse(sdp=answer.sdp, type=answer.type)


def main():
    parser = argparse.ArgumentParser(description="WebRTC视频接收服务端")
    parser.add_argument("--config", default="configs/b_infer_cpu.yaml", help="配置文件路径")
    parser.add_argument("--host", help="服务器主机地址")
    parser.add_argument("--port", type=int, help="服务器端口")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)
    STATE["config"] = config
    
    # 获取配置值
    host = args.host or config.get("server.host", "0.0.0.0")
    port = args.port or config.get("server.port", 8000)
    log_level = config.get("logging.level", "INFO")
    log_file_path = config.get("logging.file_path", "")
    
    # 配置日志
    configure_root_logger(
        level=getattr(logging, log_level),
        file_path=log_file_path if log_file_path else None,
        use_color=True,
    )
    
    logger = setup_logger(
        "server",
        component="device_b",
        level=getattr(logging, log_level),
        file_path=log_file_path if log_file_path else None,
    )
    STATE["logger"] = logger
    
    # 创建检测器
    detector = create_detector(config, logger)
    STATE["detector"] = detector
    
    logger.info("=" * 60)
    logger.info(f"[START] 服务端启动 | http://{host}:{port}/offer")
    logger.info(f"  推理后端: {config.get('inference.backend', 'onnx')}")
    logger.info(f"  推理设备: {config.get('inference.device', 'cpu')}")
    logger.info(f"  模型路径: {config.get('inference.model_path', 'N/A')}")
    logger.info("=" * 60)
    
    # 启动服务器
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
