# apps/device_a_sender.py
"""
设备A发送端启动脚本

功能：
1. 读取视频文件，通过WebRTC发送给Server
2. 接收检测结果，实时绘制到视频上
3. 输出带注释的视频文件
"""

from __future__ import annotations
import argparse
import asyncio
import logging
import uuid
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config.loader import load_config
from core.logging.setup import setup_logger, configure_root_logger
from core.webrtc.peer_a import PeerA


async def main_async():
    parser = argparse.ArgumentParser(description="WebRTC视频发送端")
    parser.add_argument("--config", default="configs/a_sender_file.yaml", help="配置文件路径")
    parser.add_argument("--signaling_url", help="信令服务器URL")
    parser.add_argument("--video", help="视频文件路径")
    parser.add_argument("--output", help="输出视频路径")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)
    
    # 获取配置值
    session_id = config.get("device.session_id") or uuid.uuid4().hex[:8]
    signaling_url = args.signaling_url or config.get("webrtc.signaling_url", "http://localhost:8000/offer")
    ice_servers = config.get("webrtc.ice_servers", [])
    video_path = args.video or config.get("video.input_path", "assets/video/video.mp4")
    output_path = args.output or config.get("annotation.annotated_output_path", "assets/output/annotated.mp4")
    log_level = config.get("logging.level", "INFO")
    log_file_path = config.get("logging.file_path", "")
    
    # 发送帧率控制（降低以避免VP8 CPU编码丢帧）
    target_fps = config.get("performance.target_fps", config.get("video.target_fps", 4.0))
    
    # 配置日志
    configure_root_logger(
        level=getattr(logging, log_level),
        file_path=log_file_path if log_file_path else None,
        use_color=True,
    )
    
    logger = setup_logger(
        "sender",
        component="device_a",
        level=getattr(logging, log_level),
        file_path=log_file_path if log_file_path else None,
    )

    logger.info("=" * 60)
    logger.info(f"[START] 发送端启动 | session={session_id}")
    logger.info(f"  信令服务器: {signaling_url}")
    logger.info(f"  输入视频: {video_path}")
    logger.info(f"  输出视频: {output_path}")
    logger.info(f"  目标帧率: {target_fps} fps")
    logger.info("=" * 60)

    # 创建PeerA
    peer = PeerA(
        session_id=session_id,
        logger=logger,
        signaling_url=signaling_url,
        video_path=video_path,
        output_path=output_path,
        target_fps=target_fps,
        ice_servers=ice_servers,
    )
    
    try:
        # 建立连接
        await peer.connect()
        
        # 等待处理完成
        while peer._running:
            await asyncio.sleep(1.0)
    
    except KeyboardInterrupt:
        logger.info("[STOP] 用户中断")
    
    except Exception as e:
        logger.exception(f"[ERROR] 发生异常: {e}")
    
    finally:
        await peer.close()
        logger.info("[END] 发送端已关闭")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
