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
import threading
import queue
import cv2

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config.loader import load_config
from core.logging.setup import setup_logger, configure_root_logger
from core.webrtc.peer_a import PeerA


def setup_custom_logger():
    logging.basicConfig(level=logging.INFO)
    return logging.getLogger("PeerA")


async def main_async_wrapper(peer, logger):
    try:
        await peer.connect()
        while peer._running:
            await asyncio.sleep(0.5)
    except Exception as e:
        logger.exception(f"异步任务异常: {e}")
    finally:
        await peer.close()
        await asyncio.sleep(0.5)
        logger.info("[END] 异步连接已关闭")
        peer._running = False


def main():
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
    realtime_display = config.get("annotation.realtime_display", "false")
    init_prompts = config.get("video.init_prompts", "")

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
    logger.info(f"  初始化检测类别: {init_prompts}")
    logger.info(f"  输出视频: {output_path}")
    logger.info(f"  实时显示: {realtime_display}")
    logger.info(f"  目标帧率: {target_fps} fps")
    logger.info("=" * 60)

    display_queue = queue.Queue(maxsize=1)
    exit_event = threading.Event()
    shared_context = {"peer": None}
    win_name = "Annotated Frame"

    # 2. 定义异步运行环境
    def run_async_logic():
        # 为子线程创建新的事件循环
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        # 创建PeerA
        peer = PeerA(
            session_id=session_id,
            logger=logger,
            signaling_url=signaling_url,
            video_path=video_path,
            init_prompts=init_prompts,
            output_path=output_path,
            target_fps=target_fps,
            ice_servers=ice_servers,
            realtime_display=realtime_display,
            display_queue=display_queue,
        )
        shared_context["peer"] = peer
        peer._running = True

        try:
            # 这里的 main_async_wrapper 是你之前的异步包装函数
            loop.run_until_complete(main_async_wrapper(peer, logger))
        finally:
            peer._running = False
            exit_event.set()
            loop.close()

    # 3. 启动异步子线程
    async_thread = threading.Thread(target=run_async_logic, daemon=True)
    async_thread.start()

    # 4. 主线程唯一的显示循环
    if realtime_display:
        logger.info("[UI] 显示循环已启动")
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1000, 1200)
        try:
            while not exit_event.is_set():
                try:
                    # 获取帧并显示
                    img = display_queue.get(timeout=0.1)
                    cv2.imshow(win_name, img)
                    # waitKey 必须且只能在主线程运行
                    if cv2.waitKey(1) == 27:  # ESC
                        if shared_context["peer"]:
                            shared_context["peer"]._running = False
                        exit_event.set()
                        break
                except queue.Empty:
                    if not async_thread.is_alive():
                        break
                    cv2.waitKey(1)
        finally:
            cv2.destroyAllWindows()  # 只有开启了才需要销毁
    else:
        logger.info("[UI] 实时显示已禁用，仅后台处理数据...")
        while not exit_event.is_set():
            if not async_thread.is_alive():
                break
            exit_event.wait(timeout=1.0)  # 释放 CPU

    # 5. 统一收尾
    logger.info("[MAIN] 正在清理资源...")
    exit_event.set()
    async_thread.join(timeout=3.0)
    logger.info("[EXIT] 程序完全退出")


if __name__ == "__main__":
    main()
