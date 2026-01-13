# apps/device_a_sender.py
from __future__ import annotations
import argparse
import asyncio
import logging
import uuid

from core.logging.setup import setup_logger
from core.logging.tracing import bind_session, bind_logger
from core.runtime.lifecycle import Lifecycle
from core.webrtc.peer_a import PeerA

async def main_async():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signaling_url", required=True, help="e.g. http://<B_IP>:8000/offer")
    parser.add_argument("--video", required=True, help="path to local video file")
    parser.add_argument("--meta_every_n", type=int, default=1, help="send frame_meta every N frames")
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--session_id", default="", help="optional fixed session id")
    args = parser.parse_args()

    session_id = args.session_id or uuid.uuid4().hex[:8]
    logger = setup_logger("device_a", component="device_a", level=getattr(logging, args.log_level))
    bind_session(logger, session_id)

    lc = Lifecycle(logger=logger)

    with bind_logger(logger, session_id=session_id, task="bootstrap"):
        logger.info(f"device_a starting session={session_id}")

    peer = PeerA(
        session_id=session_id,
        logger=logger,
        lifecycle=lc,
        signaling_url=args.signaling_url,
        video_path=args.video,
        meta_every_n=args.meta_every_n,
    )

    await peer.connect()

    try:
        while True:
            await asyncio.sleep(3600)
    except KeyboardInterrupt:
        with bind_logger(logger, session_id=session_id, task="shutdown"):
            logger.info("keyboard interrupt, shutting down")
        await peer.close()
        await lc.shutdown(timeout_s=3.0)

def main():
    asyncio.run(main_async())

if __name__ == "__main__":
    main()
