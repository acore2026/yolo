# apps/device_b_server.py
import argparse
import asyncio
import logging
import uuid
from core.logging.setup import setup_logger
from core.logging.tracing import bind_logger, bind_session
from core.runtime.lifecycle import Lifecycle

async def recv_stats_loop(logger: logging.Logger):
    """
    Placeholder for M0: on_track() created task.
    Replace this with real recv_fps/last_shape stats in peer_b.
    """
    i = 0
    while True:
        await asyncio.sleep(1.0)
        i += 1
        logger.debug(f"recv_fps=9.02 last_shape=1356x754 tick={i}")

async def meta_rx_loop(logger: logging.Logger):
    """
    Placeholder for M0: on_datachannel message loop.
    Replace with real dc.on('message') handler and mapping pts->ts_sender_ms.
    """
    pts = 0
    while True:
        await asyncio.sleep(0.5)
        pts += 1
        logger.debug(f"meta_rx pts={pts} ts_sender_ms=<mock>")

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_level", default="DEBUG", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--session_id", default="", help="optional fixed session id for debugging")
    args = parser.parse_args()

    session_id = args.session_id or uuid.uuid4().hex[:8]
    logger = setup_logger("device_b", component="device_b", level=getattr(logging, args.log_level))
    bind_session(logger, session_id)

    lc = Lifecycle(logger=logger)

    with bind_logger(logger, session_id=session_id, task="bootstrap"):
        logger.info("device_b server boot")

    # M0 placeholders: simulate two key loops
    lc.create_task(recv_stats_loop(logger), name="b.recv_stats_loop")
    lc.create_task(meta_rx_loop(logger), name="b.meta_rx_loop")

    # Simulate a crash to verify exception visibility (optional).
    # Comment out after you confirm logging works.
    async def crash_once():
        await asyncio.sleep(3.0)
        raise RuntimeError("intentional crash to validate lifecycle exception logging")
    lc.create_task(crash_once(), name="b.crash_once")

    try:
        while True:
            await asyncio.sleep(3600)
    except KeyboardInterrupt:
        with bind_logger(logger, session_id=session_id, task="shutdown"):
            logger.info("keyboard interrupt, shutting down")
        await lc.shutdown(timeout_s=3.0)

if __name__ == "__main__":
    asyncio.run(main())
