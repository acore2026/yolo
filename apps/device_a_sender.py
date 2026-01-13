# apps/device_a_sender.py
import argparse
import asyncio
import logging
import time
import uuid
from collections import deque
from core.logging.setup import setup_logger
from core.logging.tracing import bind_logger, bind_session
from core.runtime.lifecycle import Lifecycle

def now_ms() -> int:
    return int(time.time() * 1000)

class SlidingWindow:
    def __init__(self, maxlen: int = 200):
        self.buf = deque(maxlen=maxlen)

    def add(self, v: float):
        self.buf.append(float(v))

    def p50(self) -> float:
        return self._percentile(50)

    def p95(self) -> float:
        return self._percentile(95)

    def _percentile(self, p: int) -> float:
        if not self.buf:
            return 0.0
        arr = sorted(self.buf)
        k = int((p / 100.0) * (len(arr) - 1))
        return arr[k]

async def meta_tx_loop(logger: logging.Logger, session_id: str, pts_rate_hz: float = 10.0):
    pts = 0
    period = 1.0 / max(1e-6, pts_rate_hz)
    while True:
        pts += 1
        ts = now_ms()
        # In real M0: send over DataChannel
        logger.debug(f"meta_tx pts={pts} ts_sender_ms={ts}")
        await asyncio.sleep(period)

async def det_rx_loop(logger: logging.Logger, session_id: str, win: SlidingWindow):
    """
    Placeholder for receiving det payload.
    Real M0: dc.on('message') receive DetResult and compute e2e_ms.
    """
    pts = 0
    while True:
        await asyncio.sleep(0.12)
        pts += 1
        # simulate loopback: sender ts is a bit earlier
        ts_sender_ms = now_ms() - 80
        e2e = now_ms() - ts_sender_ms
        win.add(e2e)
        logger.debug(f"det_rx pts={pts} ts_sender_ms={ts_sender_ms} e2e_ms={e2e}")

async def reporter_loop(logger: logging.Logger, win: SlidingWindow):
    while True:
        await asyncio.sleep(2.0)
        logger.info(f"e2e_ms_p50={win.p50():.1f} e2e_ms_p95={win.p95():.1f} samples={len(win.buf)}")

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_level", default="DEBUG", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--session_id", default="")
    args = parser.parse_args()

    session_id = args.session_id or uuid.uuid4().hex[:8]
    logger = setup_logger("device_a", component="device_a", level=getattr(logging, args.log_level))
    bind_session(logger, session_id)

    lc = Lifecycle(logger=logger)
    win = SlidingWindow(maxlen=300)

    with bind_logger(logger, session_id=session_id, task="bootstrap"):
        logger.info("device_a sender boot")

    lc.create_task(meta_tx_loop(logger, session_id, pts_rate_hz=10.0), name="a.meta_tx_loop")
    lc.create_task(det_rx_loop(logger, session_id, win), name="a.det_rx_loop")
    lc.create_task(reporter_loop(logger, win), name="a.reporter_loop")

    try:
        while True:
            await asyncio.sleep(3600)
    except KeyboardInterrupt:
        with bind_logger(logger, session_id=session_id, task="shutdown"):
            logger.info("keyboard interrupt, shutting down")
        await lc.shutdown(timeout_s=3.0)

if __name__ == "__main__":
    asyncio.run(main())
