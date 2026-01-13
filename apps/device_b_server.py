# apps/device_b_server.py
from __future__ import annotations
import argparse
import logging
import uuid

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from core.logging.setup import setup_logger
from core.logging.tracing import bind_session, bind_logger
from core.runtime.lifecycle import Lifecycle
from core.webrtc.peer_b import PeerB

app = FastAPI()
STATE = {
    "peer": None,      # type: ignore
    "lc": None,        # type: ignore
    "logger": None,    # type: ignore
    "max_infer_fps": 10.0,   # NEW
    "burst": 1.0
}

class OfferReq(BaseModel):
    session_id: str
    sdp: str
    type: str

class AnswerResp(BaseModel):
    sdp: str
    type: str

@app.post("/offer", response_model=AnswerResp)
async def offer(req: OfferReq):
    logger = STATE["logger"]
    lc: Lifecycle = STATE["lc"]
    max_infer_fps = STATE["max_infer_fps"]

    session_id = req.session_id or uuid.uuid4().hex[:8]
    bind_session(logger, session_id)

    with bind_logger(logger, session_id=session_id, task="http.offer"):
        logger.info(f"offer received, max_infer_fps={max_infer_fps}")

    peer = PeerB(session_id=session_id, logger=logger, lifecycle=lc, max_infer_fps=max_infer_fps)
    STATE["peer"] = peer

    ans = await peer.accept_offer(req.sdp, req.type)
    return AnswerResp(sdp=ans.sdp, type=ans.type)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max_infer_fps", type=int, default=10)
    parser.add_argument("--burst", type=int, default=10)
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logger = setup_logger("device_b", component="device_b", level=getattr(logging, args.log_level))
    lc = Lifecycle(logger=logger)

    STATE["logger"] = logger
    STATE["lc"] = lc
    STATE["max_infer_fps"] = args.max_infer_fps
    STATE["burst"] = args.burst

    with bind_logger(logger, session_id="-", task="bootstrap"):
        logger.info(f"device_b signaling server starting at http://{args.host}:{args.port}/offer")

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")

if __name__ == "__main__":
    main()
