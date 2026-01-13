# core/proto/messages.py
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Literal, Optional

ProtoType = Literal["frame_meta", "det_result", "heartbeat"]

@dataclass
class FrameMeta:
    v: int
    type: Literal["frame_meta"]
    session_id: str
    pts: int
    ts_sender_ms: int

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "FrameMeta":
        if d.get("v") != 1 or d.get("type") != "frame_meta":
            raise ValueError(f"invalid frame_meta header: v={d.get('v')} type={d.get('type')}")
        return FrameMeta(
            v=1,
            type="frame_meta",
            session_id=str(d["session_id"]),
            pts=int(d["pts"]),
            ts_sender_ms=int(d["ts_sender_ms"]),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DetResult:
    v: int
    type: Literal["det_result"]
    session_id: str
    pts: int
    ts_sender_ms: int
    ts_infer_ms: int
    infer_ms: int
    dets: List[Any]
    note: Optional[str] = None

    @staticmethod
    def loopback(session_id: str, pts: int, ts_sender_ms: int, ts_infer_ms: int) -> "DetResult":
        return DetResult(
            v=1,
            type="det_result",
            session_id=session_id,
            pts=pts,
            ts_sender_ms=ts_sender_ms,
            ts_infer_ms=ts_infer_ms,
            infer_ms=0,
            dets=[],
            note="loopback",
        )

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "DetResult":
        if d.get("v") != 1 or d.get("type") != "det_result":
            raise ValueError(f"invalid det_result header: v={d.get('v')} type={d.get('type')}")
        return DetResult(
            v=1,
            type="det_result",
            session_id=str(d["session_id"]),
            pts=int(d["pts"]),
            ts_sender_ms=int(d["ts_sender_ms"]),
            ts_infer_ms=int(d["ts_infer_ms"]),
            infer_ms=int(d.get("infer_ms", 0)),
            dets=list(d.get("dets", [])),
            note=d.get("note"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
