# core/proto/codec.py
import json
from typing import Any, Dict

def dumps(msg: Dict[str, Any]) -> str:
    # 统一压缩输出，便于 DC 传输
    return json.dumps(msg, separators=(",", ":"), ensure_ascii=False)

def loads(s: str) -> Dict[str, Any]:
    d = json.loads(s)
    if not isinstance(d, dict):
        raise ValueError("protocol message must be json object")
    return d
