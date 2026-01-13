from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple, List


@dataclass(frozen=True)
class Det:
    cls_id: int
    score: float
    bbox_xyxy: Tuple[float, float, float, float]


@dataclass(frozen=True)
class LetterBoxInfo:
    r: float
    pad_w: float
    pad_h: float
    new_w: int
    new_h: int


@dataclass
class TrtIOInfo:
    input_name: str
    input_shape: Tuple[int, ...]
    output_names: List[str]
    output_shapes: List[Tuple[int, ...]]
    output_dtypes: List[Any]  # numpy dtype
