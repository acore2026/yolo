# core/visualization/annotate.py
from __future__ import annotations
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np


def draw_dets_bgr(
    img_bgr: np.ndarray,
    dets: List[Dict[str, Any]],
    *,
    score_thres: float = 0.0,
    show_label: bool = True,
) -> np.ndarray:
    """
    dets: [{ "cls_id": int, "score": float, "xyxy": [x1,y1,x2,y2] }, ...]
    """
    if img_bgr is None:
        return img_bgr
    out = img_bgr.copy()

    for d in dets or []:
        score = float(d.get("score", 0.0))
        if score < score_thres:
            continue
        cls_id = int(d.get("cls_id", -1))
        x1, y1, x2, y2 = d.get("xyxy", [0, 0, 0, 0])

        x1 = int(round(x1)); y1 = int(round(y1))
        x2 = int(round(x2)); y2 = int(round(y2))

        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if show_label:
            txt = f"{cls_id}:{score:.2f}"
            cv2.putText(out, txt, (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return out


def draw_pts(out_bgr: np.ndarray, pts: int) -> np.ndarray:
    if out_bgr is None:
        return out_bgr
    img = out_bgr
    cv2.putText(img, f"pts={pts}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return img
