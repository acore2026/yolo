from __future__ import annotations

from typing import List, Tuple, Optional
import numpy as np

from .types import Det, LetterBoxInfo


def nms_xyxy(dets: np.ndarray, iou_thres: float) -> np.ndarray:
    """
    dets: [N, 6] => x1,y1,x2,y2,score,cls
    return keep indices
    """
    if dets.size == 0:
        return np.empty((0,), dtype=np.int64)

    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1e-6) * (y2 - y1 + 1e-6)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]

    return np.asarray(keep, dtype=np.int64)


def _undo_letterbox_xyxy(
    x1: float, y1: float, x2: float, y2: float,
    info: LetterBoxInfo,
    orig_hw: Tuple[int, int],
) -> Tuple[float, float, float, float]:
    H, W = orig_hw
    x1 = (x1 - info.pad_w) / info.r
    x2 = (x2 - info.pad_w) / info.r
    y1 = (y1 - info.pad_h) / info.r
    y2 = (y2 - info.pad_h) / info.r
    x1 = float(max(0, min(W - 1, x1)))
    x2 = float(max(0, min(W - 1, x2)))
    y1 = float(max(0, min(H - 1, y1)))
    y2 = float(max(0, min(H - 1, y2)))
    return x1, y1, x2, y2


def parse_output_n6(
    out: np.ndarray,
    *,
    conf_thres: float,
    iou_thres: float,
    info: LetterBoxInfo,
    orig_hw: Tuple[int, int],
) -> List[Det]:
    """
    out: [N,6] or [1,N,6], each row: x1,y1,x2,y2,score,cls
    """
    if out.ndim == 3:
        out = out[0]
    if out.size == 0:
        return []

    dets = out.astype(np.float32, copy=False)
    dets = dets[dets[:, 4] >= conf_thres]
    if dets.size == 0:
        return []

    results: List[Det] = []
    cls_ids = dets[:, 5].astype(np.int32)
    for c in np.unique(cls_ids):
        cdets = dets[cls_ids == c]
        keep = nms_xyxy(cdets[:, :6], iou_thres)
        for k in cdets[keep]:
            x1, y1, x2, y2, score, _ = k.tolist()
            x1, y1, x2, y2 = _undo_letterbox_xyxy(x1, y1, x2, y2, info, orig_hw)
            results.append(Det(int(c), float(score), (x1, y1, x2, y2)))

    results.sort(key=lambda d: d.score, reverse=True)
    return results


def parse_output_yolo_head(
    out: np.ndarray,
    *,
    conf_thres: float,
    iou_thres: float,
    info: LetterBoxInfo,
    orig_hw: Tuple[int, int],
) -> List[Det]:
    """
    Typical YOLOv8 head output:
      [1, N, 4+C] or [1, 4+C, N]
    Assumption: boxes are cx,cy,w,h in input pixel scale.
    """
    arr = out.astype(np.float32, copy=False)
    if arr.ndim == 3:
        arr = arr[0]  # [N,4+C] or [4+C,N]
    if arr.ndim != 2 or arr.shape[1] < 6:
        # Try transpose if looks like [4+C, N]
        if arr.ndim == 2 and arr.shape[0] > 6 and arr.shape[1] > 6 and arr.shape[0] < arr.shape[1]:
            arr = arr.T
        else:
            raise RuntimeError(f"YOLO head output shape not recognized: {out.shape}")

    if arr.shape[1] < 6:
        raise RuntimeError(f"YOLO head output shape not recognized after transpose: {arr.shape}")

    boxes = arr[:, :4]
    scores_all = arr[:, 4:]

    cls_id = np.argmax(scores_all, axis=1).astype(np.int32)
    score = scores_all[np.arange(scores_all.shape[0]), cls_id]

    keep0 = score >= conf_thres
    if not np.any(keep0):
        return []

    boxes = boxes[keep0]
    score = score[keep0]
    cls_id = cls_id[keep0]

    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - bw / 2
    y1 = cy - bh / 2
    x2 = cx + bw / 2
    y2 = cy + bh / 2

    dets0 = np.stack([x1, y1, x2, y2, score, cls_id.astype(np.float32)], axis=1)

    results: List[Det] = []
    cls_ids = dets0[:, 5].astype(np.int32)
    for c in np.unique(cls_ids):
        cdets = dets0[cls_ids == c]
        keep = nms_xyxy(cdets, iou_thres)
        for k in cdets[keep]:
            x1, y1, x2, y2, sc, _ = k.tolist()
            x1, y1, x2, y2 = _undo_letterbox_xyxy(x1, y1, x2, y2, info, orig_hw)
            results.append(Det(int(c), float(sc), (x1, y1, x2, y2)))

    results.sort(key=lambda d: d.score, reverse=True)
    return results


def auto_parse(
    outputs: List[np.ndarray],
    *,
    force_mode: Optional[str],
    conf_thres: float,
    iou_thres: float,
    info: LetterBoxInfo,
    orig_hw: Tuple[int, int],
) -> List[Det]:
    """
    force_mode: "n6" | "yolo" | None
    """
    if not outputs:
        return []

    if force_mode == "n6":
        return parse_output_n6(outputs[0], conf_thres=conf_thres, iou_thres=iou_thres, info=info, orig_hw=orig_hw)

    if force_mode == "yolo":
        return parse_output_yolo_head(outputs[0], conf_thres=conf_thres, iou_thres=iou_thres, info=info, orig_hw=orig_hw)

    # auto detect
    for out in outputs:
        s = out.shape
        if (len(s) == 2 and s[1] == 6) or (len(s) == 3 and s[-1] == 6):
            return parse_output_n6(out, conf_thres=conf_thres, iou_thres=iou_thres, info=info, orig_hw=orig_hw)

    return parse_output_yolo_head(outputs[0], conf_thres=conf_thres, iou_thres=iou_thres, info=info, orig_hw=orig_hw)
