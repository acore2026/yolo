# -*- coding: utf-8 -*-
"""
Run YOLOv8s-worldv2 ONNX on a video, save per-frame results + optional vis video.

Assumptions (matches common YOLO-World ONNX exports):
- Model input: float32, RGB, NCHW, range [0,1]
- Model output: (N, 4+1+K) or (1,N,4+1+K) or flattened
  where columns are: [x1, y1, x2, y2, obj, cls0, cls1, ... clsK-1]
  final_score = obj * max(cls_scores)

If your export is different (e.g., includes NMS, different box encoding), adjust parse_outputs().
"""

import os
import math
import argparse
from typing import Tuple, List

import numpy as np
import cv2
import av
import onnxruntime as ort


# ---------------------------
# Utils: letterbox
# ---------------------------
def letterbox(
    img_rgb: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = False,
    scale_fill: bool = False,
    scale_up: bool = True,
    stride: int = 32,
):
    """
    Letterbox resize (Ultralytics-like).
    Returns: img_out, r, (pad_w, pad_h)
      - r: scaling ratio (single float)
      - pad_w/pad_h: left/top padding in pixels (float)
    """
    assert img_rgb.ndim == 3 and img_rgb.shape[2] == 3
    h0, w0 = img_rgb.shape[:2]
    h1, w1 = new_shape

    # Scale ratio
    r = min(h1 / h0, w1 / w0)
    if not scale_up:
        r = min(r, 1.0)

    # Compute new unpadded size
    new_unpad = (int(round(w0 * r)), int(round(h0 * r)))  # (w, h)

    # Compute padding
    dw, dh = w1 - new_unpad[0], h1 - new_unpad[1]  # width/height padding
    if auto:
        dw, dh = dw % stride, dh % stride
    elif scale_fill:
        dw, dh = 0, 0
        new_unpad = (w1, h1)
        r = (w1 / w0 + h1 / h0) / 2

    dw /= 2
    dh /= 2

    # Resize
    if (w0, h0) != new_unpad:
        img = cv2.resize(img_rgb, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        img = img_rgb

    # Pad
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return img, r, (dw, dh)


# ---------------------------
# Utils: NMS
# ---------------------------
def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    # a,b: [x1,y1,x2,y2]
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter + 1e-9
    return float(inter / union)


def nms_xyxy(dets: np.ndarray, iou_thres: float) -> np.ndarray:
    """
    dets: (M, 6) -> [x1,y1,x2,y2,score,cls]
    returns filtered dets.
    """
    if dets.size == 0:
        return dets

    # sort by score desc
    order = dets[:, 4].argsort()[::-1]
    dets = dets[order]

    keep = []
    while len(dets) > 0:
        best = dets[0]
        keep.append(best)
        if len(dets) == 1:
            break
        rest = dets[1:]

        # class-aware NMS (common choice). If you want class-agnostic, remove cls filter.
        same_cls = rest[:, 5] == best[5]
        filtered = []
        for i, d in enumerate(rest):
            if same_cls[i]:
                if iou_xyxy(best[:4], d[:4]) <= iou_thres:
                    filtered.append(d)
            else:
                filtered.append(d)
        dets = np.array(filtered, dtype=np.float32) if filtered else np.zeros((0, 6), dtype=np.float32)

    return np.stack(keep, axis=0).astype(np.float32)


# ---------------------------
# Output parsing (YOLO-World style)
# ---------------------------
def parse_outputs(raw_out: np.ndarray) -> np.ndarray:
    """
    Normalize output to shape (N, C).
    Handles (1,N,C), (N,C), flattened.
    """
    out = raw_out
    if isinstance(out, list) or isinstance(out, tuple):
        # if session.run returns a list; pick the first by default
        out = out[0]

    out = np.asarray(out)

    if out.ndim == 3 and out.shape[0] == 1:
        out = out[0]  # (N,C)
    elif out.ndim == 1:
        # Try to infer C by common patterns: 6 or 7 or 4+1+K
        # If you know C, pass it in; here we infer by preferring 7 first.
        for C in (7, 6):
            if out.size % C == 0:
                out = out.reshape(-1, C)
                break

    if out.ndim != 2 or out.shape[1] < 6:
        raise ValueError(f"Unexpected output shape: {out.shape}. "
                         f"Need (N, >=6) where cols are [x1,y1,x2,y2,obj,cls...].")

    return out.astype(np.float32)


def postprocess(
    out_nc: np.ndarray,
    scale: float,
    pad: Tuple[float, float],
    orig_hw: Tuple[int, int],
    conf_thres: float,
    iou_thres: float,
    class_names: List[str] | None,
) -> np.ndarray:
    """
    Returns dets in original image coordinate:
      (M, 6) -> [x1,y1,x2,y2,score,cls]
    """
    h0, w0 = orig_hw
    dw, dh = pad

    x1y1x2y2 = out_nc[:, 0:4]
    obj = out_nc[:, 4:5]
    cls_scores = out_nc[:, 5:]  # (N,K)

    # Score = obj * max(cls)
    cls_id = np.argmax(cls_scores, axis=1).astype(np.int32)  # (N,)
    cls_conf = cls_scores[np.arange(cls_scores.shape[0]), cls_id][:, None]  # (N,1)
    score = (obj * cls_conf).reshape(-1)

    # Filter by conf
    keep = score >= conf_thres
    if not np.any(keep):
        return np.zeros((0, 6), dtype=np.float32)

    boxes = x1y1x2y2[keep].copy()
    score = score[keep].astype(np.float32)
    cls_id = cls_id[keep].astype(np.float32)  # store as float for stacking

    # Map boxes back to original frame (inverse letterbox)
    # boxes are in letterboxed input coordinates
    boxes[:, [0, 2]] -= dw
    boxes[:, [1, 3]] -= dh
    boxes[:, 0:4] /= scale

    # Clip to image
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w0 - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h0 - 1)

    dets = np.concatenate([boxes, score[:, None], cls_id[:, None]], axis=1).astype(np.float32)

    # NMS
    dets = nms_xyxy(dets, iou_thres=iou_thres)

    return dets


# ---------------------------
# Saving
# ---------------------------
def save_txt_xyxy(dets: np.ndarray, path_txt: str, class_names: List[str] | None):
    """
    Save: cls_id score x1 y1 x2 y2
    """
    os.makedirs(os.path.dirname(path_txt), exist_ok=True)
    with open(path_txt, "w", encoding="utf-8") as f:
        for d in dets:
            x1, y1, x2, y2, score, cls = d.tolist()
            cls_int = int(round(cls))
            cls_name = class_names[cls_int] if (class_names and 0 <= cls_int < len(class_names)) else str(cls_int)
            f.write(f"{cls_int}\t{cls_name}\t{score:.6f}\t{x1:.2f}\t{y1:.2f}\t{x2:.2f}\t{y2:.2f}\n")


def save_txt_yolo_norm(dets: np.ndarray, path_txt: str, orig_hw: Tuple[int, int]):
    """
    Save: cls_id x_center y_center w h (normalized)
    """
    h, w = orig_hw
    os.makedirs(os.path.dirname(path_txt), exist_ok=True)
    with open(path_txt, "w", encoding="utf-8") as f:
        for d in dets:
            x1, y1, x2, y2, score, cls = d.tolist()
            cls_int = int(round(cls))
            xc = (x1 + x2) / 2.0 / w
            yc = (y1 + y2) / 2.0 / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            f.write(f"{cls_int} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {score:.6f}\n")


def draw_dets(img_bgr: np.ndarray, dets: np.ndarray, class_names: List[str] | None):
    for d in dets:
        x1, y1, x2, y2, score, cls = d.tolist()
        cls_int = int(round(cls))
        name = class_names[cls_int] if (class_names and 0 <= cls_int < len(class_names)) else str(cls_int)
        cv2.rectangle(img_bgr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(
            img_bgr,
            f"{name}:{score:.2f}",
            (int(x1), max(0, int(y1) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )


def parse_imgsz(s: str):
    """
    Accept:
      "640"        -> (640, 640)
      "640,384"    -> (640, 384)  # (H, W)
    """
    s = s.strip()
    if "," in s:
        h, w = s.split(",")
        return (int(h), int(w))
    else:
        v = int(s)
        return (v, v)

# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="Path to YOLOv8s-worldv2 ONNX")
    ap.add_argument("--video", required=True, help="Path to input video")
    ap.add_argument("--outdir", default="onnx_video_out", help="Output directory")
    ap.add_argument("--imgsz", type=Tuple, default=(768, 1376), help="Model input size (square), e.g. 640")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    ap.add_argument("--classes", default="", help='Comma-separated class names (must match K in output), e.g. "person,car"')
    ap.add_argument("--save_vis", action="store_true", help="Save visualization video")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="ONNXRuntime EP")
    args = ap.parse_args()

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    txt_xyxy_dir = os.path.join(outdir, "txt_xyxy")
    txt_yolo_dir = os.path.join(outdir, "txt_yolo")
    vis_dir = os.path.join(outdir, "vis")
    os.makedirs(txt_xyxy_dir, exist_ok=True)
    os.makedirs(txt_yolo_dir, exist_ok=True)
    if args.save_vis:
        os.makedirs(vis_dir, exist_ok=True)

    class_names = [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None

    # ONNXRuntime session
    providers = ["CPUExecutionProvider"]
    if args.device == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    sess = ort.InferenceSession(args.onnx, providers=providers)
    in0 = sess.get_inputs()[0].name

    # Print IO signature (helps you verify K/classes)
    print("ONNX inputs:")
    for i in sess.get_inputs():
        print(" ", i.name, i.shape, i.type)
    print("ONNX outputs:")
    for o in sess.get_outputs():
        print(" ", o.name, o.shape, o.type)

    # Video reader
    container = av.open(args.video)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"

    # Optional writer
    writer = None
    if args.save_vis:
        # We'll initialize after reading first frame
        pass

    frame_idx = 0
    input_size = args.imgsz

    for frame in container.decode(stream):
        img_rgb = frame.to_ndarray(format="rgb24")  # HWC RGB uint8
        h0, w0 = img_rgb.shape[:2]

        # letterbox
        img_lb, r, (dw, dh) = letterbox(img_rgb, new_shape=input_size)

        # to NCHW float32 0~1
        x = img_lb.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]  # (1,3,H,W)

        # infer
        outs = sess.run(None, {in0: x})
        out_nc = parse_outputs(outs[0])

        # If class_names provided, validate K
        K = out_nc.shape[1] - 5
        if class_names is not None and len(class_names) != K:
            # Not fatal: still run, but warn once
            if frame_idx == 0:
                print(f"[WARN] Provided {len(class_names)} class names, but model output K={K}. "
                      f"Will still run; labels may be misaligned.")

        # postprocess back to original
        dets = postprocess(
            out_nc=out_nc,
            scale=r,
            pad=(dw, dh),
            orig_hw=(h0, w0),
            conf_thres=args.conf,
            iou_thres=args.iou,
            class_names=class_names,
        )

        # save txt
        base = f"frame_{frame_idx:06d}"
        save_txt_xyxy(dets, os.path.join(txt_xyxy_dir, base + ".txt"), class_names)
        save_txt_yolo_norm(dets, os.path.join(txt_yolo_dir, base + ".txt"), (h0, w0))

        # vis
        if args.save_vis:
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            draw_dets(img_bgr, dets, class_names)

            if writer is None:
                fps = float(stream.average_rate) if stream.average_rate is not None else 25.0
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_path = os.path.join(vis_dir, "vis.mp4")
                writer = cv2.VideoWriter(out_path, fourcc, fps, (w0, h0))
                print("Saving vis video to:", out_path)

            writer.write(img_bgr)

        if frame_idx % 50 == 0:
            print(f"[INFO] frame={frame_idx}, dets={len(dets)}")

        frame_idx += 1

    if writer is not None:
        writer.release()

    print("[DONE] Outputs saved to:", os.path.abspath(outdir))


if __name__ == "__main__":
    main()
