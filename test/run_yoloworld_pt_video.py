# -*- coding: utf-8 -*-
"""
run_yoloworld_pt_video.py

Use Ultralytics YOLO (PyTorch .pt) to run YOLOv8-World v2 on a video,
reusing Ultralytics' built-in preprocessing, prompt handling, and NMS.

Outputs:
- outdir/txt_xyxy/frame_000001.txt  : cls_id  cls_name  score  x1 y1 x2 y2
- outdir/txt_yolo/frame_000001.txt  : cls_id  xc yc w h score   (normalized)
- outdir/vis/vis.mp4 (optional)     : visualization video

Typical usage:
  python run_yoloworld_pt_video.py \
    --pt yolov8s-worldv2.pt \
    --video input.mp4 \
    --outdir pt_video_out \
    --classes "person,car" \
    --imgsz 768,1376 \
    --conf 0.25 \
    --iou 0.45 \
    --device 0 \
    --save_vis

Notes:
- For YOLO-World, passing --classes is important; it sets open-vocab prompts via Ultralytics.
- imgsz can be "640" or "768,1376" meaning (H,W).
"""

import os
import argparse
from typing import Tuple, List, Optional

import numpy as np
import cv2
import av

from ultralytics import YOLO


def parse_imgsz(s: str) -> Tuple[int, int]:
    """
    Accept:
      "640"      -> (640,640)
      "768,1376" -> (768,1376)  # (H,W)
    """
    s = str(s).strip()
    if "," in s:
        h, w = s.split(",")
        return int(h), int(w)
    v = int(s)
    return v, v


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def save_txt_xyxy(dets: np.ndarray, path_txt: str, class_names: Optional[List[str]]):
    """
    dets: (M,6) -> [x1,y1,x2,y2,score,cls]
    """
    ensure_dir(os.path.dirname(path_txt))
    with open(path_txt, "w", encoding="utf-8") as f:
        for x1, y1, x2, y2, score, cls in dets.tolist():
            cls_int = int(round(cls))
            cls_name = (
                class_names[cls_int] if class_names and 0 <= cls_int < len(class_names) else str(cls_int)
            )
            f.write(f"{cls_int}\t{cls_name}\t{score:.6f}\t{x1:.2f}\t{y1:.2f}\t{x2:.2f}\t{y2:.2f}\n")


def save_txt_yolo_norm(dets: np.ndarray, path_txt: str, orig_hw: Tuple[int, int]):
    """
    dets: (M,6) -> [x1,y1,x2,y2,score,cls]
    """
    h, w = orig_hw
    ensure_dir(os.path.dirname(path_txt))
    with open(path_txt, "w", encoding="utf-8") as f:
        for x1, y1, x2, y2, score, cls in dets.tolist():
            cls_int = int(round(cls))
            xc = ((x1 + x2) / 2.0) / w
            yc = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            f.write(f"{cls_int} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {score:.6f}\n")


def draw_dets(img_bgr: np.ndarray, dets: np.ndarray, class_names: Optional[List[str]]):
    for x1, y1, x2, y2, score, cls in dets.tolist():
        cls_int = int(round(cls))
        name = class_names[cls_int] if class_names and 0 <= cls_int < len(class_names) else str(cls_int)
        cv2.rectangle(img_bgr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(
            img_bgr,
            f"{name}:{score:.2f}",
            (int(x1), max(0, int(y1) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )


def results_to_dets_ultralytics(res) -> np.ndarray:
    """
    Convert Ultralytics Results to ndarray (M,6): [x1,y1,x2,y2,score,cls]
    """
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 6), dtype=np.float32)

    xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)      # (M,4)
    conf = res.boxes.conf.detach().cpu().numpy().astype(np.float32)      # (M,)
    cls = res.boxes.cls.detach().cpu().numpy().astype(np.float32)        # (M,)

    dets = np.concatenate([xyxy, conf[:, None], cls[:, None]], axis=1).astype(np.float32)
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True, help="Path to YOLOv8-World v2 .pt")
    ap.add_argument("--video", required=True, help="Path to input video")
    ap.add_argument("--outdir", default="pt_video_out", help="Output directory")
    ap.add_argument("--classes", default="", help='Comma-separated prompts/classes, e.g. "person,car"')
    ap.add_argument("--imgsz", default="640", help='Inference size: "640" or "768,1376" (H,W)')
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    ap.add_argument("--device", default="", help='Device: ""(auto), "cpu", "0", "0,1"')
    ap.add_argument("--half", action="store_true", help="Use FP16 (GPU only)")
    ap.add_argument("--save_vis", action="store_true", help="Save visualization video")
    ap.add_argument("--max_frames", type=int, default=-1, help="Process at most N frames (-1 = all)")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    txt_xyxy_dir = os.path.join(args.outdir, "txt_xyxy")
    txt_yolo_dir = os.path.join(args.outdir, "txt_yolo")
    vis_dir = os.path.join(args.outdir, "vis")
    ensure_dir(txt_xyxy_dir)
    ensure_dir(txt_yolo_dir)
    if args.save_vis:
        ensure_dir(vis_dir)

    # Load model
    model = YOLO(args.pt)

    # Set open-vocab prompts for YOLO-World
    prompts = [c.strip() for c in args.classes.split(",") if c.strip()]
    if prompts:
        # Ultralytics YOLO-World API: set_classes([...]) is the common pattern
        model.set_classes(prompts)

    imgsz_hw = parse_imgsz(args.imgsz)  # (H,W)

    # Video reader (PyAV)
    container = av.open(args.video)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"

    # Optional writer (init after first frame)
    writer = None
    out_vis_path = os.path.join(vis_dir, "vis.mp4")

    # Class name mapping
    # For YOLO-World, model.names should reflect prompts after set_classes
    class_names = None
    try:
        # model.names can be dict or list depending on ultralytics version
        if isinstance(model.names, dict):
            class_names = [model.names[i] for i in range(len(model.names))]
        elif isinstance(model.names, list):
            class_names = model.names
    except Exception:
        class_names = prompts if prompts else None

    frame_idx = 0
    for frame in container.decode(stream):
        img_rgb = frame.to_ndarray(format="rgb24")
        h0, w0 = img_rgb.shape[:2]

        # Ultralytics expects BGR numpy if passing ndarray? It can handle both, but safest is BGR.
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # Inference with Ultralytics (preprocess + NMS handled internally)
        # stream=False: process this single frame
        results = model.predict(
            source=img_bgr,
            imgsz=list(imgsz_hw),   # ultralytics accepts int or (h,w); list is safe across versions
            conf=args.conf,
            iou=args.iou,
            device=args.device if args.device != "" else None,
            half=args.half,
            verbose=False,
            stream=False,
        )

        # results is a list with one Results object
        res0 = results[0]
        dets = results_to_dets_ultralytics(res0)  # (M,6) xyxy score cls in ORIGINAL frame coords

        base = f"frame_{frame_idx:06d}"
        save_txt_xyxy(dets, os.path.join(txt_xyxy_dir, base + ".txt"), class_names)
        save_txt_yolo_norm(dets, os.path.join(txt_yolo_dir, base + ".txt"), (h0, w0))

        if args.save_vis:
            vis = img_bgr.copy()
            draw_dets(vis, dets, class_names)

            if writer is None:
                fps = float(stream.average_rate) if stream.average_rate is not None else 25.0
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_vis_path, fourcc, fps, (w0, h0))
                print("Saving vis video to:", out_vis_path)

            writer.write(vis)

        if frame_idx % 50 == 0:
            print(f"[INFO] frame={frame_idx}, dets={len(dets)}")

        frame_idx += 1
        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break

    if writer is not None:
        writer.release()

    print("[DONE] Outputs saved to:", os.path.abspath(args.outdir))


if __name__ == "__main__":
    main()
