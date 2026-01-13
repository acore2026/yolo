from __future__ import annotations

from typing import Tuple
import numpy as np
import cv2

from .types import LetterBoxInfo


def letterbox_bgr(
    img_bgr: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, LetterBoxInfo]:
    """
    YOLO letterbox (keep ratio + pad).
    Return padded image and transform info.
    """
    h, w = img_bgr.shape[:2]
    new_h, new_w = new_shape

    r = min(new_w / w, new_h / h)
    resized_w, resized_h = int(round(w * r)), int(round(h * r))

    img_resized = cv2.resize(img_bgr, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    pad_w = new_w - resized_w
    pad_h = new_h - resized_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    img_padded = cv2.copyMakeBorder(
        img_resized, pad_top, pad_bottom, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT, value=color
    )

    info = LetterBoxInfo(
        r=float(r),
        pad_w=float(pad_left),
        pad_h=float(pad_top),
        new_w=int(new_w),
        new_h=int(new_h),
    )
    return img_padded, info


def preprocess_yolov8_bgr(
    img_bgr: np.ndarray,
    input_size: int,
) -> Tuple[np.ndarray, LetterBoxInfo]:
    """
    BGR -> letterbox -> RGB -> normalize -> NCHW float32
    Output shape: (1,3,H,W)
    """
    img_pad, info = letterbox_bgr(img_bgr, (input_size, input_size))
    img_rgb = cv2.cvtColor(img_pad, cv2.COLOR_BGR2RGB)
    img = img_rgb.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # CHW
    img = np.expand_dims(img, 0)        # NCHW
    return img, info
