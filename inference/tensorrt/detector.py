from __future__ import annotations

import time
import logging
from typing import List, Optional, Tuple, Any

import numpy as np

from .trt_engine import TrtEngineRunner
from .preprocess import preprocess_yolov8_bgr
from .postprocess import auto_parse
from .types import Det


class Yolov8WorldTRTDetector:
    """
    High-level detector:
      BGR frame -> preprocess -> TRT infer -> postprocess -> Det list
    """

    def __init__(
        self,
        *,
        engine_path: str,
        input_size: int = 640,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        logger: Optional[logging.Logger] = None,
        force_parse_mode: Optional[str] = None,  # "n6" | "yolo" | None
    ):
        self.log = logger or logging.getLogger("trt.detector")
        self.input_size = int(input_size)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.force_parse_mode = force_parse_mode

        self._runner = TrtEngineRunner(
            engine_path=engine_path,
            input_shape=(1, 3, self.input_size, self.input_size),
            logger=self.log,
        )

        # cache for mode if auto
        self._cached_mode: Optional[str] = None

    def infer_bgr(self, img_bgr: np.ndarray) -> Tuple[List[Det], int]:
        """
        Return (dets, infer_ms). infer_ms includes H2D+TRT+D2H only (not preprocess/post).
        """
        if img_bgr is None or img_bgr.size == 0:
            return [], 0

        orig_h, orig_w = img_bgr.shape[:2]

        inp, lb_info = preprocess_yolov8_bgr(img_bgr, self.input_size)

        t0 = time.time()
        outs = self._runner.infer(inp)
        infer_ms = int((time.time() - t0) * 1000)

        dets = auto_parse(
            [o.astype(np.float32, copy=False) for o in outs],
            force_mode=self.force_parse_mode,
            conf_thres=self.conf_thres,
            iou_thres=self.iou_thres,
            info=lb_info,
            orig_hw=(orig_h, orig_w),
        )
        return dets, infer_ms


def avframe_to_bgr(frame: Any) -> np.ndarray:
    """
    Convert av.VideoFrame -> BGR ndarray.
    aiortc track.recv() returns av.VideoFrame in practice.
    """
    return frame.to_ndarray(format="bgr24")
