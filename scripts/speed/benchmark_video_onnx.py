import argparse
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Stats:
    times_ms: List[float]

    def summary(self) -> Dict[str, float]:
        if not self.times_ms:
            return {"count": 0}
        arr = np.array(self.times_ms, dtype=np.float64)
        return {
            "count": float(len(arr)),
            "avg_ms": float(arr.mean()),
            "p50_ms": float(np.percentile(arr, 50)),
            "p90_ms": float(np.percentile(arr, 90)),
            "p99_ms": float(np.percentile(arr, 99)),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
        }


def create_session(model_path: str, provider: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if provider == "cpu":
        providers = ["CPUExecutionProvider"]
    elif provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif provider == "trt":
        providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    elif provider == "auto":
        # ORT 返回的是可用 provider 列表（不保证顺序最优），仍建议显式指定 cuda/trt
        providers = ort.get_available_providers()
    else:
        raise ValueError(f"Unknown provider: {provider}")

    sess = ort.InferenceSession(model_path, providers=providers, sess_options=so)
    print("Session providers:", sess.get_providers())
    return sess


def preprocess_bgr_to_nchw_fp32(frame_bgr: np.ndarray, input_hw: Tuple[int, int]) -> np.ndarray:
    """最通用的 baseline：resize + BGR->RGB + 归一化到[0,1] + NCHW FP32"""
    h, w = input_hw
    img = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = img.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
    x = np.expand_dims(x, axis=0)   # -> NCHW
    return x


def run_benchmark(
    video_path: str,
    sess: ort.InferenceSession,
    input_hw: Tuple[int, int],
    warmup_frames: int,
    max_frames: int,
    stride: int,
    include_post: bool,
) -> Dict[str, Dict[str, float]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    input_name = sess.get_inputs()[0].name

    # stats collectors
    s_decode = Stats([])
    s_pre = Stats([])
    s_infer = Stats([])
    s_post = Stats([])
    s_e2e = Stats([])

    # total counters
    processed = 0
    decoded = 0

    # 端到端总耗时（从第一帧开始算到最后一帧结束）
    t_global0 = time.perf_counter()

    while True:
        if processed == warmup_frames:
            t_global0 = time.perf_counter()

        # decode timing
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t1 = time.perf_counter()
        s_decode.times_ms.append((t1 - t0) * 1000.0)

        if not ok:
            break
        decoded += 1

        # stride（跳帧）
        if stride > 1 and (decoded - 1) % stride != 0:
            continue

        # preprocess
        t0 = time.perf_counter()
        x = preprocess_bgr_to_nchw_fp32(frame, input_hw)
        t1 = time.perf_counter()
        s_pre.times_ms.append((t1 - t0) * 1000.0)

        # warmup：只跑不计入 infer/post/e2e 统计（但 decode/pre 仍会记录，你也可按需改）
        if processed < warmup_frames:
            sess.run(None, {input_name: x})
            processed += 1
            continue

        # end-to-end per frame
        t_e2e0 = time.perf_counter()

        # infer
        t0 = time.perf_counter()
        outputs = sess.run(None, {input_name: x})
        t1 = time.perf_counter()
        s_infer.times_ms.append((t1 - t0) * 1000.0)

        # post (占位：只计时，不做真实解码；你可替换为自己的 NMS/Decode)
        if include_post:
            t0 = time.perf_counter()
            _ = outputs  # 在这里接入你的后处理
            t1 = time.perf_counter()
            s_post.times_ms.append((t1 - t0) * 1000.0)
        else:
            s_post.times_ms.append(0.0)

        t_e2e1 = time.perf_counter()
        s_e2e.times_ms.append((t_e2e1 - t_e2e0) * 1000.0)

        processed += 1

        if max_frames > 0 and (processed - warmup_frames) >= max_frames:
            break

    t_global1 = time.perf_counter()
    cap.release()

    # 只统计“有效帧”（排除 warmup）
    effective_frames = max(0, processed - warmup_frames)
    total_s = (t_global1 - t_global0)

    result = {
        "global": {
            "decoded_frames": float(decoded),
            "processed_frames_total": float(processed),
            "warmup_frames": float(warmup_frames),
            "effective_frames": float(effective_frames),
            "total_time_s": float(total_s),
            "e2e_fps": float(effective_frames / total_s) if total_s > 0 else 0.0,
        },
        "decode": s_decode.summary(),
        "preprocess": s_pre.summary(),
        "infer": s_infer.summary(),
        "post": s_post.summary(),
        "e2e_per_frame": s_e2e.summary(),
    }
    return result


def print_report(report: Dict[str, Dict[str, float]]) -> None:
    g = report["global"]
    print("\n=== Video Benchmark Report ===")
    print(f"decoded_frames          : {int(g['decoded_frames'])}")
    print(f"processed_frames_total  : {int(g['processed_frames_total'])}")
    print(f"warmup_frames           : {int(g['warmup_frames'])}")
    print(f"effective_frames        : {int(g['effective_frames'])}")
    print(f"total_time_s            : {g['total_time_s']:.3f}")
    print(f"end_to_end_fps          : {g['e2e_fps']:.3f}")

    def block(name: str):
        s = report[name]
        if s.get("count", 0) == 0:
            print(f"\n[{name}] no samples")
            return
        print(f"\n[{name}] count={int(s['count'])}  avg={s['avg_ms']:.3f}ms  "
              f"p50={s['p50_ms']:.3f}ms  p90={s['p90_ms']:.3f}ms  p99={s['p99_ms']:.3f}ms  "
              f"min={s['min_ms']:.3f}ms  max={s['max_ms']:.3f}ms")

    block("decode")
    block("preprocess")
    block("infer")
    block("post")
    block("e2e_per_frame")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="ONNX model path")
    ap.add_argument("--video", required=True, help="Video path")
    ap.add_argument("--provider", default="cuda", choices=["cpu", "cuda", "trt", "auto"])
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--width", type=int, default=1376)
    ap.add_argument("--warmup", type=int, default=30, help="warmup frames (excluded from infer/e2e stats)")
    ap.add_argument("--max_frames", type=int, default=0, help="0 means full video (excluding warmup cap logic)")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth decoded frame")
    ap.add_argument("--include_post", action="store_true", help="include post stage timing placeholder")
    args = ap.parse_args()

    sess = create_session(args.model, args.provider)
    report = run_benchmark(
        video_path=args.video,
        sess=sess,
        input_hw=(args.height, args.width),
        warmup_frames=args.warmup,
        max_frames=args.max_frames,
        stride=args.stride,
        include_post=args.include_post,
    )
    print_report(report)


if __name__ == "__main__":
    main()
