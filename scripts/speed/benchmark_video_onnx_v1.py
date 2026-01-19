import argparse
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np

# -------- Metrics --------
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

def preprocess_bgr_to_nchw_fp32(frame_bgr: np.ndarray, input_hw: Tuple[int, int]) -> np.ndarray:
    """Baseline: resize -> (optional BGR2RGB) -> float32[0,1] -> NCHW"""
    h, w = input_hw
    img = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    # 如果你确认模型吃 BGR，可注释下一行进一步降 preprocess 耗时
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = img.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))          # CHW
    x = np.ascontiguousarray(x)[None, ...]  # NCHW contiguous
    return x

# -------- Backend Interface --------
class InferBackend:
    def run(self, x_nchw_fp32: np.ndarray):
        raise NotImplementedError

    def close(self):
        pass

# -------- ORT Backend --------
class ORTBackend(InferBackend):
    def __init__(self, model_path: str, provider: str):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if provider == "cpu":
            providers = ["CPUExecutionProvider"]
        elif provider == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif provider == "ort_trt":
            providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            raise ValueError(f"Unknown ORT provider: {provider}")

        self.sess = ort.InferenceSession(model_path, providers=providers, sess_options=so)
        self.input_name = self.sess.get_inputs()[0].name
        print("ORT Session providers:", self.sess.get_providers())

    def run(self, x_nchw_fp32: np.ndarray):
        outs = self.sess.run(None, {self.input_name: x_nchw_fp32})
        # 强制同步点：避免 GPU 异步导致“infer 计时虚低”
        _ = outs[0].copy()
        return outs

# -------- TensorRT Engine Backend --------
class TRTEngineBackend(InferBackend):
    def __init__(self, engine_path: str):
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401  (initializes CUDA context)
        except Exception as e:
            raise RuntimeError(
                "trt_engine backend requires tensorrt + pycuda.\n"
                "If pycuda is missing, install it in the same python env.\n"
                f"Original import error: {e}"
            )

        self.trt = trt
        self.cuda = cuda
        self.logger = trt.Logger(trt.Logger.WARNING)

        with open(engine_path, "rb") as f:
            engine_data = f.read()

        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create TensorRT execution context")

        # 目前按“固定 shape engine”实现；若 engine 是动态 shape，需要 set_input_shape + profile（可后续扩展）
        self.stream = self.cuda.Stream()

        # 只支持单输入（images），输出数量不限制
        self.input_idx = 0
        self.input_name = self.engine.get_tensor_name(self.input_idx)
        self.input_dtype = self.trt.nptype(self.engine.get_tensor_dtype(self.input_name))

        # 获取输入 shape
        in_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        if any(d < 0 for d in in_shape):
            raise RuntimeError(
                f"Engine input is dynamic shape: {in_shape}. "
                "Please set shapes via optimization profile and extend code to call context.set_input_shape()."
            )
        self.input_shape = in_shape  # e.g. (1,3,768,1376)

        # Allocate device buffers for all tensors
        self.bindings = []
        self.device_ptrs = {}
        self.host_outputs = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)  # INPUT/OUTPUT
            dtype = self.trt.nptype(self.engine.get_tensor_dtype(name))
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                raise RuntimeError(f"Dynamic tensor shape not supported in this minimal backend: {name} shape={shape}")

            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            dptr = self.cuda.mem_alloc(nbytes)
            self.device_ptrs[name] = dptr
            self.bindings.append(int(dptr))

            if mode == self.trt.TensorIOMode.OUTPUT:
                # host buffer for output (page-locked can be faster, but keep it simple first)
                self.host_outputs[name] = np.empty(shape, dtype=dtype)

        # Tell TRT which device pointer maps to which tensor name (new API)
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            self.context.set_tensor_address(name, int(self.device_ptrs[name]))

        print("TensorRT engine loaded.")
        print("Input:", self.input_name, self.input_shape, self.input_dtype)
        print("Outputs:", list(self.host_outputs.keys()))

    def run(self, x_nchw_fp32: np.ndarray):
        # Validate shape
        if tuple(x_nchw_fp32.shape) != tuple(self.input_shape):
            raise ValueError(f"Input shape mismatch: got {x_nchw_fp32.shape}, engine expects {self.input_shape}")

        # H2D
        self.cuda.memcpy_htod_async(self.device_ptrs[self.input_name], x_nchw_fp32.astype(self.input_dtype, copy=False), self.stream)

        # Execute
        ok = self.context.execute_async_v3(stream_handle=int(self.stream.handle))
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")

        # D2H for outputs (also acts as a sync point after stream.synchronize)
        for name, host_arr in self.host_outputs.items():
            self.cuda.memcpy_dtoh_async(host_arr, self.device_ptrs[name], self.stream)

        self.stream.synchronize()
        return self.host_outputs

    def close(self):
        # pycuda handles most cleanup; keep method for symmetry
        pass

# -------- Backend factory --------
def create_backend(model_path: str, provider: str) -> InferBackend:
    ext = os.path.splitext(model_path)[1].lower()
    if provider == "trt_engine":
        return TRTEngineBackend(model_path)

    # ORT backends expect ONNX
    if ext != ".onnx":
        raise RuntimeError(f"ORT provider '{provider}' requires an .onnx model. Got: {model_path}")
    return ORTBackend(model_path, provider)

# -------- Benchmark runner --------
def run_benchmark(
    video_path: str,
    backend: InferBackend,
    input_hw: Tuple[int, int],
    warmup_frames: int,
    max_frames: int,
    stride: int,
    include_post: bool,
    e2e_include_decode: bool,
) -> Dict[str, Dict[str, float]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    s_decode = Stats([])
    s_pre = Stats([])
    s_infer = Stats([])
    s_post = Stats([])
    s_e2e = Stats([])

    decoded = 0
    processed = 0
    effective = 0

    t_global0 = time.perf_counter()

    while True:
        if processed == warmup_frames:
            t_global0 = time.perf_counter()
        # Optionally include decode into per-frame e2e
        t_frame0 = time.perf_counter() if e2e_include_decode else None

        # decode
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t1 = time.perf_counter()
        s_decode.times_ms.append((t1 - t0) * 1000.0)

        if not ok:
            break
        decoded += 1

        # stride
        if stride > 1 and (decoded - 1) % stride != 0:
            continue

        # preprocess
        t0 = time.perf_counter()
        x = preprocess_bgr_to_nchw_fp32(frame, input_hw)
        t1 = time.perf_counter()
        s_pre.times_ms.append((t1 - t0) * 1000.0)

        # warmup: run but don't count infer/e2e
        if processed < warmup_frames:
            backend.run(x)
            processed += 1
            continue

        # per-frame e2e start (if not include decode)
        if not e2e_include_decode:
            t_frame0 = time.perf_counter()

        # infer
        t0 = time.perf_counter()
        _outs = backend.run(x)
        t1 = time.perf_counter()
        s_infer.times_ms.append((t1 - t0) * 1000.0)

        # post (placeholder)
        t0 = time.perf_counter()
        if include_post:
            # TODO: replace with your decode/NMS
            pass
        t1 = time.perf_counter()
        s_post.times_ms.append((t1 - t0) * 1000.0)

        t_frame1 = time.perf_counter()
        s_e2e.times_ms.append((t_frame1 - t_frame0) * 1000.0)

        processed += 1
        effective += 1

        if max_frames > 0 and effective >= max_frames:
            break

    t_global1 = time.perf_counter()
    cap.release()
    backend.close()

    total_s = (t_global1 - t_global0)
    report = {
        "global": {
            "decoded_frames": float(decoded),
            "processed_frames_total": float(processed),
            "warmup_frames": float(warmup_frames),
            "effective_frames": float(effective),
            "total_time_s": float(total_s),
            "end_to_end_fps": float(effective / total_s) if total_s > 0 else 0.0,
        },
        "decode": s_decode.summary(),
        "preprocess": s_pre.summary(),
        "infer": s_infer.summary(),
        "post": s_post.summary(),
        "e2e_per_frame": s_e2e.summary(),
    }
    return report

def print_report(r: Dict[str, Dict[str, float]]):
    g = r["global"]
    print("\n=== Video Benchmark Report ===")
    print(f"decoded_frames          : {int(g['decoded_frames'])}")
    print(f"processed_frames_total  : {int(g['processed_frames_total'])}")
    print(f"warmup_frames           : {int(g['warmup_frames'])}")
    print(f"effective_frames        : {int(g['effective_frames'])}")
    print(f"total_time_s            : {g['total_time_s']:.3f}")
    print(f"end_to_end_fps          : {g['end_to_end_fps']:.3f}")

    def blk(name: str):
        s = r[name]
        if s.get("count", 0) == 0:
            print(f"\n[{name}] no samples")
            return
        print(
            f"\n[{name}] count={int(s['count'])}  avg={s['avg_ms']:.3f}ms  "
            f"p50={s['p50_ms']:.3f}ms  p90={s['p90_ms']:.3f}ms  p99={s['p99_ms']:.3f}ms  "
            f"min={s['min_ms']:.3f}ms  max={s['max_ms']:.3f}ms"
        )

    blk("decode")
    blk("preprocess")
    blk("infer")
    blk("post")
    blk("e2e_per_frame")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".onnx for ORT, .engine/.trt for trt_engine")
    ap.add_argument("--video", required=True)
    ap.add_argument("--provider", default="cuda", choices=["cpu", "cuda", "ort_trt", "trt_engine"])
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--width", type=int, default=1376)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--max_frames", type=int, default=0, help="0 means full video (after warmup)")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--include_post", action="store_true")
    ap.add_argument("--e2e_include_decode", action="store_true",
                    help="If set, e2e_per_frame includes decode+pre+infer+post; otherwise pre+infer+post.")
    args = ap.parse_args()

    backend = create_backend(args.model, args.provider)
    report = run_benchmark(
        video_path=args.video,
        backend=backend,
        input_hw=(args.height, args.width),
        warmup_frames=args.warmup,
        max_frames=args.max_frames,
        stride=args.stride,
        include_post=args.include_post,
        e2e_include_decode=args.e2e_include_decode,
    )
    print_report(report)

if __name__ == "__main__":
    main()
