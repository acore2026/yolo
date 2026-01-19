import time
import argparse
import numpy as np
import onnxruntime as ort
import tensorrt as trt
from statistics import mean

def create_session(model_path, provider):
    providers = {
        "cpu": ["CPUExecutionProvider"],
        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "trt": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        "auto": ort.get_available_providers(),
    }[provider]

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        model_path,
        providers=providers,
        sess_options=so,
    )
    print("Session providers:", sess.get_providers())
    return sess


def benchmark_loop(
    sess,
    batch=1,
    h=768,
    w=1376,
    loops=100,
    warmup=20,
):
    input_name = sess.get_inputs()[0].name

    # warmup（不计入统计）
    for _ in range(warmup):
        x = np.random.rand(batch, 3, h, w).astype(np.float32)
        sess.run(None, {input_name: x})

    times = []

    for _ in range(loops):
        x = np.random.rand(batch, 3, h, w).astype(np.float32)

        t0 = time.perf_counter()
        sess.run(None, {input_name: x})
        t1 = time.perf_counter()

        times.append((t1 - t0) * 1000)  # ms

    times = np.array(times)

    metrics = {
        "avg_ms": times.mean(),
        "p50_ms": np.percentile(times, 50),
        "p90_ms": np.percentile(times, 90),
        "p99_ms": np.percentile(times, 99),
        "fps": 1000.0 / times.mean(),
    }
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="path to onnx model")
    parser.add_argument("--provider", default="cuda",
                        choices=["cpu", "cuda", "trt", "auto"])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1376)
    parser.add_argument("--loops", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    sess = create_session(args.model, args.provider)

    metrics = benchmark_loop(
        sess,
        batch=args.batch,
        h=args.height,
        w=args.width,
        loops=args.loops,
        warmup=args.warmup,
    )

    print("\n=== ONNX Runtime Benchmark (loop x) ===")
    for k, v in metrics.items():
        print(f"{k:>8}: {v:.3f}")
