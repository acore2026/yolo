# inference/trt/detector.py
"""
TensorRT推理后端
- 兼容 TRT8/9 legacy bindings (execute_async_v2 / execute_v2)
- 兼容 TRT10 tensor I/O (set_tensor_address + execute_async_v3)
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
from av import VideoFrame

import time

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError:
    trt = None
    cuda = None

from inference.common.types import Det, Shape
from inference.common.preprocess import preprocess_frame
from inference.common.postprocess import postprocess_detections
from inference.models.adapters import YOLOAdapter

logger = logging.getLogger(__name__)


# -----------------------------
# Robust tensor/binding enumeration
# -----------------------------
def _nb_io_tensors(engine):
    # TRT10/9 常见：num_io_tensors 或 getNbIOTensors
    if hasattr(engine, "num_io_tensors"):
        try:
            return int(engine.num_io_tensors)
        except Exception:
            pass
    for fn in ("getNbIOTensors", "getNbIoTensors", "get_nb_io_tensors", "get_nb_iotensors"):
        if hasattr(engine, fn):
            try:
                return int(getattr(engine, fn)())
            except Exception:
                pass
    return None


def _iter_io_tensors(engine):
    """
    目标：不触发任何越界调用（避免 TRT 打 ERROR 日志）
    优先走：getNbIOTensors() + getIOTensorName(i)
    """
    # 1) 优先：用 n 限定范围，彻底避免 probe 越界
    n = _nb_io_tensors(engine)
    if n is not None:
        if hasattr(engine, "get_io_tensor_name"):
            for i in range(n):
                yield engine.get_io_tensor_name(i)
            return
        if hasattr(engine, "getIOTensorName"):
            for i in range(n):
                yield engine.getIOTensorName(i)
            return

    # 2) 次优：get_tensor_name(i)（有些版本不区分 IO，但通常不会像 getIOTensorName 那样越界就打 ERROR）
    if hasattr(engine, "get_tensor_name"):
        i = 0
        while True:
            try:
                name = engine.get_tensor_name(i)
            except Exception:
                break
            if not name:
                break
            yield name
            i += 1
        return

    # 3) legacy bindings
    if hasattr(engine, "num_bindings") and hasattr(engine, "get_binding_name"):
        for i in range(engine.num_bindings):
            yield engine.get_binding_name(i)
        return

    raise RuntimeError("Cannot enumerate engine tensors/bindings with this TensorRT binding.")

def _is_input_tensor(engine, name: str, idx_fallback: Optional[int] = None) -> bool:
    # tensor-mode API
    if hasattr(engine, "get_tensor_mode"):
        try:
            return engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
        except Exception:
            pass
    # legacy binding fallback
    if idx_fallback is not None and hasattr(engine, "binding_is_input"):
        return bool(engine.binding_is_input(idx_fallback))
    return False


def _get_tensor_shape(engine, context, name: str, idx_fallback: Optional[int] = None) -> Tuple[int, ...]:
    # context shape（动态 shape 时更可信）
    if hasattr(context, "get_tensor_shape"):
        try:
            s = tuple(context.get_tensor_shape(name))
            if s and all(isinstance(x, (int, np.integer)) for x in s):
                return s
        except Exception:
            pass
    # engine shape（可能含 -1）
    if hasattr(engine, "get_tensor_shape"):
        try:
            return tuple(engine.get_tensor_shape(name))
        except Exception:
            pass
    # legacy binding shape
    if idx_fallback is not None and hasattr(engine, "get_binding_shape"):
        return tuple(engine.get_binding_shape(idx_fallback))
    raise RuntimeError(f"Cannot get shape for tensor/binding: {name}")


def _get_tensor_dtype(engine, name: str, idx_fallback: Optional[int] = None):
    if hasattr(engine, "get_tensor_dtype"):
        try:
            return trt.nptype(engine.get_tensor_dtype(name))
        except Exception:
            pass
    if idx_fallback is not None and hasattr(engine, "get_binding_dtype"):
        return trt.nptype(engine.get_binding_dtype(idx_fallback))
    raise RuntimeError(f"Cannot get dtype for tensor/binding: {name}")


# -----------------------------
# Execute wrapper for TRT8~10
# -----------------------------
def _supports_execute_async_v3(context) -> bool:
    return hasattr(context, "execute_async_v3") and hasattr(context, "set_tensor_address")


def _execute(context, bindings, stream) -> None:
    """
    优先走 TRT10 tensor I/O：execute_async_v3(stream_handle)
    否则走 legacy：execute_async_v2(bindings, stream_handle) 或 execute_v2(bindings)
    """
    if _supports_execute_async_v3(context):
        context.execute_async_v3(stream_handle=stream.handle)
        return

    if hasattr(context, "execute_async_v2"):
        context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
        return

    if hasattr(context, "execute_v2"):
        # execute_v2 是同步的；这里仍可用 stream 做 memcpy 异步 + execute 同步
        context.execute_v2(bindings=bindings)
        return

    raise RuntimeError("No supported execute API found on IExecutionContext (v2/v3).")


class TensorRTDetector:
    """TensorRT检测器"""

    def __init__(
        self,
        engine_path: str,
        input_size: Tuple[int, int] = (640, 640),
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        text_prompts: Optional[List[str]] = None,
        labels: Optional[List[str]] = None,
    ):
        if trt is None:
            raise ImportError("TensorRT not installed. Install TensorRT and pycuda.")

        self.engine_path = Path(engine_path)
        if not self.engine_path.exists():
            raise FileNotFoundError(f"Engine file not found: {engine_path}")

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.text_prompts = text_prompts or []
        self.labels = labels or []

        logger.info(f"Loading TensorRT engine: {engine_path}")
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        with open(self.engine_path, "rb") as f:
            engine_data = f.read()

        self.engine = self.runtime.deserialize_cuda_engine(engine_data)
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine")

        self.context = self.engine.create_execution_context()

        # 打印 IO tensors（不会再越界）
        names = list(_iter_io_tensors(self.engine))
        # print("[TRT] tensors:", names)
        # for n in names:
        #     try:
        #         if hasattr(self.engine, "get_tensor_shape"):
        #             print("[TRT] engine shape", n, tuple(self.engine.get_tensor_shape(n)))
        #     except Exception as e:
        #         print("[TRT] engine shape err", n, e)

        # ===== 关键：以 engine 输入 shape 作为实际 input_size（避免你现在 640x640 vs 704x1248 不一致）=====
        # 约定模型输入名优先取第一个 INPUT tensor
        input_name = None
        for n in names:
            if _is_input_tensor(self.engine, n, idx_fallback=None):
                input_name = n
                break
        if input_name is None:
            # fallback：常见 YOLO 输入叫 images
            input_name = "images" if "images" in names else names[0]

        in_shape = _get_tensor_shape(self.engine, self.context, input_name, idx_fallback=None)
        # in_shape: (N,C,H,W)
        if len(in_shape) == 4 and all(d > 0 for d in in_shape):
            H, W = int(in_shape[2]), int(in_shape[3])
            self.input_size = (H, W)  # (width, height)
        else:
            # 动态 shape 场景：仍用用户传入 input_size（但你必须在这里 set shape）
            self.input_size = input_size

        logger.info(f"[TRT] resolved input_size from engine: {self.input_size}")

        # 分配GPU内存（会缓存 inputs/outputs 的 name/shape/dtype）
        self.inputs, self.outputs, self.bindings, self.stream, self.name2rec = self._allocate_buffers()

        # TRT10 tensor I/O：绑定 device ptr 到 tensor name（一次性绑定即可）
        if _supports_execute_async_v3(self.context):
            for rec in (self.inputs + self.outputs):
                self.context.set_tensor_address(rec["name"], int(rec["device"]))

        # 适配器
        self.adapter = YOLOAdapter(
            model_type="yolo_world",
            text_prompts=self.text_prompts,
        )

        logger.info(f"TensorRT detector initialized: input_size={self.input_size}")

        self.frame_count = 0  # 用于计数处理的帧数
        # 用于存储各项平均耗时
        self.stats = {
            "preprocess": 0,
            "inference": 0,
            "postprocess": 0,
            "total": 0
        }

    def _allocate_buffers(self):
        inputs: List[Dict[str, Any]] = []
        outputs: List[Dict[str, Any]] = []
        stream = cuda.Stream()

        names = list(_iter_io_tensors(self.engine))

        # legacy bindings 映射：name->index，用于 dtype/shape 兜底
        name_to_idx = {}
        if hasattr(self.engine, "num_bindings") and hasattr(self.engine, "get_binding_name"):
            for i in range(self.engine.num_bindings):
                name_to_idx[self.engine.get_binding_name(i)] = i

        # bindings 指针数组：仅 legacy execute_v2/async_v2 需要（必须按 binding index 顺序）
        bindings = None
        if hasattr(self.engine, "num_bindings"):
            bindings = [0] * int(self.engine.num_bindings)
        else:
            bindings = []

        name2rec: Dict[str, Dict[str, Any]] = {}

        for name in names:
            idx = name_to_idx.get(name, None)

            # 如果 tensor-mode API 可用，过滤掉非 IO tensor
            if hasattr(self.engine, "get_tensor_mode"):
                try:
                    mode = self.engine.get_tensor_mode(name)
                    if mode not in (trt.TensorIOMode.INPUT, trt.TensorIOMode.OUTPUT):
                        continue
                except Exception:
                    pass

            is_input = _is_input_tensor(self.engine, name, idx_fallback=idx)
            dtype = _get_tensor_dtype(self.engine, name, idx_fallback=idx)
            shape = _get_tensor_shape(self.engine, self.context, name, idx_fallback=idx)

            if any(int(d) == -1 for d in shape):
                raise RuntimeError(
                    f"Tensor shape unresolved for '{name}': {shape}. "
                    f"Dynamic shape requires setting input shape before allocating buffers."
                )

            size = int(trt.volume(shape))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)

            rec = {"name": name, "host": host_mem, "device": device_mem, "shape": tuple(int(x) for x in shape), "dtype": dtype}
            name2rec[name] = rec

            if bindings is not None and idx is not None:
                bindings[idx] = int(device_mem)

            if is_input:
                inputs.append(rec)
            else:
                outputs.append(rec)

        return inputs, outputs, bindings, stream, name2rec

    def infer(self, frame: VideoFrame) -> List[Det]:
        start_time = time.perf_counter()

        # 预处理（这里用已对齐的 self.input_size）
        preprocess_start = time.perf_counter()
        original_shape = Shape(width=frame.width, height=frame.height)
        preprocessed, scale, pad = preprocess_frame(
            frame,
            input_size=self.input_size,
            normalize=True,
        )
        # print(f"original_shape: {original_shape}")
        # print(f"input_size: {self.input_size}")
        # 输入拷贝
        preprocessed_flat = np.ascontiguousarray(preprocessed.ravel(), dtype=np.float32)
        np.copyto(self.inputs[0]["host"], preprocessed_flat)

        cuda.memcpy_htod_async(self.inputs[0]["device"], self.inputs[0]["host"], self.stream)
        preprocess_time = (time.perf_counter() - preprocess_start) * 1000

        # 执行推理（自动适配 v2 / v3）
        inference_start = time.perf_counter()
        _execute(self.context, self.bindings, self.stream)
        inference_time = (time.perf_counter() - inference_start) * 1000

        # 输出拷贝回 host + reshape（直接使用 outputs 中缓存的 shape，禁止再用 legacy binding API）
        postprocess_start = time.perf_counter()
        reshaped_outputs = []
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host"], out["device"], self.stream)
        self.stream.synchronize()

        for out in self.outputs:
            reshaped_outputs.append(out["host"].reshape(out["shape"]))

        # adapter
        outputs = self.adapter.process_outputs(reshaped_outputs, original_shape)

        # postprocess
        detections = postprocess_detections(
            outputs=outputs[0] if isinstance(outputs, list) else outputs,
            original_shape=original_shape,
            input_shape=self.input_size,
            scale=scale,
            pad=pad,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            labels=self.labels,
        )

        postprocess_time = (time.perf_counter() - postprocess_start) * 1000
        total_time = (time.perf_counter() - start_time) * 1000

        # 累加统计数据
        self.frame_count += 1
        self.stats["preprocess"] += preprocess_time
        self.stats["inference"] += inference_time
        self.stats["postprocess"] += postprocess_time
        self.stats["total"] += total_time

        # 每 50 次打印一次平均报表
        if self.frame_count % 50 == 0:
            avg = {k: v / 50 for k, v in self.stats.items()}
            logger.info(
                f"\n--- 性能报表 (第 {self.frame_count} 帧) ---\n"
                f"预处理耗时: {avg['preprocess']:.2f} ms\n"
                f"纯推理耗时: {avg['inference']:.2f} ms\n"
                f"后处理耗时: {avg['postprocess']:.2f} ms\n"
                f"---------------------------\n"
                f"单帧处理总耗时: {avg['total']:.2f} ms (约 {1000 / avg['total']:.1f} FPS)\n"
            )
            # 重置统计
            self.stats = {k: 0 for k in self.stats}

        return detections

    def warmup(self, iterations: int = 1) -> None:
        import time
        logger.info(f"Warming up TensorRT engine ({iterations} iterations)...")
        start_time = time.time()

        dummy_input = np.zeros((1, 3, self.input_size[1], self.input_size[0]), dtype=np.float32)
        dummy_input_flat = np.ascontiguousarray(dummy_input.ravel(), dtype=np.float32)

        for i in range(iterations):
            try:
                np.copyto(self.inputs[0]["host"], dummy_input_flat)
                cuda.memcpy_htod_async(self.inputs[0]["device"], self.inputs[0]["host"], self.stream)
                _execute(self.context, self.bindings, self.stream)
                self.stream.synchronize()
            except Exception as e:
                logger.warning(f"Warmup iteration {i+1} failed: {e}")

        elapsed = time.time() - start_time
        logger.info(f"TensorRT engine warmup completed in {elapsed:.2f}s")
