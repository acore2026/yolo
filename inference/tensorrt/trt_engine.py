from __future__ import annotations

import os
import logging
from typing import List, Tuple, Any

import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401

from .types import TrtIOInfo


class TrtEngineRunner:
    """
    TensorRT engine loader + execution context + IO buffer manager.
    - Load/deserialize once
    - Allocate IO buffers once
    - Per-infer: H2D -> execute -> D2H
    """

    def __init__(
        self,
        engine_path: str,
        input_shape: Tuple[int, ...],  # e.g. (1,3,640,640)
        logger: logging.Logger,
    ):
        self.log = logger
        self.engine_path = engine_path
        self.input_shape = tuple(input_shape)

        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.trt_logger)

        self.engine = self._load_engine(engine_path)
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.input_idx, self.output_idxs = self._find_io_tensors()
        self.input_name = self.engine.get_tensor_name(self.input_idx)

        self._set_input_shape(self.input_name, self.input_shape)
        self.io_info = self._allocate_io()

        self.log.info(
            f"TRT engine ready: {os.path.basename(engine_path)} | "
            f"input={self.io_info.input_name} {self.io_info.input_shape} | "
            f"outputs={list(zip(self.io_info.output_names, self.io_info.output_shapes))}"
        )

    def _load_engine(self, path: str) -> trt.ICudaEngine:
        if not os.path.exists(path):
            raise FileNotFoundError(f"TensorRT engine not found: {path}")
        with open(path, "rb") as f:
            engine_bytes = f.read()
        engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine")
        return engine

    def _find_io_tensors(self) -> Tuple[int, List[int]]:
        input_idx = -1
        outs: List[int] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                input_idx = i
            else:
                outs.append(i)
        if input_idx < 0:
            raise RuntimeError("No input tensor found in engine")
        if not outs:
            raise RuntimeError("No output tensors found in engine")
        return input_idx, outs

    def _set_input_shape(self, name: str, shape: Tuple[int, ...]) -> None:
        ok = self.context.set_input_shape(name, shape)
        if not ok:
            raise RuntimeError(f"Failed to set input shape: {name} -> {shape}")

    def _allocate_io(self) -> TrtIOInfo:
        in_dtype = trt.nptype(self.engine.get_tensor_dtype(self.input_name))
        in_size = int(np.prod(self.input_shape))
        self.h_input = cuda.pagelocked_empty(in_size, dtype=in_dtype)
        self.d_input = cuda.mem_alloc(self.h_input.nbytes)

        out_names: List[str] = []
        out_shapes: List[Tuple[int, ...]] = []
        out_dtypes: List[Any] = []
        self.h_outputs: List[np.ndarray] = []
        self.d_outputs: List[cuda.DeviceAllocation] = []

        # Bind addresses
        self.context.set_tensor_address(self.input_name, int(self.d_input))

        for out_idx in self.output_idxs:
            out_name = self.engine.get_tensor_name(out_idx)
            out_shape = tuple(self.context.get_tensor_shape(out_name))
            if -1 in out_shape:
                raise RuntimeError(f"Output shape still dynamic after set_input_shape: {out_name} {out_shape}")

            out_dtype = trt.nptype(self.engine.get_tensor_dtype(out_name))
            out_size = int(np.prod(out_shape))

            h_out = cuda.pagelocked_empty(out_size, dtype=out_dtype)
            d_out = cuda.mem_alloc(h_out.nbytes)

            self.context.set_tensor_address(out_name, int(d_out))

            out_names.append(out_name)
            out_shapes.append(out_shape)
            out_dtypes.append(out_dtype)
            self.h_outputs.append(h_out)
            self.d_outputs.append(d_out)

        return TrtIOInfo(
            input_name=self.input_name,
            input_shape=self.input_shape,
            output_names=out_names,
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )

    def infer(self, input_nchw: np.ndarray) -> List[np.ndarray]:
        """
        input_nchw must match input_shape and dtype compatible with engine input.
        Returns list of outputs as numpy arrays with proper shapes.
        """
        if tuple(input_nchw.shape) != self.input_shape:
            raise ValueError(f"input shape mismatch: got {input_nchw.shape}, expect {self.input_shape}")

        # Copy input to pagelocked host
        np.copyto(self.h_input, input_nchw.ravel())

        # H2D
        cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)

        ok = self.context.execute_async_v3(stream_handle=int(self.stream.handle))
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")

        # D2H
        for h_out, d_out in zip(self.h_outputs, self.d_outputs):
            cuda.memcpy_dtoh_async(h_out, d_out, self.stream)

        self.stream.synchronize()

        outs: List[np.ndarray] = []
        for h_out, shape in zip(self.h_outputs, self.io_info.output_shapes):
            outs.append(np.array(h_out, copy=False).reshape(shape))
        return outs
