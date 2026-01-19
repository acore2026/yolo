#!/bin/bash
# 运行设备B（服务器端，GPU推理）

CONFIG=${1:-configs/b_infer_gpu.yaml}
# CONFIG=${1:-configs/b_infer_gpu_onnx.yaml}

echo "Starting Device B (Server) with GPU inference, config: $CONFIG"
python apps/device_b_server.py --config "$CONFIG"