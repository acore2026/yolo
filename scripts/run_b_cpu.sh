#!/bin/bash
# 运行设备B（服务器端，CPU推理）

CONFIG=${1:-configs/b_infer_cpu.yaml}

echo "Starting Device B (Server) with CPU inference, config: $CONFIG"
python apps/device_b_server.py --config "$CONFIG"