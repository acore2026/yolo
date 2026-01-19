#!/bin/bash
# 运行设备A（发送端）

# CONFIG=${1:-configs/a_sender_file.yaml}

# CONFIG=${1:-configs/a_sender_with_feedback.yaml}

CONFIG=${1:-configs/a_sender_save_annotated.yaml}

echo "Starting Device A (Sender) with config: $CONFIG"
python apps/device_a_sender.py --config "$CONFIG"