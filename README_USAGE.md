# WebRTC实时推理系统使用指南

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 模型转换（如果使用.pt模型）

```bash
# 转换为ONNX
python scripts/model_conversion/convert_yolo_world.py \
    --pt_path assets/models/yolov8s-worldv2.pt \
    --input_size 1120 832 \
    --opset_version 12 \
    --to_onnx \
    --text_prompts "dog"

# 转换为TensorRT（需要GPU）
python scripts/model_conversion/convert_yolo_world.py \
    --pt_path assets/models/yolov8s-worldv2.pt \
    --to_tensorrt \
    --input_size 1120 832 \
    --text_prompts "dog" \
    --fp16
```

### 3. 启动设备B（服务器端）

```bash
# CPU推理
python apps/device_b_server.py --config configs/b_infer_cpu.yaml

# GPU推理
python apps/device_b_server.py --config configs/b_infer_gpu.yaml
```

### 4. 启动设备A（发送端）

```bash
# 基本模式（仅接收检测结果）
python apps/device_a_sender.py --config configs/a_sender_file.yaml

# 视频回传模式（接收带检测框的视频）
python apps/device_a_sender.py --config configs/a_sender_with_feedback.yaml
```

## 配置文件说明

### 设备A配置 (a_sender_file.yaml)

```yaml
device:
  type: "sender"
  
webrtc:
  signaling_url: "http://localhost:8000/offer"
  
video:
  input_path: "assets/video/video.mp4"
  meta_every_n: 1
  
feedback:
  receive_video: false  # 是否接收回传视频
  display_video: false  # 是否显示视频
  save_video: false    # 是否保存视频
```

### 设备B配置 (b_infer_cpu.yaml)

```yaml
device:
  type: "server"
  
server:
  host: "0.0.0.0"
  port: 8000
  
inference:
  backend: "onnx"  # 或 "tensorrt"
  device: "cpu"    # 或 "cuda"
  model_path: "assets/models/yolov8s-worldv2.onnx"
  text_prompts: ["person in black", "white car"]
  confidence_threshold: 0.5
  iou_threshold: 0.45
  input_size: [640, 640]
```

## 功能特性

### 1. 支持YOLO-World文本提示

YOLO-World支持自定义文本提示进行检测，例如：
- `"person in black"` - 检测穿黑色衣服的人
- `"white car"` - 检测白色汽车
- `"red bicycle"` - 检测红色自行车

在配置文件的 `inference.text_prompts` 中设置。

### 2. 视频回传和可视化

设备A可以接收设备B回传的带检测框的视频：
- `receive_video: true` - 启用视频回传
- `display_video: true` - 实时显示视频窗口
- `save_video: true` - 保存视频到文件

### 3. 双推理后端支持

- **ONNX Runtime**: 支持CPU和CUDA
- **TensorRT**: 高性能GPU推理，支持FP16/INT8

### 4. 实时性能监控

系统自动输出：
- 端到端延迟统计（p50/p95/p99）
- 推理帧率
- 丢帧率
- 上行+推理延迟
- 下行延迟

## 故障排除

### 模型文件未找到

确保模型文件路径正确，并且已经完成模型转换。

### CUDA不可用

如果使用GPU推理但CUDA不可用，系统会自动回退到CPU。

### 视频文件无法打开

检查视频文件路径和格式，确保是有效的视频文件。

### 检测结果为空

检查：
1. 文本提示是否与模型转换时一致
2. 置信度阈值是否设置过高
3. 模型是否正确加载