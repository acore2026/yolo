# 模型转换脚本使用说明

## YOLOv8s-worldv2.pt 模型转换

### 前置要求

1. 安装依赖：
```bash
pip install ultralytics onnxruntime tensorrt pycuda
```

2. 准备模型文件：
   - 将 `yolov8s-worldv2.pt` 放在 `assets/models/` 目录下

### 转换为ONNX

```bash
python scripts/model_conversion/convert_yolo_world.py \
    --pt_path assets/models/yolov8s-worldv2.pt \
    --output_dir assets/models \
    --to_onnx \
    --text_prompts "person in pink" "white car" "red bicycle" \
    --input_size 768 1376 \
    --opset_version 17
```

### 转换为TensorRT

```bash
python scripts/model_conversion/convert_yolo_world.py \
    --pt_path assets/models/yolov8s-worldv2.pt \
    --output_dir assets/models \
    --to_tensorrt \
    --text_prompts "person in pink" "white car" "red bicycle" \
    --input_size 640 640 \
    --fp16 \
    --workspace_size 2147483648
```

### 同时转换为ONNX和TensorRT

```bash
python scripts/model_conversion/convert_yolo_world.py \
    --pt_path assets/models/yolov8s-worldv2.pt \
    --output_dir assets/models \
    --to_onnx \
    --to_tensorrt \
    --text_prompts "person in black" "white car" "red bicycle"
```

### 参数说明

- `--pt_path`: PyTorch模型文件路径（必需）
- `--output_dir`: 输出目录（默认：assets/models）
- `--to_onnx`: 转换为ONNX格式
- `--to_tensorrt`: 转换为TensorRT格式
- `--text_prompts`: YOLO-World文本提示列表（支持自定义检测目标）
- `--input_size`: 输入尺寸 [width height]（默认：640 640）
- `--opset_version`: ONNX opset版本（默认：11）
- `--fp16`: 使用FP16精度（TensorRT）
- `--workspace_size`: TensorRT工作空间大小（字节，默认：1GB）

### 注意事项

1. **文本提示**：YOLO-World支持自定义文本提示，例如：
   - `"person in black"` - 检测穿黑色衣服的人
   - `"white car"` - 检测白色汽车
   - `"red bicycle"` - 检测红色自行车

2. **模型转换时间**：
   - ONNX转换：通常需要几分钟
   - TensorRT转换：可能需要10-30分钟，取决于GPU性能

3. **TensorRT要求**：
   - 需要NVIDIA GPU
   - 需要安装TensorRT和CUDA
   - 建议使用FP16精度以提升性能

4. **模型兼容性**：
   - 转换后的模型需要在配置文件中指定正确的路径
   - 文本提示必须与转换时使用的提示一致