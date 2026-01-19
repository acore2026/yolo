# python scripts/speed/benchmark_speed.py \
#   --model assets/models/yolov8s-worldv2.onnx \
#   --provider cpu \
#   --height 768 \
#   --width 1376

python scripts/speed/benchmark_speed.py \
  --model assets/models/yolov8s-worldv2.trt \
  --provider trt \
  --height 768 \
  --width 1376


# python scripts/speed/benchmark_speed.py \
#   --model assets/models/yolov8s-worldv2.onnx \
#   --provider cuda \
#   --height 768 \
#   --width 1376

# python scripts/speed/benchmark_speed.py \
#   --model assets/models/yolov8l-worldv2.onnx \
#   --provider cuda \
#   --height 768 \
#   --width 1376