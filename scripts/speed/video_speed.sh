# python scripts/speed/benchmark_video_onnx.py \
#   --model assets/models/yolov8s-worldv2.onnx \
#   --video assets/videos/demo_video.mp4 \
#   --provider cuda \
#   --height 768 --width 1376 \
#   --warmup 30 \
#   --max_frames 0 \
#   --stride 1


python scripts/speed/benchmark_video_onnx.py \
  --model assets/models/yolov8s-worldv2.onnx \
  --video assets/videos/demo_video.mp4 \
  --provider cuda \
  --height 768 --width 1376 \
  --warmup 30 \
  --max_frames 0 \
  --stride 1

python scripts/speed/benchmark_video_onnx_v1.py \
  --model assets/models/yolov8s-worldv2.trt \
  --provider trt_engine \
  --video /path/to/video.mp4 \
  --height 768 --width 1376 \
  --warmup 30
