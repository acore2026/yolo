# python test/run_yoloworld_onnx_video.py \
#   --onnx /root/webrtc-realtime-infer/assets/models/yolov8l-worldv2.onnx \
#   --video /root/webrtc-realtime-infer/assets/videos/demo_video.mp4 \
#   --outdir /root/webrtc-realtime-infer/assets/outputs \
#   --imgsz 768,1376 \
#   --conf 0.25 \
#   --iou 0.45 \
#   --classes "person in pink" \
#   --save_vis


python test/run_yoloworld_pt_video.py \
  --pt /root/webrtc-realtime-infer/assets/models/yolov8l-worldv2.pt \
  --video /root/webrtc-realtime-infer/assets/videos/demo_video.mp4 \
  --outdir /root/webrtc-realtime-infer/assets/outputs \
  --classes "person in pink" \
  --imgsz 768,1376 \
  --conf 0.25 \
  --iou 0.45 \
  --device 0 \
  --save_vis
