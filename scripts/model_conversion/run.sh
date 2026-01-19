# python scripts/model_conversion/convert_yolo_world.py \
#     --pt_path assets/models/yolov8l-worldv2.pt \
#     --output_dir assets/models \
#     --to_onnx \
#     --text_prompts "person in pink" \
#     --input_size 768 1376 \
#     --opset_version 18

# python scripts/model_conversion/convert_yolo_world.py \
#     --pt_path assets/models/yolov8l-worldv2.pt \
#     --output_dir assets/models \
#     --to_onnx \
#     --text_prompts "person in pink" "white car" "red bicycle" \
#     --input_size 768 1376 \
#     --opset_version 17

# python scripts/model_conversion/convert_yolo_world.py \
#     --pt_path assets/models/yolov8s-worldv2.pt \
#     --output_dir assets/models \
#     --to_tensorrt \
#     --text_prompts "person in pink" "white car" "red bicycle" \
#     --input_size 768 1376 \
#     --fp16 \
#     --workspace_size 2147483648


# python scripts/model_conversion/convert_yolo_world.py \
#     --pt_path assets/models/yolov8l-worldv2-resize.pt \
#     --output_dir assets/models \
#     --to_onnx \
#     --text_prompts "dog" \
#     --input_size 384 640 \
#     --opset_version 18

# python scripts/model_conversion/convert_yolo_world.py \
#     --pt_path assets/models/yolov8l-worldv2.pt \
#     --output_dir assets/models \
#     --to_onnx \
#     --text_prompts "dog" \
#     --input_size 704 1248 \
#     --opset_version 18

# python scripts/model_conversion/convert_yolo_world.py \
#     --pt_path assets/models/yolov8s-worldv2-resize.pt \
#     --output_dir assets/models \
#     --to_onnx \
#     --text_prompts "dog" \
#     --input_size 384 640 \
#     --opset_version 18

python scripts/model_conversion/convert_yolo_world.py \
    --pt_path assets/models/yolov8s-worldv2.pt \
    --output_dir assets/models \
    --to_onnx \
    --text_prompts "dog" \
    --input_size 704 1248 \
    --opset_version 18