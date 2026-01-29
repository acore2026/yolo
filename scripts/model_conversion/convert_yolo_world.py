# scripts/model_conversion/convert_yolo_world.py
"""
YOLOv8s-worldv2.pt 模型转换脚本
将PyTorch模型转换为ONNX和TensorRT格式
"""
from __future__ import annotations
import argparse
import logging
from pathlib import Path
import sys

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def convert_pt_to_onnx(
    pt_path: str,
    onnx_path: str,
    input_size: tuple = (640, 640),
    opset_version: int = 12,
    simplify: bool = True,
    text_prompts: list = None,
) -> None:
    """
    将PyTorch模型转换为ONNX格式
    
    Args:
        pt_path: PyTorch模型路径 (.pt)
        onnx_path: 输出ONNX模型路径
        input_size: 输入尺寸 (width, height)
        opset_version: ONNX opset版本
        simplify: 是否简化模型
        text_prompts: YOLO-World文本提示列表
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics not installed. Install with: pip install ultralytics")
        raise
    
    logger.info(f"Loading PyTorch model from {pt_path}")
    model = YOLO(pt_path)
    
    # 如果是YOLO-World模型，设置文本提示
    if text_prompts and hasattr(model, 'set_classes'):
        logger.info(f"Setting text prompts: {text_prompts}")
        model.set_classes(text_prompts)
    
    logger.info(f"Exporting to ONNX: {onnx_path}")
    model.export(
        format='onnx',
        imgsz=input_size,
        opset=opset_version,
        simplify=simplify,
        dynamic=False,  # 固定输入尺寸以提高性能
    )
    
    # 重命名输出文件
    output_file = Path(pt_path).parent / f"{Path(pt_path).stem}.onnx"
    if output_file.exists():
        import shutil
        shutil.move(str(output_file), onnx_path)
        logger.info(f"ONNX model saved to {onnx_path}")
    else:
        logger.warning(f"Expected ONNX file not found at {output_file}")


def convert_onnx_to_tensorrt(
    onnx_path: str,
    trt_path: str,
    input_size: tuple = (640, 640),
    fp16: bool = True,
    int8: bool = False,
    workspace_size: int = 1073741824,  # 1GB
) -> None:
    """
    将ONNX模型转换为TensorRT引擎
    
    Args:
        onnx_path: ONNX模型路径
        trt_path: 输出TensorRT引擎路径
        input_size: 输入尺寸 (width, height)
        fp16: 是否使用FP16精度
        int8: 是否使用INT8精度
        workspace_size: TensorRT工作空间大小（字节）
    """
    try:
        import tensorrt as trt
        import numpy as np
    except ImportError:
        logger.error("TensorRT not installed. Install TensorRT and tensorrt package.")
        raise
    
    logger.info(f"Loading ONNX model: {onnx_path}")
    logger.info(f"Converting to TensorRT: {trt_path}")
    
    # 创建TensorRT logger和builder
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # 解析ONNX模型
    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            for error in range(parser.num_errors):
                logger.error(parser.get_error(error))
            raise RuntimeError("ONNX parsing failed")
    
    # 配置builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("Using FP16 precision")
    
    if int8 and builder.platform_has_fast_int8:
        config.set_flag(trt.BuilderFlag.INT8)
        logger.info("Using INT8 precision")
    
    # 设置输入形状
    input_tensor = network.get_input(0)
    profile = builder.create_optimization_profile()
    profile.set_shape(
        input_tensor.name,
        (1, 3, input_size[0], input_size[1]),  # (batch, channels, height, width)
        (1, 3, input_size[0], input_size[1]),
        (1, 3, input_size[0], input_size[1]),
    )
    config.add_optimization_profile(profile)
    
    # 构建引擎
    logger.info("Building TensorRT engine (this may take a while)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        raise RuntimeError("TensorRT engine build failed")
    
    # 保存引擎
    with open(trt_path, 'wb') as f:
        f.write(serialized_engine)
    
    logger.info(f"TensorRT engine saved to {trt_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert YOLOv8s-worldv2.pt to ONNX and TensorRT")
    parser.add_argument("--pt_path", required=True, help="Path to .pt model file")
    parser.add_argument("--onnx_path", required=True, help="Path to .onnx model file")
    parser.add_argument("--output_dir", default="assets/models", help="Output directory")
    parser.add_argument("--to_onnx", action="store_true", help="Convert to ONNX")
    parser.add_argument("--to_tensorrt", action="store_true", help="Convert to TensorRT")
    parser.add_argument("--input_size", type=int, nargs=2, default=[640, 640], help="Input size [width, height]")
    parser.add_argument("--text_prompts", nargs="+", default=["person", "car", "bicycle"], 
                       help="YOLO-World text prompts")
    parser.add_argument("--opset_version", type=int, default=11, help="ONNX opset version")
    parser.add_argument("--fp16", action="store_true", default=True, help="Use FP16 for TensorRT")
    parser.add_argument("--workspace_size", type=int, default=1073741824, help="TensorRT workspace size (bytes)")
    
    args = parser.parse_args()
    
    pt_path = Path(args.pt_path)
    if not pt_path.exists():
        logger.error(f"Model file not found: {pt_path}")
        return
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model_name = pt_path.stem
    input_size = tuple(args.input_size)
    
    # 转换为ONNX
    if args.to_onnx or (not args.to_tensorrt):
        onnx_path = output_dir / f"{model_name}.onnx"
        logger.info("=" * 50)
        logger.info("Converting to ONNX...")
        logger.info("=" * 50)
        convert_pt_to_onnx(
            pt_path=str(pt_path),
            onnx_path=str(onnx_path),
            input_size=input_size,
            opset_version=args.opset_version,
            text_prompts=args.text_prompts,
        )
    
    # 转换为TensorRT
    if args.to_tensorrt:
        onnx_path = output_dir / f"{model_name}.onnx"
        if not onnx_path.exists():
            logger.warning(f"ONNX file not found: {onnx_path}, converting first...")
            convert_pt_to_onnx(
                pt_path=str(pt_path),
                onnx_path=str(onnx_path),
                input_size=input_size,
                opset_version=args.opset_version,
                text_prompts=args.text_prompts,
            )
        
        trt_path = output_dir / f"{model_name}.trt"
        logger.info("=" * 50)
        logger.info("Converting to TensorRT...")
        logger.info("=" * 50)
        convert_onnx_to_tensorrt(
            onnx_path=str(onnx_path),
            trt_path=str(trt_path),
            input_size=input_size,
            fp16=args.fp16,
            workspace_size=args.workspace_size,
        )
    
    logger.info("=" * 50)
    logger.info("Conversion completed!")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()