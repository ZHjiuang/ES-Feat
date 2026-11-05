import argparse
import os
import sys

import torch
import torch.nn as nn
from e2cnn import nn as e2nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_cnn import ESFeatModel


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def recursive_convert(module):
    """
    Recursively traverse an e2cnn model and bake equivariant layers into standard
    PyTorch layers (`nn.Conv2d`, `nn.BatchNorm2d`, `nn.ReLU`, `nn.AvgPool2d`, `nn.Sigmoid`).
    """
    for name, child in module.named_children():
        child_type_str = str(type(child))

        # 1. Replace e2nn.SequentialModule containers with standard nn.Sequential
        if "SequentialModule" in child_type_str:
            print(f"  [Container] Entering {name}...")
            recursive_convert(child)

            new_seq = nn.Sequential()
            for sub_name, sub_module in child.named_children():
                new_seq.add_module(sub_name, sub_module)

            setattr(module, name, new_seq)
            print(f"  [Container] Replaced {name} with nn.Sequential")
            continue

        # 2. Convert atomic equivariant modules
        if isinstance(child, e2nn.EquivariantModule):
            if "PointwiseNonLinearity" in child_type_str:
                print(f"    [Convert] {name}: PointwiseNonLinearity(p_sigmoid) -> nn.Sigmoid")
                setattr(module, name, nn.Sigmoid())
                continue

            if "PointwiseAvgPoolAntialiased" in child_type_str:
                print(f"    [Convert] {name}: PointwiseAvgPoolAntialiased -> nn.AvgPool2d")
                setattr(module, name, nn.AvgPool2d(kernel_size=2, stride=2))
                continue

            try:
                exported_child = child.export()
                setattr(module, name, exported_child)
            except Exception as e:
                print(f"    [Error] Failed to export {name} ({child_type_str}): {e}")
        else:
            recursive_convert(child)


def export_onnx(weights_path, onnx_path, img_size=512):
    """Load ESFeat-S weights, bake e2cnn layers into standard PyTorch CNN, and export to ONNX."""
    print(f"Loading ESFeat-S weights from: {weights_path}")
    model = ESFeatModel(deploy=False)

    ckpt = torch.load(weights_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    model.load_state_dict(ckpt)
    model.eval()

    print("Baking equivariant structure into standard CNN layers...")
    recursive_convert(model)

    # Enable deploy mode across all submodules
    model.deploy = True
    model.backbone.deploy = True
    for m in model.modules():
        if hasattr(m, "deploy"):
            m.deploy = True

    print(f"Exporting ONNX model to: {onnx_path}")
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    dummy_input = torch.randn(1, 3, img_size, img_size)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        opset_version=12,
        input_names=["input"],
        output_names=["descriptors", "keypoints", "heatmap", "offset"],
        do_constant_folding=True,
    )
    print(f"ONNX export finished: {onnx_path}")


def convert_rknn(onnx_path, rknn_path, target_platform="rk3588"):
    """Convert exported ONNX model to RKNN format."""
    try:
        from rknn.api import RKNN
    except ImportError:
        print("RKNN Toolkit (`rknn.api`) is not installed in the current environment; skipping RKNN build.")
        return

    rknn = RKNN(verbose=True)

    print("--> Configuring RKNN...")
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[1, 1, 1]],
        target_platform=target_platform,
        float_dtype="float16",
        optimization_level=3,
    )

    print(f"--> Loading ONNX model: {onnx_path}")
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print("Failed to load ONNX model!")
        return

    print("--> Building RKNN model (FP16)...")
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        print("Failed to build RKNN model!")
        return

    print(f"--> Exporting RKNN model to: {rknn_path}")
    ret = rknn.export_rknn(rknn_path)
    if ret != 0:
        print("Failed to export RKNN model!")
        return

    rknn.release()
    print("--> RKNN conversion succeeded!")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert ESFeat-S PyTorch weights to ONNX and RKNN.")
    parser.add_argument(
        "--weights",
        type=str,
        default=os.path.join(PROJECT_ROOT, "weights", "esfeat_s.pth"),
        help="Path to the trained ESFeat-S (.pth) checkpoint.",
    )
    parser.add_argument(
        "--onnx",
        type=str,
        default=os.path.join(PROJECT_ROOT, "weights", "esfeat_512.onnx"),
        help="Output path for the baked ONNX model.",
    )
    parser.add_argument(
        "--rknn",
        type=str,
        default=os.path.join(PROJECT_ROOT, "weights", "esfeat_512.rknn"),
        help="Output path for the converted RKNN model.",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=512,
        help="Input resolution (height and width) for fixed-shape export.",
    )
    parser.add_argument(
        "--platform",
        type=str,
        default="rk3588",
        help="Target Rockchip NPU platform.",
    )
    parser.add_argument(
        "--skip_rknn",
        action="store_true",
        help="Export ONNX only and skip the RKNN conversion step.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_onnx(args.weights, args.onnx, img_size=args.img_size)
    if not args.skip_rknn:
        convert_rknn(args.onnx, args.rknn, target_platform=args.platform)
