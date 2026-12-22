"""加载训练权重并对单张图像执行确定性增强。"""
import argparse
from pathlib import Path

from PIL import Image, ImageOps
import torch

from data.common import ROOT, read_image
from models import UNet
from scripts.unet_common import device_for


def load_model(checkpoint, device="auto"):
    """返回 eval 模式的模型与保存的训练配置。"""
    device = device_for(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    model = UNet(**config["model"]).to(device)
    model.load_state_dict(state["model_state_dict"])
    return model.eval(), config


@torch.inference_mode()
def enhance_image(model, path, image_size):
    """采用与验证集相同的等比缩放、居中裁剪和 RGB 归一化。"""
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    rgb = ImageOps.fit(read_image(path), (width, height), Image.Resampling.BICUBIC)
    tensor = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
    tensor = tensor.reshape(height, width, 3).permute(2, 0, 1).contiguous().float().div_(255)
    output = model(tensor.unsqueeze(0).to(next(model.parameters()).device))[0]
    pixels = output.permute(1, 2, 0).mul(255).round().to(torch.uint8).cpu()
    return Image.frombytes("RGB", (width, height), pixels.numpy().tobytes())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/unet/best_unet.pth")
    cli.add_argument("--device", default="auto")
    args = cli.parse_args()
    model, config = load_model(args.checkpoint, args.device)
    image = enhance_image(model, args.input, config["image_size"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
