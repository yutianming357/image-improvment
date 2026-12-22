"""在固定 UIEB 测试集上评估保存的最佳验证模型。"""
import argparse
from pathlib import Path
from random import Random

import torch

from data.common import ROOT, write_csv
from scripts.inference_unet import load_model
from scripts.unet_common import batch_to, loader_for
from utils.metrics import paired_metrics
from utils.unet_visualization import save_comparison


@torch.inference_mode()
def evaluate(model, config):
    """导出逐图指标、算术平均和固定随机样本对照图。"""
    device = next(model.parameters()).device
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    loader = loader_for(config, "test", device)
    count = len(loader.dataset)
    selected = set(Random(config["seed"]).sample(range(count), min(count, config["visual_samples"])))
    root = ROOT / config["paths"]["results"]
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    for batch in loader:
        source, target = batch_to(batch, device)
        output = model(source)
        for i, (psnr, ssim) in enumerate(paired_metrics(output, target, config["ssim_window"])):
            name = batch["name"][i]
            index = len(rows)
            rows.append(dict(image_name=name, psnr=psnr, ssim=ssim))
            if index in selected:
                save_comparison((source[i], output[i], target[i]), name,
                                images / f"{index:03d}_{Path(name).stem}.png")
    folder = root / "metrics"
    write_csv(folder / "test_metrics.csv", ("image_name", "psnr", "ssim"), rows)
    means = {key: sum(row[key] for row in rows) / count for key in ("psnr", "ssim")}
    return folder, count, means


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/unet/best_unet.pth")
    cli.add_argument("--device", default="auto")
    args = cli.parse_args()
    model, config = load_model(args.checkpoint, args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    folder, count, means = evaluate(model, config)
    summary = (f"Checkpoint: {args.checkpoint.resolve()}\nBest validation epoch: {state['epoch']}\n"
               f"Samples: {count}\nPSNR: {means['psnr']:.6f} dB\nSSIM: {means['ssim']:.6f}\n")
    (folder / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
