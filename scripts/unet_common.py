"""训练和评估共享的配置与数据入口。"""
import argparse

import torch
from torch.utils.data import DataLoader, Subset
import yaml

from data.common import ROOT
from data.dataset import UnderwaterDataset

CONFIG = ROOT / "configs/train_unet.yaml"


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--config", default=CONFIG, type=type(ROOT))
    return cli


def config_from(path):
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def device_for(value):
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if value == "auto" else value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA 不可用，当前 PyTorch 为 {torch.__version__}，"
                           f"CUDA 构建版本为 {torch.version.cuda}")
    return device


def loader_for(config, mode, device, generator=None, limit=None):
    """直接复用成员 1 的 CSV 和配对增强逻辑。"""
    dataset = UnderwaterDataset(ROOT / config["manifests"][mode],
                               image_size=config["image_size"], mode=mode)
    if not len(dataset):
        raise ValueError(f"{mode} split is empty")
    if limit is not None:
        if limit < 1:
            raise ValueError("sample limit must be positive")
        dataset = Subset(dataset, range(min(limit, len(dataset))))
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=mode == "train",
                      num_workers=config["num_workers"], generator=generator,
                      pin_memory=device.type == "cuda")


def batch_to(batch, device):
    return tuple(batch[key].to(device, non_blocking=True) for key in ("input", "target"))
