"""为 U-Net 和 Attention U-Net 提供配对图像张量。"""
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

from .common import SPLITS, csv_path, load_config, read_csv, read_image


class UnderwaterDataset(Dataset):
    """读取监督 CSV。image_size 接收整数或 (高度, 宽度)。"""

    def __init__(self, csv_file, image_size=None, mode="train", *, config=None):
        config = load_config() if config is None else config
        if mode not in SPLITS:
            raise ValueError(f"invalid mode: {mode}")
        self.csv_file = Path(csv_file).resolve()
        self.rows = read_csv(self.csv_file, ("image_name", "input_path", "target_path"))
        size = config["image_size"] if image_size is None else image_size
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        if len(self.size) != 2 or any(type(value) is not int or value <= 0 for value in self.size):
            raise ValueError("image_size must be a positive int or (height, width)")
        self.mode = mode
        self.flip_probability = config["flip_probability"]
        if not 0 <= self.flip_probability <= 1:
            raise ValueError("flip_probability must be in [0,1]")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        images = [read_image(csv_path(self.csv_file, row[key]))
                  for key in ("input_path", "target_path")]
        if images[0].size != images[1].size:
            raise ValueError(f"paired source sizes differ: {row['image_name']}")
        # 两张图用同一等比缩放和居中裁剪规则，每种翻转只采样一次。
        height, width = self.size
        images = [ImageOps.fit(image, (width, height), Image.Resampling.BICUBIC)
                  for image in images]
        if self.mode == "train":
            for flip in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
                if torch.rand(()).item() < self.flip_probability:
                    images = [image.transpose(flip) for image in images]
        tensors = [torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
                   .reshape(height, width, 3).permute(2, 0, 1).contiguous()
                   .to(torch.float32).div_(255) for image in images]
        return {"input": tensors[0], "target": tensors[1], "name": row["image_name"]}
