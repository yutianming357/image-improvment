"""配置、清单和图像检查共用接口。"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/data_config.yaml"
SPLITS = ("train", "val", "test")
FIELDS = ("image_name", "input_path", "target_path", "width", "height",
          "channels", "file_format", "input_hash", "target_hash",
          "target_channels", "target_format")
CHALLENGING = ("image_name", "input_path", "width", "height", "channels",
               "file_format", "input_hash")
FORMATS = {"JPEG", "PNG", "BMP", "TIFF", "WEBP", "GIF"}
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}


def load_config(path=CONFIG):
    """路径以项目根目录为基准，也支持绝对路径。"""
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config["paths"] = {key: ROOT / value for key, value in config["paths"].items()}
    return config


def run(main):
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    try:
        main(load_config(args.config))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"FAILED: {exc}\n")


def read_csv(path, required=FIELDS):
    """严格读取表头和必填字段，错误包含文件和行号。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers) or not set(required) <= set(headers):
            raise ValueError(f"{path}: invalid CSV header {headers}")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()) or any(
                not row[key].strip() for key in required
            ):
                raise ValueError(f"{path}:{reader.line_num}: incomplete CSV row")
            rows.append(row)
        return rows


def write_csv(path, fields, rows):
    """先完整写入临时文件，再替换目标清单。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def csv_path(csv_file, value):
    return (Path(csv_file).parent / value).resolve()


def relative_path(csv_file, image):
    try:
        return Path(os.path.relpath(image, csv_file.parent)).as_posix()
    except ValueError:
        return image.as_posix()


def read_image(path):
    """应用 EXIF 方向并返回完全解码的 RGB 图像。"""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_info(path):
    """记录有效方向下的尺寸、源通道、格式和 RGB 像素指纹。"""
    with Image.open(path) as image:
        fmt = image.format
        if fmt not in FORMATS or getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"unsupported image format or frame count: {fmt}")
        channels = len(image.getbands())
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        width, height = rgb.size
        digest = hashlib.sha256(f"{width}x{height}:".encode())
        digest.update(rgb.tobytes())
    return width, height, channels, fmt, digest.hexdigest()
