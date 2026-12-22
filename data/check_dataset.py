"""全量检查监督数据、挑战清单、跨集泄漏与 DataLoader。"""
import torch
from torch.utils.data import DataLoader

from .common import CHALLENGING, SPLITS, csv_path, image_info, read_csv, run
from .dataset import UnderwaterDataset


def check_tensor(tensor, shape):
    """验证形状、类型、有限性及像素范围。"""
    if not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != torch.float32:
        raise ValueError(f"expected float32 tensor of shape {shape}")
    if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
        raise ValueError("tensor contains non-finite or out-of-range values")


def main(config):
    """重新解码验证实际像素指纹，并对三个子集执行全量张量检查。"""
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    folder = config["paths"]["processed"]
    paths = config["paths"]
    metadata = read_csv(folder / "metadata.csv")
    expected = {row["image_name"]: row for row in metadata}
    if len(expected) != len(metadata):
        raise ValueError("metadata.csv contains duplicate names")
    seen, fingerprints = set(), {}
    challenge_file = folder / "challenging.csv"

    def inspect(manifest, row, role, source_folder, split):
        path = csv_path(manifest, row[f"{role}_path"])
        if not path.is_relative_to(source_folder.resolve()):
            raise ValueError(f"{path} is outside {source_folder}")
        width, height, channels, fmt, digest = image_info(path)
        source_channels = row["channels"] if role == "input" else row["target_channels"]
        source_format = row["file_format"] if role == "input" else row["target_format"]
        if (width, height, channels, fmt, digest) != (
            int(row["width"]), int(row["height"]), int(source_channels), source_format,
            row[f"{role}_hash"],
        ):
            raise ValueError(f"image no longer matches manifest: {path}")
        identity = (split, row["image_name"])
        previous = fingerprints.setdefault(digest, identity)
        if previous != identity and not (previous[0] == split == "challenging"):
            raise ValueError(f"pixel duplication/leakage: {previous} / {identity}")

    challenging = read_csv(challenge_file, CHALLENGING)
    for row in challenging:
        inspect(challenge_file, row, "input", paths["challenging"], "challenging")
    lines = [f"challenging: {len(challenging)} verified"]
    for split in SPLITS:
        manifest = folder / f"{split}.csv"
        rows = read_csv(manifest)
        if not rows:
            raise ValueError(f"empty split: {split}")
        for row in rows:
            name = row["image_name"]
            if name in seen or expected.get(name) != row:
                raise ValueError(f"duplicate sample or metadata mismatch: {name}")
            seen.add(name)
            inspect(manifest, row, "input", paths["raw"], split)
            inspect(manifest, row, "target", paths["reference"], split)
        dataset = UnderwaterDataset(manifest, mode=split, config=config)
        shape = (3, *dataset.size)
        for sample in dataset:
            for key in ("input", "target"):
                check_tensor(sample[key], shape)
        count = min(config["batch_size"], len(dataset))
        first = next(iter(DataLoader(dataset, batch_size=count, num_workers=0)))
        for key in ("input", "target"):
            check_tensor(first[key], (count, *shape))
        lines.append(f"{split}: {len(dataset)} samples verified, batch {(count, *shape)}")
    if seen != expected.keys():
        raise ValueError("splits do not cover metadata.csv")
    lines.append("PASS: CSV, source images, tensors, batches and split leakage")
    report = paths["analysis"] / "dataset_report.txt"
    with report.open("a", encoding="utf-8") as stream:
        stream.write("\n完整检查\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    run(main)
