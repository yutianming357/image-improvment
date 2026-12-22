"""扫描 UIEB，建立同名一一配对和质量报告。"""
from collections import Counter, defaultdict

from PIL import Image

from .common import (CHALLENGING, FIELDS, SUFFIXES, image_info, relative_path,
                     run, write_csv)


def scan(folder, issues, damaged):
    """检查所有图像候选项，保留所有同名候选以识别歧义。"""
    index = defaultdict(list)
    info = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUFFIXES:
            issues.append(f"非支持扩展名，未纳入：{path}")
            continue
        index[path.stem.casefold()].append(path)
        try:
            info[path] = image_info(path)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            damaged.add(path)
            issues.append(f"无法读取或格式不受支持：{path} ({exc})")
    for key, paths in index.items():
        if len(paths) > 1:
            issues.append(f"重复匹配键 {key}：{', '.join(map(str, paths))}")
    return index, info


def manifest_row(path, info, manifest):
    width, height, channels, fmt, digest = info
    return dict(image_name=path.name, input_path=relative_path(manifest, path),
                width=width, height=height, channels=channels, file_format=fmt,
                input_hash=digest)


def main(config):
    """检查目录，输出 metadata.csv、challenging.csv 和逐项质量报告。"""
    paths = config["paths"]
    folders = [paths[key].resolve() for key in ("raw", "reference", "challenging")]
    for folder in folders:
        if not folder.is_dir():
            raise ValueError(f"缺少 UIEB 目录：{folder}，请参阅 README.md")
    for index, folder in enumerate(folders):
        for other in folders[index + 1:]:
            if folder == other or folder in other.parents or other in folder.parents:
                raise ValueError(f"UIEB 源目录必须相互独立：{folder} / {other}")
    print("UIEB 源目录检查通过", *folders, sep="\n", flush=True)
    issues, damaged = [], set()
    (raw, raw_info), (ref, ref_info), (challenge, challenge_info) = [
        scan(folder, issues, damaged) for folder in folders
    ]
    all_hashes = defaultdict(list)
    for source in (raw_info, ref_info, challenge_info):
        for path, info in source.items():
            all_hashes[info[-1]].append(path)
    for files in all_hashes.values():
        if len(files) > 1:
            issues.append(f"RGB 像素重复：{', '.join(map(str, files))}")

    metadata = paths["processed"] / "metadata.csv"
    challenging_file = paths["processed"] / "challenging.csv"
    challenge_hashes = {info[-1] for info in challenge_info.values()}
    used_hashes, pairs = set(), []
    for key in sorted(raw.keys() | ref.keys()):
        inputs, targets = raw.get(key, []), ref.get(key, [])
        if len(inputs) != 1 or len(targets) != 1:
            issues.append(f"缺失或配对歧义 {key}：输入 {inputs}，参考 {targets}")
            continue
        source, target = inputs[0], targets[0]
        if source not in raw_info or target not in ref_info:
            continue
        left, right = raw_info[source], ref_info[target]
        if left[:2] != right[:2]:
            issues.append(f"配对尺寸不一致 {source.name}：{left[:2]} / {right[:2]}")
            continue
        hashes = {left[-1], right[-1]}
        if key in challenge or challenge_hashes & hashes or used_hashes & hashes:
            issues.append(f"排除重复或与挑战集重叠的配对：{source} / {target}")
            continue
        used_hashes.update(hashes)
        pairs.append(manifest_row(source, left, metadata) | dict(
            target_path=relative_path(metadata, target), target_hash=right[-1],
            target_channels=right[2], target_format=right[3],
        ))
    challenge_rows = [manifest_row(path, challenge_info[path], challenging_file)
                      for path in sorted(challenge_info)]
    raw_count = sum(map(len, raw.values()))
    ref_count = sum(map(len, ref.values()))
    sizes = Counter(info[:2] for info in raw_info.values())
    report = [
        f"输入图像：{raw_count}", f"参考图像：{ref_count}", f"成功配对：{len(pairs)}",
        f"配对失败（输入）：{raw_count - len(pairs)}",
        f"未纳入的参考：{ref_count - len(pairs)}", f"损坏或不支持图像：{len(damaged)}",
        f"有效挑战图像：{len(challenge_rows)}", f"不同输入尺寸：{len(sizes)}",
        "输入尺寸分布（含所有可读原图）",
        *(f"{w}×{h}: {n}" for (w, h), n in sorted(sizes.items())),
        "问题明细", *(issues or ["无"]),
    ]
    output = paths["analysis"] / "dataset_report.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:8]), flush=True)
    print(f"质量报告：{output}", flush=True)
    if not pairs or not challenge_rows:
        raise ValueError("没有有效配对或挑战子集为空，请检查报告和下载目录")
    write_csv(metadata, FIELDS, pairs)
    write_csv(challenging_file, CHALLENGING, challenge_rows)


if __name__ == "__main__":
    run(main)
