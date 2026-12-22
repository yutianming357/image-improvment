"""按官方名单或固定随机种子划分监督样本。"""
from collections import Counter
from math import floor, isclose
from random import Random

from .common import FIELDS, ROOT, SPLITS, read_csv, run, write_csv


def allocate(rows, ratios, rng):
    """用最大余数分配整数样本数，再按固定种子打乱。"""
    keys = tuple(ratios)
    exact = {key: len(rows) * ratios[key] for key in keys}
    counts = {key: floor(exact[key]) for key in keys}
    extras = sorted(keys, key=lambda key: exact[key] - counts[key], reverse=True)
    for key in extras[:len(rows) - sum(counts.values())]:
        counts[key] += 1
    shuffled = sorted(rows, key=lambda row: row["image_name"].casefold())
    rng.shuffle(shuffled)
    groups, offset = {}, 0
    for key, count in counts.items():
        groups[key] = shuffled[offset:offset + count]
        offset += count
    return groups


def official_groups(rows, files, ratios, rng):
    """验证名单完整互斥，官方仅给 train/test 时从 train 留出验证集。"""
    names = {row["image_name"].casefold(): row for row in rows}
    stems = {value.rsplit(".", 1)[0]: row for value, row in names.items()}
    groups = {}
    assigned = set()
    for key, path in files.items():
        selected = []
        for line in (ROOT / path).read_text(encoding="utf-8-sig").splitlines():
            identifier = line.strip().casefold()
            if not identifier or identifier.startswith("#"):
                continue
            row = names.get(identifier) or stems.get(identifier)
            if row is None or row["image_name"] in assigned:
                raise ValueError(f"{path}: unknown or repeated sample {line}")
            assigned.add(row["image_name"])
            selected.append(row)
        groups[key] = selected
    if len(assigned) != len(rows) or not {"train", "test"} <= groups.keys():
        raise ValueError("官方名单须完整覆盖有效配对，并提供 train 和 test")
    if "val" not in groups:
        total = ratios["train"] + ratios["val"]
        groups.update(allocate(groups["train"],
                               {key: ratios[key] / total for key in ("train", "val")}, rng))
    return groups


def main(config):
    """生成 train.csv、val.csv、test.csv，挑战清单由准备阶段单独生成。"""
    folder = config["paths"]["processed"]
    rows = read_csv(folder / "metadata.csv")
    names = Counter(row["image_name"].casefold() for row in rows)
    hashes = Counter(digest for row in rows
                     for digest in {row["input_hash"], row["target_hash"]})
    if any(count > 1 for count in (*names.values(), *hashes.values())):
        raise ValueError("metadata.csv 含重复名称或像素，请重新配对")
    ratios = {key: config["ratios"][key] for key in SPLITS}
    if not all(0 < value < 1 for value in ratios.values()) or not isclose(sum(ratios.values()), 1):
        raise ValueError("划分比例须为正且总和为 1")
    rng = Random(config["seed"])
    files = {key: config["official_split"][key] for key in SPLITS
             if config["official_split"].get(key)}
    groups = official_groups(rows, files, ratios, rng) if files else allocate(rows, ratios, rng)
    if any(not groups[key] for key in SPLITS):
        raise ValueError("至少一个监督子集为空，无法完成划分")
    print("划分依据：官方名单" if files else f"划分种子：{config['seed']}")
    for key in SPLITS:
        write_csv(folder / f"{key}.csv", FIELDS, groups[key])
        print(f"{key}: {len(groups[key])}")


if __name__ == "__main__":
    run(main)
