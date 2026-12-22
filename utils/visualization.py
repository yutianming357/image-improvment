"""按固定种子显示原始配对，并绘制划分与图像尺寸统计。"""
from random import Random

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from data.common import SPLITS, csv_path, read_csv, read_image, run


def main(config):
    """输出并排图像和统计图到配置指定的目录。"""
    paths = config["paths"]
    output = paths["analysis"]
    output.mkdir(parents=True, exist_ok=True)
    folder = paths["processed"]
    metadata = folder / "metadata.csv"
    rows = read_csv(metadata)
    counts = [len(read_csv(folder / f"{split}.csv")) for split in SPLITS]
    selected = Random(config["seed"]).sample(rows, min(config["sample_count"], len(rows)))
    if not selected:
        raise ValueError("没有可视化样本")
    samples = Figure(figsize=(10, 3 * len(selected)), layout="constrained")
    FigureCanvasAgg(samples)
    samples.suptitle("Paired underwater images")
    for axes, row in zip(samples.subplots(len(selected), 2, squeeze=False), selected):
        for ax, field, title in zip(axes, ("input_path", "target_path"), ("Raw", "Reference")):
            image = read_image(csv_path(metadata, row[field]))
            image.thumbnail((640, 480))
            ax.imshow(image)
            ax.set_title(f"{title} | {row['image_name']}")
            ax.axis("off")
    samples.savefig(output / "dataset_samples.png", dpi=130)

    stats = Figure(figsize=(11, 4), layout="constrained")
    FigureCanvasAgg(stats)
    stats.suptitle("Supervised dataset summary")
    left, right = stats.subplots(1, 2)
    bars = left.bar(SPLITS, counts, label="Paired samples")
    left.bar_label(bars)
    left.set(title="Split sizes", ylabel="Images")
    left.legend()
    mesh = right.hexbin([int(row["width"]) for row in rows],
                        [int(row["height"]) for row in rows], gridsize=24, mincnt=1)
    right.set(title="Original input resolution distribution", xlabel="Width (px)", ylabel="Height (px)")
    stats.colorbar(mesh, ax=right, label="Paired images per bin")
    stats.savefig(output / "dataset_statistics.png", dpi=150)
    print(f"Saved dataset_samples.png and dataset_statistics.png to {output}")


if __name__ == "__main__":
    run(main)
