"""保存基线训练曲线和三列增强对比。"""
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def save_curves(history, folder):
    folder.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    figure = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2).flat
    series = (
        ("train_loss", "Training L1 loss", "L1"),
        ("val_loss", "Validation L1 loss", "L1"),
        ("val_psnr", "Validation PSNR", "dB"),
        ("val_ssim", "Validation SSIM", "SSIM"),
    )
    for axis, (key, title, unit) in zip(axes, series):
        values = [row[key] for row in history]
        axis.plot(epochs, values, marker=".", label=title)
        axis.set(title=title, xlabel="Epoch", ylabel=unit)
        axis.legend()
        panel = Figure(figsize=(7, 4), layout="constrained")
        FigureCanvasAgg(panel)
        plot = panel.subplots()
        plot.plot(epochs, values, marker=".", label=title)
        plot.set(title=title, xlabel="Epoch", ylabel=unit)
        plot.legend()
        panel.savefig(folder / f"{key}.png", dpi=140)
    figure.savefig(folder / "training_curves.png", dpi=150)


def save_comparison(images, name, path):
    figure = Figure(figsize=(9, 3.4), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(name)
    for axis, title, image in zip(figure.subplots(1, 3), ("Input", "U-Net", "Reference"), images):
        axis.imshow(image.detach().float().cpu().permute(1, 2, 0).numpy())
        axis.set_title(title)
        axis.axis("off")
    figure.savefig(path, dpi=120)
