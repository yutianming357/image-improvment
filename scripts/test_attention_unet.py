"""在原留出集评估注意力实验，并统一测量三个模型的推理延迟。"""
from random import Random
from statistics import mean, median

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import torch

from data.common import ROOT, read_csv, write_csv
from models.attention_unet import AttentionUNet
from models.unet import UNet
from scripts.unet_common import batch_to, loader_for, config_from
from utils.metrics import paired_metrics
from utils.seed import seed_everything

VARIANTS = {
    "unet_gpu": "U-Net",
    "attention_unet": "Attention U-Net",
    "attention_unet_deep": "Attention U-Net (deep)",
}


def load_best(variant, device):
    """根据变体加载按验证 PSNR 选出的权重，核实训练已完成。"""
    attention = variant != "unet_gpu"
    filename = "attention_unet" if attention else "unet"
    folder = ROOT / "checkpoints" / variant
    last = torch.load(folder / f"last_{filename}.pth", map_location="cpu", weights_only=True)
    if last["epoch"] != last["config"]["epochs"] or last["train_limit"] is not None:
        raise ValueError(f"incomplete training: {variant}")
    best = torch.load(folder / f"best_{filename}.pth", map_location="cpu", weights_only=True)
    winner = max(last["history"], key=lambda row: row["val_psnr"])
    if best["epoch"] != winner["epoch"] or best["best_val_psnr"] != winner["val_psnr"]:
        raise ValueError(f"incorrect best checkpoint: {variant}")
    config = best["config"]
    if config != config_from(ROOT / f"configs/train_{variant}.yaml"):
        raise ValueError(f"config mismatch: {variant}")
    model_class = AttentionUNet if attention else UNet
    model = model_class(**config["model"])
    model.load_state_dict(best["model_state_dict"])
    return model.eval().to(device), config, winner


def comparison(images, name, title, path):
    """原样显示三列 RGB，避免额外的颜色校正。"""
    figure = Figure(figsize=(9, 3.4), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(name)
    for axis, label, image in zip(figure.subplots(1, 3), ("Input", title, "Reference"), images):
        axis.imshow(image.permute(1, 2, 0).cpu().numpy())
        axis.set_title(label)
        axis.axis("off")
    figure.savefig(path, dpi=120)


@torch.inference_mode()
def evaluate(model, config, device, title, winner):
    """逐图计算 RGB PSNR/SSIM，沿用基线选图种子和顺序。"""
    loader = loader_for(config, "test", device)
    selected = set(Random(config["seed"]).sample(range(len(loader.dataset)), config["visual_samples"]))
    folder = ROOT / config["paths"]["results"]
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    for batch in loader:
        source, target = batch_to(batch, device)
        output = model(source)
        if output.shape != target.shape or not torch.isfinite(output).all():
            raise ValueError("invalid prediction")
        for i, (psnr, ssim) in enumerate(paired_metrics(output, target, config["ssim_window"])):
            name = batch["name"][i]
            index = len(rows)
            rows.append(dict(image_name=name, psnr=psnr, ssim=ssim))
            if index in selected:
                comparison((source[i], output[i], target[i]), name, title,
                           images / f"{index:03d}_{name.rsplit('.', 1)[0]}.png")
    metrics = folder / "metrics"
    write_csv(metrics / "test_metrics.csv", ("image_name", "psnr", "ssim"), rows)
    summary = (f"{title}\nBest validation epoch: {winner['epoch']}\nSamples: {len(rows)}\n"
               f"PSNR: {mean(row['psnr'] for row in rows):.6f} dB\n"
               f"SSIM: {mean(row['ssim'] for row in rows):.6f}\n")
    (metrics / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    return rows


@torch.inference_mode()
def latency(models, sample):
    """同一真实样本，预热后轮换顺序，CUDA Event 只计 FP32 前向。"""
    times = {name: [] for name in models}
    for model in models.values():
        for _ in range(30):
            model(sample)
    torch.cuda.synchronize()
    order = list(models)
    for repeat in range(15):
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                models[name](sample)
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) / 20)
        order = order[1:] + order[:1]
    return times


def main():
    baseline = config_from(ROOT / "configs/train_unet_gpu.yaml")
    seed_everything(baseline["seed"])
    device = torch.device("cuda")
    reference_names = [row["image_name"] for row in read_csv(ROOT / baseline["manifests"]["test"])]
    models, results = {}, []
    for variant, title in VARIANTS.items():
        model, config, winner = load_best(variant, device)
        for key in baseline.keys() - {"paths", "model"}:
            if config[key] != baseline[key]:
                raise ValueError(f"protocol differs: {key}")
        if variant == "unet_gpu":
            rows = read_csv(ROOT / "results/unet_gpu/metrics/test_metrics.csv",
                            ("image_name", "psnr", "ssim"))
        else:
            rows = evaluate(model, config, device, title, winner)
        if [row["image_name"] for row in rows] != reference_names:
            raise ValueError("test order or sample mismatch")
        models[variant] = model
        results.append(dict(variant=variant, model=title, epoch=winner["epoch"],
                            val_psnr=winner["val_psnr"], val_ssim=winner["val_ssim"],
                            psnr=mean(float(row["psnr"]) for row in rows),
                            ssim=mean(float(row["ssim"]) for row in rows),
                            parameters=sum(p.numel() for p in model.parameters())))
    batch = next(iter(loader_for(baseline, "test", device)))
    sample = batch["input"][:1].to(device)
    times = latency(models, sample)
    folder = ROOT / "results/attention_unet/metrics"
    write_csv(folder / "latency_ms.csv", tuple(models),
              [dict(zip(models, values)) for values in zip(*times.values())])
    for row in results:
        row["ms"] = median(times[row["variant"]])
        row["fps"] = 1000 / row["ms"]
        print(row)
    write_csv(folder / "ablation.csv", tuple(results[0]), results)


if __name__ == "__main__":
    main()
