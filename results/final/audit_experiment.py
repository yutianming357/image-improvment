"""Run from project root with python -m results.final.audit_experiment."""
from pathlib import Path
from statistics import mean, stdev, median
import csv
import math
import re

import torch
from PIL import Image
from data.common import ROOT, image_info, csv_path, write_csv
from scripts.test_attention_unet import VARIANTS, load_best
from scripts.unet_common import loader_for
from utils.seed import seed_everything
from utils.unet_visualization import save_curves

out = ROOT / "results/final"
names = list(VARIANTS)
keys = ["baseline", "four", "deep"]
scores = ("psnr", "ssim")


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def export(name, rows):
    write_csv(out / (name + ".csv"), tuple(rows[0]), rows)


@torch.inference_mode()
def measure(models, sample):
    """固定单图，轮换顺序，计时范围只含 500 次模型前向。"""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert sample.shape == (1, 3, 256, 256) and sample.dtype == torch.float32
    assert sample.is_cuda and not torch.is_autocast_enabled("cuda")
    timings = {v: [] for v in names}
    for model in models.values():
        assert not model.training and all(p.is_cuda and p.dtype == torch.float32 for p in model.parameters())
        for _ in range(50):
            prediction = model(sample)
        assert prediction.shape == sample.shape and prediction.dtype == torch.float32
    for i in range(3):
        for variant in names[i:] + names[:i]:
            model = models[variant]
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            torch.cuda.synchronize()
            start.record()
            for _ in range(500):
                model(sample)
            end.record()
            torch.cuda.synchronize()
            timings[variant].append(start.elapsed_time(end) / 500)
    return timings


def verify_data(manifests):
    """重新读取并核对每张图像的 RGB 哈希和跨集重复。"""
    seen = {}
    for split, path in manifests.items():
        rows = read(path)
        assert len(rows) == (707 if split == "train" else 88)
        for row in rows:
            for role in ("input", "target"):
                file = csv_path(ROOT / path, row[role + "_path"])
                digest = image_info(file)[-1]
                assert digest == row[role + "_hash"], file
                for key in (file, digest, row["image_name"].casefold()):
                    assert seen.setdefault(key, split) == split, key
        print("Verified", split, len(rows), flush=True)


def main():
    seed_everything(42)
    device = torch.device("cuda")
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
    models, by_name, summary = {}, {}, []
    old = {r["variant"]:r for r in read("results/attention_unet/metrics/ablation.csv")}
    raw_times = read("results/attention_unet/metrics/latency_ms.csv")
    for variant in names:
        model, config, winner = load_best(variant, device)
        models[variant] = model
        if variant == names[0]:
            reference = config
            files = [r["image_name"] for r in read(config["manifests"]["test"])]
            assert len(files) == len(set(files)) == 88
        assert all(reference[k] == config[k] for k in reference.keys() - {"model","paths"})
        train = read(f"logs/{variant}/train_log.csv")
        log = (ROOT / f"logs/{variant}/train.log").read_text(encoding="utf-8")
        assert "AMP=True" in log and "PyTorch=2.9.1+cu128 CUDA=12.8 device=cuda GPU=NVIDIA GeForce RTX 5070 Laptop GPU" in log
        assert list(map(int,re.findall(r"Epoch (\d+)/80 ", log))) == list(range(1,81))
        base = "unet" if variant == names[0] else "attention_unet"
        last = torch.load(ROOT / f"checkpoints/{variant}/last_{base}.pth", map_location="cpu", weights_only=True)
        assert last["config"] == config and last["scaler_state_dict"] and last["scheduler_state_dict"]["last_epoch"] == 80
        assert len(train) == len(last["history"]) == 80
        history = [{k:float(v) for k,v in r.items()} for r in train]
        assert history == last["history"] and all(math.isfinite(v) for r in history for v in r.values())
        assert [r["epoch"] for r in history] == list(range(1,81))
        assert max(history, key=lambda r:r["val_psnr"]) == winner
        save_curves(history, out / "curves" / variant)
        for path in (out / "curves" / variant).glob("*.png"):
            with Image.open(path) as picture:
                picture.verify()
        data = read(f"results/{variant}/metrics/test_metrics.csv")
        aligned = {r["image_name"]:{k:float(r[k]) for k in scores} for r in data}
        assert len(data) == len(aligned) == 88 and set(aligned) == set(files)
        assert all(math.isfinite(value) for r in aligned.values() for value in r.values())
        by_name[variant] = aligned
        record = dict(model=variant, samples=len(data), parameters=sum(p.numel() for p in model.parameters()),
                      best_epoch=winner["epoch"], val_psnr=winner["val_psnr"], val_ssim=winner["val_ssim"])
        for k in scores:
            record[k] = mean(aligned[f][k] for f in files)
            assert abs(record[k] - float(old[variant][k])) < 1e-10
        assert record["parameters"] == int(old[variant]["parameters"])
        assert len(raw_times)==15 and abs(median(float(r[variant]) for r in raw_times)-float(old[variant]["ms"]))<1e-8
        summary.append(record)
        print(variant, record, "scale", last["scaler_state_dict"]["scale"], "lr", history[-1]["learning_rate"])
    details = []
    for file in files:
        entry = dict(image_name=file)
        for k in scores:
            a,b,c = [by_name[v][file][k] for v in names]
            for label, value in zip(keys + ["four_minus_baseline","deep_minus_baseline","four_minus_deep"], [a,b,c,b-a,c-a,b-c]):
                entry[label+"_"+k] = value
        details.append(entry)
    export("per_image_comparison",details)
    comparisons = []
    for i,j,label in [(1,0,"four_minus_baseline"),(2,0,"deep_minus_baseline"),(1,2,"four_minus_deep")]:
        row = dict(model=names[i], reference=names[j], samples=len(files))
        for k in scores:
            values = [r[label+"_"+k] for r in details]
            row[k+"_delta"] = mean(values)
            row[k+"_wins"] = sum(x>0 for x in values)
            row[k+"_ties"] = values.count(0)
            row[k+"_losses"] = sum(x<0 for x in values)
        comparisons.append(row)
        print(row)
    export("metrics_comparison",comparisons)
    export("final_metrics_comparison",summary)
    batch = next(iter(loader_for(reference,"test",device)))
    sample = batch["input"][:1].to(device)
    times = measure(models,sample)
    latency, final = [], []
    for v in names:
        ms = mean(times[v])
        stats = dict(model=v, gpu=torch.cuda.get_device_name(0), pytorch=str(torch.__version__),
                     cuda=torch.version.cuda, precision="FP32 TF32 off", batch=1, input_size="256x256",
                     image=batch["name"][0], warmup=50, forwards_per_round=500, rounds=3,
                     mean_ms=ms, sample_sd_ms=stdev(times[v]), fps=1000/ms)
        latency.append(dict(**stats, round1_ms=times[v][0], round2_ms=times[v][1], round3_ms=times[v][2]))
        final.append(dict(**stats, historical_median_ms=old[v]["ms"], historical_fps=old[v]["fps"]))
        print(latency[-1],flush=True)
    export("latency_comparison",latency)
    export("final_latency_comparison",final)
    verify_data(reference["manifests"])


if __name__ == "__main__":
    main()
