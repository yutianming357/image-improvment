"""在 UIEB 上训练标准 U-Net 并保存最佳验证权重。"""
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from data.common import ROOT, write_csv
from models import UNet
from scripts.unet_common import batch_to, config_from, device_for, loader_for, parser
from utils.logger import make_logger
from utils.metrics import paired_metrics
from utils.seed import seed_everything
from utils.unet_visualization import save_curves


@torch.inference_mode()
def validate(model, loader, device, criterion, window):
    """按真实样本数平均验证损失和指标。"""
    model.eval()
    loss = psnr = ssim = 0.
    count = 0
    for batch in loader:
        source, target = batch_to(batch, device)
        output = model(source)
        loss += criterion(output, target).item() * len(source)
        count += len(source)
        for p, s in paired_metrics(output, target, window):
            psnr += p
            ssim += s
    return loss / count, psnr / count, ssim / count


def save_checkpoint(state, path):
    """完整写入后再替换已有的断点文件。"""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main(model_class=UNet, checkpoint_name="unet"):
    cli = parser(__doc__)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--device", help="覆盖配置设备，例如 cuda、cuda:0 或 cpu")
    cli.add_argument("--stop-after", type=int, help="暂停于指定 epoch，保留配置中的计划轮数")
    cli.add_argument("--train-limit", type=int, help="仅用于 CPU 或小规模验收")
    args = cli.parse_args()
    config = config_from(args.config)
    if args.device is not None:
        config["device"] = args.device
    if checkpoint_name == "attention_unet":
        variant = {4: "attention_unet", 2: "attention_unet_deep"}.get(config["model"].get("gate_count"))
        if not variant or config["paths"] != {key: f"{key}/{variant}" for key in ("checkpoints", "logs", "results")}:
            cli.error("choose a dedicated attention configuration with --config")
    stop = config["epochs"] if args.stop_after is None else args.stop_after
    if not 1 <= stop <= config["epochs"]:
        cli.error("--stop-after must be between 1 and configured epochs")
    if config["optimizer"] != "Adam" or config["loss"] != "L1Loss":
        cli.error("baseline requires Adam and L1Loss")
    seed_everything(config["seed"])
    device = device_for(config["device"])
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    paths = {key: ROOT / path for key, path in config["paths"].items()}
    paths["checkpoints"].mkdir(parents=True, exist_ok=True)
    last = paths["checkpoints"] / f"last_{checkpoint_name}.pth"
    if not args.resume and last.exists():
        cli.error("checkpoint exists; use --resume or a separate configured output directory")
    logger = make_logger(paths["logs"] / "train.log")
    logger.info("PyTorch=%s CUDA=%s device=%s GPU=%s", torch.__version__, torch.version.cuda,
                device, torch.cuda.get_device_name(device) if device.type == "cuda" else "n/a")
    logger.info("Config=%s train_limit=%s", config, args.train_limit)
    generator = torch.Generator().manual_seed(config["seed"])
    training = loader_for(config, "train", device, generator, args.train_limit)
    validation = loader_for(config, "val", device)
    model = model_class(**config["model"]).to(device)
    logger.info("Parameters=%d train=%d val=%d", sum(p.numel() for p in model.parameters()),
                len(training.dataset), len(validation.dataset))
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **config["scheduler"])
    amp = config["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best, history = 1, -float("inf"), []
    if not args.resume:
        logger.info("Starting with randomly initialized weights")
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        saved_config = state["config"]
        if any(saved_config.get(key) != value for key, value in config.items()
               if key not in {"epochs", "device", "paths"}):
            cli.error("resume configuration differs from checkpoint")
        if state["train_limit"] != args.train_limit:
            cli.error("--train-limit must match the checkpoint")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if amp and state["scaler_state_dict"]:
            scaler.load_state_dict(state["scaler_state_dict"])
        start, best, history = state["epoch"] + 1, state["best_val_psnr"], state["history"]
        torch.set_rng_state(state["torch_rng"])
        generator.set_state(state["loader_rng"])
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        # 最佳权重保存在同一次运行的输出目录中。
        if not (paths["checkpoints"] / f"best_{checkpoint_name}.pth").is_file():
            cli.error("resume requires best_unet.pth in the configured checkpoint directory")
        logger.info("Resuming at epoch %d", start)
    if stop < start:
        cli.error("requested stop epoch precedes the next epoch")
    verified_placement = False
    for epoch in range(start, stop + 1):
        then = perf_counter()
        model.train()
        total = 0.
        lr = optimizer.param_groups[0]["lr"]
        updates = 0
        for batch in training:
            source, target = batch_to(batch, device)
            if not verified_placement:
                model_device = next(model.parameters()).device
                if source.device != model_device or target.device != model_device:
                    raise RuntimeError("model and batch must be on the same device")
                logger.info("Placement: model=%s input=%s target=%s AMP=%s",
                            model_device, source.device, target.device, amp)
                verified_placement = True
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                output = model(source)
                loss = criterion(output, target)
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite loss at epoch {epoch}")
            previous_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            updates += int(scaler.get_scale() >= previous_scale)
            total += loss.item() * len(source)
        if not updates:
            raise RuntimeError(f"no optimizer updates at epoch {epoch}")
        val_loss, psnr, ssim = validate(model, validation, device, criterion, config["ssim_window"])
        scheduler.step(val_loss)
        row = dict(epoch=epoch, train_loss=total / len(training.dataset),
                   val_loss=val_loss, val_psnr=psnr, val_ssim=ssim, learning_rate=lr,
                   epoch_time=perf_counter() - then)
        history.append(row)
        improved = psnr > best
        best = max(best, psnr)
        state = dict(epoch=epoch, model_state_dict=model.state_dict(), config=config,
                     optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                     scaler_state_dict=scaler.state_dict(), best_val_psnr=best, history=history,
                     train_limit=args.train_limit, torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                     loader_rng=generator.get_state())
        if improved:
            save_checkpoint(state, paths["checkpoints"] / f"best_{checkpoint_name}.pth")
        save_checkpoint(state, last)
        write_csv(paths["logs"] / "train_log.csv", tuple(row), history)
        save_curves(history, paths["results"] / "curves")
        logger.info("Epoch %d/%d %s optimizer_updates=%d best=%s",
                    epoch, config["epochs"], row, updates, improved)


if __name__ == "__main__":
    main()
