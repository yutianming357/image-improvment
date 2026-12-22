"""运行模型形状、反传、指标恒等性及真实 UIEB 批次检查。"""
import math

import torch
from torch.nn.functional import l1_loss

from models import UNet
from scripts.unet_common import batch_to, config_from, device_for, loader_for, parser
from utils.metrics import paired_metrics
from utils.seed import seed_everything


def main():
    cli = parser(__doc__)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    config = config_from(args.config)
    seed_everything(config["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = device_for(args.device)
    model = UNet(**config["model"]).to(device)
    source = torch.rand(2, 3, config["image_size"], config["image_size"], device=device)
    output = model(source)
    assert output.shape == source.shape and output.dtype == torch.float32
    assert torch.isfinite(output).all() and 0 <= output.min() <= output.max() <= 1
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    initial = model.output.weight.detach().clone()
    l1_loss(output, source).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(initial, model.output.weight)
    psnr, ssim = next(paired_metrics(source[:1], source[:1], config["ssim_window"]))
    assert math.isinf(psnr) and math.isclose(ssim, 1.)
    batch = next(iter(loader_for(config, "train", device)))
    source, target = batch_to(batch, device)
    assert source.shape == target.shape
    if device.type == "cuda":
        # 使用与训练脚本一致的精度设置，在真实批次验证参数更新。
        optimizer.zero_grad(set_to_none=True)
        initial = model.output.weight.detach().clone()
        scaler = torch.amp.GradScaler("cuda", enabled=config["amp"])
        with torch.autocast("cuda", enabled=config["amp"]):
            prediction = model(source)
            loss = l1_loss(prediction, target)
        assert prediction.is_cuda and prediction.shape == target.shape
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        scaler.step(optimizer)
        scaler.update()
        assert not torch.equal(initial, model.output.weight)
        print("CUDA:", torch.version.cuda, torch.cuda.get_device_name(device))
        print("Real UIEB CUDA L1:", loss.item())
        print("Peak allocated MiB:", round(torch.cuda.max_memory_allocated(device) / 1024**2))
    print("PASS: shape, output range, backward, Adam update, metric identity, real UIEB batch")
    print("Parameters:", sum(parameter.numel() for parameter in model.parameters()))
    print("UIEB Batch:", batch["input"].shape)


if __name__ == "__main__":
    main()
