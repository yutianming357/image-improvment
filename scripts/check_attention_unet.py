"""检查两个模型的门控、梯度、参数更新与真实 UIEB 批次。"""
import torch
from torch.nn.functional import l1_loss

from data.common import ROOT
from models.attention_gate import AttentionGate
from models.attention_unet import AttentionUNet
from scripts.unet_common import config_from, loader_for, batch_to
from utils.seed import seed_everything


def check(config):
    seed_everything(config["seed"])
    device = torch.device(config["device"])
    model = AttentionUNet(**config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    weights = []

    def capture(module, inputs, output):
        output.retain_grad()
        weights.append(output)

    handles = [gate.score.register_forward_hook(capture) for gate in model.gates]
    for real in (False, True):
        weights.clear()
        if real:
            batch = next(iter(loader_for(config, "train", device)))
            source, target = batch_to(batch, device)
        else:
            source = torch.rand(2, 3, 256, 256, device=device)
            target = source
        optimizer.zero_grad(set_to_none=True)
        prediction = model(source)
        assert prediction.shape == target.shape == source.shape
        assert torch.isfinite(prediction).all() and prediction.min() >= 0 and prediction.max() <= 1
        assert len(weights) == len(model.gates)
        before = [gate.score[1].weight.detach().clone() for gate in model.gates]
        loss = l1_loss(prediction, target)
        loss.backward()
        for level, mask in enumerate(weights):
            edge = 32 * 2 ** level
            assert mask.shape == (len(source), 1, edge, edge)
            assert torch.isfinite(mask).all() and 0 <= mask.min() <= mask.max() <= 1
            assert torch.isfinite(mask.grad).all() and mask.grad.abs().sum() > 0
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        assert all(not torch.equal(old, gate.score[1].weight) for old, gate in zip(before, model.gates))
        print("PASS", len(weights), "gates", "UIEB" if real else "random",
              source.shape, source.device, sum(p.numel() for p in model.parameters()))
    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    gate = AttentionGate(5, 7, 3)
    assert gate(torch.rand(2, 5, 9, 11), torch.rand(2, 7, 9, 11)).shape == (2, 5, 9, 11)
    for variant in ("attention_unet", "attention_unet_deep"):
        check(config_from(ROOT / f"configs/train_{variant}.yaml"))
