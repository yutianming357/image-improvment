"""复用标准 U-Net 的主干，在从深到浅的跳连中加入门控。"""
import torch
from torch import nn
from torch.nn import functional as F

from .attention_gate import AttentionGate
from .unet import UNet


class AttentionUNet(UNet):
    def __init__(self, in_channels=3, out_channels=3, base_channels=32, gate_count=4):
        super().__init__(in_channels, out_channels, base_channels)
        if gate_count not in (2, 4):
            raise ValueError("gate_count must be 2 or 4")
        # 门控初始化不改变随后数据增强所用的 CPU 随机序列。
        with torch.random.fork_rng(devices=[]):
            self.gates = nn.ModuleList(
                AttentionGate(up.out_channels, up.out_channels, max(1, up.out_channels // 2))
                for up in self.up[:gate_count]
            )

    def forward(self, x):
        height, width = x.shape[-2:]
        x = F.pad(x, (0, -width % 16, 0, -height % 16))
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for level, (up, block, skip) in enumerate(zip(self.up, self.decoder, reversed(skips))):
            x = up(x)
            if level < len(self.gates):
                skip = self.gates[level](skip, x)
            x = block(torch.cat((skip, x), dim=1))
        return self.output(x).sigmoid()[..., :height, :width]
