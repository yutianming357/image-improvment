"""带拼接跳连的标准 U-Net。"""
import torch
from torch import nn
from torch.nn import functional as F


def double_conv(in_channels, out_channels):
    """两组保持空间尺寸的卷积、批归一化与 ReLU。"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """输入和输出使用 BCHW，输出由 Sigmoid 限制在 [0, 1]。"""

    def __init__(self, in_channels=3, out_channels=3, base_channels=32):
        super().__init__()
        widths = [base_channels * 2 ** level for level in range(5)]
        self.encoder = nn.ModuleList(double_conv(a, b) for a, b in
                                     zip([in_channels, *widths[:3]], widths[:4]))
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(*widths[-2:])
        pairs = list(zip(widths[:0:-1], widths[-2::-1]))
        self.up = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in pairs)
        self.decoder = nn.ModuleList(double_conv(2 * b, b) for _, b in pairs)
        self.output = nn.Conv2d(widths[0], out_channels, 1)

    def forward(self, x):
        height, width = x.shape[-2:]
        # 补齐至 16 的倍数，让四次池化与跳连对齐，最后裁掉补边。
        x = F.pad(x, (0, -width % 16, 0, -height % 16))
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            x = block(torch.cat((skip, up(x)), dim=1))
        return self.output(x).sigmoid()[..., :height, :width]
