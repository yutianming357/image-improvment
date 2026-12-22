"""加性空间注意力门。"""
from torch import nn


class AttentionGate(nn.Module):
    def __init__(self, x_channels, g_channels, hidden_channels):
        super().__init__()
        self.skip_projection = nn.Conv2d(x_channels, hidden_channels, 1)
        self.gate_projection = nn.Conv2d(g_channels, hidden_channels, 1)
        self.score = nn.Sequential(nn.ReLU(), nn.Conv2d(hidden_channels, 1, 1), nn.Sigmoid())

    def forward(self, x, g):
        """要求上采样后的 g 与 x 同分辨率，单通道权重在特征通道间共享。"""
        if x.ndim != 4 or g.ndim != 4 or x.shape[0] != g.shape[0] or x.shape[2:] != g.shape[2:]:
            raise ValueError(f"expected aligned BCHW tensors: {x.shape}, {g.shape}")
        if x.size(1) != self.skip_projection.in_channels or g.size(1) != self.gate_projection.in_channels:
            raise ValueError("attention gate channel mismatch")
        weights = self.score(self.skip_projection(x) + self.gate_projection(g))
        return x * weights
