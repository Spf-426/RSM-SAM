from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# Parallel feature adaptation
# ----------------------------------------------------------------------

class ConvNormAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=3, p=1, groups=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, padding=p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )


class ORSIAdapter(nn.Module):
    """Remote-sensing domain adapter.

    x_out = x + gamma * Gate(x) * Conv1x1(DWConv3x3(GELU(Conv1x1(x))))
    This gives SAM2 features local texture calibration without full fine-tuning.
    """
    def __init__(self, channels: int = 256, reduction: int = 4):
        super().__init__()
        mid = max(32, channels // reduction)
        self.down = nn.Conv2d(channels, mid, 1, bias=False)
        self.dw = nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False)
        self.bn = nn.BatchNorm2d(mid)
        self.act = nn.GELU()
        self.up = nn.Conv2d(mid, channels, 1, bias=False)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(16, channels // 8), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(16, channels // 8), channels, 1),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        y = self.down(x)
        y = self.act(self.bn(self.dw(y)))
        y = self.up(y)
        return x + self.gamma * self.gate(x) * y
