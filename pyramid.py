"""Multiresolution rectified-flow network on TAESD codes of 224-pixel images."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from models import SinEmb


class Residual(nn.Module):
    def __init__(self, channels, cond):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.affine = nn.Linear(cond, 2 * channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, embedding):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.affine(embedding)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return x + self.conv2(F.silu(h))


class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(n, 3, c // 32, 32, h * w).permute(1, 0, 2, 4, 3)
        values = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
        return x + self.out(values.transpose(-1, -2).reshape(n, c, h, w))


class PyramidFlow(nn.Module):
    def __init__(self, width=64, classes=32):
        super().__init__()
        cond = 3 * width
        deep = width * 2
        self.time = nn.Sequential(SinEmb(width), nn.Linear(width, cond), nn.SiLU(), nn.Linear(cond, cond))
        self.layout = nn.Embedding(classes + 1, cond)
        self.inp = nn.Conv2d(16, width, 3, padding=1)
        self.enc = nn.ModuleList([Residual(width, cond) for _ in range(2)])
        self.down = nn.Conv2d(width, deep, 4, 2, 1)
        self.mid = nn.ModuleList([Residual(deep, cond) for _ in range(4)])
        self.attention = nn.ModuleList([SpatialAttention(deep) for _ in range(2)])
        self.up = nn.Conv2d(deep, 4 * width, 3, padding=1)
        self.dec = nn.ModuleList([Residual(width, cond) for _ in range(3)])
        self.fine_attention = SpatialAttention(width)
        self.out = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 16, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z, t, layout):
        # Unit-variance input and an analytic skip for the linear data-to-noise path.
        time = t[:, None, None, None]
        variance = (1 - time).square() + time.square()
        embed = self.time(t * 1000) + self.layout(layout)
        h = self.inp(F.pixel_unshuffle(z * variance.rsqrt(), 2))
        skip = [h]
        for block in self.enc:
            h = block(h, embed)
            skip.append(h)
        h = self.down(h)
        for i, block in enumerate(self.mid):
            h = block(h, embed)
            if i % 2 == 1:
                h = self.attention[i // 2](h)
        h = F.pixel_shuffle(self.up(h), 2)
        for block, residual in zip(self.dec, reversed(skip)):
            h = block((h + residual) / math.sqrt(2), embed)
        h = self.fine_attention(h)
        estimate = F.pixel_shuffle(self.out(h), 2)
        return (2 * time - 1) * z / variance + estimate * variance.rsqrt()
