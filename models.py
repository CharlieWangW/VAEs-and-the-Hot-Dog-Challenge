"""Velocity-field UNet for rectified-flow generation in the SD-2 VAE latent space.

Shared by `train_flow_matching.py` (fits v_theta) and `generate.py` (samples). The
network is deliberately small (4x14x14 latents) so it trains within the T4 budget.
`base` (channel width) is the main capacity knob.
"""
import math

import torch
import torch.nn as nn


def unpack_weights(state):
    return {
        name: value[0].float() * value[1] if isinstance(value, tuple) else value
        for name, value in state.items()
    }


class SinEmb(nn.Module):
    """Sinusoidal timestep embedding."""

    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, t):
        half = self.d // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], -1)


class Block(nn.Module):
    """Two conv layers + GroupNorm/SiLU with a timestep-conditioned bias and a residual."""

    def __init__(self, ci, co, td):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, padding=1)
        self.c2 = nn.Conv2d(co, co, 3, padding=1)
        self.n1 = nn.GroupNorm(8, co)
        self.n2 = nn.GroupNorm(8, co)
        self.tm = nn.Linear(td, co)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x, t):
        h = self.act(self.n1(self.c1(x)))
        h = h + self.tm(t)[..., None, None]
        h = self.act(self.n2(self.c2(h)))
        return h + self.skip(x)


class SpatialPrior(nn.Module):
    """A small class-conditional velocity network for 4×4 latent maps."""

    def __init__(self, classes):
        super().__init__()
        self.labels = nn.Embedding(classes, 32)
        self.time = SinEmb(32)
        self.inp = nn.Linear(128, 128)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
            for _ in range(2)
        ])
        self.out = nn.Linear(128, 64)

    def forward(self, x, t, labels):
        time = t.view(-1, 1, 1, 1)
        variance = (1 - time).square() + time.square()
        h = torch.cat(((x / variance.sqrt()).flatten(1), self.labels(labels), self.time(t * 1000)), dim=1)
        h = torch.nn.functional.silu(self.inp(h))
        for block in self.blocks:
            h = h + block(h)
        return (2 * time - 1) * x / variance + self.out(h).reshape_as(x) / variance.sqrt()


class UNet(nn.Module):
    """Predicts the velocity v_theta(z, t) for a [B,4,14,14] latent and scalar time t."""

    def __init__(self, ch=4, base=128, td=256, multiscale=False, global_context=False, classes=0,
                 spatial=False, time_scale=1):
        super().__init__()
        self.time_scale = time_scale
        if classes:
            self.layout = nn.Embedding(classes + 1, td)
            nn.init.zeros_(self.layout.weight)
        self.global_context = global_context
        if global_context:
            width = 2 * base
            self.token_norm = nn.LayerNorm(width)
            self.token_position = nn.Parameter(torch.randn(1, 196, width) * 0.02)
            self.token_mix = nn.MultiheadAttention(width, 4, batch_first=True)
            nn.init.zeros_(self.token_mix.out_proj.weight)
            nn.init.zeros_(self.token_mix.out_proj.bias)
        self.multiscale = multiscale
        if multiscale:
            width = base * 2
            self.down = nn.Conv2d(width, width, 4, 2, 1)
            self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
            self.norm = nn.LayerNorm(width)
            self.position = nn.Parameter(torch.randn(1, 49, width) * 0.02)
        self.temb = nn.Sequential(SinEmb(td), nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td))
        self.inp = nn.Conv2d(ch, base, 3, padding=1)
        self.d1 = Block(base, base * 2, td)
        self.d2 = Block(base * 2, base * 2, td)
        self.mid = Block(base * 2, base * 2, td)
        self.u1 = Block(base * 2 + base * 2, base * 2, td)
        self.u2 = Block(base * 2 + base, base, td)
        self.out = nn.Conv2d(base, ch, 1)
        if spatial:
            self.spatial_in = nn.Conv2d(4, base, 3, padding=1, bias=False)
            nn.init.zeros_(self.spatial_in.weight)

    def forward(self, x, t, layout=None, spatial=None):
        te = self.temb(t if self.time_scale == 1 else t * self.time_scale)
        if layout is not None:
            te = te + self.layout(layout)
        x0 = self.inp(x)
        if spatial is not None:
            spatial = nn.functional.interpolate(spatial, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x0 = x0 + self.spatial_in(spatial)
        h1 = self.d1(x0, te)
        h2 = self.d2(self.down(h1) if self.multiscale else h1, te)
        m = self.mid(h2, te)
        if self.global_context:
            tokens = m.flatten(2).transpose(1, 2)
            position = self.token_position
            if m.shape[-2:] != (14, 14):
                grid = position.transpose(1, 2).reshape(1, -1, 14, 14)
                grid = nn.functional.interpolate(grid, size=m.shape[-2:], mode="bilinear", align_corners=False)
                position = grid.flatten(2).transpose(1, 2)
            q = self.token_norm(tokens) + position
            mixed, _ = self.token_mix(q, q, q, need_weights=False)
            m = m + mixed.transpose(1, 2).reshape_as(m)
        if self.multiscale:
            sequence = m.flatten(2).transpose(1, 2)
            query = self.norm(sequence) + self.position
            mixed, _ = self.attention(query, query, query, need_weights=False)
            m = (sequence + mixed).transpose(1, 2).reshape_as(m)
        u = self.u1(torch.cat([m, h2], 1), te)
        if self.multiscale:
            u = nn.functional.interpolate(u, size=x0.shape[-2:], mode="nearest") + h1
        u = self.u2(torch.cat([u, x0], 1), te)
        return self.out(u)
