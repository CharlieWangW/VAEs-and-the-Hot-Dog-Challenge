"""A residual RGB detail model for images decoded by frozen TAESD."""
import torch
from torch import nn
from torch.nn import functional as F

from models import Block, SinEmb


def blend_detail(image, refined, strength, chroma_smooth=0.):
    """Soften high-frequency colour in the correction while retaining its luminance."""
    if not chroma_smooth:
        return (refined if strength == 1 else image.lerp(refined, strength)).clamp(0, 1)
    correction = refined - image
    luminance = (correction * correction.new_tensor([.2126, .7152, .0722])[None, :, None, None]).sum(
        dim=1, keepdim=True)
    chroma = correction - luminance
    kernel = chroma.new_tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
    smooth = F.conv2d(F.pad(chroma, (1, 1, 1, 1), mode="replicate"),
                      kernel.expand(3, 1, 3, 3).contiguous(), groups=3)
    return (image + strength * (luminance + chroma.lerp(smooth, chroma_smooth))).clamp(0, 1)


class LatentUpsampler(nn.Module):
    """Predict the 160-pixel TAESD code from the matching 112-pixel code."""

    def __init__(self, width=48):
        super().__init__()
        self.stem = nn.Conv2d(4, width, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1)) for _ in range(3))
        self.detail = nn.Conv2d(width, 16, 3, padding=1)
        nn.init.zeros_(self.detail.weight)
        nn.init.zeros_(self.detail.bias)

    def forward(self, code):
        features = self.stem(code)
        for block in self.blocks:
            features = features + 0.5 * block(features)
        residual = F.pixel_shuffle(self.detail(F.silu(features)), 2)
        residual = F.interpolate(residual, size=(20, 20), mode="bilinear", align_corners=False, antialias=True)
        return F.interpolate(code, size=(20, 20), mode="bilinear", align_corners=False) + residual


class DetailNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.stem = nn.Conv2d(12, width, 3, padding=1)
        self.down = nn.Conv2d(width, width * 2, 4, stride=2, padding=1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv2d(2 * width, 2 * width, 3, padding=1), nn.LeakyReLU(0.1),
            nn.Conv2d(2 * width, 2 * width, 3, padding=1)) for _ in range(3))
        self.up = nn.Conv2d(2 * width, 4 * width, 3, padding=1)
        self.out = nn.Conv2d(width, 12, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, image):
        stem = F.leaky_relu(self.stem(F.pixel_unshuffle(image, 2)), 0.1)
        h = self.down(stem)
        for block in self.blocks:
            h = h + 0.5 * block(h)
        h = F.leaky_relu(F.pixel_shuffle(self.up(h), 2) + stem, 0.1)
        return image + F.pixel_shuffle(self.out(h), 2)


class ResidualDetailFlow(nn.Module):
    """Predict a velocity for the RGB residual of a 2× upsampled condition."""

    def __init__(self):
        super().__init__()
        self.time = nn.Sequential(SinEmb(64), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.stem = nn.Conv2d(15, 32, 3, padding=1)
        self.down = nn.Conv2d(32, 48, 4, stride=2, padding=1)
        self.blocks = nn.ModuleList([Block(48, 48, 128) for _ in range(3)])
        self.up = nn.Conv2d(48, 128, 3, padding=1)
        self.fine = Block(32, 32, 128)
        self.out = nn.Conv2d(32, 12, 3, padding=1)

    def forward(self, residual, t, coarse):
        time = self.time(1000 * t)
        skip = F.silu(self.stem(torch.cat((residual, 2 * coarse - 1), dim=1)))
        h = self.down(skip)
        for block in self.blocks:
            h = block(h, time)
        h = F.pixel_shuffle(self.up(h), 2) + skip
        return self.out(self.fine(h, time))

    @staticmethod
    def base_image(coarse):
        return F.interpolate(coarse, scale_factor=2, mode="bilinear", align_corners=False)
