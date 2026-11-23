"""A residual RGB detail model for images decoded by frozen TAESD."""
import torch
from torch import nn
from torch.nn import functional as F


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
