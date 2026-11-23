"""Fold the four square-image poses into one orientation before encoding."""
import torch
from torch.nn import functional as F


def estimate_pose(rgb):
    smooth = F.avg_pool2d(rgb, 5, stride=1)
    dx = smooth[:, :, 1:-1, 2:] - smooth[:, :, 1:-1, :-2]
    dy = smooth[:, :, 2:, 1:-1] - smooth[:, :, :-2, 1:-1]
    r, g, b = smooth[:, :, 1:-1, 1:-1].unbind(1)
    warm = ((r - b).clamp_min(0) * (r - g + 0.12).clamp_min(0))[:, None]
    a = (warm * (dx.square() - dy.square())).sum((1, 2, 3))
    b = (warm * dx * dy).sum((1, 2, 3))
    return 2 * (a > 0).long() + (b > 0).long()


def transform_pose(images, poses, inverse=False):
    def transpose(x):
        return torch.where((poses >= 2)[:, None, None, None], x.transpose(-1, -2), x)
    def flip(x):
        return torch.where((poses % 2 == 1)[:, None, None, None], x.flip((-1,)), x)
    return transpose(flip(images)) if inverse else flip(transpose(images))
