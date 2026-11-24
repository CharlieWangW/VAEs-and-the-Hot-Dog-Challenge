"""Fit a small adapter to paired 112- and 160-pixel codes from frozen TAESD."""
import argparse
import copy
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from detail import LatentUpsampler
from train_layout import pose_latents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8000)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Steps must be positive")
    torch.manual_seed(6405)
    torch.backends.cudnn.allow_tf32 = True
    output = Path("_runs")
    output.mkdir(exist_ok=True)
    low = pose_latents()
    high = pose_latents(160, reference=low)
    if not torch.equal(low["train_pose"], high["train_pose"]):
        raise ValueError("Mismatched training poses")
    x, y = low["train"].cuda().float(), high["train"].cuda().float()
    model = LatentUpsampler().cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    critic = nn.Sequential(nn.Conv2d(4, 32, 3, padding=1), nn.LeakyReLU(0.2),
                           nn.Conv2d(32, 48, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
                           nn.Conv2d(48, 1, 3, padding=1)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    disc_opt = torch.optim.AdamW(critic.parameters(), lr=0.00015, betas=(0., 0.99))
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(x), (64,), device="cuda")
        target = y[idx]
        pred = model(x[idx])
        loss = F.l1_loss(pred, target)
        for dim in (2, 3):
            loss = loss + 0.2 * F.l1_loss(pred.diff(dim=dim), target.diff(dim=dim))
        if step > 4000:
            critic.requires_grad_(True)
            dloss = F.relu(1 - critic(target)).mean() + F.relu(1 + critic(pred.detach())).mean()
            disc_opt.zero_grad(set_to_none=True)
            dloss.backward()
            disc_opt.step()
            critic.requires_grad_(False)
            loss = loss - 0.012 * critic(pred).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.003, 1 / step))
        if step % 1000 == 0 or step == args.steps:
            with torch.no_grad():
                valid = ema(low["test"][:128].cuda().float())
                val_l1 = F.l1_loss(valid, high["test"][:128].cuda().float()).item()
            path = output / f"latent_up_{step}.pt"
            torch.save({k: v.cpu().half() for k, v in ema.state_dict().items()}, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            print(step, val_l1, time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
