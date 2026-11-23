"""Fit a classifier-free rectified flow conditioned on training-set latent clusters."""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from models import UNet
from train import cache_latents


def layout_features(x):
    pooled = F.adaptive_avg_pool2d(x, 4)
    variance = F.adaptive_avg_pool2d(x.square(), 4) - pooled.square()
    return torch.cat((pooled.flatten(1), 0.5 * variance.clamp_min(0).sqrt().flatten(1)), 1)


@torch.no_grad()
def cluster(train, test, count, rng):
    features = layout_features(train)
    validation = layout_features(test)
    centres = features[torch.randperm(len(features), device=train.device, generator=rng)[:count]]
    for _ in range(40):
        labels = torch.cdist(features, centres).argmin(1)
        sizes = torch.bincount(labels, minlength=count)
        sums = torch.zeros_like(centres).index_add_(0, labels, features)
        centres = torch.where(sizes[:, None] > 0, sums / sizes.clamp_min(1)[:, None], centres)
    labels = torch.cdist(features, centres).argmin(1)
    return labels, torch.cdist(validation, centres).argmin(1), torch.bincount(labels, minlength=count)


def loss(model, data, labels, count, batch, rng):
    options = dict(device=data.device, generator=rng)
    indices = torch.randint(len(data), (batch,), **options)
    clean = data[indices]
    condition = labels[indices].masked_fill(torch.rand(batch, **options) < 0.15, count)
    noise = torch.randn(clean.shape, **options)
    t = torch.rand(batch, **options)
    return F.mse_loss(model(clean.lerp(noise, t[:, None, None, None]), t, condition), noise - clean)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--classes", type=int, default=32)
    args = p.parse_args()
    torch.manual_seed(112)
    rng = torch.Generator(device="cuda").manual_seed(112)
    torch.backends.cudnn.allow_tf32 = True
    ck = torch.load(args.init, weights_only=True, map_location="cpu")
    data = cache_latents()
    mean, std = ck["mean"].cuda(), ck["std"].cuda()
    train, test = [(data[k].cuda().float() - mean) / std for k in ("train", "test")]
    labels, val_labels, sizes = cluster(train, test, args.classes, rng)
    model = UNet(base=ck["base"], td=ck["td"], global_context=True, classes=args.classes).cuda()
    status = model.load_state_dict(ck["model"], strict=False)
    if status.missing_keys != ["layout.weight"] or status.unexpected_keys:
        raise ValueError("Initialise from the unconditional full-resolution attention network")
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    body = [v for k, v in model.named_parameters() if k != "layout.weight"]
    opt = torch.optim.AdamW([{"params": body}, {"params": model.layout.parameters(), "lr": 0.003}], lr=0.0002)
    rows = []
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        error = loss(model, train, labels, args.classes, 64, rng)
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.001, 1 / step))
        if step % 1000 == 0 or step == args.steps:
            with torch.no_grad():
                vrng = torch.Generator(device="cuda").manual_seed(701)
                val = torch.stack([loss(ema, test, val_labels, args.classes, 64, vrng) for _ in range(8)]).mean().item()
            elapsed = time.perf_counter() - start
            rows.append(dict(step=step, loss=error.item(), validation=val, seconds=elapsed))
            print(rows[-1], flush=True)
            with Path("experiments/layout.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            out = {k: ck[k] for k in ("base", "td", "global_context", "mean", "std")}
            out.update(step=step, layout_probabilities=(sizes / sizes.sum()).cpu(), guidance=1., churn=3.,
                       model={k: v.cpu().half() for k, v in ema.state_dict().items()})
            torch.save(out, f"_runs/layout_{step}.pt")
    info = dict(seed=112, steps=args.steps, cluster_sizes=sizes.tolist(), seconds=elapsed,
                gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    Path("experiments/layout.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
