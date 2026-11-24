"""Fit a classifier-free rectified flow conditioned on training-set latent clusters."""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from models import UNet, unpack_weights
from courseutils import get_dataset
from pose import estimate_pose, transform_pose
from tiny_autoencoder import Encoder
from train import REV, cache_latents


@torch.inference_mode()
def pose_latents():
    cache = Path(f"_runs/pose-{REV}-112.pt")
    if cache.exists():
        return torch.load(cache, weights_only=True)
    weights = Path("_deps/taesd/taesd_encoder.pth")
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(f"https://raw.githubusercontent.com/madebyollin/taesd/{REV}/taesd_encoder.pth",
                                       str(weights), hash_prefix="15bc6128f0ac51c673d3427216082ebfa62402ffc89763af74edfe259b32d49d")
    encoder = Encoder().cuda().eval()
    encoder.load_state_dict(torch.load(weights, weights_only=True))
    data = {}
    transform = transforms.Compose([transforms.Resize((112,112)), transforms.ToTensor()])
    for split in ("train","test"):
        codes, poses = [], []
        for images, _ in DataLoader(get_dataset("_data", transform, split), batch_size=32):
            images = images.cuda()
            pose = estimate_pose(images)
            codes.append(encoder(transform_pose(images, pose)).cpu().half())
            poses.append(pose.cpu())
        data[split] = torch.cat(codes)
        data[f"{split}_pose"] = torch.cat(poses)
    torch.save(data, cache.with_suffix(".tmp"))
    cache.with_suffix(".tmp").replace(cache)
    return data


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


def loss(model, data, labels, count, batch, rng, time_sampling="uniform"):
    options = dict(device=data.device, generator=rng)
    indices = torch.randint(len(data), (batch,), **options)
    clean = data[indices]
    condition = labels[indices].masked_fill(torch.rand(batch, **options) < 0.15, count)
    noise = torch.randn(clean.shape, **options)
    if time_sampling == "logit-normal":
        t = (1.3 * torch.randn(batch, **options)).sigmoid()
    else:
        t = torch.rand(batch, **options)
    return F.mse_loss(model(clean.lerp(noise, t[:, None, None, None]), t, condition), noise - clean)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--classes", type=int, default=32)
    p.add_argument("--pose", action="store_true")
    p.add_argument("--finetune", action="store_true", help="Continue a trained layout EMA with a fresh optimiser")
    p.add_argument("--time-sampling", choices=("uniform", "logit-normal"), default="uniform")
    args = p.parse_args()
    if args.steps < 1:
        p.error("Steps must be positive")
    for folder in ("_runs", "experiments"):
        Path(folder).mkdir(exist_ok=True)
    torch.manual_seed(112)
    rng = torch.Generator(device="cuda").manual_seed(112)
    torch.backends.cudnn.allow_tf32 = True
    ck = torch.load(args.init, weights_only=True, map_location="cpu")
    if args.finetune and (
        len(ck.get("layout_probabilities", [])) != args.classes
        or ("pose_counts" in ck) != args.pose
    ):
        p.error("Fine-tuning requires matching layout classes and pose preprocessing")
    tag = "pose_layout" if args.pose else "layout"
    if ck["base"] != 32:
        tag += f"_w{ck['base']}"
    if args.finetune:
        tag += "_ft"
    if args.time_sampling != "uniform":
        tag += "_logit"
    data = pose_latents() if args.pose else cache_latents()
    mean, std = ck["mean"].cuda(), ck["std"].cuda()
    train, test = [(data[k].cuda().float() - mean) / std for k in ("train", "test")]
    labels, val_labels, sizes = cluster(train, test, args.classes, rng)
    probabilities = (sizes / sizes.sum()).cpu()
    if args.pose:
        joint = torch.bincount(labels.cpu() * 4 + data["train_pose"], minlength=args.classes * 4)
        pose_counts = joint.reshape(args.classes, 4).float()
    if args.finetune and (
        not torch.equal(probabilities, ck["layout_probabilities"])
        or (args.pose and not torch.equal(pose_counts, ck["pose_counts"]))
    ):
        raise ValueError("Recomputed layout counts differ from the initial checkpoint")
    model = UNet(base=ck["base"], td=ck["td"], global_context=True, classes=args.classes).cuda()
    status = model.load_state_dict(unpack_weights(ck["model"]), strict=args.finetune)
    if not args.finetune and (status.missing_keys != ["layout.weight"] or status.unexpected_keys):
        raise ValueError("Initialise from the unconditional full-resolution attention network")
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    body = [v for k, v in model.named_parameters() if k != "layout.weight"]
    lr, layout_lr = (0.00008, 0.0002) if args.finetune else (0.0002, 0.003)
    opt = torch.optim.AdamW([{"params": body}, {"params": model.layout.parameters(), "lr": layout_lr}], lr=lr)
    rows = []
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        error = loss(model, train, labels, args.classes, 64, rng, args.time_sampling)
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
            with Path(f"experiments/{tag}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            out = {k: ck[k] for k in ("base", "td", "global_context", "mean", "std")}
            out.update(step=step, layout_probabilities=probabilities, guidance=1., churn=3.,
                       model={k: v.cpu().half() for k, v in ema.state_dict().items()})
            if args.pose:
                out["pose_counts"] = pose_counts
            torch.save(out, f"_runs/{tag}_{step}.pt")
    info = dict(seed=112, steps=args.steps, time_sampling=args.time_sampling, finetune=args.finetune,
                cluster_sizes=sizes.tolist(), seconds=elapsed,
                gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    Path(f"experiments/{tag}.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
