"""Train a multi-resolution flow on frozen TAESD codes from 224-pixel images."""
import argparse
import copy
import csv
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from courseutils import get_dataset
from pyramid import PyramidFlow
from tiny_autoencoder import Encoder
from train import REV, cache_latents
from train_layout import cluster


@torch.inference_mode()
def high_resolution_codes():
    path = Path(f"_runs/latents-{REV}-224-flips.pt")
    if path.exists():
        return torch.load(path, weights_only=True)
    cache_latents()
    enc = Encoder().eval().cuda().to(memory_format=torch.channels_last)
    enc.load_state_dict(torch.load("_deps/taesd/taesd_encoder.pth", weights_only=True))
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    result = {}
    for split in ("train", "test"):
        chunks = []
        for x, _ in DataLoader(get_dataset("_data", transform, split), 16):
            x = x.cuda()
            if split == "train":
                x = torch.cat([x, x.flip((-1,))])
            chunks.append(enc(x).half().cpu())
        result[split] = torch.cat(chunks, 0)
    torch.save(result, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return result


def loss(net, x, labels, classes, n, rng):
    device = x.device
    idx = torch.randint(len(x), (n,), generator=rng, device=device)
    data = x[idx]
    t = torch.rand(n, device=device, generator=rng)
    noise = torch.randn(data.shape, device=device, generator=rng)
    labels = labels[idx].masked_fill(torch.rand(n, device=device, generator=rng) < 0.12, classes)
    noisy = data.lerp(noise, t[:, None, None, None])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
        prediction = net(noisy, t, labels)
    return F.mse_loss(prediction.float(), noise - data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=48000)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for folder in ("_runs", "experiments"):
        Path(folder).mkdir(exist_ok=True)
    torch.manual_seed(229)
    rng = torch.Generator(device="cuda").manual_seed(229)
    torch.backends.cudnn.allow_tf32 = True
    data = high_resolution_codes()
    train, valid = (data[s].cuda().float() for s in ("train", "test"))
    mean = train.mean((0, 2, 3), keepdim=True)
    std = train.std((0, 2, 3), keepdim=True)
    train = (train - mean) / std
    valid = (valid - mean) / std
    classes = 32
    ids, val_ids, sizes = cluster(train, valid, classes, rng)
    model = PyramidFlow(args.width, classes).cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    resume = Path("_runs/pyramid_resume.pt")
    first, previous = 0, 0.
    if args.resume:
        saved = torch.load(resume, weights_only=True)
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        rng.set_state(saved["rng"])
        first, previous = saved["step"], saved["seconds"]
        del saved
    start = time.perf_counter()
    print(f"Pyramid parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    for step in range(first + 1, args.steps + 1):
        rate = 0.0003 * min(1., step/500) * (0.65 if step > 30000 else 1.)
        opt.param_groups[0]["lr"] = rate
        error = loss(model, train, ids, classes, args.batch, rng)
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.0007, 1 / step))
        if step % 1000 == 0 or step == args.steps:
            with torch.no_grad():
                vrng = torch.Generator(device="cuda").manual_seed(554)
                valid_error = torch.stack([loss(ema, valid, val_ids, classes, args.batch, vrng)
                                           for _ in range(6)]).mean().item()
            elapsed = time.perf_counter() - start + previous
            row = dict(step=step, mse=error.item(), heldout=valid_error, seconds=elapsed, lr=rate)
            print(row, flush=True)
            with Path("experiments/pyramid.csv").open("w" if step == 1000 and not first else "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
            ck = dict(pyramid=True, width=args.width, step=step, latent_side=28, mean=mean.cpu(),
                      std=std.cpu(), guidance=0.5, churn=2., layout_probabilities=(sizes/sizes.sum()).cpu(),
                      model={k:v.cpu().half() for k,v in ema.state_dict().items()})
            torch.save(ck, f"_runs/pyramid_{step}.pt")
            if step % 4000 == 0 or step == args.steps:
                state = dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                             rng=rng.get_state(), step=step, seconds=elapsed)
                torch.save(state, resume.with_suffix(".tmp"))
                resume.with_suffix(".tmp").replace(resume)


if __name__ == "__main__":
    main()
