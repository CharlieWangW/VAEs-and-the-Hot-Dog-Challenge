"""Rectified flow on frozen TAESD latents. Checkpoints include training provenance."""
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
from torchvision.utils import save_image

from courseutils import get_dataset
from models import UNet, unpack_weights
from tiny_autoencoder import Encoder, Decoder

REV = "fdbae2df989db95761f482efb8977e1182fb68d2"
ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def cache_latents():
    cache = Path("_runs") / f"latents-{REV}-112.pt"
    if cache.exists():
        return torch.load(cache, weights_only=True)
    encoder = Encoder().eval().requires_grad_(False).cuda()
    weights = Path("_deps/taesd/taesd_encoder.pth")
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            f"https://raw.githubusercontent.com/madebyollin/taesd/{REV}/taesd_encoder.pth", str(weights),
            hash_prefix="15bc6128f0ac51c673d3427216082ebfa62402ffc89763af74edfe259b32d49d")
    encoder.load_state_dict(torch.load(weights, weights_only=True))
    decoder = Decoder().eval().cuda()
    decoder.load_state_dict(unpack_weights(torch.load(ROOT / "checkpoints/taesd_decoder.pt", weights_only=True)))
    transform = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor()])
    result = {}
    for split in ("train", "test"):
        loader = DataLoader(get_dataset("_data", transform, split), batch_size=32)
        chunks = []
        for x, _ in loader:
            z = encoder(x.cuda())
            if not chunks and split == "test":
                recon = decoder(z).clamp(0, 1)
                save_image(torch.cat([x[:8], recon[:8].cpu()]), "figures/taesd_recon.png", nrow=8)
            chunks.append(z.cpu().half())
        result[split] = torch.cat(chunks)
        assert result[split].shape[1:] == (4, 14, 14) and result[split].isfinite().all()
    partial = cache.with_suffix(".tmp")
    torch.save(result, partial)
    partial.replace(cache)
    return result


def objective(model, data, batch, rng):
    x = data[torch.randint(len(data), (batch,), device=data.device, generator=rng)]
    noise = torch.randn(x.shape, device=x.device, generator=rng)
    t = torch.rand(batch, device=x.device, generator=rng)
    pred = model(x.lerp(noise, t[:, None, None, None]), t)
    return F.mse_loss(pred, noise - x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--seed", type=int, default=38)
    p.add_argument("--resume", type=Path)
    p.add_argument("--multiscale", action="store_true")
    p.add_argument("--context-init", type=Path, help="Add zero-initialised global attention to an existing single-scale EMA")
    args = p.parse_args()
    if args.context_init and args.multiscale:
        p.error("Full-resolution context requires the single-scale network")
    if args.steps < 1 or args.batch < 1 or args.base < 8 or args.base % 8:
        p.error("Use positive steps and batch size, and a positive base divisible by eight")
    tag = "multiscale" if args.multiscale else "flow"
    if args.context_init:
        tag = "context"
    if args.base != 32:
        tag += f"_w{args.base}"
    for folder in ("_runs", "experiments", "checkpoints", "figures"):
        Path(folder).mkdir(exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    begin = time.perf_counter()
    data = cache_latents()
    train = data["train"].cuda().float()
    test = data["test"].cuda().float()
    mean = train.mean((0, 2, 3), keepdim=True)
    std = train.std((0, 2, 3), keepdim=True)
    train = (train - mean) / std
    test = (test - mean) / std
    net = UNet(base=args.base, td=128, multiscale=args.multiscale, global_context=bool(args.context_init)).cuda()
    if args.context_init:
        init = torch.load(args.context_init, map_location="cpu", weights_only=True)
        status = net.load_state_dict(unpack_weights(init["model"]), strict=False)
        if status.unexpected_keys or any(not key.startswith("token_") for key in status.missing_keys):
            raise ValueError("Incompatible warm-start checkpoint")
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    first, previous, rows = 0, 0., []
    if args.resume:
        state = torch.load(args.resume, weights_only=True)
        if (args.seed, args.base, args.batch) != tuple(state["settings"]):
            raise ValueError("Resume with the original seed, base and batch")
        if args.steps <= state["step"]:
            p.error("Resume with a larger target step count than the checkpoint")
        net.load_state_dict(state["net"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        rng.set_state(state["rng"])
        first, previous, rows = state["step"], state["seconds"], state["rows"]
    start = time.perf_counter()
    for step in range(first + 1, args.steps + 1):
        loss = objective(net, train, args.batch, rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(.001, 1 / step))
        if step % 250 == 0 or step == args.steps:
            with torch.inference_mode():
                vrng = torch.Generator(device="cuda").manual_seed(701)
                val = torch.stack([objective(ema, test, 64, vrng) for _ in range(8)]).mean().item()
            elapsed = time.perf_counter() - start + previous
            rows.append(dict(step=step, minibatch_mse=loss.item(), heldout_mse=val, seconds=elapsed))
            print(rows[-1], flush=True)
            with open(f"experiments/{tag}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            ck = dict(global_context=bool(args.context_init), multiscale=args.multiscale, base=args.base, td=128, step=step, mean=mean.cpu(), std=std.cpu(),
                      model={k:v.cpu().half() for k,v in ema.state_dict().items()})
            torch.save(ck, f"_runs/{tag}_{step}.pt")
            state = dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                         rng=rng.get_state(), step=step, seconds=elapsed, rows=rows,
                         settings=[args.seed, args.base, args.batch])
            torch.save(state, f"_runs/{tag}_resume.tmp")
            Path(f"_runs/{tag}_resume.tmp").replace(f"_runs/{tag}_resume.pt")
    info = dict(steps=args.steps, seed=args.seed, batch=args.batch, base=args.base,
                gpu=torch.cuda.get_device_name(), seconds=elapsed, preparation_seconds=start-begin,
                peak_mib=torch.cuda.max_memory_allocated()/2**20, parameters=sum(p.numel() for p in net.parameters()))
    Path(f"experiments/{tag}.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
