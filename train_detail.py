"""Learn RGB detail from paired frozen-decoder reconstructions and real training images."""
import argparse
import copy
import csv
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from courseutils import get_dataset
from detail import DetailNet, ResidualDetailFlow
from models import unpack_weights
from tiny_autoencoder import Decoder
from train import cache_latents


@torch.inference_mode()
def pairs(split, latents, decoder):
    transform = transforms.Compose([transforms.Resize((112, 112)), transforms.PILToTensor()])
    images = torch.cat([x for x, _ in DataLoader(get_dataset("_data", transform, split), 64)])
    decoded = torch.cat([(decoder(z.cuda().float()).clamp(0, 1) * 255).round().byte()
                         for z in latents.split(32)])
    return images.cuda(), decoded


def discriminator():
    layers = []
    channels = 3
    for width in (24, 48, 96, 128):
        layers.extend([nn.utils.parametrizations.spectral_norm(nn.Conv2d(channels, width, 4, 2, 1)),
                       nn.LeakyReLU(0.2)])
        channels = width
    return nn.Sequential(*layers, nn.Conv2d(channels, 1, 3, padding=1))


def gradients(x):
    return x[:, :, 1:, :] - x[:, :, :-1, :], x[:, :, :, 1:] - x[:, :, :, :-1]


def residual_loss(net, target, decoded, rng):
    n = len(target)
    options = dict(device=target.device, generator=rng)
    mix = 0.65 + 0.35 * torch.rand(n, 1, 1, 1, **options)
    coarse = F.avg_pool2d(target.lerp(decoded, mix), 2)
    blur = F.avg_pool2d(coarse, 3, 1, 1, count_include_pad=False)
    coarse = coarse.lerp(blur, 0.4 * torch.rand(n, 1, 1, 1, **options))
    coarse = (coarse + 0.025 * torch.randn(coarse.shape, **options)).clamp(0, 1)
    clean = F.pixel_unshuffle((target - net.base_image(coarse)) / 0.12, 2)
    t = torch.rand(n, **options)
    noise = torch.randn(clean.shape, **options)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
        pred = net(clean.lerp(noise, t[:, None, None, None]), t, coarse)
    return F.mse_loss(pred.float(), noise - clean)


def train_residual(args, train, recon, valid, valid_recon):
    model = ResidualDetailFlow().cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00025)
    rng = torch.Generator(device="cuda").manual_seed(813)
    tag = args.run_name or "residual_detail"
    rows = []
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(train), (32,), device="cuda", generator=rng)
        target, decoded = train[idx].float() / 255, recon[idx].float() / 255
        if step % 2:
            target, decoded = target.flip((-1,)), decoded.flip((-1,))
        loss = residual_loss(model, target, decoded, rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(.002, 1 / step))
        if step % 1000 == 0 or step == args.steps:
            with torch.no_grad():
                vrng = torch.Generator(device="cuda").manual_seed(814)
                validation = torch.stack([
                    residual_loss(ema, x.float() / 255, y.float() / 255, vrng)
                    for x, y in zip(valid[:128].split(32), valid_recon[:128].split(32))
                ]).mean().item()
            row = dict(step=step, training_mse=loss.item(), validation=validation,
                       seconds=time.perf_counter() - start)
            rows.append(row)
            print(row, flush=True)
            with Path(f"experiments/{tag}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
                writer.writerows(rows)
            torch.save({k: v.cpu().half() for k, v in ema.state_dict().items()}, f"_runs/{tag}_{step}.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--generated", type=Path, help="Independent generated training images for unpaired refinement")
    p.add_argument("--init", type=Path)
    p.add_argument("--run-name", help="Distinct filename prefix for this training run")
    p.add_argument("--residual-flow", action="store_true", help="Train the conditional 56-to-112 RGB residual flow")
    args = p.parse_args()
    if args.steps < 1:
        p.error("Steps must be positive")
    if args.residual_flow and (args.generated or args.init):
        p.error("Residual flow training uses paired data and starts from scratch")
    for folder in ("_runs", "experiments"):
        Path(folder).mkdir(exist_ok=True)
    tag = "transfer" if args.generated else "detail"
    if args.run_name:
        if not args.run_name.replace("_", "").isalnum():
            p.error("Use letters, digits and underscores for the run name")
        tag = args.run_name
    torch.manual_seed(813)
    torch.backends.cudnn.allow_tf32 = True
    data = cache_latents()
    decoder = Decoder().eval().cuda()
    decoder.load_state_dict(unpack_weights(torch.load("checkpoints/taesd_decoder.pt", weights_only=True)))
    train, recon = pairs("train", data["train"], decoder)
    valid, valid_recon = pairs("test", data["test"], decoder)
    if args.residual_flow:
        train_residual(args, train, recon, valid, valid_recon)
        return
    generated = None
    if args.generated:
        images = []
        for path in sorted(args.generated.glob("*.png")):
            with Image.open(path) as source:
                images.append(transforms.functional.pil_to_tensor(source.convert("RGB")))
        if not images:
            raise ValueError("Provide a folder containing generated RGB training images")
        generated = torch.stack(images).cuda()
    model = DetailNet().cuda().to(memory_format=torch.channels_last)
    if args.init:
        model.load_state_dict(unpack_weights(torch.load(args.init, weights_only=True)))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    critic = discriminator().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0002, betas=(0.9, 0.99))
    dopt = torch.optim.AdamW(critic.parameters(), lr=0.00015, betas=(0., 0.99))
    rows = []
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(train), (24,), device="cuda")
        target, x = train[idx].float() / 255, recon[idx].float() / 255
        if step % 2:
            x, target = x.flip((-1,)), target.flip((-1,))
        # Small blurs span the softer edges encountered in generated images.
        if step % 3 == 0:
            x = x.lerp(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False), 0.4)
        if generated is not None:
            sample = generated[torch.randint(len(generated), (16,), device="cuda")].float() / 255
            if step % 2:
                sample = sample.flip((-1,))
            batch = model(torch.cat((x, sample)))
            pred, unpaired = batch.split((len(x), len(sample)))
        else:
            pred = model(x)
            batch = pred
        critic.requires_grad_(True)
        dloss = F.relu(1 - critic(target)).mean() + F.relu(1 + critic(batch.detach())).mean()
        dopt.zero_grad(set_to_none=True)
        dloss.backward()
        dopt.step()
        critic.requires_grad_(False)
        pixel = F.l1_loss(pred, target)
        edge = sum(F.l1_loss(a, b) for a, b in zip(gradients(pred), gradients(target))) / 2
        weight = min(1., step / 1000) * 0.012
        loss = pixel + 0.5 * edge - weight * critic(pred).mean()
        if generated is not None:
            coarse = F.l1_loss(F.avg_pool2d(unpaired, 8), F.avg_pool2d(sample, 8))
            loss = loss + 0.8 * coarse + 0.15 * F.l1_loss(unpaired, sample) - 0.025 * critic(unpaired).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(.005, 1 / step))
        if step % 500 == 0 or step == args.steps:
            with torch.no_grad():
                gt, blurry = valid[:128].float() / 255, valid_recon[:128].float() / 255
                improved = torch.cat([ema(v).clamp(0, 1) for v in blurry.split(16)])
                row = dict(step=step, training_l1=pixel.item(), baseline_l1=F.l1_loss(blurry, gt).item(),
                           refined_l1=F.l1_loss(improved, gt).item(), seconds=time.perf_counter()-start)
            rows.append(row)
            print(row, flush=True)
            with Path(f"experiments/{tag}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
                writer.writerows(rows)
            torch.save({k:v.cpu().half() for k,v in ema.state_dict().items()}, f"_runs/{tag}_{step}.pt")


if __name__ == "__main__":
    main()
