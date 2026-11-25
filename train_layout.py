"""Fit a classifier-free rectified flow conditioned on training-set latent clusters."""
import argparse
import copy
import csv
import json
import tempfile
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from models import SpatialPrior, UNet, unpack_weights
from courseutils import get_dataset
from pose import estimate_pose, transform_pose
from tiny_autoencoder import Encoder
from train import REV, cache_latents


def pose_encoder(name):
    if name == "sd-mse":
        from diffusers import AutoencoderKL
        from safetensors.torch import load_file

        path = Path("_deps/sd-vae-ft-mse-31f26fd")
        model = AutoencoderKL.from_config(json.loads((path / "config.json").read_text()))
        state = load_file(str(path / "diffusion_pytorch_model.safetensors"))
        model._convert_deprecated_attention_blocks(state)
        model.load_state_dict(state)
        model.eval().cuda().half()

        def encode(images):
            posterior = model.encode((2 * images - 1).half()).latent_dist
            return posterior.mode() * model.config.scaling_factor

        return encode
    weights = Path("_deps/taesd/taesd_encoder.pth")
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(f"https://raw.githubusercontent.com/madebyollin/taesd/{REV}/taesd_encoder.pth",
                                       str(weights), hash_prefix="15bc6128f0ac51c673d3427216082ebfa62402ffc89763af74edfe259b32d49d")
    encoder = Encoder().cuda().eval()
    encoder.load_state_dict(torch.load(weights, weights_only=True))
    return encoder


@torch.inference_mode()
def pose_latents(resolution=112, reference=None, encoder_name="taesd"):
    revision = REV if encoder_name == "taesd" else "sd-mse-31f26fde"
    cache = Path(f"_runs/pose-{revision}-{resolution}.pt")
    if cache.exists():
        return torch.load(cache, weights_only=True)
    if resolution != 112 and reference is None:
        reference = pose_latents()
    encoder = pose_encoder(encoder_name)
    data = {}
    transform = transforms.Compose([transforms.Resize((resolution, resolution)), transforms.ToTensor()])
    for split in ("train","test"):
        codes, poses = [], []
        offset = 0
        for images, _ in DataLoader(get_dataset("_data", transform, split), batch_size=32):
            images = images.cuda()
            pose = (estimate_pose(images) if reference is None else
                    reference[f"{split}_pose"][offset:offset + len(images)].cuda())
            offset += len(images)
            codes.append(encoder(transform_pose(images, pose)).cpu().half())
            poses.append(pose.cpu())
        data[split] = torch.cat(codes)
        data[f"{split}_pose"] = torch.cat(poses)
    with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".tmp", delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(data, temp)
        temp.replace(cache)
    finally:
        temp.unlink(missing_ok=True)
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


def loss(model, data, labels, count, batch, rng, time_sampling="uniform", spatial=None, prior=None):
    options = dict(device=data.device, generator=rng)
    indices = torch.randint(len(data), (batch,), **options)
    clean = data[indices]
    condition = labels[indices].masked_fill(torch.rand(batch, **options) < 0.15, count)
    noise = torch.randn(clean.shape, **options)
    if time_sampling == "logit-normal":
        t = (1.3 * torch.randn(batch, **options)).sigmoid()
    else:
        t = torch.rand(batch, **options)
    time = t[:, None, None, None]
    inputs = clean.lerp(noise, time)
    if spatial is None:
        return F.mse_loss(model(inputs, t, condition), noise - clean)
    layouts, scale = spatial
    layout = layouts[indices]
    layout_noise = torch.randn(layout.shape, **options)
    velocity = prior(layout.lerp(layout_noise, time), t, labels[indices])
    prior_loss = F.mse_loss(velocity, layout_noise - layout)
    condition_map = (layout + 0.10 * torch.randn(layout.shape, **options)) * scale
    condition_map = condition_map.masked_fill((condition == count)[:, None, None, None], 0)
    fine_loss = F.mse_loss(model(inputs, t, condition, condition_map), noise - clean)
    return fine_loss + prior_loss


def main():
    p = argparse.ArgumentParser()
    initialization = p.add_mutually_exclusive_group(required=True)
    initialization.add_argument("--init", type=Path)
    initialization.add_argument("--from-scratch", action="store_true", help="Randomly initialise the layout-conditioned flow")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--resume", type=Path, help="Resume an interrupted from-scratch run")
    p.add_argument("--bf16", action="store_true", help="Use bfloat16 autocast during training")
    p.add_argument("--resolution", type=int, choices=(112, 160),
                   help="Image resolution for pose-conditioned training (defaults to the checkpoint resolution)")
    p.add_argument("--encoder", choices=("taesd", "sd-mse"), help="Frozen encoder for pose-conditioned training")
    p.add_argument("--base", type=int, help="Channel width for from-scratch training (default: 48)")
    p.add_argument("--time-scale", type=int, help="Multiplier for the sinusoidal time embedding (default: 1)")
    p.add_argument("--classes", type=int, default=32)
    p.add_argument("--pose", action="store_true")
    p.add_argument("--finetune", action="store_true", help="Continue a trained layout EMA with a fresh optimiser")
    p.add_argument("--spatial", action="store_true", help="Learn a coarse layout prior and spatial conditioning")
    p.add_argument("--run-name", help="Override the output filename prefix")
    p.add_argument("--time-sampling", choices=("uniform", "logit-normal"), default="uniform")
    args = p.parse_args()
    if args.steps < 1:
        p.error("Steps must be positive")
    if args.time_scale is not None and (args.time_scale < 1 or not args.from_scratch):
        p.error("--time-scale requires --from-scratch and a positive integer")
    if args.base is not None and (not args.from_scratch or args.base < 8 or args.base % 8):
        p.error("--base requires --from-scratch and a positive multiple of eight")
    if args.run_name and not args.run_name.replace("_", "").isalnum():
        p.error("Use letters, digits and underscores for the run name")
    if args.spatial and not (args.finetune and args.pose):
        p.error("Spatial conditioning requires fine-tuning a pose checkpoint")
    if args.from_scratch and args.finetune:
        p.error("Fine-tuning requires initial model weights")
    if args.resume and not args.from_scratch:
        p.error("--resume applies to from-scratch training")
    if args.bf16 and torch.cuda.get_device_capability()[0] < 8:
        p.error("The training GPU must support native bfloat16")
    for folder in ("_runs", "experiments"):
        Path(folder).mkdir(exist_ok=True)
    torch.manual_seed(112)
    torch.set_num_threads(4)
    rng = torch.Generator(device="cuda").manual_seed(112)
    torch.backends.cudnn.allow_tf32 = True
    if args.from_scratch:
        reference = cache_latents()["train"].cuda().float()
        ck = dict(base=args.base or 48, td=128, global_context=True, time_scale=args.time_scale or 1,
                  mean=reference.mean((0, 2, 3), keepdim=True).cpu(),
                  std=reference.std((0, 2, 3), keepdim=True).cpu())
        del reference
    else:
        ck = torch.load(args.init, weights_only=True, map_location="cpu")
    encoder_name = args.encoder or ck.get("encoder_name", "taesd")
    if encoder_name != "taesd" and not args.pose:
        p.error("SD encoding requires pose preprocessing")
    resolution = args.resolution or 8 * ck.get("latent_side", 14)
    if resolution != 112 and (not args.pose or args.spatial):
        p.error("Higher resolutions require pose-conditioned class-only training")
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
    if args.from_scratch:
        tag += "_scratch"
    if args.time_sampling != "uniform":
        tag += "_logit"
    time_scale = ck.get("time_scale", 1)
    if time_scale != 1:
        tag += f"_t{time_scale}"
    if args.spatial:
        tag += "_spatial"
    if resolution != 112:
        tag += f"_r{resolution}"
    if encoder_name != "taesd":
        tag += "_sd_mse"
    tag = args.run_name or tag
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
    if resolution != 112 or encoder_name != "taesd":
        codes = pose_latents(resolution, reference=data, encoder_name=encoder_name)
        train, test = [(codes[k].cuda().float() - mean) / std for k in ("train", "test")]
    model = UNet(base=ck["base"], td=ck["td"], global_context=True, classes=args.classes,
                 spatial=args.spatial, time_scale=time_scale).cuda()
    if not args.from_scratch:
        status = model.load_state_dict(unpack_weights(ck["model"]), strict=False)
        expected = ["spatial_in.weight"] if args.spatial else ([] if args.finetune else ["layout.weight"])
        if status.missing_keys != expected or status.unexpected_keys:
            raise ValueError("Initial checkpoint does not match the requested layout model")
    if args.bf16:
        model = model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    body = [v for k, v in model.named_parameters() if k != "layout.weight"]
    lr, layout_lr = (0.00008, 0.0002) if args.finetune else (0.0002, 0.003)
    opt = torch.optim.AdamW([{"params": body}, {"params": model.layout.parameters(), "lr": layout_lr}],
                            lr=lr, fused=args.bf16)
    train_spatial = test_spatial = prior = prior_ema = None
    if args.spatial:
        coarse_train, coarse_test = (F.adaptive_avg_pool2d(x, 4) for x in (train, test))
        scale = coarse_train.std(dim=(0, 2, 3), keepdim=True).clamp_min(0.001)
        train_spatial, test_spatial = ((coarse_train / scale, scale), (coarse_test / scale, scale))
        prior = SpatialPrior(args.classes).cuda()
        prior_ema = copy.deepcopy(prior).eval().requires_grad_(False)
        opt.add_param_group({"params": prior.parameters(), "lr": 0.0005})
    rows = []
    first, previous = 0, 0.
    settings = [args.pose, args.classes, args.time_sampling, args.bf16]
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state.get("encoder_name", "taesd") != encoder_name:
            p.error("Resume with the same encoder")
        if state.get("resolution", 112) != resolution:
            p.error("Resume with the same training resolution")
        if state.get("time_scale", 1) != time_scale:
            p.error("Resume with the time scale used to create the checkpoint")
        if state["model"]["inp.weight"].shape[0] != ck["base"]:
            p.error("Resume with the channel width used to create the checkpoint")
        if (state["settings"] != settings or not torch.equal(state["probabilities"], probabilities)
                or (args.pose and not torch.equal(state["pose_counts"], pose_counts))):
            raise ValueError("Resume with matching preprocessing and training settings")
        first, previous, rows = state["step"], state["seconds"], state["rows"]
        if first >= args.steps:
            p.error("Resume with a larger target step count")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        del state
    start = time.perf_counter()
    for step in range(first + 1, args.steps + 1):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            error = loss(model, train, labels, args.classes, 64, rng, args.time_sampling, train_spatial, prior)
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.001, 1 / step))
            if prior is not None:
                torch._foreach_lerp_(list(prior_ema.parameters()), list(prior.parameters()), max(0.001, 1 / step))
        if step % 1000 == 0 or step == args.steps:
            with torch.no_grad():
                vrng = torch.Generator(device="cuda").manual_seed(701)
                val = torch.stack([
                    loss(ema, test, val_labels, args.classes, 64, vrng, spatial=test_spatial, prior=prior_ema)
                    for _ in range(8)
                ]).mean().item()
            elapsed = previous + time.perf_counter() - start
            rows.append(dict(step=step, loss=error.item(), validation=val, seconds=elapsed))
            print(rows[-1], flush=True)
            with Path(f"experiments/{tag}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            out = {k: ck[k] for k in ("base", "td", "global_context", "mean", "std")}
            out.update(step=step, encoder_name=encoder_name, latent_side=resolution // 8, time_scale=time_scale, layout_probabilities=probabilities, guidance=1., churn=3.,
                       model={k: v.cpu().half() for k, v in ema.state_dict().items()})
            if args.pose:
                out["pose_counts"] = pose_counts
            if prior_ema is not None:
                out["spatial_prior"] = {k: v.cpu().half() for k, v in prior_ema.state_dict().items()}
                out["spatial_scale"] = scale.cpu()
            output = Path(f"_runs/{tag}_{step}.pt")
            torch.save(out, output.with_suffix(".tmp"))
            output.with_suffix(".tmp").replace(output)
            if args.from_scratch and (step % 5000 == 0 or step == args.steps):
                state = dict(step=step, seconds=elapsed, rows=rows, model=model.state_dict(),
                             ema=ema.state_dict(), optimizer=opt.state_dict(), rng=rng.get_state(),
                             settings=settings, probabilities=probabilities, time_scale=time_scale, resolution=resolution, encoder_name=encoder_name)
                if args.pose:
                    state["pose_counts"] = pose_counts
                resume = Path(f"_runs/{tag}_resume.pt")
                torch.save(state, resume.with_suffix(".tmp"))
                resume.with_suffix(".tmp").replace(resume)
    info = dict(seed=112, steps=args.steps, time_sampling=args.time_sampling, time_scale=time_scale, finetune=args.finetune,
                from_scratch=args.from_scratch, bf16=args.bf16, base=ck["base"], resolution=resolution, encoder_name=encoder_name,
                cluster_sizes=sizes.tolist(), seconds=elapsed,
                gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    Path(f"experiments/{tag}.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
