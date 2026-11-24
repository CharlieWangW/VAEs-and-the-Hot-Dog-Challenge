"""Sample the trained coursework generator into the challenge output directory."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.utils import save_image

from vae_skeleton import VAE
from models import SpatialPrior, UNet, unpack_weights
from detail import DetailNet, LatentUpsampler, ResidualDetailFlow, blend_detail
from pose import transform_pose
from pyramid import PyramidFlow
from tiny_autoencoder import Decoder

ROOT = Path(__file__).resolve().parent


def load_velocity(ck, device):
    classes = len(ck.get("layout_probabilities", []))
    if ck.get("pyramid"):
        net = PyramidFlow(ck["width"], classes)
    else:
        net = UNet(base=ck["base"], td=ck["td"], multiscale=ck.get("multiscale", False),
                   global_context=ck.get("global_context", False), classes=classes,
                   spatial="spatial_prior" in ck, time_scale=ck.get("time_scale", 1))
    net = net.to(device).eval()
    net.load_state_dict(unpack_weights(ck["model"]))
    return net


def guided_velocity(strong, weak, strength):
    """Extrapolate from an earlier velocity estimate towards the better-trained model."""
    def velocity(z, t):
        prediction = strong(z, t)
        return prediction + strength * (prediction - weak(z, t))
    return velocity


def layout_velocity(model, labels, classes, strength, weak=None, early_strength=0., early_window=None,
                    spatial=None):
    conditions = torch.cat((labels, torch.full_like(labels, classes)))
    spatial_args = () if spatial is None else (torch.cat((spatial, torch.zeros_like(spatial))),)
    def velocity(z, t):
        cond, uncond = model(torch.cat((z, z)), torch.cat((t, t)), conditions, *spatial_args).chunk(2)
        prediction = cond + strength * (cond - uncond)
        if weak is not None and early_strength:
            residual = early_strength * (uncond - weak(z, t))
            if early_window is not None:
                active = (t > early_window[0]) & (t < early_window[1])
                residual = residual * active[:, None, None, None]
            prediction = prediction + residual
        return prediction
    return velocity


def integrate(net, z, steps, solver, churn=0., generator=None):
    times = torch.linspace(1., 0., steps + 1, device=z.device)
    for t, end in zip(times[:-1], times[1:]):
        if churn and 0.05 < t < 0.85:
            # Move to a slightly noisier marginal, preserving the clean signal coefficient.
            noisier = (t + churn * (t - end)).clamp(max=1.)
            retain = (1 - noisier) / (1 - t)
            sigma = (noisier.square() - (retain * t).square()).clamp_min(0).sqrt()
            fresh = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=generator)
            z = retain * z + sigma * fresh
            t = noisier
        dt = end - t
        velocity = net(z, t.expand(len(z)))
        if solver == "heun":
            predicted = z + dt * velocity
            velocity = (velocity + net(predicted, end.expand(len(z)))) / 2
        z = z + dt * velocity
    return z


def refine_residual(model, image, generator, steps):
    coarse = F.avg_pool2d(image, 2)
    shape = (len(image), 12, *coarse.shape[-2:])
    noise = torch.randn(shape, device=image.device, dtype=image.dtype, generator=generator)
    detail = integrate(lambda z, t: model(z, t, coarse), noise, steps, "heun")
    return model.base_image(coarse) + 0.12 * F.pixel_shuffle(detail, 2)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=381)
    parser.add_argument("--model", choices=["flow", "vae"], default="flow")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--solver", choices=["heun", "euler"], default="heun")
    parser.add_argument("--weak", type=Path)
    parser.add_argument("--early-strength", type=float, help="Additional early-model guidance for a layout model")
    parser.add_argument("--early-window", type=float, nargs=2, metavar=("LOW", "HIGH"))
    parser.add_argument("--detail", type=Path, help="Override the RGB detail network weights")
    parser.add_argument("--residual-detail", type=Path, help="Override with RGB residual-flow weights")
    parser.add_argument("--residual-steps", type=int)
    parser.add_argument("--detail-strength", type=float, help="Fraction of the predicted RGB correction to apply")
    parser.add_argument("--detail-chroma-smooth", type=float, help="Smooth colour changes in the RGB correction")
    parser.add_argument("--guidance", type=float, help="Override the checkpoint guidance strength")
    parser.add_argument("--churn", type=float, help="Extra noise-level steps in the middle of the trajectory")
    args = parser.parse_args()
    if args.detail and args.residual_detail:
        parser.error("Choose one RGB refiner")
    if args.n < 1 or args.batch < 1 or (args.steps is not None and args.steps < 1):
        parser.error("n and batch must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Choose an empty output directory")
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = "flow.pt" if args.model == "flow" else "hotdog_vae.pt"
    ck = torch.load(args.ckpt or ROOT / "checkpoints" / name, map_location="cpu", weights_only=True)
    steps = args.steps or ck.get("sampling_steps", 24)
    residual_steps = ck.get("residual_steps", 8) if args.residual_steps is None else args.residual_steps
    if residual_steps < 1:
        parser.error("Residual steps must be positive")
    detail_strength = ck.get("detail_strength", 1.) if args.detail_strength is None else args.detail_strength
    chroma_smooth = (ck.get("detail_chroma_smooth", 0.) if args.detail_chroma_smooth is None
                     else args.detail_chroma_smooth)
    if not 0 <= detail_strength <= 1:
        parser.error("Detail strength must be between zero and one")
    if not 0 <= chroma_smooth <= 1:
        parser.error("Chroma smoothing must be between zero and one")
    if args.model == "flow":
        model = load_velocity(ck, device)
        weak = ck.get("weak")
        probabilities = ck.get("layout_probabilities")
        strength = ck.get("guidance", 1.) if args.guidance is None else args.guidance
        if args.weak:
            weak = torch.load(args.weak, map_location="cpu", weights_only=True)
        if weak is not None:
            weak_classes = len(weak.get("layout_probabilities", []))
            early_model = load_velocity(weak, device)
            if weak_classes:
                def weak(z, t):
                    return early_model(z, t, torch.full_like(t, weak_classes, dtype=torch.long))
            else:
                weak = early_model
            if probabilities is None:
                model = guided_velocity(model, weak, strength)
        early_strength = ck.get("early_strength", 0.5) if args.early_strength is None else args.early_strength
        early_window = ck.get("early_window") if args.early_window is None else args.early_window
        if early_window is not None and not 0 <= early_window[0] < early_window[1] <= 1:
            parser.error("The early guidance window must satisfy 0 <= LOW < HIGH <= 1")
        if probabilities is not None:
            probabilities = probabilities.to(device)
        spatial_prior = None
        if "spatial_prior" in ck:
            spatial_prior = SpatialPrior(len(probabilities)).to(device).eval()
            spatial_prior.load_state_dict(unpack_weights(ck["spatial_prior"]))
            spatial_scale = ck["spatial_scale"].to(device)
            spatial_rng = torch.Generator(device=device).manual_seed((args.seed + 2) % (2**64))
        pose_counts = ck.get("pose_counts")
        if pose_counts is not None:
            pose_counts = pose_counts.to(device)
        decoder = Decoder().to(device).eval()
        decoder.load_state_dict(unpack_weights(torch.load(ROOT / "checkpoints/taesd_decoder.pt", weights_only=True)))
        upsampler = None
        if "latent_upsampler" in ck:
            if ck.get("latent_side", 14) != 14:
                raise ValueError("The latent upsampler requires 112-pixel flow codes")
            upsampler = LatentUpsampler().to(device).eval()
            upsampler.load_state_dict(unpack_weights(ck["latent_upsampler"]))
        detail = None
        if detail_strength:
            residual = args.residual_detail is not None or (args.detail is None and "residual_detail" in ck)
            weights = ck.get("residual_detail" if residual else "detail")
            override = args.residual_detail or args.detail
            if override is not None:
                weights = torch.load(override, weights_only=True, map_location="cpu")
            if weights is not None:
                detail = (ResidualDetailFlow() if residual else DetailNet()).to(device).eval()
                detail.load_state_dict(unpack_weights(weights))
                if residual:
                    detail_rng = torch.Generator(device=device).manual_seed((args.seed + 1) % (2**64))
        mean, std = ck["mean"].to(device), ck["std"].to(device)
    else:
        model = VAE(**ck["config"]).to(device).eval()
        model.load_state_dict(unpack_weights(ck["model"]))
    churn = ck.get("churn", 0.) if args.churn is None else args.churn
    for offset in range(0, args.n, args.batch):
        count = min(args.batch, args.n - offset)
        if args.model == "flow":
            side = ck.get("latent_side", 14)
            noise = torch.randn(count, 4, side, side, device=device)
            velocity = model
            if probabilities is not None:
                labels = torch.multinomial(probabilities, count, replacement=True)
                spatial = None
                if spatial_prior is not None:
                    coarse_noise = torch.randn(count, 4, 4, 4, device=device, generator=spatial_rng)
                    spatial = spatial_scale * integrate(lambda z, t: spatial_prior(z, t, labels),
                                                        coarse_noise, 12, "heun")
                velocity = layout_velocity(model, labels, len(probabilities), strength, weak, early_strength,
                                           early_window, spatial)
            z = integrate(velocity, noise, steps, args.solver, churn)
            code = z * std + mean
            mix = ck.get("latent_up_mix", 1.)
            images = decoder(upsampler(code) if upsampler is not None else code).clamp(0, 1)
            if images.shape[-1] != 112:
                images = F.interpolate(images, (112, 112), mode="bilinear", align_corners=False, antialias=True)
            if upsampler is not None and mix != 1:
                images = decoder(code).clamp(0, 1).lerp(images, mix)
            if pose_counts is not None:
                poses = torch.multinomial(pose_counts[labels], 1).flatten()
                images = transform_pose(images, poses, inverse=True)
            if detail is not None:
                refined = (refine_residual(detail, images, detail_rng, residual_steps)
                           if residual else detail(images))
                images = blend_detail(images, refined, detail_strength, chroma_smooth)
        else:
            z = torch.randn(count, model.latent_dim, device=device)
            images = F.interpolate((model.decode(z) + 1) / 2, size=112, mode="bilinear", align_corners=False)
        if not torch.isfinite(images).all():
            raise FloatingPointError("Nonfinite image")
        for i, image in enumerate(images.cpu()):
            save_image(image, args.out / f"{offset + i:06d}.png")


if __name__ == "__main__":
    main()
