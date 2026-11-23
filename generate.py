"""Sample the trained coursework generator into the challenge output directory."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.utils import save_image

from vae_skeleton import VAE
from models import UNet
from tiny_autoencoder import Decoder

ROOT = Path(__file__).resolve().parent


def load_velocity(ck, device):
    net = UNet(base=ck["base"], td=ck["td"], multiscale=ck.get("multiscale", False),
               global_context=ck.get("global_context", False)).to(device).eval()
    net.load_state_dict(ck["model"])
    return net


def guided_velocity(strong, weak, strength):
    """Extrapolate from an earlier velocity estimate towards the better-trained model."""
    def velocity(z, t):
        prediction = strong(z, t)
        return prediction + strength * (prediction - weak(z, t))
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


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=381)
    parser.add_argument("--model", choices=["flow", "vae"], default="flow")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--solver", choices=["heun", "euler"], default="heun")
    parser.add_argument("--weak", type=Path)
    parser.add_argument("--guidance", type=float, help="Override the checkpoint guidance strength")
    parser.add_argument("--churn", type=float, help="Extra noise-level steps in the middle of the trajectory")
    args = parser.parse_args()
    if args.n < 1 or args.batch < 1 or args.steps < 1:
        parser.error("n and batch must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Choose an empty output directory")
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = "flow.pt" if args.model == "flow" else "hotdog_vae.pt"
    ck = torch.load(args.ckpt or ROOT / "checkpoints" / name, map_location="cpu", weights_only=True)
    if args.model == "flow":
        model = load_velocity(ck, device)
        weak = ck.get("weak")
        if args.weak:
            weak = torch.load(args.weak, map_location="cpu", weights_only=True)
        if weak is not None:
            strength = ck.get("guidance", 1.) if args.guidance is None else args.guidance
            model = guided_velocity(model, load_velocity(weak, device), strength)
        decoder = Decoder().to(device).eval()
        decoder.load_state_dict(torch.load(ROOT / "checkpoints/taesd_decoder.pt", weights_only=True))
        mean, std = ck["mean"].to(device), ck["std"].to(device)
    else:
        model = VAE(**ck["config"]).to(device).eval()
        model.load_state_dict(ck["model"])
    churn = ck.get("churn", 0.) if args.churn is None else args.churn
    for offset in range(0, args.n, args.batch):
        count = min(args.batch, args.n - offset)
        if args.model == "flow":
            noise = torch.randn(count, 4, 14, 14, device=device)
            z = integrate(model, noise, args.steps, args.solver, churn)
            images = decoder(z * std + mean).clamp(0, 1)
        else:
            z = torch.randn(count, model.latent_dim, device=device)
            images = F.interpolate((model.decode(z) + 1) / 2, size=112, mode="bilinear", align_corners=False)
        if not torch.isfinite(images).all():
            raise FloatingPointError("Nonfinite image")
        for i, image in enumerate(images.cpu()):
            save_image(image, args.out / f"{offset + i:06d}.png")


if __name__ == "__main__":
    main()
