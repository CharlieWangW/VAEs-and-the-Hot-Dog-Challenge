"""Sample the trained coursework generator into the challenge output directory."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.utils import save_image

from vae_skeleton import VAE

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=381)
    args = parser.parse_args()
    if args.n < 1 or args.batch < 1:
        parser.error("n and batch must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Choose an empty output directory")
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ROOT / "checkpoints/hotdog_vae.pt", map_location="cpu", weights_only=True)
    model = VAE(**ck["config"]).to(device).eval()
    model.load_state_dict(ck["model"])
    for offset in range(0, args.n, args.batch):
        count = min(args.batch, args.n - offset)
        z = torch.randn(count, model.latent_dim, device=device)
        images = F.interpolate((model.decode(z) + 1) / 2, size=112, mode="bilinear", align_corners=False)
        for i, image in enumerate(images.cpu()):
            save_image(image, args.out / f"{offset + i:06d}.png")


if __name__ == "__main__":
    main()
