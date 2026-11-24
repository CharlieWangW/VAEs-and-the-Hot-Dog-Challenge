"""Evaluate fixed, unfiltered samples using the starter's public metric."""
import argparse
import csv
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torchvision.transforms.functional import resize
from torchvision.utils import save_image

from courseutils import get_classifier
from generate import guided_velocity, integrate, load_velocity
from models import unpack_weights
from tiny_autoencoder import Decoder


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    p.add_argument("--solvers", nargs="+", default=["heun"])
    p.add_argument("--steps", nargs="+", type=int, default=[24])
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--weak", type=Path)
    p.add_argument("--guidance", type=float)
    p.add_argument("--churn", type=float)
    args = p.parse_args()
    Path("experiments").mkdir(exist_ok=True)
    detector = get_classifier("cuda")
    decoder = Decoder().cuda().eval()
    decoder.load_state_dict(unpack_weights(torch.load("checkpoints/taesd_decoder.pt", weights_only=True)))
    for path in args.checkpoints:
        ck = torch.load(path, map_location="cuda", weights_only=True)
        net = load_velocity(ck, "cuda")
        tag = "multiscale" if ck.get("multiscale") else "flow"
        out = Path("experiments/comparisons.csv" if tag == "flow" else "experiments/multiscale_comparisons.csv")
        weak = ck.get("weak")
        if args.weak:
            weak = torch.load(args.weak, map_location="cuda", weights_only=True)
        if weak is not None:
            strength = ck.get("guidance", 1.) if args.guidance is None else args.guidance
            net = guided_velocity(net, load_velocity(weak, "cuda"), strength)
            tag += f"_guide{weak['step']}_{strength:g}"
            out = Path(f"experiments/{tag}_comparisons.csv")
        churn = ck.get("churn", 0.) if args.churn is None else args.churn
        if ck.get("global_context"):
            tag += "_context"
        if churn:
            tag += f"_churn{churn:g}"
        if ck.get("global_context") or churn:
            out = Path(f"experiments/{tag}_comparisons.csv")
        for solver in args.solvers:
            for steps in args.steps:
                rng = torch.Generator(device="cuda").manual_seed(381)
                probs, vectors = [], []
                start = time.perf_counter()
                for offset in range(0, args.n, 32):
                    n = min(32, args.n-offset)
                    noise = torch.randn(n, 4, 14, 14, device="cuda", generator=rng)
                    z = integrate(net, noise, steps, solver, churn, generator=rng)
                    x = decoder(z * ck["std"] + ck["mean"]).clamp(0, 1)
                    x = (x * 255 + 0.5).floor().div(255)
                    if offset == 0:
                        save_image(x[:16], f"figures/{tag}_{ck['step']}_{solver}_{steps}.png", nrow=4)
                    resized = resize(x, [224, 224], antialias=True)
                    probs.append(detector.predict(resized)[1][:, 55].cpu())
                    vectors.append(F.interpolate(resized, (16, 16)).flatten(1).cpu())
                embeddings = F.normalize(torch.cat(vectors), dim=1)
                similarities = embeddings @ embeddings.T
                similarities.fill_diagonal_(-1)
                dup = (similarities.max(1).values > 0.99).float().mean().item()
                prob = torch.cat(probs).mean().item()
                row = dict(train_step=ck["step"], solver=solver, steps=steps, n=args.n, seed=381,
                           probability=prob, duplicates=dup, public_metric=prob*(1-dup),
                           evaluation_seconds=time.perf_counter()-start)
                print(row, flush=True)
                with out.open("a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=row)
                    if f.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)


if __name__ == "__main__":
    main()
