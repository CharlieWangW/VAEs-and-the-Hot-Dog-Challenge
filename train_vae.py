"""Train either stage locally; keep 28px tensors resident on the GPU."""
import argparse
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms
from torchvision.utils import save_image

from courseutils import get_dataset
from vae_skeleton import VAE, vae_loss


def load_split(stage, train):
    if stage == "mnist":
        ds = datasets.MNIST("_data", train=train, download=True)
        return ds.data.unsqueeze(1), ds.targets
    resize = transforms.Compose([transforms.Resize((28, 28)), transforms.PILToTensor()])
    ds = get_dataset("_data", resize, "train" if train else "test")
    return torch.stack([x for x, _ in ds]), None


def prepare(raw, stage):
    return (raw >= 128).float() if stage == "mnist" else raw.float().div(127.5).sub(1)


@torch.inference_mode()
def figures(stage, model, test, labels, history, seed):
    def display(x):
        return x.sigmoid() if stage == "mnist" else (x + 1) / 2

    prefix = f"figures/{stage}_"
    x = test[:12]
    mu, _ = model.encode(x)
    inputs = x if stage == "mnist" else (x + 1) / 2
    save_image(torch.cat([inputs, display(model.decode(mu))]), prefix + "recon.png", nrow=12)
    z = torch.randn(36, model.latent_dim, device=x.device)
    save_image(display(model.decode(z)), prefix + "prior.png", nrow=6)
    end = int((labels[:12] != labels[0]).nonzero()[0].item()) if labels is not None else 1
    alpha = torch.linspace(0, 1, 9, device=x.device)[:, None]
    save_image(display(model.decode(mu[0].lerp(mu[end], alpha))), prefix + "interp.png", nrow=9)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
    for ax, key in zip(axes, ("total", "nll", "kl")):
        for split in ("train", "test"):
            ax.plot([r["epoch"] for r in history], [r[f"{split}_{key}"] for r in history], label=split)
        ax.set(xlabel="Epoch", ylabel=key.upper() + " per image")
        ax.legend()
    fig.savefig(prefix + "curves.png", dpi=140)
    plt.close(fig)
    if labels is not None:
        from sklearn.manifold import TSNE
        means = torch.cat([model.encode(chunk)[0] for chunk in test[:1500].split(128)])
        coords = TSNE(random_state=seed, perplexity=30).fit_transform(means.cpu().numpy())
        fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
        dots = ax.scatter(*coords.T, c=labels[:len(coords)], cmap="tab10", s=5, vmin=-0.5, vmax=9.5)
        fig.colorbar(dots, ticks=range(10), label="Digit")
        ax.set(title="MNIST test posterior means", xlabel="t-SNE 1", ylabel="t-SNE 2")
        fig.savefig(prefix + "tsne.png", dpi=140)
        plt.close(fig)


def compose_report_figures(stage):
    # The marking preview limits the number of distinct embedded image files.
    prefix = f"figures/{stage}_"
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1.45]})
    panels = [("prior", "Prior samples"), ("recon", "Inputs (top) and reconstructions"),
              ("hist", "Raw training pixel intensities"), ("interp", "Posterior-mean interpolation")]
    for ax, (key, title) in zip(axes.flat, panels):
        ax.imshow(plt.imread(prefix + key + ".png"), interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.savefig(prefix + "overview.png", dpi=150)
    plt.close(fig)


def epoch_pass(model, data, batch_size, beta, optimizer=None):
    training = optimizer is not None
    model.train(training)
    indices = (torch.randperm if training else torch.arange)(len(data), device=data.device)
    sums = torch.zeros(3, device=data.device)
    with torch.set_grad_enabled(training):
        for ids in indices.split(batch_size):
            x = data[ids]
            pred, mu, logvar = model(x)
            losses = vae_loss(pred, x, mu, logvar, beta)
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses[0].backward()
                optimizer.step()
            sums += torch.stack(losses).detach() * len(x)
    if not sums.isfinite().all():
        raise FloatingPointError("Nonfinite VAE objective")
    return (sums / len(data)).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["mnist", "hotdog"], default="hotdog")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=38)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    dev = torch.device("cuda")
    for folder in ("figures", "experiments", "checkpoints", "_runs"):
        Path(folder).mkdir(exist_ok=True)
    stage = args.stage
    raw, _ = load_split(stage, True)
    held, labels = load_split(stage, False)
    pixels = raw[:1024].flatten().float().div(255)
    fig, ax = plt.subplots(figsize=(4, 2.6), constrained_layout=True)
    ax.hist(pixels.numpy(), bins=32, range=(0, 1))
    ax.set(xlabel="Pixel intensity before modelling transform", ylabel="Count")
    fig.savefig(f"figures/{stage}_hist.png", dpi=120)
    plt.close(fig)
    train, test = prepare(raw.to(dev), stage), prepare(held.to(dev), stage)
    config = dict(channels=train.shape[1], latent_dim=32 if stage == "mnist" else 10)
    model = VAE(**config).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    history = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for ep in range(args.epochs):
        beta = min(1., ep / max(1, args.epochs // 3))
        row = dict(epoch=ep + 1, beta=beta)
        for split, data, opt in (("train", train, optimizer), ("test", test, None)):
            values = epoch_pass(model, data, args.batch, beta, opt)
            row.update(zip([f"{split}_{k}" for k in ("total", "nll", "kl")], values))
        history.append(row)
        print(stage, row, flush=True)
    elapsed = time.perf_counter() - start
    where = "_runs" if stage == "mnist" else "checkpoints"
    torch.save(dict(config=config, model=model.state_dict()), f"{where}/{stage}_vae.pt")
    with open(f"experiments/{stage}.csv", "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    metrics = dict(**vars(args), **config, parameters=sum(p.numel() for p in model.parameters()),
                   seconds=elapsed, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                   gpu=torch.cuda.get_device_name(), train=len(train), test=len(test),
                   zero_or_one_fraction=pixels.eq(0).logical_or(pixels.eq(1)).float().mean().item())
    Path(f"experiments/{stage}.json").write_text(json.dumps(metrics, indent=2))
    figures(stage, model.eval(), test, labels, history, args.seed)
    compose_report_figures(stage)


if __name__ == "__main__":
    main()
