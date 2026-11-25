"""Package a sampling EMA and only the auxiliary weights used at inference."""
import argparse
from pathlib import Path

import torch


def quantize_weights(state):
    packed = {}
    for name, weight in state.items():
        if (isinstance(weight, torch.Tensor) and weight.is_floating_point()
                and weight.ndim >= 2 and weight.numel() >= 256):
            weight = weight.float()
            dims = tuple(range(1, weight.ndim))
            scale = (weight.abs().amax(dim=dims, keepdim=True) / 127).clamp_min(1e-12)
            weight = ((weight / scale).round().clamp(-127, 127).to(torch.int8), scale)
        packed[name] = weight
    return packed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--average-with", type=Path, nargs="+",
                   help="Additional unpacked velocity EMAs from the same training run")
    p.add_argument("--weak", type=Path)
    p.add_argument("--detail", type=Path)
    p.add_argument("--latent-upsampler", type=Path, help="Paired 112-to-160 latent adapter")
    p.add_argument("--latent-up-mix", type=float, help="Fraction of the upsampled decode to keep")
    p.add_argument("--detail-strength", type=float)
    p.add_argument("--detail-chroma-smooth", type=float)
    p.add_argument("--guidance", type=float)
    p.add_argument("--early-strength", type=float)
    p.add_argument("--early-window", type=float, nargs=2, metavar=("LOW", "HIGH"))
    p.add_argument("--churn", type=float)
    p.add_argument("--steps", type=int)
    p.add_argument("--int8", action="store_true", help="Store large weights as per-output-channel INT8")
    p.add_argument("--residual-detail", type=Path, help="Replace the RGB refiner with trained residual-flow weights")
    p.add_argument("--residual-steps", type=int)
    args = p.parse_args()
    if args.detail and args.residual_detail:
        p.error("Choose one RGB refiner")
    ck = torch.load(args.source, weights_only=True, map_location="cpu")
    if args.latent_up_mix is not None and not 0 <= args.latent_up_mix <= 1:
        p.error("--latent-up-mix must be between zero and one")
    if args.latent_upsampler:
        if ck.get("latent_side", 14) != 14:
            p.error("Latent upsampling requires a 112-pixel flow")
        ck["latent_upsampler"] = torch.load(args.latent_upsampler, weights_only=True, map_location="cpu")
    if args.latent_up_mix is not None:
        if "latent_upsampler" not in ck:
            p.error("--latent-up-mix requires a latent upsampler")
        ck["latent_up_mix"] = args.latent_up_mix
    if args.average_with:
        states = [ck["model"]]
        for path in args.average_with:
            other = torch.load(path, weights_only=True, map_location="cpu")
            if other.get("encoder_name", "taesd") != ck.get("encoder_name", "taesd"):
                p.error("Cannot average checkpoints trained with different encoders")
            if other.get("latent_side", 14) != ck.get("latent_side", 14):
                p.error("Cannot average checkpoints trained at different resolutions")
            if other.get("time_scale", 1) != ck.get("time_scale", 1):
                p.error("Cannot average checkpoints with different time scales")
            for key in ("base", "td", "global_context", "mean", "std", "layout_probabilities", "pose_counts"):
                if key in ck or key in other:
                    if key not in ck or key not in other or not torch.equal(
                            torch.as_tensor(ck[key]), torch.as_tensor(other[key])):
                        p.error(f"Cannot average checkpoints with different {key}")
            if other["model"].keys() != ck["model"].keys():
                p.error("Cannot average different velocity architectures")
            states.append(other["model"])
        averaged = {}
        for name, weight in ck["model"].items():
            values = [state[name] for state in states]
            if any(not isinstance(v, torch.Tensor) or not v.is_floating_point()
                   or v.shape != weight.shape for v in values):
                p.error("Averaging requires matching unpacked floating-point weights")
            averaged[name] = torch.stack([v.float() for v in values]).mean(0).to(weight.dtype)
        ck["model"] = averaged
    for name in ("weak", "detail"):
        path = getattr(args, name)
        if path is not None:
            ck[name] = torch.load(path, weights_only=True, map_location="cpu")
    if args.detail:
        ck.pop("residual_detail", None)
    if args.residual_detail:
        ck["residual_detail"] = torch.load(args.residual_detail, weights_only=True, map_location="cpu")
        ck.pop("detail", None)
    for option, key in (("guidance", "guidance"), ("early_strength", "early_strength"),
                        ("detail_strength", "detail_strength"),
                        ("detail_chroma_smooth", "detail_chroma_smooth"),
                        ("residual_steps", "residual_steps"),
                        ("early_window", "early_window"), ("churn", "churn"), ("steps", "sampling_steps")):
        value = getattr(args, option)
        if value is not None:
            ck[key] = value
    if args.int8:
        if "model" not in ck:
            ck = quantize_weights(ck)
        else:
            ck["model"] = quantize_weights(ck["model"])
            if "weak" in ck:
                ck["weak"]["model"] = quantize_weights(ck["weak"]["model"])
            for name in ("detail", "residual_detail", "spatial_prior", "latent_upsampler"):
                if name in ck:
                    ck[name] = quantize_weights(ck[name])
    temp = args.output.with_suffix(".tmp")
    torch.save(ck, temp)
    temp.replace(args.output)
    print(f"Packaged {args.output.stat().st_size / 1e6:.3f} MB in {args.output}")


if __name__ == "__main__":
    main()
