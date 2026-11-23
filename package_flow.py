"""Package a sampling EMA and only the auxiliary weights used at inference."""
import argparse
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--weak", type=Path)
    p.add_argument("--detail", type=Path)
    p.add_argument("--detail-strength", type=float)
    p.add_argument("--guidance", type=float)
    p.add_argument("--early-strength", type=float)
    p.add_argument("--early-window", type=float, nargs=2, metavar=("LOW", "HIGH"))
    p.add_argument("--churn", type=float)
    p.add_argument("--steps", type=int)
    args = p.parse_args()
    ck = torch.load(args.source, weights_only=True, map_location="cpu")
    for name in ("weak", "detail"):
        path = getattr(args, name)
        if path is not None:
            ck[name] = torch.load(path, weights_only=True, map_location="cpu")
    for option, key in (("guidance", "guidance"), ("early_strength", "early_strength"),
                        ("detail_strength", "detail_strength"),
                        ("early_window", "early_window"), ("churn", "churn"), ("steps", "sampling_steps")):
        value = getattr(args, option)
        if value is not None:
            ck[key] = value
    temp = args.output.with_suffix(".tmp")
    torch.save(ck, temp)
    temp.replace(args.output)
    print(f"Packaged {args.output.stat().st_size / 1e6:.3f} MB in {args.output}")


if __name__ == "__main__":
    main()
