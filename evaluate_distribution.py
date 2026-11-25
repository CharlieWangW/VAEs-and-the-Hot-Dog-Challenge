"""Compare generated and held-out images using Gaussian MMD on CLIP embeddings."""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from courseutils import get_dataset

SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    Path("experiments").mkdir(exist_ok=True)
    weights = Path("_deps/ViT-B-32.pt")
    if not weights.exists():
        weights.parent.mkdir(exist_ok=True)
        torch.hub.download_url_to_file(
            f"https://openaipublic.azureedge.net/clip/models/{SHA}/ViT-B-32.pt",
            str(weights), hash_prefix=SHA)
    net = torch.jit.load(str(weights), map_location="cuda").eval()
    transform = transforms.Compose([
        transforms.Resize((112, 112)), transforms.Resize((224, 224), InterpolationMode.BICUBIC),
        transforms.ToTensor(), transforms.Normalize((.48145466, .4578275, .40821073),
                                                   (.26862954, .26130258, .27577711))])

    def encode(x):
        return torch.nn.functional.normalize(net.encode_image(x.cuda()).float(), dim=1)

    reference = torch.cat([encode(x) for x, _ in DataLoader(get_dataset("_data", transform, "test"), 32)])
    def kernel(x, y):
        return torch.exp(-torch.cdist(x, y).square() / (2 * 0.5 ** 2)).mean()

    for folder in args.folders:
        filenames = sorted(folder.glob("*.png"))
        vectors = []
        for i in range(0, len(filenames), 32):
            batch = []
            for path in filenames[i:i+32]:
                with Image.open(path) as image:
                    batch.append(transform(image.convert("RGB")))
            vectors.append(encode(torch.stack(batch)))
        samples = torch.cat(vectors)
        distance = kernel(reference, reference) + kernel(samples, samples) - 2 * kernel(samples, reference)
        row = dict(run=folder.name, generated=len(samples), reference=len(reference),
                   clip_b32_mmd2_x1000=1000 * distance.item())
        print(row, flush=True)
        with Path("experiments/distribution.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row)
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
