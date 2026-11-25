"""Load the course dataset and public hot-dog classifier on Windows or Linux."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
REVISION = "7ad6d5b023b950b4e22156d31d12f15302ddb23c"


def ensure_utils():
    if importlib.util.find_spec("icl_dl_cw2_utils") is not None:
        return
    cache = ROOT / "_deps"
    cache.mkdir(exist_ok=True)
    package = cache / "icl_dl_cw2_utils"
    if not package.is_dir():
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            archive = cache / "course.zip"
            if not archive.exists():
                archive = Path(folder) / "course.zip"
                urllib.request.urlretrieve(
                    f"https://codeload.github.com/bkainz/icl_dl_cw2_utils/zip/{REVISION}", archive
                )
            with zipfile.ZipFile(archive) as source:
                source.extractall(folder)
            extracted = Path(folder) / f"icl_dl_cw2_utils-{REVISION}"
            try:
                os.rename(extracted, package)
            except OSError:
                if not package.is_dir():
                    raise
    sys.path.insert(0, str(cache))


def get_dataset(data_root, transform, split="train"):
    ensure_utils()
    from icl_dl_cw2_utils.utils.hotdogdataset import DLHotDogDataset
    return DLHotDogDataset(data_root, transform=transform, split=split)


def get_classifier(device, checkpoint_path="./_deps/hotdog_ckpt.pth"):
    ensure_utils()
    from icl_dl_cw2_utils.utils.food_resnet import HotDogClassifier
    return HotDogClassifier(checkpoint_path=checkpoint_path, device=device)
