"""
utils/dataset.py – DataLoader for BOSSBase + custom datasets.

Expects flat directories of images (any format readable by PIL).
Cover and secret images are paired by sorted filename index (with wrap-around
so the two sets can be of different sizes).
"""

import os
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".pgm"}


def _list_images(directory: str) -> list:
    p = Path(directory)
    if not p.exists():
        return []
    files = sorted(
        f for f in p.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return [str(f) for f in files]


class SteganographyDataset(Dataset):
    """
    Pairs cover images (BOSSBase) with secret images (custom dir).

    Args:
        cover_dir   : path to cover images
        secret_dir  : path to secret images (will wrap-around if shorter)
        image_size  : resize both images to (image_size × image_size)
        augment     : apply random horizontal-flip augmentation to covers
        split       : optional pre-built list of indices into cover_paths
    """

    def __init__(
        self,
        cover_dir: str,
        secret_dir: str,
        image_size: int = 256,
        augment: bool = False,
        split: Optional[list] = None,
    ):
        self.cover_paths  = _list_images(cover_dir)
        self.secret_paths = _list_images(secret_dir)

        if not self.cover_paths:
            raise FileNotFoundError(
                f"No images found in cover directory: {cover_dir}"
            )
        if not self.secret_paths:
            raise FileNotFoundError(
                f"No images found in secret directory: {secret_dir}"
            )

        if split is not None:
            self.cover_paths = [self.cover_paths[i] for i in split]

        self.to_tensor = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),          # → [0, 1] float, (C, H, W)
        ])
        self.augment = augment

    def __len__(self) -> int:
        return len(self.cover_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cover_path  = self.cover_paths[idx]
        secret_path = self.secret_paths[idx % len(self.secret_paths)]

        cover  = self._load(cover_path)
        secret = self._load(secret_path)

        if self.augment and torch.rand(1).item() > 0.5:
            cover  = T.functional.hflip(cover)
            secret = T.functional.hflip(secret)

        return cover, secret

    def _load(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        return self.to_tensor(img)


# ─── Quick sanity-check ───────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    cover_dir  = sys.argv[1] if len(sys.argv) > 1 else "data/bossbase"
    secret_dir = sys.argv[2] if len(sys.argv) > 2 else "data/custom"
    ds = SteganographyDataset(cover_dir, secret_dir, image_size=256)
    print(f"Dataset size: {len(ds)}")
    c, s = ds[0]
    print(f"Cover shape:  {c.shape}, Secret shape: {s.shape}")
    print(f"Cover range:  [{c.min():.3f}, {c.max():.3f}]")
