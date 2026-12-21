# -*-coding:utf-8-*-
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def _list_files(root: str) -> List[Path]:
    root = Path(root)
    files = [p for p in root.rglob('*') if p.suffix.lower() in IMG_EXTS]
    return sorted(files)


def _stem_key(p: Path) -> str:
    # remove common GT suffixes to improve image-mask matching
    name = p.stem
    for suf in ['_mask', '_gt', '_GT', '_label', '_sal', '_seg']:
        if name.endswith(suf):
            name = name[:-len(suf)]
    return name


def build_pairs(img_dir: str, mask_dir: str) -> List[Tuple[Path, Path]]:
    imgs = _list_files(img_dir)
    masks = _list_files(mask_dir)
    mask_map = {_stem_key(m): m for m in masks}
    pairs = []
    missed = []
    for img in imgs:
        key = _stem_key(img)
        if key in mask_map:
            pairs.append((img, mask_map[key]))
        else:
            # fallback: exact stem prefix matching
            cands = [m for m in masks if _stem_key(m).lower() == key.lower()]
            if cands:
                pairs.append((img, cands[0]))
            else:
                missed.append(img.name)
    if not pairs:
        raise RuntimeError(f'No image-mask pairs found: img_dir={img_dir}, mask_dir={mask_dir}')
    if missed:
        print(f'[Dataset] Warning: {len(missed)} images have no matched masks. First 5: {missed[:5]}')
    return pairs


class ORSISODDataset(Dataset):
    """Simple ORSI-SOD dataset.

    Expected inputs are explicit image and mask directories, e.g.
    dataset/EORSSD/train_images and dataset/EORSSD/train_GT.
    Mask is binarized to [0,1].
    """

    def __init__(
        self,
        img_dir: str,
        mask_dir: str,
        size: int = 384,
        training: bool = True,
    ):
        self.pairs = build_pairs(img_dir, mask_dir)
        self.size = size
        self.training = training
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.pairs)

    def _augment(self, img: Image.Image, mask: Image.Image):
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        return img, mask

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        if self.training:
            img, mask = self._augment(img, mask)

        img = img.resize((self.size, self.size), Image.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.NEAREST)

        img_np = np.asarray(img).astype(np.float32) / 255.0
        mask_np = (np.asarray(mask).astype(np.float32) > 127).astype(np.float32)

        img_t = torch.from_numpy(img_np).permute(2, 0, 1)
        img_t = (img_t - self.mean) / self.std
        mask_t = torch.from_numpy(mask_np).unsqueeze(0)

        return {
            'image': img_t,
            'mask': mask_t,
            'name': img_path.stem,
            'img_path': str(img_path),
        }
