"""Datasets, field-realistic augmentations, and MixUp/CutMix helpers."""

from __future__ import annotations

import csv
import math
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from .constants import PLANTDOC_CLASSES

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore", message="Corrupt EXIF data.*", category=UserWarning)
warnings.filterwarnings("ignore", message="Palette images with Transparency.*", category=UserWarning)


class ManifestImageDataset(Dataset):
    """Image dataset backed by an audited CSV manifest or extracted folders."""

    def __init__(
        self,
        samples: List[Tuple[Path, int, float]],
        transform: Optional[Callable] = None,
    ) -> None:
        self.samples = samples  # (path, label_idx, domain_weight)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label, weight = self.samples[idx]
        try:
            with Image.open(path) as img:
                # Fast libjpeg DCT downscale for massive 5-11 MB web-scraped images
                try:
                    img.draft("RGB", (768, 768))
                except Exception:
                    pass
                try:
                    img = ImageOps.exif_transpose(img)
                except Exception:
                    pass
                img = img.convert("RGB")
                if max(img.size) > 768:
                    img.thumbnail((768, 768), Image.Resampling.BILINEAR)
        except Exception:
            # Graceful fallback if a single scraped image is corrupted at decode time
            fallback_idx = (idx + 1) % len(self.samples)
            f_path, label, weight = self.samples[fallback_idx]
            with Image.open(f_path) as img:
                img = img.convert("RGB")
                if max(img.size) > 768:
                    img.thumbnail((768, 768), Image.Resampling.BILINEAR)

        if self.transform is not None:
            img = self.transform(img)
        return img, label, torch.tensor(weight, dtype=torch.float32)


def build_transforms(
    img_size: int,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    strong_aug: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Build field-realistic train and deterministic eval transforms."""
    train_ops = [
        transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
    ]
    if strong_aug:
        train_ops.append(transforms.TrivialAugmentWide())
    train_ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ]
    )

    resize_dim = int(round(img_size * 1.12))
    eval_ops = [
        transforms.Resize((resize_dim, resize_dim)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def load_plantdoc_samples(
    data_dir: Path,
    manifest_csv: Path,
    split: str,
    domain_weight: float = 1.0,
) -> List[Tuple[Path, int, float]]:
    """Load (path, label_idx, weight) for split in {'train', 'val', 'test'} from extracted plantdoc_clean."""
    samples: List[Tuple[Path, int, float]] = []
    with open(manifest_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            fname = Path(row["source_path"]).name
            img_path = data_dir / "plantdoc_clean" / split / row["label"] / fname
            if img_path.exists():
                samples.append((img_path, int(row["label_idx"]), domain_weight))
    return samples


def load_plantwild_samples(
    data_dir: Path,
    manifest_csv: Path,
    matched_27_only: bool = False,
    domain_weight: float = 0.65,
) -> Tuple[List[Tuple[Path, int, float]], List[str]]:
    """Load PlantWild samples (either all 89 classes or only the 27 classes mapped to PlantDoc)."""
    rows = []
    with open(manifest_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if matched_27_only and not row["plantdoc_match_class"]:
                continue
            rows.append(row)

    if matched_27_only:
        class_names = list(PLANTDOC_CLASSES)
        class_to_idx = {c: i for i, c in enumerate(class_names)}
    else:
        class_names = sorted({r["plantwild_class"] for r in rows})
        class_to_idx = {c: i for i, c in enumerate(class_names)}

    samples: List[Tuple[Path, int, float]] = []
    for r in rows:
        fname = Path(r["source_path"]).name
        img_path = data_dir / "plantwild_clean" / r["plantwild_class"] / fname
        if not img_path.exists():
            continue
        cls_key = r["plantdoc_match_class"] if matched_27_only else r["plantwild_class"]
        samples.append((img_path, class_to_idx[cls_key], domain_weight))
    return samples, class_names


def split_samples_stratified(
    samples: List[Tuple[Path, int, float]], val_ratio: float = 0.10, seed: int = 42
) -> Tuple[List[Tuple[Path, int, float]], List[Tuple[Path, int, float]]]:
    """Stratified split for PlantWild Stage-1 pretraining."""
    rng = np.random.default_rng(seed)
    by_cls: Dict[int, List[Tuple[Path, int, float]]] = {}
    for item in samples:
        by_cls.setdefault(item[1], []).append(item)
    tr, va = [], []
    for cls_id in sorted(by_cls):
        items = list(by_cls[cls_id])
        idx = rng.permutation(len(items))
        n_val = max(1, int(round(len(items) * val_ratio)))
        for k in idx[:n_val]:
            va.append(items[k])
        for k in idx[n_val:]:
            tr.append(items[k])
    return tr, va


def make_balanced_sampler(samples: List[Tuple[Path, int, float]], power: float = 0.5) -> WeightedRandomSampler:
    """Mild inverse-frequency sampler (power=0.5 uses 1/sqrt(count)) to aid minority classes without overfitting."""
    labels = [s[1] for s in samples]
    counts = np.bincount(labels)
    class_weights = np.where(counts > 0, 1.0 / np.power(np.maximum(counts, 1), power), 0.0)
    sample_weights = [float(class_weights[s[1]] * s[2]) for s in samples]
    return WeightedRandomSampler(sample_weights, num_samples=len(samples), replacement=True)


def mixup_or_cutmix_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    sample_weights: Optional[torch.Tensor] = None,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 1.0,
    prob: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Apply MixUp or CutMix and return (mixed_images, soft_targets, mixed_sample_weights)."""
    soft_targets = torch.zeros((targets.size(0), num_classes), device=images.device).scatter_(
        1, targets.unsqueeze(1), 1.0
    )
    if np.random.rand() > prob:
        return images, soft_targets, sample_weights

    perm = torch.randperm(images.size(0), device=images.device)
    use_cutmix = np.random.rand() < 0.5

    if not use_cutmix:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        mixed = lam * images + (1.0 - lam) * images[perm]
    else:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        _, _, h, w = images.shape
        cut_rat = math.sqrt(1.0 - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)
        cx = int(np.random.randint(w))
        cy = int(np.random.randint(h))
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, cx + cut_w // 2)
        y2 = min(h, cy + cut_h // 2)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))

    soft_targets = lam * soft_targets + (1.0 - lam) * soft_targets[perm]
    mixed_weights = (
        lam * sample_weights + (1.0 - lam) * sample_weights[perm]
        if sample_weights is not None
        else None
    )
    return mixed, soft_targets, mixed_weights
