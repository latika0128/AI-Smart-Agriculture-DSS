"""Evaluation utilities with Test-Time Augmentation (TTA), Top-K, ECE, and confusion analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from .calibrate import compute_ece


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect raw logits and ground-truth labels; optional 4-view TTA."""
    model.eval()
    all_logits: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    for batch in loader:
        images, labels = batch[0].to(device), batch[1]
        if not use_tta:
            logits = model(images)
        else:
            # 4-view TTA: original, horizontal flip, slight zoom crop + flip
            _, _, h, w = images.shape
            crop_margin_h = max(4, int(h * 0.08))
            crop_margin_w = max(4, int(w * 0.08))
            cropped = images[:, :, crop_margin_h : h - crop_margin_h, crop_margin_w : w - crop_margin_w]
            zoomed = F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)

            views = [
                images,
                torch.flip(images, dims=[3]),
                zoomed,
                torch.flip(zoomed, dims=[3]),
            ]
            logits = sum(model(v) for v in views) / len(views)

        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def evaluate_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_names: List[str],
    temperature: float = 1.0,
    out_dir: Path | None = None,
    prefix: str = "test",
) -> Dict:
    """Compute comprehensive metrics and optionally export CSV report and confusion matrix."""
    scaled_probs = F.softmax(logits.float() / max(temperature, 1e-4), dim=-1).numpy()
    y_true = labels.numpy()
    y_pred = scaled_probs.argmax(axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    top3_idx = np.argsort(scaled_probs, axis=1)[:, -3:]
    top3_acc = float(np.mean([y_true[i] in top3_idx[i] for i in range(len(y_true))]))
    ece = compute_ece(scaled_probs, y_true)

    metrics = {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "top3_accuracy": round(top3_acc, 4),
        "ece": round(ece, 4),
        "num_samples": int(len(y_true)),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        report_dict = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        pd.DataFrame(report_dict).T.to_csv(out_dir / f"{prefix}_classification_report.csv")

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        fig, ax = plt.subplots(figsize=(14, 12))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set(
            xticks=np.arange(len(class_names)),
            yticks=np.arange(len(class_names)),
            xticklabels=class_names,
            yticklabels=class_names,
            ylabel="True label",
            xlabel="Predicted label",
            title=f"{prefix.upper()} Confusion Matrix (Acc={acc*100:.2f}%, Macro-F1={macro_f1:.3f})",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
        plt.setp(ax.get_yticklabels(), fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"{prefix}_confusion_matrix.png", dpi=180)
        plt.close(fig)

        # Save top misclassifications
        errors = []
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                if i != j and cm[i, j] > 0:
                    errors.append({"true": class_names[i], "predicted": class_names[j], "count": int(cm[i, j])})
        errors.sort(key=lambda x: x["count"], reverse=True)
        pd.DataFrame(errors[:25]).to_csv(out_dir / f"{prefix}_top_confusions.csv", index=False)

        with open(out_dir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    return metrics
