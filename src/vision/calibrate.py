"""Post-hoc temperature scaling calibration and ECE calculation."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, Dict[str, float]]:
    """Optimize scalar temperature T > 0 on validation logits to minimize NLL."""
    logits = logits.detach().float().cpu()
    labels = labels.detach().long().cpu()

    nll_criterion = nn.CrossEntropyLoss()
    before_nll = float(nll_criterion(logits, labels).item())
    before_probs = F.softmax(logits, dim=-1).numpy()
    before_ece = compute_ece(before_probs, labels.numpy())

    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=100)

    def _closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = nll_criterion(logits / temp, labels)
        loss.backward()
        return loss

    optimizer.step(_closure)
    optimal_temp = float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())

    after_nll = float(nll_criterion(logits / optimal_temp, labels).item())
    after_probs = F.softmax(logits / optimal_temp, dim=-1).numpy()
    after_ece = compute_ece(after_probs, labels.numpy())

    stats = {
        "temperature": optimal_temp,
        "val_nll_before": round(before_nll, 4),
        "val_nll_after": round(after_nll, 4),
        "val_ece_before": round(before_ece, 4),
        "val_ece_after": round(after_ece, 4),
    }
    return optimal_temp, stats
