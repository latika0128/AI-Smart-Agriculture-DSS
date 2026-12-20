"""Loss functions supporting soft MixUp/CutMix targets, label smoothing, and domain weights."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftTargetCrossEntropy(nn.Module):
    """Cross-entropy accepting soft probability targets with optional label smoothing and sample weights."""

    def __init__(self, label_smoothing: float = 0.05) -> None:
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_classes = logits.size(-1)
        if targets.ndim == 1:
            soft = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
        else:
            soft = targets

        if self.label_smoothing > 0.0:
            soft = (1.0 - self.label_smoothing) * soft + (self.label_smoothing / num_classes)

        log_probs = F.log_softmax(logits, dim=-1)
        per_sample = -(soft * log_probs).sum(dim=-1)
        if sample_weights is not None:
            per_sample = per_sample * sample_weights
            return per_sample.sum() / torch.clamp(sample_weights.sum(), min=1e-6)
        return per_sample.mean()
