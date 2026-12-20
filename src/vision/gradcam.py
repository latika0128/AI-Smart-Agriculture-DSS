"""Grad-CAM visual explanation generator for CNN & Vision Transformer leaf predictions."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .models import get_gradcam_target_layer


def _apply_jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Pure-NumPy jet-like colormap mapping [0, 1] float array to uint8 RGB."""
    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


class GradCAM:
    """Compute spatial Grad-CAM heatmaps for ConvNeXt, EfficientNet, ResNet, and Swin."""

    def __init__(self, model: nn.Module, arch: str) -> None:
        self.model = model
        self.arch = arch
        self.target_layer = get_gradcam_target_layer(model, arch)
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activation),
            self.target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(
        self, input_tensor: torch.Tensor, class_idx: Optional[int] = None
    ) -> Tuple[np.ndarray, int]:
        """Generate normalized [0, 1] Grad-CAM heatmap for a single image tensor (1, C, H, W)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[0, class_idx]
        score.backward()

        act = self.activations
        grad = self.gradients
        if act is None or grad is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        # Handle Swin Transformer token shape (B, H, W, C) or (B, N, C)
        if act.ndim == 3:
            b, n, c = act.shape
            side = int(round(n**0.5))
            act = act.view(b, side, side, c).permute(0, 3, 1, 2)
            grad = grad.view(b, side, side, c).permute(0, 3, 1, 2)
        elif act.ndim == 4 and self.arch == "swin_tiny" and act.shape[-1] > act.shape[1]:
            act = act.permute(0, 3, 1, 2)
            grad = grad.permute(0, 3, 1, 2)

        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, class_idx


def overlay_heatmap_on_pil(
    pil_image: Image.Image, heatmap: np.ndarray, alpha: float = 0.42
) -> Image.Image:
    """Blend normalized heatmap onto an RGB PIL image."""
    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.float32)
    h_img, w_img = rgb.shape[:2]
    hm_resized = np.asarray(
        Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w_img, h_img), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    colored = _apply_jet_colormap(hm_resized).astype(np.float32)
    blended = np.clip((1.0 - alpha) * rgb + alpha * colored, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)
