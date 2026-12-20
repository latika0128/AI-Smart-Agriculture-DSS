"""Unified model factory and checkpoint loading for Objective 1 vision backbones."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

try:
    import timm

    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

from torchvision import models as tv_models

SUPPORTED_MODELS: Dict[str, Dict] = {
    "efficientnet_b4": {
        "timm_name": "tf_efficientnet_b4.ns_jft_in1k",
        "img_size": 380,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
    "convnext_tiny": {
        "timm_name": "convnext_tiny.fb_in22k_ft_in1k_384",
        "img_size": 288,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
    "efficientnet_v2_s": {
        "timm_name": "tf_efficientnetv2_s.in21k_ft_in1k",
        "img_size": 300,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
    "swin_tiny": {
        "timm_name": "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
        "img_size": 224,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
    "resnet18": {
        "timm_name": "resnet18",
        "img_size": 224,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
}


def get_model_spec(arch: str, img_size: int | None = None) -> Dict:
    """Return image size and normalization stats for a supported architecture."""
    if arch not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported arch '{arch}'. Choose from {list(SUPPORTED_MODELS.keys())}")
    spec = dict(SUPPORTED_MODELS[arch])
    if img_size is not None:
        spec["img_size"] = img_size
    return spec


def _build_torchvision_fallback(arch: str, num_classes: int, pretrained: bool, drop_rate: float) -> nn.Module:
    if arch == "efficientnet_b4":
        weights = tv_models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b4(weights=weights)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=drop_rate), nn.Linear(in_f, num_classes))
        return model
    if arch == "convnext_tiny":
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = tv_models.convnext_tiny(weights=weights)
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_f, num_classes)
        return model
    if arch == "efficientnet_v2_s":
        weights = tv_models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_v2_s(weights=weights)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=drop_rate), nn.Linear(in_f, num_classes))
        return model
    if arch == "swin_tiny":
        weights = tv_models.Swin_T_Weights.DEFAULT if pretrained else None
        model = tv_models.swin_t(weights=weights)
        in_f = model.head.in_features
        model.head = nn.Linear(in_f, num_classes)
        return model
    if arch == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet18(weights=weights)
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=drop_rate), nn.Linear(in_f, num_classes))
        return model
    raise ValueError(f"Unsupported fallback arch: {arch}")


def build_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    drop_rate: float = 0.3,
    drop_path_rate: float = 0.2,
    init_checkpoint: str | None = None,
) -> Tuple[nn.Module, bool]:
    """Build a classification model and optionally load backbone weights from Stage 1.

    Returns (model, used_timm).
    """
    spec = get_model_spec(arch)
    used_timm = False
    if HAS_TIMM:
        try:
            model = timm.create_model(
                spec["timm_name"],
                pretrained=pretrained and init_checkpoint is None,
                num_classes=num_classes,
                drop_rate=drop_rate,
                drop_path_rate=drop_path_rate,
            )
            used_timm = True
        except Exception:
            model = _build_torchvision_fallback(arch, num_classes, pretrained and init_checkpoint is None, drop_rate)
    else:
        model = _build_torchvision_fallback(arch, num_classes, pretrained and init_checkpoint is None, drop_rate)

    if init_checkpoint is not None:
        load_backbone_weights(model, init_checkpoint)

    return model, used_timm


def load_backbone_weights(model: nn.Module, checkpoint_path: str) -> None:
    """Load Stage-1 pretrained weights into Stage-2 model, skipping mismatched head shapes."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model_state = model.state_dict()
    filtered = {
        k: v
        for k, v in state_dict.items()
        if k in model_state and model_state[k].shape == v.shape
    }
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(
        f"[init_checkpoint] Loaded {len(filtered)}/{len(model_state)} tensors "
        f"(re-initialized head keys: {len(missing)}, skipped: {len(unexpected)})"
    )


def get_param_groups(
    model: nn.Module,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float = 1e-2,
) -> list[dict]:
    """Split parameters into backbone vs classifier head with differential LRs and no-decay biases/norms."""
    head_keywords = ("head", "fc", "classifier")
    backbone_decay, backbone_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = any(name.startswith(k) or f".{k}." in name for k in head_keywords)
        no_decay = param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "bn" in name.lower()
        if is_head:
            (head_no_decay if no_decay else head_decay).append(param)
        else:
            (backbone_no_decay if no_decay else backbone_decay).append(param)

    groups = []
    if backbone_decay:
        groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay})
    if backbone_no_decay:
        groups.append({"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0})
    if head_decay:
        groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay})
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0})
    return groups


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze all non-head parameters."""
    head_keywords = ("head", "fc", "classifier")
    for name, param in model.named_parameters():
        is_head = any(name.startswith(k) or f".{k}." in name for k in head_keywords)
        param.requires_grad = True if is_head else trainable


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the last spatial feature layer suitable for Grad-CAM."""
    if arch == "resnet18":
        return model.layer4[-1]
    if arch == "convnext_tiny":
        if hasattr(model, "stages"):  # timm
            return model.stages[-1].blocks[-1]
        return model.features[-1][-1]  # torchvision
    if arch in ("efficientnet_b4", "efficientnet_v2_s"):
        if hasattr(model, "conv_head"):  # timm
            return model.conv_head
        return model.features[-1]  # torchvision
    if arch == "swin_tiny":
        if hasattr(model, "layers"):  # timm
            return model.layers[-1].blocks[-1].norm1
        return model.features[-1][-1].norm1
    raise ValueError(f"No Grad-CAM target layer configured for {arch}")
