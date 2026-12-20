"""Clean inference & Grad-CAM API for downstream Objective 2, Objective 3, and Streamlit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Union

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

from .constants import PLANTDOC_CLASSES, PLANTDOC_CROP_MAP
from .gradcam import GradCAM, overlay_heatmap_on_pil
from .models import build_model, get_model_spec


@dataclass
class LeafPredictionResult:
    predicted_class: str
    crop: str
    confidence: float
    top_k: List[Dict[str, Union[str, float]]]
    is_uncertain: bool
    uncertainty_reason: str
    gradcam_overlay: Image.Image


class LeafDiseasePredictor:
    """Loads a calibrated Objective-1 model bundle and serves TTA predictions + Grad-CAM."""

    def __init__(
        self,
        artifact_dir: Path,
        device: str | None = None,
        confidence_threshold: float = 0.55,
        margin_threshold: float = 0.12,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold

        config_path = self.artifact_dir / "model_config.json"
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.arch: str = self.config["arch"]
        self.class_names: List[str] = self.config.get("class_names", PLANTDOC_CLASSES)
        self.temperature: float = float(self.config.get("temperature", 1.0))
        self.img_size: int = int(self.config["img_size"])
        spec = get_model_spec(self.arch, img_size=self.img_size)

        self.model, _ = build_model(self.arch, num_classes=len(self.class_names), pretrained=False)
        ckpt_path = self.artifact_dir / self.config.get("checkpoint_name", "best_model.pth")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

        resize_dim = int(round(self.img_size * 1.12))
        self.transform = transforms.Compose(
            [
                transforms.Resize((resize_dim, resize_dim)),
                transforms.CenterCrop(self.img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=spec["mean"], std=spec["std"]),
            ]
        )

    def predict(
        self, image: Union[str, Path, Image.Image], top_k: int = 3, use_tta: bool = True
    ) -> LeafPredictionResult:
        """Predict disease class with calibrated probabilities, uncertainty check, and Grad-CAM."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                pil_img = ImageOps.exif_transpose(im).convert("RGB")
        else:
            pil_img = ImageOps.exif_transpose(image).convert("RGB")

        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if not use_tta:
                logits = self.model(tensor)
            else:
                _, _, h, w = tensor.shape
                mh, mw = max(4, int(h * 0.08)), max(4, int(w * 0.08))
                zoomed = F.interpolate(
                    tensor[:, :, mh : h - mh, mw : w - mw],
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )
                views = [tensor, torch.flip(tensor, dims=[3]), zoomed, torch.flip(zoomed, dims=[3])]
                logits = sum(self.model(v) for v in views) / len(views)

            probs = F.softmax(logits.float() / max(self.temperature, 1e-4), dim=-1)[0].cpu()

        top_probs, top_indices = torch.topk(probs, k=min(top_k, len(self.class_names)))
        top_list = [
            {
                "class_name": self.class_names[int(idx)],
                "crop": PLANTDOC_CROP_MAP.get(self.class_names[int(idx)], "Unknown"),
                "probability": round(float(p), 4),
            }
            for p, idx in zip(top_probs, top_indices)
        ]

        best_cls = top_list[0]["class_name"]
        best_prob = float(top_list[0]["probability"])
        second_prob = float(top_list[1]["probability"]) if len(top_list) > 1 else 0.0
        margin = best_prob - second_prob

        is_uncertain = False
        reason = ""
        if best_prob < self.confidence_threshold:
            is_uncertain = True
            reason = f"Low calibrated confidence ({best_prob*100:.1f}% < {self.confidence_threshold*100:.0f}%)."
        elif margin < self.margin_threshold:
            is_uncertain = True
            reason = (
                f"Close match between {best_cls} ({best_prob*100:.1f}%) and "
                f"{top_list[1]['class_name']} ({second_prob*100:.1f}%)."
            )

        # Generate Grad-CAM for the predicted class
        cam_gen = GradCAM(self.model, self.arch)
        try:
            heatmap, _ = cam_gen.generate(tensor, class_idx=int(top_indices[0].item()))
            overlay = overlay_heatmap_on_pil(pil_img, heatmap)
        finally:
            cam_gen.close()

        return LeafPredictionResult(
            predicted_class=best_cls,
            crop=PLANTDOC_CROP_MAP.get(best_cls, "Unknown"),
            confidence=best_prob,
            top_k=top_list,
            is_uncertain=is_uncertain,
            uncertainty_reason=reason,
            gradcam_overlay=overlay,
        )
