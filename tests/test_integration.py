"""Cross-objective integration tests verifying Obj 1, Obj 2, Obj 3 & Streamlit app wiring."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

from src.crop.recommend import CropRecommender
from src.treatment.advisor import TreatmentAdvisor

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestUnifiedDSSIntegration(unittest.TestCase):
    def test_streamlit_app_parses_cleanly(self) -> None:
        app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
        self.assertTrue(app_path.exists())
        ast.parse(app_path.read_text(encoding="utf-8"))

    def test_sample_leaves_present_for_demo(self) -> None:
        leaves = list((PROJECT_ROOT / "data" / "sample_leaves").glob("*.jpg"))
        self.assertGreaterEqual(len(leaves), 6)

    def test_vision_model_factory_imports_with_torch_and_timm(self) -> None:
        from src.vision.models import build_model, get_gradcam_target_layer

        model, used_timm = build_model("convnext_tiny", num_classes=27, pretrained=False)
        self.assertTrue(used_timm)
        layer = get_gradcam_target_layer(model, "convnext_tiny")
        self.assertIsNotNone(layer)

    def test_end_to_end_obj1_mock_to_obj2_and_obj3(self) -> None:
        advisor = TreatmentAdvisor()
        recommender = CropRecommender()

        # Verify Obj 1 -> Obj 2 wiring
        pred = {
            "predicted_class": "Tomato Septoria leaf spot",
            "confidence": 0.529,
            "is_uncertain": True,
            "uncertainty_reason": "Low calibrated confidence (52.9% < 55%).",
            "top_k": [
                {"class_name": "Tomato Septoria leaf spot", "probability": 0.529},
                {"class_name": "Tomato leaf bacterial spot", "probability": 0.241},
            ],
        }
        adv = advisor.advise_from_prediction(pred, temp_c=23.0, humidity_pct=84.0)
        self.assertEqual(adv.status, "UNCERTAIN_REVIEW_REQUIRED")
        self.assertTrue(adv.chemical_withheld)
        self.assertEqual(adv.weather_risk.risk_level, "High")

        # Verify Obj 3 wiring
        crop_res = recommender.recommend(
            {"N": 90, "P": 42, "K": 43, "temperature": 21, "humidity": 82, "ph": 6.5, "rainfall": 203},
            include_lime=False,
            desired_crop="maize",
            state="Andhra Pradesh",
        )
        self.assertEqual(crop_res.recommended_crop, "rice")
        self.assertIsNotNone(crop_res.counterfactual)


if __name__ == "__main__":
    unittest.main()
