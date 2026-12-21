"""Unit tests for Objective 3: Crop recommender, SHAP/LIME XAI, counterfactuals, and regional yields."""

from __future__ import annotations

import unittest

from src.crop.constants import CROP_FEATURES, RECOMMENDED_TO_YIELD_CROP
from src.crop.recommend import CropRecommender


class TestObjective3Crop(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recommender = CropRecommender()

    def test_recommend_rice_with_shap_lime_and_yield(self) -> None:
        rice_sample = {
            "N": 90.0,
            "P": 42.0,
            "K": 43.0,
            "temperature": 21.0,
            "humidity": 82.0,
            "ph": 6.5,
            "rainfall": 203.0,
        }
        res = self.recommender.recommend(
            rice_sample,
            top_k=3,
            include_lime=True,
            desired_crop="maize",
            state="Andhra Pradesh",
            season="Kharif",
        )
        self.assertEqual(res.recommended_crop, "rice")
        self.assertGreater(res.confidence, 0.70)
        self.assertEqual(len(res.top_k), 3)
        self.assertEqual(len(res.shap_explanation["contributions"]), len(CROP_FEATURES))
        self.assertIsNotNone(res.lime_explanation)
        self.assertEqual(len(res.lime_explanation["contributions"]), len(CROP_FEATURES))
        self.assertTrue(res.regional_yield_context["available"])
        self.assertEqual(res.regional_yield_context["apy_crop_name"], "Rice")
        self.assertIn("ml_estimated_yield_t_per_ha", res.regional_yield_context)

    def test_soil_counterfactual_keeps_weather_fixed(self) -> None:
        sample = {
            "N": 20.0,
            "P": 60.0,
            "K": 20.0,
            "temperature": 22.0,
            "humidity": 65.0,
            "ph": 6.5,
            "rainfall": 85.0,
        }
        cf = self.recommender.counterfactual_advisor.suggest_adjustments(sample, target_crop="maize")
        self.assertEqual(cf.target_crop, "maize")
        self.assertGreaterEqual(cf.projected_probability, cf.current_probability)
        # Only soil features (N, P, K, ph) may ever appear in adjustments
        for adj in cf.adjustments:
            self.assertIn(adj["feature"], {"N", "P", "K", "ph"})

    def test_unmapped_horticultural_crop_handled_gracefully(self) -> None:
        ctx = self.recommender.get_regional_yield_context("apple", state="Himachal Pradesh")
        self.assertFalse(ctx["available"])
        self.assertEqual(len(RECOMMENDED_TO_YIELD_CROP), 12)


if __name__ == "__main__":
    unittest.main()
