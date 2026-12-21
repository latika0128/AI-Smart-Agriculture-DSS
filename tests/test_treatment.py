"""Unit tests for Objective 2: Treatment KB validation, weather risk & safety-gated advisor."""

from __future__ import annotations

import unittest

from src.treatment.advisor import TreatmentAdvisor
from src.treatment.schema import validate_knowledge_base
from src.vision.constants import PLANTDOC_CLASSES


class TestObjective2Treatment(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.advisor = TreatmentAdvisor()

    def test_exact_27_class_coverage_and_validation(self) -> None:
        self.assertEqual(len(self.advisor.kb), 27)
        self.assertEqual(set(self.advisor.kb.keys()), set(PLANTDOC_CLASSES))
        self.assertEqual(validate_knowledge_base(self.advisor.kb), [])

    def test_healthy_classes_never_prescribe_chemicals(self) -> None:
        healthy = [r for r in self.advisor.kb.values() if r["is_healthy"]]
        self.assertEqual(len(healthy), 10)
        for rec in healthy:
            self.assertEqual(rec["chemical_control"], [], f"{rec['class_name']} must not have chemicals")

    def test_viral_mosaic_has_no_fungicides(self) -> None:
        tomv = self.advisor.lookup_class("Tomato leaf mosaic virus")
        self.assertEqual(tomv.pathogen_type, "Virus")
        self.assertEqual(tomv.chemical_control, [])
        self.assertIn("NO FUNGICIDE", tomv.chemical_note.upper())

    def test_confident_diseased_path_and_high_weather_risk(self) -> None:
        pred = {
            "predicted_class": "Potato leaf late blight",
            "confidence": 0.89,
            "is_uncertain": False,
            "uncertainty_reason": "",
            "top_k": [
                {"class_name": "Potato leaf late blight", "crop": "Potato", "probability": 0.89},
                {"class_name": "Potato leaf early blight", "crop": "Potato", "probability": 0.06},
            ],
        }
        adv = self.advisor.advise_from_prediction(pred, temp_c=18.0, humidity_pct=92.0)
        self.assertEqual(adv.status, "CONFIDENT_DISEASED")
        self.assertFalse(adv.chemical_withheld)
        self.assertEqual(adv.weather_risk.risk_level, "High")
        self.assertTrue(len(adv.chemical_control) >= 1)

    def test_confident_healthy_path(self) -> None:
        pred = {
            "predicted_class": "Cherry leaf",
            "confidence": 0.91,
            "is_uncertain": False,
            "uncertainty_reason": "",
            "top_k": [{"class_name": "Cherry leaf", "crop": "Cherry", "probability": 0.91}],
        }
        adv = self.advisor.advise_from_prediction(pred, temp_c=24.0, humidity_pct=65.0)
        self.assertEqual(adv.status, "CONFIDENT_HEALTHY")
        self.assertTrue(adv.is_healthy)
        self.assertEqual(adv.chemical_control, [])
        self.assertEqual(adv.weather_risk.risk_level, "Not Applicable (Healthy)")

    def test_uncertain_safety_gate_withholds_chemicals_and_compares_top2(self) -> None:
        # Mirrors our exact #1 confusion pair & Objective 1 Grad-CAM uncertainty trigger!
        pred = {
            "predicted_class": "Corn leaf blight",
            "confidence": 0.49,
            "is_uncertain": True,
            "uncertainty_reason": "Close match between Corn leaf blight (49.0%) and Corn Gray leaf spot (41.0%).",
            "top_k": [
                {"class_name": "Corn leaf blight", "crop": "Corn", "probability": 0.49},
                {"class_name": "Corn Gray leaf spot", "crop": "Corn", "probability": 0.41},
                {"class_name": "Corn rust leaf", "crop": "Corn", "probability": 0.04},
            ],
        }
        adv = self.advisor.advise_from_prediction(pred, temp_c=25.0, humidity_pct=88.0)
        self.assertEqual(adv.status, "UNCERTAIN_REVIEW_REQUIRED")
        self.assertTrue(adv.chemical_withheld)
        self.assertEqual(adv.chemical_control, [])
        self.assertEqual(len(adv.candidate_comparisons), 2)
        self.assertIn("cigar-shaped", adv.candidate_comparisons[0].distinguishing_features.lower())
        self.assertIn("rectangular", adv.candidate_comparisons[1].distinguishing_features.lower())

        md = self.advisor.export_advisory_markdown(adv)
        self.assertIn("SAFETY GATE TRIGGERED", md)
        self.assertIn("Top Candidate Comparison", md)

    def test_weather_risk_low_and_not_provided(self) -> None:
        low_adv = self.advisor.lookup_class("Potato leaf late blight", temp_c=35.0, humidity_pct=35.0)
        self.assertEqual(low_adv.weather_risk.risk_level, "Low")

        none_adv = self.advisor.lookup_class("Apple Scab Leaf")
        self.assertEqual(none_adv.weather_risk.risk_level, "Not Provided")


if __name__ == "__main__":
    unittest.main()
