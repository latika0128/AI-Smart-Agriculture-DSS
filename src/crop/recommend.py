"""Production Explainable Crop Recommendation API for Objective 3 and Streamlit."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from .constants import CROP_FEATURES, RECOMMENDED_TO_YIELD_CROP
from .counterfactual import SoilAdjustmentSuggestion, SoilCounterfactualAdvisor
from .explain import CropExplainer

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "crop"


@dataclass
class CropRecommendationResult:
    recommended_crop: str
    confidence: float
    top_k: List[Dict[str, Any]]
    shap_explanation: Dict[str, Any]
    lime_explanation: Optional[Dict[str, Any]] = None
    regional_yield_context: Optional[Dict[str, Any]] = None
    counterfactual: Optional[SoilAdjustmentSuggestion] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CropRecommender:
    """Serves calibrated crop recommendations + SHAP/LIME + soil counterfactuals + regional yields."""

    def __init__(self, artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR) -> None:
        self.artifact_dir = Path(artifact_dir)
        with open(self.artifact_dir / "crop_model_config.json", "r", encoding="utf-8") as f:
            self.config = json.load(f)

        bundle = joblib.load(self.artifact_dir / self.config["bundle_file"])
        self.model_name: str = bundle["model_name"]
        self.model = bundle["model"]
        self.class_names: List[str] = list(bundle["class_names"])
        self.X_background: pd.DataFrame = bundle["X_background"]

        self.explainer = CropExplainer(self.model, self.X_background, self.class_names)
        self.counterfactual_advisor = SoilCounterfactualAdvisor(
            model=self.model,
            class_names=self.class_names,
            crop_profiles=self.config["dataset_audit"]["crop_profiles_train"],
            feature_stds=self.config["dataset_audit"]["feature_stds_train"],
        )

        # Optional regional yield lookup + ML model
        self.yield_lookup: Dict[str, Dict[str, Any]] = {}
        lookup_path = self.artifact_dir / "regional_yield_lookup.json"
        if lookup_path.exists():
            with open(lookup_path, "r", encoding="utf-8") as f:
                self.yield_lookup = json.load(f)

        self.yield_bundle = None
        yield_path = self.artifact_dir / "yield_champion_bundle.joblib"
        if yield_path.exists():
            self.yield_bundle = joblib.load(yield_path)

    def get_regional_yield_context(
        self,
        recommended_crop: str,
        state: Optional[str] = None,
        season: Optional[str] = None,
        temp_c: Optional[float] = None,
        humidity_pct: Optional[float] = None,
        rainfall_mm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Return historical + ML-estimated Indian state yield context if crop maps to APY data."""
        mapped_crop = RECOMMENDED_TO_YIELD_CROP.get(recommended_crop.lower())
        if mapped_crop is None:
            return {
                "available": False,
                "reason": (
                    f"'{recommended_crop}' is a horticultural crop not tracked in the Indian APY "
                    "state yield dataset (12 major field/plantation crops are tracked)."
                ),
            }

        if not state:
            # Aggregate national median across all states for that crop
            matches = [v for v in self.yield_lookup.values() if v["crop"] == mapped_crop]
            if not matches:
                return {"available": False, "reason": f"No historical records for {mapped_crop}."}
            return {
                "available": True,
                "apy_crop_name": mapped_crop,
                "scope": "All-India median across states (1997-2020)",
                "median_yield_t_per_ha": round(float(np.median([m["median_yield"] for m in matches])), 3),
                "states_tracked": len(matches),
            }

        key = f"{mapped_crop}||{state}"
        hist = self.yield_lookup.get(key)
        out: Dict[str, Any] = {
            "available": True,
            "apy_crop_name": mapped_crop,
            "state": state,
            "historical": hist,
        }

        if self.yield_bundle is not None:
            use_season = season or (hist["seasons"][0] if hist and hist.get("seasons") else "Kharif")
            row = pd.DataFrame(
                [
                    {
                        "crop": mapped_crop,
                        "season": use_season,
                        "state": state,
                        "log_area": float(np.log1p(10000.0)),
                        "fertilizer_per_ha": 120.0,
                        "pesticide_per_ha": 0.30,
                        "avg_temp_c": float(temp_c if temp_c is not None else (hist["avg_temp_c"] if hist else 26.0)),
                        "total_rainfall_mm": float(
                            rainfall_mm * 5.0 if rainfall_mm is not None else (hist["avg_rainfall_mm"] if hist else 1000.0)
                        ),
                        "avg_humidity_percent": float(
                            humidity_pct if humidity_pct is not None else (hist["avg_humidity_pct"] if hist else 70.0)
                        ),
                    }
                ]
            )
            pred_log = float(np.clip(self.yield_bundle["pipeline"].predict(row)[0], 0.0, 12.0))
            out["ml_estimated_yield_t_per_ha"] = round(float(np.expm1(pred_log)), 3)
            out["season_used"] = use_season
            out["yield_model"] = self.yield_bundle["model_name"]

        return out

    def recommend(
        self,
        soil_weather: Dict[str, float],
        top_k: int = 3,
        include_lime: bool = True,
        desired_crop: Optional[str] = None,
        state: Optional[str] = None,
        season: Optional[str] = None,
    ) -> CropRecommendationResult:
        """Run full explainable crop recommendation pipeline."""
        df = pd.DataFrame([[float(soil_weather[f]) for f in CROP_FEATURES]], columns=CROP_FEATURES)
        probs = self.model.predict_proba(df)[0]
        order = np.argsort(probs)[::-1][:top_k]

        top_list = [
            {"crop": self.class_names[int(i)], "probability": round(float(probs[int(i)]), 4)}
            for i in order
        ]
        best_crop = top_list[0]["crop"]
        best_prob = float(top_list[0]["probability"])

        shap_exp = self.explainer.explain_shap(soil_weather, target_class=best_crop)
        lime_exp = self.explainer.explain_lime(soil_weather, target_class=best_crop) if include_lime else None

        cf = None
        if desired_crop:
            cf = self.counterfactual_advisor.suggest_adjustments(soil_weather, target_crop=desired_crop)

        yield_ctx = self.get_regional_yield_context(
            best_crop,
            state=state,
            season=season,
            temp_c=soil_weather.get("temperature"),
            humidity_pct=soil_weather.get("humidity"),
            rainfall_mm=soil_weather.get("rainfall"),
        )

        return CropRecommendationResult(
            recommended_crop=best_crop,
            confidence=best_prob,
            top_k=top_list,
            shap_explanation=shap_exp,
            lime_explanation=lime_exp,
            regional_yield_context=yield_ctx,
            counterfactual=cf,
        )
