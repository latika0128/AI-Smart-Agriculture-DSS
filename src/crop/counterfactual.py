"""Actionable 'What-If' soil adjustment counterfactuals (keeping weather strictly fixed)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .constants import (
    CROP_FEATURES,
    FEATURE_DISPLAY_NAMES,
    FEATURE_UNITS,
    SOIL_ACTIONABLE_FEATURES,
    SOIL_BOUNDS,
    WEATHER_FIXED_FEATURES,
)


@dataclass
class SoilAdjustmentSuggestion:
    target_crop: str
    current_probability: float
    projected_probability: float
    achieved: bool
    weather_compatible: bool
    weather_warnings: List[str]
    adjustments: List[Dict[str, Any]]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SoilCounterfactualAdvisor:
    """Computes minimum realistic soil (N, P, K, pH) changes to make a target crop viable.

    Uncontrollable weather features (temperature, humidity, rainfall) are held strictly fixed.
    """

    def __init__(
        self,
        model: Any,
        class_names: List[str],
        crop_profiles: Dict[str, Dict[str, Dict[str, float]]],
        feature_stds: Dict[str, float],
    ) -> None:
        self.model = model
        self.class_names = list(class_names)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.crop_profiles = crop_profiles
        self.feature_stds = feature_stds

    def _predict_prob(self, sample: Dict[str, float], target_idx: int) -> float:
        df = pd.DataFrame([[sample[f] for f in CROP_FEATURES]], columns=CROP_FEATURES)
        probs = self.model.predict_proba(df)[0]
        return float(probs[target_idx])

    def check_weather_compatibility(
        self, sample: Dict[str, float], target_crop: str
    ) -> List[str]:
        """Flag if fixed local climate lies far outside the target crop's agronomic envelope."""
        profile = self.crop_profiles[target_crop]
        warnings: List[str] = []
        for wf in WEATHER_FIXED_FEATURES:
            val = float(sample[wf])
            lo, hi = profile[wf]["min"], profile[wf]["max"]
            margin = 0.15 * max(hi - lo, 1.0)
            if val < lo - margin or val > hi + margin:
                warnings.append(
                    f"{FEATURE_DISPLAY_NAMES[wf]} ({val:.1f} {FEATURE_UNITS[wf]}) is outside "
                    f"{target_crop}'s typical range ({lo:.1f}–{hi:.1f} {FEATURE_UNITS[wf]})."
                )
        return warnings

    def suggest_adjustments(
        self,
        sample: Dict[str, float],
        target_crop: str,
        target_prob: float = 0.65,
    ) -> SoilAdjustmentSuggestion:
        """Find minimum normalized L1 soil changes (N, P, K, pH) to reach target_prob."""
        target_crop = target_crop.strip().lower()
        if target_crop not in self.class_to_idx:
            raise KeyError(f"Unknown target crop '{target_crop}'.")

        target_idx = self.class_to_idx[target_crop]
        current_prob = self._predict_prob(sample, target_idx)
        weather_warnings = self.check_weather_compatibility(sample, target_crop)
        weather_ok = len(weather_warnings) == 0

        if current_prob >= target_prob:
            return SoilAdjustmentSuggestion(
                target_crop=target_crop,
                current_probability=round(current_prob, 4),
                projected_probability=round(current_prob, 4),
                achieved=True,
                weather_compatible=weather_ok,
                weather_warnings=weather_warnings,
                adjustments=[],
                summary=f"Your soil and weather already strongly suit {target_crop} ({current_prob*100:.1f}%).",
            )

        profile = self.crop_profiles[target_crop]
        target_soil = {f: profile[f]["median"] for f in SOIL_ACTIONABLE_FEATURES}

        # Deterministic search over single-feature, pairwise, and interpolated soil moves
        candidates: List[tuple[float, float, Dict[str, float]]] = []

        # 1) Interpolation along line from current soil -> target crop median soil
        for alpha in np.linspace(0.1, 1.0, 19):
            cand = dict(sample)
            for f in SOIL_ACTIONABLE_FEATURES:
                lo, hi = SOIL_BOUNDS[f]
                cand[f] = float(np.clip(sample[f] + alpha * (target_soil[f] - sample[f]), lo, hi))
            p = self._predict_prob(cand, target_idx)
            cost = sum(abs(cand[f] - sample[f]) / max(self.feature_stds[f], 1e-6) for f in SOIL_ACTIONABLE_FEATURES)
            candidates.append((cost, p, cand))

        # 2) Sparse 1-feature & 2-feature subsets moving toward target median
        for i, f1 in enumerate(SOIL_ACTIONABLE_FEATURES):
            for alpha in (0.5, 0.8, 1.0):
                cand = dict(sample)
                lo, hi = SOIL_BOUNDS[f1]
                cand[f1] = float(np.clip(sample[f1] + alpha * (target_soil[f1] - sample[f1]), lo, hi))
                p = self._predict_prob(cand, target_idx)
                cost = abs(cand[f1] - sample[f1]) / max(self.feature_stds[f1], 1e-6)
                candidates.append((cost, p, cand))
            for f2 in SOIL_ACTIONABLE_FEATURES[i + 1 :]:
                for alpha in (0.5, 0.8, 1.0):
                    cand = dict(sample)
                    for f in (f1, f2):
                        lo, hi = SOIL_BOUNDS[f]
                        cand[f] = float(np.clip(sample[f] + alpha * (target_soil[f] - sample[f]), lo, hi))
                    p = self._predict_prob(cand, target_idx)
                    cost = sum(abs(cand[f] - sample[f]) / max(self.feature_stds[f], 1e-6) for f in (f1, f2))
                    candidates.append((cost, p, cand))

        feasible = [c for c in candidates if c[1] >= target_prob]
        if feasible:
            # Pick minimum L1-cost feasible adjustment
            feasible.sort(key=lambda x: (x[0], -x[1]))
            _, best_prob, best_sample = feasible[0]
            achieved = True
        else:
            # Pick highest achievable probability when climate limits full feasibility
            candidates.sort(key=lambda x: (-x[1], x[0]))
            _, best_prob, best_sample = candidates[0]
            achieved = False

        adjustments: List[Dict[str, Any]] = []
        for f in SOIL_ACTIONABLE_FEATURES:
            delta = best_sample[f] - sample[f]
            min_meaningful = 0.15 if f == "ph" else 2.0
            if abs(delta) >= min_meaningful:
                direction = "Increase" if delta > 0 else "Decrease"
                adjustments.append(
                    {
                        "feature": f,
                        "display_name": FEATURE_DISPLAY_NAMES[f],
                        "unit": FEATURE_UNITS[f],
                        "current_value": round(float(sample[f]), 2),
                        "suggested_value": round(float(best_sample[f]), 2),
                        "delta": round(float(delta), 2),
                        "action": (
                            f"{direction} {FEATURE_DISPLAY_NAMES[f]} by {abs(delta):.2f} {FEATURE_UNITS[f]} "
                            f"({sample[f]:.1f} -> {best_sample[f]:.1f})"
                        ),
                    }
                )

        if achieved:
            summary = (
                f"Adjusting soil parameters can raise {target_crop} suitability from "
                f"{current_prob*100:.1f}% to {best_prob*100:.1f}% (weather kept fixed)."
            )
        else:
            summary = (
                f"Soil amendments alone raise {target_crop} suitability only from "
                f"{current_prob*100:.1f}% to {best_prob*100:.1f}% because local climate "
                f"(temperature/humidity/rainfall) limits full suitability."
            )

        return SoilAdjustmentSuggestion(
            target_crop=target_crop,
            current_probability=round(current_prob, 4),
            projected_probability=round(best_prob, 4),
            achieved=achieved,
            weather_compatible=weather_ok,
            weather_warnings=weather_warnings,
            adjustments=adjustments,
            summary=summary,
        )
