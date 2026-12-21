"""Dataclasses and strict schema validation for the Objective 2 Treatment KB."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from src.vision.constants import PLANTDOC_CLASSES, PLANTDOC_CROP_MAP

VALID_PATHOGEN_TYPES = {
    "Fungus",
    "Oomycete",
    "Bacterium",
    "Virus",
    "None (Healthy)",
}

VALID_SEVERITY_LEVELS = {"None", "Low", "Moderate", "High", "Critical"}


@dataclass
class WeatherRiskAssessment:
    risk_level: str  # High | Moderate | Low | Not Applicable (Healthy) | Not Provided
    temp_c: Optional[float]
    humidity_pct: Optional[float]
    explanation: str
    favorable_summary: str


@dataclass
class CandidateComparison:
    class_name: str
    disease_name: str
    crop: str
    probability: float
    is_healthy: bool
    pathogen_type: str
    distinguishing_features: str
    key_symptoms: List[str]
    weather_risk: WeatherRiskAssessment


@dataclass
class TreatmentAdvisory:
    status: str  # "CONFIDENT_DISEASED" | "CONFIDENT_HEALTHY" | "UNCERTAIN_REVIEW_REQUIRED"
    predicted_class: str
    crop: str
    disease_name: str
    confidence: float
    is_healthy: bool
    is_uncertain: bool
    uncertainty_reason: str
    chemical_withheld: bool
    pathogen_type: str
    causal_agent: str
    severity_level: str
    key_symptoms: List[str]
    distinguishing_features: str
    weather_risk: WeatherRiskAssessment
    immediate_actions: List[str]
    cultural_preventive: List[str]
    biological_organic: List[str]
    chemical_control: List[Dict[str, str]]
    chemical_note: str
    safety_precautions: List[str]
    sources: List[str]
    candidate_comparisons: List[CandidateComparison] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_knowledge_base(kb: Dict[str, Dict[str, Any]]) -> List[str]:
    """Validate 1-to-1 PlantDoc coverage, agronomic safety invariants, and schema completeness.

    Returns a list of error strings (empty list means 100% valid).
    """
    errors: List[str] = []
    expected = set(PLANTDOC_CLASSES)
    actual = set(kb.keys())

    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        errors.append(f"Missing PlantDoc classes in KB ({len(missing)}): {missing}")
    if extra:
        errors.append(f"Unexpected extra classes in KB ({len(extra)}): {extra}")

    required_fields = [
        "class_name",
        "crop",
        "disease_name",
        "is_healthy",
        "pathogen_type",
        "causal_agent",
        "severity_level",
        "key_symptoms",
        "distinguishing_features",
        "favorable_weather",
        "immediate_actions",
        "cultural_preventive",
        "biological_organic",
        "chemical_control",
        "chemical_note",
        "safety_precautions",
        "sources",
    ]

    for cls_name, rec in kb.items():
        for field_name in required_fields:
            if field_name not in rec:
                errors.append(f"[{cls_name}] Missing required field '{field_name}'")

        if rec.get("class_name") != cls_name:
            errors.append(f"[{cls_name}] class_name mismatch: {rec.get('class_name')}")
        if cls_name in PLANTDOC_CROP_MAP and rec.get("crop") != PLANTDOC_CROP_MAP[cls_name]:
            errors.append(
                f"[{cls_name}] crop mismatch: got '{rec.get('crop')}', expected '{PLANTDOC_CROP_MAP[cls_name]}'"
            )
        if rec.get("pathogen_type") not in VALID_PATHOGEN_TYPES:
            errors.append(f"[{cls_name}] Invalid pathogen_type: {rec.get('pathogen_type')}")
        if rec.get("severity_level") not in VALID_SEVERITY_LEVELS:
            errors.append(f"[{cls_name}] Invalid severity_level: {rec.get('severity_level')}")

        # Agronomic safety invariants
        if rec.get("is_healthy"):
            if rec.get("chemical_control"):
                errors.append(f"[{cls_name}] Healthy class MUST NOT have chemical_control entries!")
            if rec.get("pathogen_type") != "None (Healthy)":
                errors.append(f"[{cls_name}] Healthy class must have pathogen_type='None (Healthy)'")
        else:
            if not rec.get("key_symptoms"):
                errors.append(f"[{cls_name}] Diseased class must list key_symptoms")

        # Viral safety invariant: never prescribe fungicides for viral diseases
        if rec.get("pathogen_type") == "Virus":
            for chem in rec.get("chemical_control", []):
                role = chem.get("target_role", "").lower()
                ing = chem.get("active_ingredient", "").lower()
                if "fungicid" in role or "copper" in ing or "mancozeb" in ing or "azoxystrobin" in ing:
                    errors.append(
                        f"[{cls_name}] Viral disease must NOT prescribe fungicide ({ing})!"
                    )

        for non_empty_list in ("immediate_actions", "cultural_preventive", "safety_precautions", "sources"):
            if not rec.get(non_empty_list):
                errors.append(f"[{cls_name}] Field '{non_empty_list}' must be non-empty")

        fw = rec.get("favorable_weather", {})
        t_min, t_max, rh_min = fw.get("temp_min_c"), fw.get("temp_max_c"), fw.get("humidity_min_pct")
        if t_min is not None and t_max is not None and t_min >= t_max:
            errors.append(f"[{cls_name}] Invalid temp range: {t_min} >= {t_max}")
        if rh_min is not None and not (0 <= rh_min <= 100):
            errors.append(f"[{cls_name}] Invalid humidity_min_pct: {rh_min}")

    return errors
