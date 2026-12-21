"""Safety-gated Treatment & Prevention Advisory engine connecting Objective 1 -> Objective 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schema import (
    CandidateComparison,
    TreatmentAdvisory,
    validate_knowledge_base,
)
from .weather_risk import assess_weather_risk

DEFAULT_KB_PATH = Path(__file__).resolve().parents[2] / "data" / "knowledge_base" / "disease_treatment_kb.json"


class TreatmentAdvisor:
    """Deterministic, auditable IPM advisory engine with Uncertainty Safety Gating."""

    def __init__(self, kb_path: Path | str = DEFAULT_KB_PATH) -> None:
        self.kb_path = Path(kb_path)
        with open(self.kb_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.metadata: Dict[str, Any] = payload.get("metadata", {})
        self.kb: Dict[str, Dict[str, Any]] = payload["records"]

        errors = validate_knowledge_base(self.kb)
        if errors:
            raise ValueError(f"Knowledge base failed validation ({len(errors)} errors): {errors[:3]}")

    def list_classes(self) -> List[str]:
        return sorted(self.kb.keys())

    def get_record(self, class_name: str) -> Dict[str, Any]:
        if class_name not in self.kb:
            raise KeyError(f"Unknown PlantDoc class '{class_name}'.")
        return self.kb[class_name]

    def lookup_class(
        self,
        class_name: str,
        temp_c: Optional[float] = None,
        humidity_pct: Optional[float] = None,
    ) -> TreatmentAdvisory:
        """Direct deterministic KB lookup (for browsing or confirmed diagnoses)."""
        rec = self.get_record(class_name)
        weather = assess_weather_risk(rec, temp_c=temp_c, humidity_pct=humidity_pct)
        status = "CONFIDENT_HEALTHY" if rec["is_healthy"] else "CONFIDENT_DISEASED"
        return TreatmentAdvisory(
            status=status,
            predicted_class=rec["class_name"],
            crop=rec["crop"],
            disease_name=rec["disease_name"],
            confidence=1.0,
            is_healthy=rec["is_healthy"],
            is_uncertain=False,
            uncertainty_reason="",
            chemical_withheld=False,
            pathogen_type=rec["pathogen_type"],
            causal_agent=rec["causal_agent"],
            severity_level=rec["severity_level"],
            key_symptoms=list(rec["key_symptoms"]),
            distinguishing_features=rec["distinguishing_features"],
            weather_risk=weather,
            immediate_actions=list(rec["immediate_actions"]),
            cultural_preventive=list(rec["cultural_preventive"]),
            biological_organic=list(rec["biological_organic"]),
            chemical_control=list(rec["chemical_control"]),
            chemical_note=rec["chemical_note"],
            safety_precautions=list(rec["safety_precautions"]),
            sources=list(rec["sources"]),
            candidate_comparisons=[],
        )

    def advise_from_prediction(
        self,
        prediction: Any,
        temp_c: Optional[float] = None,
        humidity_pct: Optional[float] = None,
    ) -> TreatmentAdvisory:
        """Generate a safety-gated IPM advisory from Objective 1's LeafPredictionResult (or dict).

        Safety Paths:
        1. CONFIDENT_DISEASED: Full tiered IPM plan (Cultural -> Biological -> Chemical + Safety).
        2. CONFIDENT_HEALTHY: Healthy confirmation; explicitly advises NO pesticide spraying.
        3. UNCERTAIN_REVIEW_REQUIRED: Withholds single-chemical prescription; shows Top-2
           side-by-side distinguishing symptoms + safe cultural hygiene + agronomist referral.
        """
        if isinstance(prediction, dict):
            predicted_class = prediction["predicted_class"]
            confidence = float(prediction["confidence"])
            top_k = prediction.get("top_k", [])
            is_uncertain = bool(prediction.get("is_uncertain", False))
            uncertainty_reason = str(prediction.get("uncertainty_reason", ""))
        else:
            predicted_class = prediction.predicted_class
            confidence = float(prediction.confidence)
            top_k = list(prediction.top_k)
            is_uncertain = bool(prediction.is_uncertain)
            uncertainty_reason = str(prediction.uncertainty_reason)

        rec = self.get_record(predicted_class)
        weather = assess_weather_risk(rec, temp_c=temp_c, humidity_pct=humidity_pct)

        # Build candidate comparisons for Top-2/Top-3 transparency
        candidates: List[CandidateComparison] = []
        for item in top_k[:3]:
            c_name = item["class_name"]
            if c_name not in self.kb:
                continue
            c_rec = self.kb[c_name]
            candidates.append(
                CandidateComparison(
                    class_name=c_name,
                    disease_name=c_rec["disease_name"],
                    crop=c_rec["crop"],
                    probability=float(item["probability"]),
                    is_healthy=bool(c_rec["is_healthy"]),
                    pathogen_type=c_rec["pathogen_type"],
                    distinguishing_features=c_rec["distinguishing_features"],
                    key_symptoms=list(c_rec["key_symptoms"]),
                    weather_risk=assess_weather_risk(c_rec, temp_c=temp_c, humidity_pct=humidity_pct),
                )
            )

        if not is_uncertain:
            status = "CONFIDENT_HEALTHY" if rec["is_healthy"] else "CONFIDENT_DISEASED"
            return TreatmentAdvisory(
                status=status,
                predicted_class=rec["class_name"],
                crop=rec["crop"],
                disease_name=rec["disease_name"],
                confidence=confidence,
                is_healthy=rec["is_healthy"],
                is_uncertain=False,
                uncertainty_reason="",
                chemical_withheld=False,
                pathogen_type=rec["pathogen_type"],
                causal_agent=rec["causal_agent"],
                severity_level=rec["severity_level"],
                key_symptoms=list(rec["key_symptoms"]),
                distinguishing_features=rec["distinguishing_features"],
                weather_risk=weather,
                immediate_actions=list(rec["immediate_actions"]),
                cultural_preventive=list(rec["cultural_preventive"]),
                biological_organic=list(rec["biological_organic"]),
                chemical_control=list(rec["chemical_control"]),
                chemical_note=rec["chemical_note"],
                safety_precautions=list(rec["safety_precautions"]),
                sources=list(rec["sources"]),
                candidate_comparisons=candidates,
            )

        # UNCERTAIN SAFETY GATE: Withhold chemical sprays; return safe cultural actions + Top-2 comparison
        safe_immediate = [
            "Do NOT apply chemical fungicides, bactericides, or insecticides until diagnosis is confirmed.",
            "Retake a sharp, close-up photo of a single symptomatic leaf in diffuse daylight against a plain background.",
            "Inspect both upper and lower leaf surfaces against the Top-2 candidate symptoms listed below.",
            "Isolate or prune heavily necrotic leaves safely and consult a local agronomist or Krishi Vigyan Kendra (KVK).",
        ]
        safe_cultural = list(
            dict.fromkeys(
                [
                    "Avoid overhead sprinkler irrigation to keep foliage dry while confirming the diagnosis.",
                    "Sanitize pruning tools with 70% alcohol or 1% bleach solution between plants.",
                    *rec["cultural_preventive"][:3],
                ]
            )
        )
        return TreatmentAdvisory(
            status="UNCERTAIN_REVIEW_REQUIRED",
            predicted_class=rec["class_name"],
            crop=rec["crop"],
            disease_name=rec["disease_name"],
            confidence=confidence,
            is_healthy=rec["is_healthy"],
            is_uncertain=True,
            uncertainty_reason=uncertainty_reason or "Calibrated confidence below safety threshold.",
            chemical_withheld=True,
            pathogen_type=rec["pathogen_type"],
            causal_agent=rec["causal_agent"],
            severity_level=rec["severity_level"],
            key_symptoms=list(rec["key_symptoms"]),
            distinguishing_features=rec["distinguishing_features"],
            weather_risk=weather,
            immediate_actions=safe_immediate,
            cultural_preventive=safe_cultural,
            biological_organic=[
                "Hold off on targeted bio-fungicides/bio-pesticides until candidate pathogen type is confirmed."
            ],
            chemical_control=[],
            chemical_note=(
                "SAFETY GATE ACTIVE: Chemical treatment recommendations are intentionally withheld because "
                f"model confidence is uncertain ({uncertainty_reason}). Compare the Top-2 candidate symptoms "
                "below or confirm with an agronomist before spraying."
            ),
            safety_precautions=[
                "Never spray broad-spectrum pesticides on an unconfirmed diagnosis — misapplied chemicals waste cost, harm beneficial insects, and fail against viral or mismatched pathogens.",
                *rec["safety_precautions"][:2],
            ],
            sources=list(rec["sources"]),
            candidate_comparisons=candidates[:2] if len(candidates) >= 2 else candidates,
        )

    @staticmethod
    def export_advisory_markdown(advisory: TreatmentAdvisory) -> str:
        """Render a clean farmer-readable Markdown report for Streamlit download or thesis export."""
        lines = [
            f"# Crop Advisory Report: {advisory.disease_name} ({advisory.crop})",
            f"- **Advisory Status:** `{advisory.status}`",
            f"- **Predicted Class:** `{advisory.predicted_class}` ({advisory.confidence * 100:.1f}% calibrated confidence)",
            f"- **Pathogen Type / Causal Agent:** {advisory.pathogen_type} — *{advisory.causal_agent}*",
            f"- **Severity Level:** {advisory.severity_level}",
            f"- **Weather Outbreak Risk:** `{advisory.weather_risk.risk_level}` — {advisory.weather_risk.explanation}",
            "",
        ]
        if advisory.is_uncertain:
            lines.extend(
                [
                    f"> **SAFETY GATE TRIGGERED:** {advisory.chemical_note}",
                    "",
                    "## Top Candidate Comparison (Verify Visually)",
                ]
            )
            for idx, c in enumerate(advisory.candidate_comparisons, start=1):
                lines.append(
                    f"{idx}. **{c.disease_name}** (`{c.probability * 100:.1f}%`, {c.pathogen_type}) — "
                    f"*Key cue:* {c.distinguishing_features}"
                )
            lines.append("")

        lines.append("## Immediate Actions")
        lines.extend(f"- {a}" for a in advisory.immediate_actions)
        lines.append("\n## Cultural & Preventive Management")
        lines.extend(f"- {a}" for a in advisory.cultural_preventive)
        lines.append("\n## Biological / Organic Control")
        lines.extend(f"- {a}" for a in advisory.biological_organic)

        lines.append("\n## Chemical Control")
        if advisory.chemical_control:
            for ch in advisory.chemical_control:
                lines.append(
                    f"- **{ch['active_ingredient']}** ({ch['target_role']}): {ch['dosage_and_interval']}"
                )
        lines.append(f"- *Note:* {advisory.chemical_note}")

        lines.append("\n## Safety Precautions")
        lines.extend(f"- {s}" for s in advisory.safety_precautions)
        lines.append("\n## Traceable Sources")
        lines.extend(f"- {src}" for src in advisory.sources)
        return "\n".join(lines) + "\n"
