"""Rule-based weather-risk outbreak assessment for Objective 2 disease advisories."""

from __future__ import annotations

from typing import Any, Dict, Optional

from .schema import WeatherRiskAssessment


def assess_weather_risk(
    record: Dict[str, Any],
    temp_c: Optional[float] = None,
    humidity_pct: Optional[float] = None,
) -> WeatherRiskAssessment:
    """Evaluate local outbreak risk from optional farmer temperature (C) and RH (%)."""
    fw = record.get("favorable_weather", {})
    summary = fw.get("summary", "No specific weather window documented.")

    if record.get("is_healthy", False):
        return WeatherRiskAssessment(
            risk_level="Not Applicable (Healthy)",
            temp_c=temp_c,
            humidity_pct=humidity_pct,
            explanation="Leaf is classified as healthy. Maintain routine scouting during humid or rainy periods.",
            favorable_summary=summary,
        )

    if temp_c is None and humidity_pct is None:
        return WeatherRiskAssessment(
            risk_level="Not Provided",
            temp_c=None,
            humidity_pct=None,
            explanation=(
                "Enter local temperature (°C) and relative humidity (%) to compute "
                "real-time disease spread risk."
            ),
            favorable_summary=summary,
        )

    t_min = fw.get("temp_min_c")
    t_max = fw.get("temp_max_c")
    rh_min = fw.get("humidity_min_pct")

    if t_min is None and t_max is None and rh_min is None:
        return WeatherRiskAssessment(
            risk_level="Moderate",
            temp_c=temp_c,
            humidity_pct=humidity_pct,
            explanation=(
                f"Spread of {record['disease_name']} is driven primarily by "
                f"{fw.get('spread_mechanism', 'contact/vectors')} rather than leaf-wetness thresholds alone."
            ),
            favorable_summary=summary,
        )

    temp_match = False
    temp_near = False
    if temp_c is not None and t_min is not None and t_max is not None:
        temp_match = t_min <= temp_c <= t_max
        temp_near = (t_min - 3.0) <= temp_c <= (t_max + 3.0)

    rh_match = False
    rh_near = False
    if humidity_pct is not None and rh_min is not None:
        rh_match = humidity_pct >= rh_min
        rh_near = humidity_pct >= max(0.0, rh_min - 12.0)

    # Combine available signals deterministically
    has_t = temp_c is not None and t_min is not None and t_max is not None
    has_rh = humidity_pct is not None and rh_min is not None

    if has_t and has_rh:
        if temp_match and rh_match:
            level = "High"
            detail = (
                f"Current weather ({temp_c:.1f}°C, {humidity_pct:.0f}% RH) lies squarely inside the "
                f"favorable outbreak window ({t_min:.0f}–{t_max:.0f}°C, RH >= {rh_min:.0f}%). "
                "Expect rapid lesion spread; act promptly."
            )
        elif temp_match or rh_match or (temp_near and rh_near):
            level = "Moderate"
            detail = (
                f"Current weather ({temp_c:.1f}°C, {humidity_pct:.0f}% RH) partially overlaps the "
                f"favorable window ({t_min:.0f}–{t_max:.0f}°C, RH >= {rh_min:.0f}%). "
                "Monitor foliage closely over the next 3–5 days."
            )
        else:
            level = "Low"
            detail = (
                f"Current weather ({temp_c:.1f}°C, {humidity_pct:.0f}% RH) is outside the peak "
                f"outbreak zone ({t_min:.0f}–{t_max:.0f}°C, RH >= {rh_min:.0f}%). "
                "Prioritize sanitation and preventive care before heavy spraying."
            )
    elif has_t:
        level = "High" if temp_match else ("Moderate" if temp_near else "Low")
        detail = (
            f"Temperature {temp_c:.1f}°C vs. optimal pathogen range {t_min:.0f}–{t_max:.0f}°C "
            "(provide relative humidity for full risk precision)."
        )
    else:
        level = "High" if rh_match else ("Moderate" if rh_near else "Low")
        detail = (
            f"Relative humidity {humidity_pct:.0f}% vs. pathogen threshold >= {rh_min:.0f}% "
            "(provide temperature for full risk precision)."
        )

    return WeatherRiskAssessment(
        risk_level=level,
        temp_c=temp_c,
        humidity_pct=humidity_pct,
        explanation=detail,
        favorable_summary=summary,
    )
