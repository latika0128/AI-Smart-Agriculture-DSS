"""Shared feature definitions, units, and crop-to-yield taxonomy mappings for Objective 3."""

from __future__ import annotations

from typing import Dict, List, Tuple

CROP_FEATURES: List[str] = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]

# Controllable via fertilizer/lime vs. fixed local climate
SOIL_ACTIONABLE_FEATURES: List[str] = ["N", "P", "K", "ph"]
WEATHER_FIXED_FEATURES: List[str] = ["temperature", "humidity", "rainfall"]

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "temperature": "Temperature",
    "humidity": "Relative Humidity",
    "ph": "Soil pH",
    "rainfall": "Rainfall",
}

FEATURE_UNITS: Dict[str, str] = {
    "N": "kg/ha",
    "P": "kg/ha",
    "K": "kg/ha",
    "temperature": "°C",
    "humidity": "%",
    "ph": "pH",
    "rainfall": "mm",
}

# Physical bounds for soil adjustment counterfactuals
SOIL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "N": (0.0, 150.0),
    "P": (0.0, 150.0),
    "K": (0.0, 210.0),
    "ph": (3.5, 9.5),
}

# Direct agronomic mapping between the 22 Crop_recommendation labels and Indian APY crop_yield.csv
RECOMMENDED_TO_YIELD_CROP: Dict[str, str] = {
    "rice": "Rice",
    "maize": "Maize",
    "chickpea": "Gram",
    "pigeonpeas": "Arhar/Tur",
    "mungbean": "Moong(Green Gram)",
    "blackgram": "Urad",
    "lentil": "Masoor",
    "mothbeans": "Moth",
    "cotton": "Cotton(lint)",
    "jute": "Jute",
    "coconut": "Coconut",
    "banana": "Banana",
}
