"""Leakage-free data loaders and audits for Objective 3 crop & regional yield datasets."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .constants import CROP_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CROP_ZIP = PROJECT_ROOT / "data" / "raw" / "crop" / "archive.zip"
DEFAULT_YIELD_ZIP = PROJECT_ROOT / "data" / "raw" / "crop" / "Crop yield Data with Soil And Weather Dataset.zip"


def load_crop_recommendation_data(
    zip_path: Path = DEFAULT_CROP_ZIP,
    test_size: float = 0.20,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Dict[str, Any]]:
    """Load Crop_recommendation.csv directly from archive.zip with audit stats & stratified split."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_bytes = zf.read("Crop_recommendation.csv")
    df = pd.read_csv(io.BytesIO(raw_bytes))
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    dup_count = int(df.duplicated().sum())
    null_count = int(df.isna().sum().sum())
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    X = df[CROP_FEATURES].astype(float)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # Compute agronomic profiles (median, q10, q90, min, max) strictly on TRAIN split!
    train_df = X_train.copy()
    train_df["label"] = y_train.values
    crop_profiles: Dict[str, Dict[str, Dict[str, float]]] = {}
    for crop_name, grp in train_df.groupby("label"):
        crop_profiles[str(crop_name)] = {}
        for feat in CROP_FEATURES:
            s = grp[feat]
            crop_profiles[str(crop_name)][feat] = {
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "median": round(float(s.median()), 3),
                "q10": round(float(s.quantile(0.10)), 3),
                "q90": round(float(s.quantile(0.90)), 3),
                "min": round(float(s.min()), 3),
                "max": round(float(s.max()), 3),
            }

    audit = {
        "source": str(zip_path.relative_to(PROJECT_ROOT)),
        "raw_rows": int(len(df) + dup_count),
        "clean_rows": int(len(df)),
        "duplicate_rows_removed": dup_count,
        "missing_values": null_count,
        "num_crops": int(y.nunique()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_balance": {"min_per_class": int(y.value_counts().min()), "max_per_class": int(y.value_counts().max())},
        "feature_stds_train": {f: round(float(X_train[f].std()), 4) for f in CROP_FEATURES},
        "crop_profiles_train": crop_profiles,
    }
    return X_train, X_test, y_train, y_test, audit


def load_regional_yield_data(
    zip_path: Path = DEFAULT_YIELD_ZIP,
    split_year: int = 2016,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load leakage-free regional yield dataset joined with state weather (1997-2020).

    Explicit leakage safeguards:
    1. DROPS `production` (since yield = production / area directly leaks the target).
    2. EXCLUDES `state_soil_data.csv` (30 static rows, 1 per state across 24 years -> memorizes state ID).
    3. Uses strict temporal split: train <= split_year (1997-2016), test > split_year (2017-2020).
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        yield_df = pd.read_csv(io.BytesIO(zf.read("crop_yield.csv")))
        weather_df = pd.read_csv(io.BytesIO(zf.read("state_weather_data_1997_2020.csv")))

    yield_df["crop"] = yield_df["crop"].astype(str).str.strip()
    yield_df["season"] = yield_df["season"].astype(str).str.strip()
    yield_df["state"] = yield_df["state"].astype(str).str.strip()
    weather_df["state"] = weather_df["state"].astype(str).str.strip()

    raw_rows = len(yield_df)
    # Remove non-positive area or negative yields
    yield_df = yield_df[(yield_df["area"] > 0) & (yield_df["yield"] >= 0)].copy()

    # Drop target-leaking `production` immediately
    if "production" in yield_df.columns:
        yield_df = yield_df.drop(columns=["production"])

    # Normalize fertilizer & pesticide inputs per hectare to avoid raw farm-size scaling artifacts
    yield_df["fertilizer_per_ha"] = (yield_df["fertilizer"] / yield_df["area"]).clip(lower=0.0, upper=2000.0)
    yield_df["pesticide_per_ha"] = (yield_df["pesticide"] / yield_df["area"]).clip(lower=0.0, upper=100.0)
    yield_df["log_area"] = np.log1p(yield_df["area"])

    merged = yield_df.merge(weather_df, on=["state", "year"], how="inner")

    train_df = merged[merged["year"] <= split_year].reset_index(drop=True)
    test_df = merged[merged["year"] > split_year].reset_index(drop=True)

    audit = {
        "source": str(zip_path.relative_to(PROJECT_ROOT)),
        "raw_yield_rows": int(raw_rows),
        "merged_rows": int(len(merged)),
        "train_years": f"{int(train_df['year'].min())}-{int(train_df['year'].max())}",
        "test_years": f"{int(test_df['year'].min())}-{int(test_df['year'].max())}",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "num_crops": int(merged["crop"].nunique()),
        "num_states": int(merged["state"].nunique()),
        "leakage_guards": [
            "Dropped 'production' column (prevents trivial yield = production / area leakage).",
            "Excluded 30-row static 'state_soil_data.csv' (prevents static state-identity memorization).",
            "Applied strict temporal split (1997-2016 train -> 2017-2020 unseen future test).",
        ],
    }
    return train_df, test_df, audit
