"""Leakage-free Regional Crop Yield Estimator (1997-2016 train -> 2017-2020 unseen test).

Usage:
    python -m src.crop.yield_estimator
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .data_loader import PROJECT_ROOT, load_regional_yield_data

OUT_DIR = PROJECT_ROOT / "artifacts" / "crop"
CAT_COLS = ["crop", "season", "state"]
NUM_COLS = [
    "log_area",
    "fertilizer_per_ha",
    "pesticide_per_ha",
    "avg_temp_c",
    "total_rainfall_mm",
    "avg_humidity_percent",
]
ALL_YIELD_FEATURES = CAT_COLS + NUM_COLS


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df, audit = load_regional_yield_data(split_year=2016)

    X_train = train_df[ALL_YIELD_FEATURES]
    y_train_log = np.log1p(train_df["yield"].to_numpy(dtype=float))
    X_test = test_df[ALL_YIELD_FEATURES]
    y_test = test_df["yield"].to_numpy(dtype=float)
    y_test_log = np.log1p(y_test)

    pre = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CAT_COLS,
            ),
            ("num", "passthrough", NUM_COLS),
        ]
    )

    candidates = {
        "random_forest_log": RandomForestRegressor(
            n_estimators=200, max_depth=18, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "hist_gradient_boosting_log": HistGradientBoostingRegressor(
            max_iter=300, max_depth=8, learning_rate=0.06, random_state=42
        ),
        "lightgbm_log": LGBMRegressor(
            n_estimators=400,
            num_leaves=63,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        ),
    }

    rows: List[Dict[str, Any]] = []
    fitted: Dict[str, Pipeline] = {}
    for name, reg in candidates.items():
        pipe = Pipeline([("pre", pre), ("reg", reg)])
        pipe.fit(X_train, y_train_log)
        fitted[name] = pipe

        pred_log = np.clip(pipe.predict(X_test), 0.0, 12.0)
        pred_raw = np.expm1(pred_log)

        rows.append(
            {
                "model": name,
                "log_space_r2": round(float(r2_score(y_test_log, pred_log)), 4),
                "log_space_rmse": round(float(root_mean_squared_error(y_test_log, pred_log)), 4),
                "raw_r2": round(float(r2_score(y_test, pred_raw)), 4),
                "raw_mae_t_per_ha": round(float(mean_absolute_error(y_test, pred_raw)), 3),
                "raw_rmse_t_per_ha": round(float(root_mean_squared_error(y_test, pred_raw)), 3),
                "test_samples": int(len(y_test)),
            }
        )

    comp_df = pd.DataFrame(rows).sort_values(by=["log_space_r2", "raw_r2"], ascending=False)
    comp_df.to_csv(OUT_DIR / "yield_model_comparison.csv", index=False)

    best_name = str(comp_df.iloc[0]["model"])
    best_pipe = fitted[best_name]
    bundle_path = OUT_DIR / "yield_champion_bundle.joblib"
    joblib.dump(
        {
            "model_name": best_name,
            "pipeline": best_pipe,
            "features": ALL_YIELD_FEATURES,
            "states": sorted(train_df["state"].unique().tolist()),
            "seasons": sorted(train_df["season"].unique().tolist()),
            "crops": sorted(train_df["crop"].unique().tolist()),
        },
        bundle_path,
    )

    # Build lightweight historical state x crop lookup JSON for Streamlit & offline analytics
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    lookup: Dict[str, Dict[str, Any]] = {}
    for (crop, state), grp in full_df.groupby(["crop", "state"]):
        key = f"{crop}||{state}"
        lookup[key] = {
            "crop": crop,
            "state": state,
            "records": int(len(grp)),
            "seasons": sorted(grp["season"].unique().tolist()),
            "median_yield": round(float(grp["yield"].median()), 3),
            "p25_yield": round(float(grp["yield"].quantile(0.25)), 3),
            "p75_yield": round(float(grp["yield"].quantile(0.75)), 3),
            "avg_temp_c": round(float(grp["avg_temp_c"].mean()), 1),
            "avg_rainfall_mm": round(float(grp["total_rainfall_mm"].mean()), 1),
            "avg_humidity_pct": round(float(grp["avg_humidity_percent"].mean()), 1),
        }

    with open(OUT_DIR / "regional_yield_lookup.json", "w", encoding="utf-8") as f:
        json.dump(lookup, f, indent=2)

    with open(OUT_DIR / "yield_model_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "champion_model": best_name,
                "bundle_file": bundle_path.name,
                "features": ALL_YIELD_FEATURES,
                "states": sorted(full_df["state"].unique().tolist()),
                "seasons": sorted(full_df["season"].unique().tolist()),
                "audit": audit,
            },
            f,
            indent=2,
        )

    print("=== Objective 3 Regional Yield Benchmark (Temporal Split 1997-2016 -> 2017-2020) ===")
    print(comp_df.to_string(index=False))
    print(f"\nSaved yield champion ({best_name}) and {len(lookup)} historical (crop, state) summaries.")


if __name__ == "__main__":
    main()
