"""Benchmark 5 crop classifiers with 5-fold CV, sensor-noise stress tests, and SHAP/LIME XAI.

Usage:
    python -m src.crop.train_recommender
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .constants import CROP_FEATURES
from .data_loader import PROJECT_ROOT, load_crop_recommendation_data
from .explain import CropExplainer

OUT_DIR = PROJECT_ROOT / "artifacts" / "crop"
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.15]


def _build_models(seed: int = 42) -> Dict[str, Any]:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=2, random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=1, random_state=seed, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        ),
    }


def _evaluate_noise_robustness(
    model: Any,
    X_test: pd.DataFrame,
    y_test_enc: np.ndarray,
    feature_stds: np.ndarray,
    noise_level: float,
    n_repeats: int = 5,
    base_seed: int = 100,
) -> Dict[str, float]:
    """Simulate soil/weather sensor jitter: X_noisy = X + N(0, noise_level * feature_std)."""
    if noise_level == 0.0:
        preds = model.predict(X_test)
        return {
            "acc_mean": float(accuracy_score(y_test_enc, preds)),
            "f1_mean": float(f1_score(y_test_enc, preds, average="macro")),
        }
    accs, f1s = [], []
    base_vals = X_test[CROP_FEATURES].to_numpy(dtype=float)
    for r in range(n_repeats):
        rng = np.random.default_rng(base_seed + r)
        jitter = rng.normal(loc=0.0, scale=noise_level * feature_stds, size=base_vals.shape)
        noisy_df = pd.DataFrame(base_vals + jitter, columns=CROP_FEATURES)
        preds = model.predict(noisy_df)
        accs.append(accuracy_score(y_test_enc, preds))
        f1s.append(f1_score(y_test_enc, preds, average="macro"))
    return {"acc_mean": float(np.mean(accs)), "f1_mean": float(np.mean(f1s))}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, audit = load_crop_recommendation_data(test_size=0.20, seed=42)

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)
    class_names = list(le.classes_)
    feature_stds = X_train[CROP_FEATURES].std().to_numpy(dtype=float)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = _build_models(seed=42)

    comparison_rows: List[Dict[str, Any]] = []
    noise_rows: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}

    for name, model in models.items():
        cv_out = cross_validate(
            model,
            X_train,
            y_train_enc,
            cv=cv,
            scoring={"acc": "accuracy", "f1": "f1_macro"},
            n_jobs=1,
        )
        model.fit(X_train, y_train_enc)
        fitted_models[name] = model

        probs = model.predict_proba(X_test)
        preds = np.argmax(probs, axis=1)
        top3 = np.argsort(probs, axis=1)[:, -3:]
        top3_acc = float(np.mean([y_test_enc[i] in top3[i] for i in range(len(y_test_enc))]))

        noise_metrics: Dict[float, Dict[str, float]] = {}
        for nl in NOISE_LEVELS:
            nm = _evaluate_noise_robustness(model, X_test, y_test_enc, feature_stds, noise_level=nl)
            noise_metrics[nl] = nm
            noise_rows.append(
                {
                    "model": name,
                    "noise_std_fraction": nl,
                    "accuracy_pct": round(nm["acc_mean"] * 100.0, 2),
                    "macro_f1": round(nm["f1_mean"], 4),
                }
            )

        clean_acc = float(accuracy_score(y_test_enc, preds))
        clean_f1 = float(f1_score(y_test_enc, preds, average="macro"))
        robust_10 = noise_metrics[0.10]["acc_mean"]
        robust_15 = noise_metrics[0.15]["acc_mean"]
        # Composite score balances clean generalization and sensor-noise resilience
        selection_score = 0.50 * clean_f1 + 0.30 * robust_10 + 0.20 * robust_15

        comparison_rows.append(
            {
                "model": name,
                "cv_accuracy_pct": round(float(np.mean(cv_out["test_acc"])) * 100.0, 2),
                "cv_macro_f1": round(float(np.mean(cv_out["test_f1"])), 4),
                "test_accuracy_pct": round(clean_acc * 100.0, 2),
                "test_macro_f1": round(clean_f1, 4),
                "test_top3_pct": round(top3_acc * 100.0, 2),
                "test_log_loss": round(float(log_loss(y_test_enc, probs)), 4),
                "noise_5pct_acc": round(noise_metrics[0.05]["acc_mean"] * 100.0, 2),
                "noise_10pct_acc": round(robust_10 * 100.0, 2),
                "noise_15pct_acc": round(robust_15 * 100.0, 2),
                "selection_score": round(selection_score, 4),
            }
        )

    comp_df = pd.DataFrame(comparison_rows).sort_values(
        by=["selection_score", "test_macro_f1"], ascending=False
    )
    comp_df.to_csv(OUT_DIR / "crop_model_comparison.csv", index=False)

    noise_df = pd.DataFrame(noise_rows)
    noise_df.to_csv(OUT_DIR / "noise_robustness_comparison.csv", index=False)

    # Plot sensor-noise robustness curve across all 5 models
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for name in models.keys():
        sub = noise_df[noise_df["model"] == name]
        ax.plot(
            sub["noise_std_fraction"] * 100.0,
            sub["accuracy_pct"],
            marker="o",
            linewidth=2.2,
            label=name,
        )
    ax.set_xlabel("Simulated Soil/Weather Sensor Noise (% of Feature Std Dev)")
    ax.set_ylabel("Held-Out Test Accuracy (%)")
    ax.set_title("Objective 3 Classifier Sensor-Noise Robustness Stress Test")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "noise_robustness_curve.png", dpi=180)
    plt.close(fig)

    # Select champion tree ensemble (must support TreeExplainer SHAP cleanly)
    tree_candidates = comp_df[comp_df["model"].isin(["random_forest", "xgboost", "lightgbm"])]
    champion_name = str(tree_candidates.iloc[0]["model"])
    champion_model = fitted_models[champion_name]

    # Save champion classification report & confusion matrix
    champ_preds = champion_model.predict(X_test)
    report_dict = classification_report(
        y_test_enc, champ_preds, target_names=class_names, output_dict=True, zero_division=0
    )
    pd.DataFrame(report_dict).T.to_csv(OUT_DIR / "champion_classification_report.csv")

    cm = confusion_matrix(y_test_enc, champ_preds)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Crop",
        xlabel="Predicted Crop",
        title=f"Champion ({champion_name}) Confusion Matrix (Acc={accuracy_score(y_test_enc, champ_preds)*100:.2f}%)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "champion_confusion_matrix.png", dpi=180)
    plt.close(fig)

    # Save champion joblib artifact (gitignored binary, regenerated in <5s anytime)
    bundle_path = OUT_DIR / "crop_champion_bundle.joblib"
    joblib.dump(
        {
            "model_name": champion_name,
            "model": champion_model,
            "class_names": class_names,
            "X_background": X_train.reset_index(drop=True),
        },
        bundle_path,
    )

    # Run SHAP global + local plot + quantitative SHAP vs. LIME benchmark
    explainer = CropExplainer(champion_model, X_train, class_names)
    global_importance = explainer.save_global_shap_plot(X_test, OUT_DIR / "shap_global_importance.png")

    sample_row = {f: float(X_test.iloc[0][f]) for f in CROP_FEATURES}
    explainer.save_local_comparison_plot(sample_row, OUT_DIR / "shap_vs_lime_local_sample.png")
    xai_bench = explainer.benchmark_shap_vs_lime(
        X_test, n_samples=44, out_json=OUT_DIR / "xai_shap_vs_lime_comparison.json"
    )

    config_out = {
        "champion_model": champion_name,
        "features": CROP_FEATURES,
        "class_names": class_names,
        "bundle_file": bundle_path.name,
        "global_shap_importance": global_importance,
        "xai_shap_vs_lime": xai_bench,
        "dataset_audit": audit,
    }
    with open(OUT_DIR / "crop_model_config.json", "w", encoding="utf-8") as f:
        json.dump(config_out, f, indent=2)

    print("=== Objective 3 Crop Classifier Benchmark ===")
    print(comp_df.to_string(index=False))
    print(f"\nChampion Selected: {champion_name}")
    print("Global SHAP Importance:", global_importance)
    print("SHAP vs LIME Benchmark:", xai_bench)


if __name__ == "__main__":
    main()
