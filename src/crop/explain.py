"""Dual Explainability (SHAP TreeExplainer + LIME) and quantitative XAI comparison."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

from .constants import CROP_FEATURES, FEATURE_DISPLAY_NAMES, FEATURE_UNITS


def _extract_shap_class_vector(shap_values: Any, class_idx: int) -> np.ndarray:
    """Normalize SHAP output across SHAP versions & tree models to a 1D (n_features,) vector."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[class_idx])
        return arr[0] if arr.ndim == 2 else arr
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        # Shape: (n_samples, n_features, n_classes)
        return arr[0, :, class_idx]
    if arr.ndim == 2:
        # Shape: (n_features, n_classes) or (n_samples, n_features)
        if arr.shape[0] == len(CROP_FEATURES) and arr.shape[1] > len(CROP_FEATURES):
            return arr[:, class_idx]
        return arr[0]
    return arr.reshape(-1)


def _extract_shap_matrix(shap_values: Any) -> np.ndarray:
    """Return mean absolute SHAP importance per feature across all classes & samples: (n_features,)."""
    if isinstance(shap_values, list):
        # list of (n_samples, n_features) arrays per class
        stacked = np.stack([np.abs(np.asarray(sv)) for sv in shap_values], axis=-1)
        return stacked.mean(axis=(0, 2))
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return np.abs(arr).mean(axis=(0, 2))
    return np.abs(arr).mean(axis=0)


class CropExplainer:
    """Provides local/global SHAP and local LIME explanations plus quantitative agreement benchmarks."""

    def __init__(
        self,
        model: Any,
        X_background: pd.DataFrame,
        class_names: List[str],
    ) -> None:
        self.model = model
        self.class_names = list(class_names)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.X_background = X_background[CROP_FEATURES].reset_index(drop=True)

        # Unwrap sklearn Pipeline if present
        self._estimator = model.named_steps["clf"] if hasattr(model, "named_steps") else model
        self.shap_explainer = shap.TreeExplainer(self._estimator)
        self.lime_explainer = LimeTabularExplainer(
            training_data=self.X_background.to_numpy(dtype=float),
            feature_names=CROP_FEATURES,
            class_names=self.class_names,
            mode="classification",
            random_state=42,
        )

    def _predict_proba_np(self, arr: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(arr, columns=CROP_FEATURES)
        return self.model.predict_proba(df)

    def explain_shap(
        self,
        sample: Dict[str, float],
        target_class: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute exact local SHAP attributions for a single soil/weather observation."""
        t0 = time.perf_counter()
        df = pd.DataFrame([[float(sample[f]) for f in CROP_FEATURES]], columns=CROP_FEATURES)
        probs = self.model.predict_proba(df)[0]
        cls_idx = int(np.argmax(probs)) if target_class is None else self.class_to_idx[target_class]
        cls_name = self.class_names[cls_idx]

        raw_sv = self.shap_explainer.shap_values(df)
        vec = _extract_shap_class_vector(raw_sv, cls_idx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        exp_val = self.shap_explainer.expected_value
        if isinstance(exp_val, (list, np.ndarray)):
            base_val = float(np.asarray(exp_val).reshape(-1)[cls_idx])
        else:
            base_val = float(exp_val)

        contributions = []
        for feat, val in zip(CROP_FEATURES, vec):
            contributions.append(
                {
                    "feature": feat,
                    "display_name": FEATURE_DISPLAY_NAMES[feat],
                    "value": round(float(sample[feat]), 2),
                    "unit": FEATURE_UNITS[feat],
                    "shap_value": round(float(val), 5),
                    "abs_importance": round(float(abs(val)), 5),
                    "direction": "Supports crop" if val >= 0 else "Opposes crop",
                }
            )
        contributions.sort(key=lambda x: x["abs_importance"], reverse=True)
        return {
            "method": "SHAP (TreeExplainer)",
            "target_class": cls_name,
            "probability": round(float(probs[cls_idx]), 4),
            "base_value": round(base_val, 5),
            "latency_ms": round(elapsed_ms, 2),
            "contributions": contributions,
        }

    def explain_lime(
        self,
        sample: Dict[str, float],
        target_class: Optional[str] = None,
        num_samples: int = 1000,
    ) -> Dict[str, Any]:
        """Compute local LIME surrogate weights for a single soil/weather observation."""
        t0 = time.perf_counter()
        x_row = np.array([float(sample[f]) for f in CROP_FEATURES], dtype=float)
        probs = self._predict_proba_np(x_row.reshape(1, -1))[0]
        cls_idx = int(np.argmax(probs)) if target_class is None else self.class_to_idx[target_class]
        cls_name = self.class_names[cls_idx]

        exp = self.lime_explainer.explain_instance(
            data_row=x_row,
            predict_fn=self._predict_proba_np,
            labels=(cls_idx,),
            num_features=len(CROP_FEATURES),
            num_samples=num_samples,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Map LIME's feature-index tuples cleanly back to canonical feature names
        raw_map = dict(exp.as_map()[cls_idx])
        rule_lookup: Dict[str, str] = {}
        for rule_str, _ in exp.as_list(label=cls_idx):
            for feat in CROP_FEATURES:
                if feat in rule_str.split():
                    rule_lookup[feat] = rule_str
                    break

        contributions = []
        for idx, feat in enumerate(CROP_FEATURES):
            w = float(raw_map.get(idx, 0.0))
            contributions.append(
                {
                    "feature": feat,
                    "display_name": FEATURE_DISPLAY_NAMES[feat],
                    "value": round(float(sample[feat]), 2),
                    "unit": FEATURE_UNITS[feat],
                    "lime_weight": round(w, 5),
                    "abs_importance": round(abs(w), 5),
                    "rule": rule_lookup.get(feat, f"{feat} = {sample[feat]:.2f}"),
                    "direction": "Supports crop" if w >= 0 else "Opposes crop",
                }
            )
        contributions.sort(key=lambda x: x["abs_importance"], reverse=True)
        return {
            "method": "LIME (Tabular)",
            "target_class": cls_name,
            "probability": round(float(probs[cls_idx]), 4),
            "latency_ms": round(elapsed_ms, 2),
            "contributions": contributions,
        }

    def save_global_shap_plot(self, X_eval: pd.DataFrame, out_path: Path) -> Dict[str, float]:
        """Compute and save global mean |SHAP| feature importance bar plot."""
        raw_sv = self.shap_explainer.shap_values(X_eval[CROP_FEATURES])
        mean_abs = _extract_shap_matrix(raw_sv)
        order = np.argsort(mean_abs)
        labels = [FEATURE_DISPLAY_NAMES[CROP_FEATURES[i]] for i in order]
        vals = mean_abs[order]

        fig, ax = plt.subplots(figsize=(8, 4.8))
        colors = plt.cm.viridis(np.linspace(0.25, 0.85, len(vals)))
        bars = ax.barh(labels, vals, color=colors)
        ax.set_xlabel("Mean |SHAP value| (average impact on crop prediction across 22 classes)")
        ax.set_title("Objective 3 Global Feature Importance (SHAP TreeExplainer)")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, v in zip(bars, vals):
            ax.text(v + vals.max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
        ax.set_xlim(0, vals.max() * 1.15)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)

        return {CROP_FEATURES[i]: round(float(mean_abs[i]), 5) for i in reversed(order)}

    def save_local_comparison_plot(
        self, sample: Dict[str, float], out_path: Path, target_class: Optional[str] = None
    ) -> Dict[str, Any]:
        """Render side-by-side SHAP vs LIME local attribution bars for thesis & Streamlit."""
        shap_res = self.explain_shap(sample, target_class=target_class)
        lime_res = self.explain_lime(sample, target_class=shap_res["target_class"])

        shap_map = {c["feature"]: c["shap_value"] for c in shap_res["contributions"]}
        lime_map = {c["feature"]: c["lime_weight"] for c in lime_res["contributions"]}
        ordered_feats = [c["feature"] for c in reversed(shap_res["contributions"])]
        y_labels = [f"{FEATURE_DISPLAY_NAMES[f]}\n({sample[f]:.1f} {FEATURE_UNITS[f]})" for f in ordered_feats]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), sharey=True)
        s_vals = [shap_map[f] for f in ordered_feats]
        l_vals = [lime_map[f] for f in ordered_feats]

        axes[0].barh(y_labels, s_vals, color=["#2e7d32" if v >= 0 else "#c62828" for v in s_vals])
        axes[0].axvline(0, color="black", linewidth=0.8)
        axes[0].set_title(f"SHAP ({shap_res['latency_ms']:.1f} ms)")
        axes[0].set_xlabel("SHAP contribution")
        axes[0].grid(axis="x", linestyle="--", alpha=0.4)

        axes[1].barh(y_labels, l_vals, color=["#1565c0" if v >= 0 else "#d84315" for v in l_vals])
        axes[1].axvline(0, color="black", linewidth=0.8)
        axes[1].set_title(f"LIME ({lime_res['latency_ms']:.1f} ms)")
        axes[1].set_xlabel("LIME local weight")
        axes[1].grid(axis="x", linestyle="--", alpha=0.4)

        fig.suptitle(
            f"Local Explanation Comparison — Predicted: {shap_res['target_class'].title()} "
            f"({shap_res['probability']*100:.1f}%)",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return {"shap": shap_res, "lime": lime_res}

    def benchmark_shap_vs_lime(
        self, X_test: pd.DataFrame, n_samples: int = 44, out_json: Optional[Path] = None
    ) -> Dict[str, Any]:
        """Quantify SHAP vs. LIME agreement (Top-3 overlap, Spearman rho) and latency."""
        subset = X_test[CROP_FEATURES].iloc[: min(n_samples, len(X_test))]
        top1_matches = 0
        top3_overlaps = []
        spearman_rhos = []
        shap_times = []
        lime_times = []

        for _, row in subset.iterrows():
            sample = {f: float(row[f]) for f in CROP_FEATURES}
            s_res = self.explain_shap(sample)
            l_res = self.explain_lime(sample, target_class=s_res["target_class"], num_samples=800)

            shap_times.append(s_res["latency_ms"])
            lime_times.append(l_res["latency_ms"])

            s_rank = [c["feature"] for c in s_res["contributions"]]
            l_rank = [c["feature"] for c in l_res["contributions"]]
            if s_rank[0] == l_rank[0]:
                top1_matches += 1
            top3_overlaps.append(len(set(s_rank[:3]) & set(l_rank[:3])) / 3.0)

            s_abs = [next(c["abs_importance"] for c in s_res["contributions"] if c["feature"] == f) for f in CROP_FEATURES]
            l_abs = [next(c["abs_importance"] for c in l_res["contributions"] if c["feature"] == f) for f in CROP_FEATURES]
            rho, _ = spearmanr(s_abs, l_abs)
            if not np.isnan(rho):
                spearman_rhos.append(float(rho))

        summary = {
            "num_eval_samples": int(len(subset)),
            "top1_feature_agreement_pct": round(100.0 * top1_matches / max(len(subset), 1), 2),
            "mean_top3_feature_overlap_pct": round(100.0 * float(np.mean(top3_overlaps)), 2),
            "mean_spearman_rank_corr": round(float(np.mean(spearman_rhos)), 4),
            "mean_shap_latency_ms": round(float(np.mean(shap_times)), 2),
            "mean_lime_latency_ms": round(float(np.mean(lime_times)), 2),
            "shap_speedup_factor": round(float(np.mean(lime_times) / max(np.mean(shap_times), 1e-3)), 1),
        }
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
        return summary
