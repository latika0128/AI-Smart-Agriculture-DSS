"""Aggregate Objective 1 model metrics into a unified comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Objective 1 model runs.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/vision"))
    parser.add_argument("--out-csv", type=Path, default=Path("artifacts/vision/final_model_comparison.csv"))
    args = parser.parse_args()

    rows: List[dict] = []
    for run_dir in sorted(args.artifacts_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg_path = run_dir / "model_config.json"
        if not cfg_path.exists():
            continue
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        for tag, fname in [("1x", "test_1x_metrics.json"), ("TTA", "test_tta_metrics.json")]:
            m_path = run_dir / fname
            if not m_path.exists():
                continue
            with open(m_path, "r", encoding="utf-8") as f:
                m = json.load(f)
            rows.append(
                {
                    "run_name": run_dir.name,
                    "arch": cfg.get("arch"),
                    "mode": cfg.get("mode"),
                    "eval_type": tag,
                    "accuracy_pct": round(m["accuracy"] * 100.0, 2),
                    "macro_f1": m["macro_f1"],
                    "weighted_f1": m["weighted_f1"],
                    "top3_accuracy_pct": round(m["top3_accuracy"] * 100.0, 2),
                    "ece": m["ece"],
                    "temperature": round(float(cfg.get("temperature", 1.0)), 4),
                    "num_test_samples": m["num_samples"],
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["accuracy_pct", "macro_f1"], ascending=False)
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False)
        print(df.to_string(index=False))
    else:
        print("No evaluated PlantDoc runs found under", args.artifacts_dir)


if __name__ == "__main__":
    main()
