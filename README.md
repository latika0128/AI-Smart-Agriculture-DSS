# AI-Based Smart Agriculture Decision Support System (MTech)

Modular decision-support system covering three core objectives:
1. **Crop Disease Detection** from real-world leaf images using deep learning + Grad-CAM visual explanations (`src/vision/`)
2. **Treatment & Prevention Recommendations** from a curated agricultural knowledge base *(upcoming)*
3. **Explainable Crop Recommendation** from soil & weather parameters using SHAP/LIME *(upcoming)*

## Repository Structure

```text
MTech/
├── .gitignore
├── PROJECT_GUIDE_AND_CHANGES.txt       # Detailed explanation of changes, models, pros/cons & alternatives
├── README.md
├── requirements.txt
├── artifacts/
│   └── vision/                         # Trained checkpoints (gitignored) & evaluation metrics
├── data/
│   ├── manifests/                      # Audited leakage-free train/val/test CSV manifests & audit_report.json
│   └── raw/                            # Raw datasets & zip archives (gitignored)
│       ├── crop/
│       ├── treatment/
│       └── vision/
├── docs/
│   ├── PROJECT_LOG_AND_VIVA_GUIDE.md   # Master work plan, progress tracker, change log & Viva Q&A
│   ├── diagrams/                       # Methodology flowcharts
│   ├── papers/                         # Literature survey PDFs
│   ├── reports/                        # Project report & certificates
│   └── slides/                         # Mid-review presentation deck
├── notebooks/
│   ├── Objective1_PlantDoc_Upgraded_Pipeline.ipynb
│   └── legacy/                         # Original exploratory Colab notebooks
└── src/
    └── vision/                         # Objective 1 modular Python package
```

## Objective 1 Quickstart (Google Colab GPU)

1. Audit & extract clean, leakage-free datasets (PlantDoc `2,306 train / 225 test` + PlantWild `18,148` images):
   ```bash
   python -m src.vision.data_audit --root . --out-dir data/manifests --extract-dir /content/data
   ```
2. Run [Objective1_PlantDoc_Upgraded_Pipeline.ipynb](notebooks/Objective1_PlantDoc_Upgraded_Pipeline.ipynb) on Colab GPU (Tesla T4) to benchmark `resnet18`, `efficientnet_b4`, and `convnext_tiny` (with PlantWild Stage-1 pretraining, Joint Fine-Tuning, Temperature Scaling, 4-view TTA, and Grad-CAM).
