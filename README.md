# AI-Based Smart Agriculture Decision Support System (MTech)

Modular decision-support system covering three core objectives:
1. **Crop Disease Detection** from real-world leaf images using deep learning + Grad-CAM visual explanations (`src/vision/`) — **Done (`82.67%` Test Acc / `99.11%` Top-3)**
2. **Treatment & Prevention Recommendations** from an audited, safety-gated 27-class agricultural knowledge base (`src/treatment/`) — **Done (27/27 classes, weather-risk & uncertainty gating)**
3. **Explainable Crop Recommendation** from soil & weather parameters using SHAP/LIME, soil counterfactuals & leakage-free regional yield analytics (`src/crop/`) — **Done (`99.32%` Clean / `92.77%` @ ±15% Noise, `0.9273` Yield $R^2$)**

## Repository Structure

```text
MTech/
├── .gitignore
├── .streamlit/
│   └── config.toml                     # Agricultural emerald Streamlit theme
├── PROJECT_GUIDE_AND_CHANGES.txt       # Detailed explanation of changes, models, pros/cons & alternatives
├── README.md
├── requirements.txt
├── app/
│   └── streamlit_app.py                # Unified 4-tab Decision Support System (Obj 1 + 2 + 3 + Viva)
├── artifacts/
│   ├── crop/                           # Objective 3 benchmarks, SHAP/LIME plots & yield lookup
│   ├── treatment/                      # Objective 2 KB audit summary
│   └── vision/                         # Trained checkpoints (gitignored) & evaluation metrics
├── data/
│   ├── knowledge_base/                 # Audited 27-class disease treatment JSON KB
│   ├── manifests/                      # Audited leakage-free train/val/test CSV manifests & audit_report.json
│   ├── sample_leaves/                  # 6 held-out PlantDoc test leaves for 1-click demo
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
├── src/
│   ├── crop/                           # Objective 3 recommender, SHAP/LIME, counterfactuals & yield
│   ├── treatment/                      # Objective 2 curated KB, weather-risk & safety-gated advisor
│   └── vision/                         # Objective 1 modular Python package
└── tests/
    ├── test_crop.py                    # Objective 3 recommender, XAI & counterfactual tests
    ├── test_integration.py             # Cross-objective & Streamlit integration tests
    └── test_treatment.py               # Objective 2 safety & schema unit tests
```

## Objective 1 Verified Benchmarks (Leakage-Free PlantDoc Test, `n = 225`)

Audited via exact MD5 + perceptual `dHash` (`28` quarantined in PlantDoc → `1,841 train / 458 val / 225 test`; `486` excluded in PlantWild → `18,056` clean / `6,270` matched-27):

| Run | Backbone | Strategy | Eval | Test Acc | Macro-F1 | Top-3 Acc | ECE |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `resnet18_clean` | ResNet18 | Clean PlantDoc (224px) | TTA | 55.56% | 0.5029 | 78.67% | 0.0814 |
| `effnet_b4_clean` | EfficientNet-B4 | Clean PlantDoc (380px) | TTA | 75.56% | 0.7397 | 95.11% | 0.0745 |
| `convnext_pw_to_plantdoc` | ConvNeXt-Tiny | PlantWild Stage-1 → PlantDoc | 1x | 78.67% | 0.7721 | 96.44% | 0.0483 |
| **`convnext_joint_plantdoc`** | **ConvNeXt-Tiny** | **Stage-1 → Joint-27 + Polish** | **1x / TTA** | **82.67%** | **0.8136** | **98.22% / 99.11%** | **0.0681** |

See [final_model_comparison.csv](artifacts/vision/final_model_comparison.csv), [gradcam_sample_gallery.png](artifacts/vision/gradcam_sample_gallery.png), and [PROJECT_LOG_AND_VIVA_GUIDE.md](docs/PROJECT_LOG_AND_VIVA_GUIDE.md) for full details.

## Local Quickstart (Unified Streamlit DSS on CPU)

1. Create a Python 3.12 virtual environment and install dependencies:
   ```bash
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. *(Optional for live Obj 1 image inference)* Copy your trained `best_model.pth` from Google Drive into `artifacts/vision/convnext_joint_plantdoc/best_model.pth`.
3. Rebuild Objective 2 & 3 artifacts (if needed) and launch the unified 4-tab Streamlit app:
   ```bash
   .\.venv\Scripts\python.exe -m src.treatment.kb_builder
   .\.venv\Scripts\python.exe -m src.crop.train_recommender
   .\.venv\Scripts\python.exe -m src.crop.yield_estimator
   .\.venv\Scripts\streamlit.exe run app/streamlit_app.py
   ```
4. Run all 14 unit & integration tests:
   ```bash
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```

## Objective 1 Quickstart (Google Colab GPU)

1. Audit & extract clean, leakage-free datasets (PlantDoc `2,306 train / 225 test` + PlantWild `18,148` images):
   ```bash
   python -m src.vision.data_audit --root . --out-dir data/manifests --extract-dir /content/data
   ```
2. Run [Objective1_PlantDoc_Upgraded_Pipeline.ipynb](notebooks/Objective1_PlantDoc_Upgraded_Pipeline.ipynb) on Colab GPU (Tesla T4) to benchmark `resnet18`, `efficientnet_b4`, and `convnext_tiny` (with PlantWild Stage-1 pretraining, Joint Fine-Tuning, Temperature Scaling, 4-view TTA, and Grad-CAM).
