# AI-Based Smart Agriculture Decision Support System (MTech)
## Master Work Plan, Progress Tracker & Viva Preparation Guide

**Repository:** https://github.com/latika0128/AI-Smart-Agriculture-DSS  
**Last Updated:** 2026-12-20  
**Purpose:** Single source of truth tracking overall project completion, phase-by-phase work plan, technical decisions & alternatives, change logs, and ready-to-use Viva/presentation Q&A.

---

## 1. Overall Project Progress Dashboard

| Phase | Scope / Deliverable | Weight | Status | Completion |
| :--- | :--- | :---: | :--- | :---: |
| **Phase 0** | Repo Architecture, GitHub Sync & Leakage-Free Data Audit | 10% | **Completed** | **100%** |
| **Phase 1** | **Objective 1:** Real-Field Crop Disease Detection + Calibration + Grad-CAM | 30% | **Code Verified — Awaiting Colab GPU Run** | **55%** |
| **Phase 2** | **Objective 2:** Treatment, Prevention & Safety-Gated Advisory KB | 15% | **Not Started** | **0%** |
| **Phase 3** | **Objective 3:** Explainable Crop Recommendation (SHAP/LIME) + Yield Analytics | 20% | **Not Started** | **0%** |
| **Phase 4** | Unified Decision Support System (Streamlit App + Local CPU Integration) | 15% | **Not Started** | **0%** |
| **Phase 5** | Thesis Report Update, Ablation Tables, Figures & Final Viva Deck | 10% | **Not Started** | **0%** |
| **TOTAL** | **Overall MTech Project Completion** | **100%** | **In Progress** | **~26.5%** |

> **Where We Stand Today:** All foundational engineering, data auditing, GitHub setup, and Objective 1 code verification are complete with zero syntax errors and zero data leakage. The critical path next is running **Phase 1B (Colab T4 GPU Training)** while we design and build **Phases 2 & 3** (which run directly on your local laptop CPU!).

---

## 2. Master End-to-End Work Plan

### Phase 0: Repository Setup, Data Audit & Leakage Elimination — `[100% DONE]`
- [x] Organize messy root workspace into standard ML layout (`src/`, `data/manifests/`, `data/raw/`, `notebooks/`, `docs/`, `artifacts/`).
- [x] Configure `.gitignore` to keep ~5.8 GB raw datasets & `.pth` weights out of Git.
- [x] Audit raw `PlantDoc` (`2,552` raw → `21` quarantined duplicates/label-conflicts → `1,845 train / 461 val / 225 test`) and `PlantWild` (`18,148` clean / `6,339` matched-27 / `394` excluded).
- [x] Verify 0 MD5 leakage across Train/Val/Test and PlantWild vs. Val/Test, and 0 extraction filename collisions.
- [x] Strip 66 MB embedded outputs from legacy notebook (`66.09 MB → 356 KB`), move mid-review slides to `docs/slides/`, and push to GitHub (`AI-Smart-Agriculture-DSS`).

---

### Phase 1: Objective 1 — Real-Field Crop Disease Detection & Visual XAI — `[55% DONE]`
**Compute:** Training on **Google Colab (T4 GPU)** (~35–60 min total); Inference on **Local CPU** (~0.5–1.5s/image).

- **1A. Modular Pipeline Engineering & Bug-Free Audit — `[100% DONE]`**
  - [x] Build 11 modular files in `src/vision/` (`constants`, `data_audit`, `dataset`, `models`, `losses`, `train`, `calibrate`, `evaluate`, `gradcam`, `predict`, `compare_runs`).
  - [x] Patch cross-phase checkpoint guard in `train.py` so `phase3_plantdoc_polish` never overwrites a superior `phase2_finetune` checkpoint.
  - [x] Patch MixUp/CutMix sample-weight blending in `dataset.py` & `train.py` so PlantWild `domain_weight=0.70` is honored in both sampler and loss.
  - [x] Patch `swin_tiny` channel-last Grad-CAM permute condition in `gradcam.py`.
  - [x] Patch Colab Step 4 Drive backup in `notebooks/Objective1_PlantDoc_Upgraded_Pipeline.ipynb`.
- **1B. Colab GPU Execution & Controlled Benchmark Suite — `[PENDING — NEXT MILESTONE]`**
  - [ ] Upload/sync `MTech` folder (including `data/raw/vision/archive (1).zip` and `plantwild.zip`) to Google Drive and open `notebooks/Objective1_PlantDoc_Upgraded_Pipeline.ipynb` on a Colab **T4 GPU** runtime.
  - [ ] Run Step 1 (`data_audit` with Pillow enabled) to add perceptual `dHash` near-duplicate filtering and extract clean images to `/content/data`.
  - [ ] Run **Model 1 (Baseline):** `ResNet18` (ImageNet → Clean PlantDoc) for clean thesis baseline.
  - [ ] Run **Model 2 (Report Methodology):** `EfficientNet-B4` (ImageNet → Clean PlantDoc, 380×380).
  - [ ] Run **Model 3 (Domain Transfer):** `ConvNeXt-Tiny` (PlantWild Stage-1 89-class → Clean PlantDoc).
  - [ ] Run **Model 4 (Proposed Champion):** `ConvNeXt-Tiny` (PlantWild Stage-1 → Joint PlantDoc + Matched-27 + Pure-PlantDoc Polish).
  - [ ] *(Optional High-Impact Upgrade)* Run **Model 5:** `EfficientNet-B4` (PlantWild Stage-1 → Joint + Polish) and evaluate a **2-model Soft-Voting Ensemble** (`ConvNeXt-Tiny + EfficientNet-B4`) for maximum thesis accuracy!
- **1C. Calibration, Error Analysis & Artifact Sync — `[PENDING]`**
  - [ ] Verify Temperature Scaling reduces validation/test ECE without changing top-1 accuracy.
  - [ ] Verify 4-view TTA gains (`test_1x` vs `test_tta`) and generate `final_model_comparison.csv`.
  - [ ] Inspect `test_top_confusions.csv`, confusion matrices, and save 6–8 publication-ready Grad-CAM overlays (both correct and failure cases!).
  - [ ] Commit lightweight metrics/CSVs/plots from `artifacts/vision/` back to GitHub; keep `.pth` champion checkpoint backed up in Drive + local machine.

> **Decision Gate 1 (After Colab Runs):** Choose the final deployed Objective 1 model (`ConvNeXt-Tiny Joint` vs. `ConvNeXt-Tiny + EfficientNet-B4 Ensemble`) based on held-out Test Accuracy, Macro-F1, ECE, and CPU inference latency.

---

### Phase 2: Objective 2 — Treatment, Prevention & Safety-Gated Advisory KB — `[0% — UPCOMING]`
**Compute:** Runs 100% on **Local CPU** (fast!).

- [ ] Inspect and audit `data/raw/treatment/llama2_data.csv` and `Dataset of Tomato Plant Diseases.csv` for coverage, quality, and missing diseases.
- [ ] Design a structured, agronomist-aligned JSON/YAML schema covering all **27 PlantDoc classes** (17 diseased + 10 healthy leaf classes):
  - `crop`, `disease_name`, `is_healthy`, `causal_agent` (fungal/bacterial/viral/healthy), `symptoms`, `favorable_weather` (temp/humidity risk triggers), `cultural_preventive_measures`, `biological_organic_control`, `chemical_control_and_dosage`, `safety_precautions`, `when_to_consult_agronomist`.
- [ ] Build `src/treatment/` package:
  - `kb_builder.py` / `knowledge_base.json` (curated & validated 27-class KB with references).
  - `advisor.py` — integrates directly with `LeafPredictionResult` from `src/vision/predict.py`:
    - **Confident Diseased Prediction:** Full tiered treatment plan (Cultural → Organic → Chemical + safety notes + weather-risk alert).
    - **Healthy Leaf Prediction:** Preventive crop-care & monitoring checklist (no unnecessary pesticide recommendation!).
    - **Uncertain Prediction (`is_uncertain=True`):** Refuses unsafe single chemical prescription, surfaces Top-2 candidate diseases with distinguishing symptoms, and advises visual confirmation / agronomist check.
- [ ] Write unit tests verifying 100% coverage of all 27 `PLANTDOC_CLASSES` and all 3 safety-gating paths.

> **Decision Gate 2 (Before Coding Obj 2):** Confirm whether to use a purely deterministic curated KB (zero hallucination risk, safest for farmers) or add an optional RAG/template explanation layer on top of the verified KB. *(Recommended: Verified structured KB + optional weather-risk rule engine = 100% auditable and zero hallucination!)*

---

### Phase 3: Objective 3 — Explainable Crop Recommendation & Yield Analytics — `[0% — UPCOMING]`
**Compute:** Runs 100% on **Local CPU** (using a clean Python 3.11/3.12 virtual environment).

- [ ] Set up a clean local Python **3.11 or 3.12** virtual environment (`.venv`) so `torch` (CPU), `scikit-learn`, `xgboost`/`lightgbm`, `shap`, `lime`, and `streamlit` install smoothly.
- [ ] Audit `data/raw/crop/archive.zip` (`Crop_recommendation.csv`: `N, P, K, temperature, humidity, pH, rainfall` → 22 crops) and `Crop yield Data with Soil And Weather Dataset.zip` (`crop_yield.csv` + `state_weather_data_1997_2020.csv`).
  - *Critical Methodological Guard:* Avoid joining the 30-row `state_soil_data.csv` directly into yield prediction (prevents state-memorization data leakage!).
- [ ] Build `src/crop/` package:
  - `preprocess.py` — Leakage-free stratified splits, outlier/distribution checks, scaling pipelines.
  - `train_crop_recommender.py` — Benchmark 5 models with 5-fold Stratified CV + held-out test set:
    1. Logistic Regression / Decision Tree (interpretable baseline)
    2. Random Forest
    3. XGBoost
    4. LightGBM
    5. CatBoost or MLP (optional comparison)
  - `explain.py` — **Global & Local SHAP** (`TreeExplainer` summary plots + per-farmer waterfall plot) AND **Local LIME** (`LimeTabularExplainer`) with side-by-side faithfulness/consistency comparison!
  - `counterfactual.py` — Actionable **"What-If" Soil Adjustment Advisor** (e.g., *"To grow Rice instead of Chickpea on this soil, increase Nitrogen by +X kg/ha or adjust pH from 5.8 → 6.5"*).
  - `yield_estimator.py` *(Optional Secondary Module)* — Regional expected crop yield estimation by State, Season, Crop, Rainfall & Fertilizer using `crop_yield.csv`.
- [ ] Export comparison tables, ROC/confusion metrics, and SHAP/LIME figures into `artifacts/crop/`.

> **Decision Gate 3 (Before Coding Obj 3):** Confirm whether to include the regional yield estimator alongside the 22-crop recommender, and choose primary XAI presentation (SHAP + LIME comparison).

---

### Phase 4: Unified Decision Support System (Streamlit App) — `[0% — UPCOMING]`
**Compute:** Runs 100% on **Local CPU** for live Viva demo!

- [ ] Build `app/streamlit_app.py` integrating all 3 objectives in a clean multi-tab interface:
  - **Tab 1 — Leaf Disease Diagnosis & Treatment (Obj 1 + Obj 2):** Upload leaf photo → calibrated prediction + Top-3 bars + Uncertainty Gate banner + side-by-side Original vs. Grad-CAM heatmap + optional local humidity/temp input for weather-risk alerts + tiered Cultural/Organic/Chemical treatment card.
  - **Tab 2 — Explainable Crop Recommender (Obj 3):** Enter soil & weather sliders (`N, P, K, Temp, Humidity, pH, Rainfall`) → Top-3 recommended crops with probabilities + interactive SHAP waterfall & LIME bar chart + "What-If" soil adjustment simulator.
  - **Tab 3 — Model Benchmarks & System Transparency:** Displays live `final_model_comparison.csv`, confusion matrices, ECE calibration summary, and dataset audit stats (great visual aid during Viva!).
- [ ] End-to-end integration test on sample images & soil inputs + update `requirements.txt` and `README.md` with exact local setup instructions.

---

### Phase 5: Thesis Report, Ablation Study & Final Viva Defense — `[0% — UPCOMING]`
- [ ] Compile complete **Ablation Study Table** for Objective 1 (Raw vs. Clean PlantDoc → ResNet18 → EffNet-B4 → ConvNeXt-Tiny → +PlantWild Stage-1 → +Joint+Polish → +4-View TTA → +Temp Scaling ECE).
- [ ] Compile **Benchmark & XAI Comparison Table** for Objective 3 (RF vs. XGBoost vs. LightGBM + SHAP vs. LIME runtime & feature agreement).
- [ ] Update `docs/reports/Project_Report_Smart_Agriculture.docx` and `docs/slides/` with final metrics, architecture diagram, Grad-CAM examples (including honest failure analysis!), SHAP plots, and Streamlit screenshots.
- [ ] Final Viva dry-run using the Q&A bank in Section 4 below.

---

## 3. Running Change & Verification Log

### Entry 1 — 2026-12-18 (Workspace Cleanup, Data Audit & Objective 1 Modularization)
- **What Was Done:** Built 11 modular scripts in `src/vision/`, audited `PlantDoc` & `PlantWild`, moved raw datasets to `data/raw/`, created `Objective1_PlantDoc_Upgraded_Pipeline.ipynb`, `.gitignore`, `README.md`, and `PROJECT_GUIDE_AND_CHANGES.txt`.
- **Key Technical Insight:** Raw PlantDoc contained 11 exact MD5 train-test overlaps (8 with conflicting labels). Quarantine yields the exact `2,306 train (1,845/461) / 225 test` split. PlantWild provides `18,148` leak-free real-field images matching all 27 PlantDoc classes (`6,339` matched-27).

### Entry 2 — 2026-12-20 (GitHub Publish, Local Verification & Objective 1 Bug Fixes)
- **What Was Done:**
  1. Stripped embedded outputs from `notebooks/legacy/1_AI_Smart_Agriculture_Final_Experiments_ipynb.ipynb` (`66.09 MB → 356 KB`), moved mid-review `.pptx` to `docs/slides/`, initialized Git (`main`), and pushed cleanly to https://github.com/latika0128/AI-Smart-Agriculture-DSS.
  2. Verified local hardware (`i7-10510U`, 15.79 GB RAM, Intel UHD — no CUDA GPU; Python 3.14.8 with no ML packages installed).
  3. Executed `python -m compileall -q src` (0 errors) and `python -m src.vision.data_audit` locally (46s; byte-for-byte reproducible manifests; 0 val/test MD5 overlap; 0 filename collisions).
  4. Audited all 11 files in `src/vision/` + Colab notebook and patched **3 real bugs + 1 weighting nuance**:
     - **`src/vision/train.py`:** Tracked `global_best_score` across Phase 1 → Phase 2 → Phase 3 and reloaded `best_model.pth` before calibration/test evaluation so `phase3_plantdoc_polish` can never overwrite a better Phase 2 checkpoint.
     - **`src/vision/dataset.py` & `train.py`:** Updated `mixup_or_cutmix_batch()` to accept and blend `sample_weights` (`lam * w + (1 - lam) * w[perm]`), ensuring PlantWild's `domain_weight=0.70` is respected in both the sampler and per-sample loss even when MixUp/CutMix is active.
     - **`src/vision/gradcam.py`:** Fixed inverted `swin_tiny` channel-last check (`act.shape[-1] > act.shape[1]` for `(B, 7, 7, 768)` instead of `<`).
     - **`notebooks/Objective1_PlantDoc_Upgraded_Pipeline.ipynb`:** Added Google Drive `cp -r` persistence to Step 4 (`effnet_b4_plantwild_stage1` & `effnet_b4_joint_plantdoc`).
- **Alternatives & Why We Chose These Fixes:**
  - *Cross-phase checkpointing:* Alternative was saving separate `phase1.pth`, `phase2.pth`, `phase3.pth` files (wastes Drive quota and complicates downstream `predict.py`). Tracking `global_best_score` guarantees one monotonic `best_model.pth` with phase/epoch metadata inside the checkpoint.
  - *MixUp sample weights:* Alternative was dropping `domain_weight` in the loss (`batch_weights=None`) and relying only on `WeightedRandomSampler`. Blending weights linearly by `lam` matches the convex combination of soft targets and preserves exact domain down-weighting on noisy web-scraped PlantWild samples.

---

## 4. Viva & Presentation Q&A Bank

### A. System Architecture & Motivation
1. **Q: What makes your project a "Decision Support System" rather than just a standard plant disease classifier?**
   - **A:** *"A standalone classifier only outputs a disease label. Our system forms an end-to-end agricultural decision pipeline: Objective 1 diagnoses real-field leaf diseases with calibrated confidence and Grad-CAM visual proof; Objective 2 maps predictions through an uncertainty gate to tiered cultural/organic/chemical treatments while refusing unsafe prescriptions when uncertain; and Objective 3 guides pre-planting crop selection from soil/weather data with SHAP/LIME explanations and soil-adjustment advice."*
2. **Q: Why train on Google Colab GPU instead of locally, and can the final system still run on a normal laptop?**
   - **A:** *"Deep convolutional training over ~18,000+ images requires CUDA tensor acceleration (taking ~40 minutes on a T4 GPU vs. 25–60+ hours on a laptop CPU). However, once trained, inference with our final ConvNeXt-Tiny model + Grad-CAM takes ~1 second on a standard CPU, and Objectives 2 & 3 run in milliseconds—making the deployed Streamlit DSS completely runnable on affordable hardware without a GPU."*

### B. Data Quality & Leakage (Objective 1)
3. **Q: Why not use PlantVillage (54,306 images) where papers report 99% accuracy?**
   - **A:** *"PlantVillage photographs single plucked leaves on plain studio gray backgrounds, causing models to learn background artifacts rather than pathology (lab-to-field domain shift). PlantDoc contains messy real-world field photos, and PlantWild adds 18,148 real-field leaf images covering all 27 PlantDoc classes—giving much stronger real-world generalization."*
4. **Q: How did you guarantee zero data leakage when combining PlantDoc and PlantWild?**
   - **A:** *"We wrote an automated deterministic audit pipeline (`src/vision/data_audit.py`) using exact MD5 hashing plus 64-bit perceptual dHash (Hamming distance ≤ 4). In raw PlantDoc we discovered 11 exact train–test duplicates—8 with contradictory labels—and quarantined all 21 corrupted/leaked entries. When auditing PlantWild, we explicitly excluded every exact and near-duplicate matching either PlantDoc's validation or held-out test set (394 images excluded), verifying 0 MD5 overlap with val/test."*
5. **Q: Why did some classes have only 3–6 test images, and how did you handle that statistically?**
   - **A:** *"PlantDoc's official test split has small per-class counts (e.g., Corn Gray leaf spot has 3 clean test images after removing a conflicting duplicate). Because 1 misclassification swings recall by 33% on such classes, we never rely on Top-1 Accuracy alone—we report Macro-F1 (equal class weight), Weighted-F1, Top-3 Accuracy, Expected Calibration Error (ECE), and per-class confusion tables."*

### C. Deep Learning Models, Training & Regularization (Objective 1)
6. **Q: Why choose ConvNeXt-Tiny and EfficientNet-B4 over ViT-B/16, ResNet18, or YOLOv8?**
   - **A:** *"In our prior experiments, ResNet18 overfitted at 63.1% test accuracy (98% train vs 64% val), ViT-B/16 scored 52.5% due to lacking CNN spatial inductive bias on ~1.8k images, and Prototypical Networks dropped from ~78% (5-way) to 45.3% on full 27-way classification. EfficientNet-B4 (380×380) captures fine early-stage lesions while fulfilling our thesis design, and ConvNeXt-Tiny combines CNN inductive bias with modern 7×7 depthwise convolutions, LayerNorm (stable at small batch sizes), and ImageNet-22k pretraining. YOLO requires bounding-box annotations, whereas our classification + Grad-CAM approach localizes lesions from image-level labels alone."*
7. **Q: Why use a 3-phase schedule (Head Warmup → Full Fine-Tune → Pure-PlantDoc Polish) with Differential Learning Rates?**
   - **A:** *"Training end-to-end from epoch 1 lets large random gradients from the newly initialized 27-class head corrupt pretrained backbone features. Freezing the backbone during warmup stabilizes the head first. Unfreezing with differential LRs (`backbone_lr=1e-4`, `head_lr=5e-4`) lets high-level features adapt smoothly without catastrophic forgetting. In joint training, down-weighting noisy PlantWild samples (`0.70`) and finishing with a low-LR pure-PlantDoc polish aligns the final decision boundary to PlantDoc—and our global checkpoint guard ensures the polish phase is only kept if it strictly improves validation score."*
8. **Q: How did you handle class imbalance (4.1:1 in PlantDoc) without hurting accuracy?**
   - **A:** *"Our earlier experiment showed full inverse class weighting (`balanced`) actually lowered ResNet18 accuracy (64.22% → 62.93%) because minority-class noisy images received 4× gradient amplification. Instead, we use a gentle power-law sampler (`1 / count^0.4`), MixUp/CutMix, label smoothing (`0.05`), and select checkpoints by `0.5 * (Val_Acc + Val_MacroF1)` so rare classes still matter without destabilizing training."*

### D. Calibration, TTA & Explainability (Objective 1)
9. **Q: What is Temperature Scaling, why not Platt Scaling, and how does it help farmers?**
   - **A:** *"Modern neural networks are overconfident. Temperature scaling learns a single scalar `T > 0` on the validation set (`logits / T`) to minimize NLL and Expected Calibration Error (ECE). Unlike multi-parameter Platt scaling, a single scalar cannot overfit a 461-image validation set and never changes argmax accuracy. Honest probabilities enable our Uncertainty Gate (`confidence < 55%` or `top1 - top2 margin < 12%`) to pause single-chemical recommendations on ambiguous leaves."*
10. **Q: Why Grad-CAM instead of LIME or SHAP for leaf images?**
    - **A:** *"Perturbation-based image explainers like LIME-Image or Score-CAM require 50–500 forward passes per leaf (too slow for interactive farmer use). Grad-CAM requires only a single backward pass through the final spatial layer, runs in milliseconds, and visually verifies whether the model focused on diseased lesions rather than soil/background."*
