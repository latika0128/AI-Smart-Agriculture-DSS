# AI-Based Smart Agriculture Decision Support System (MTech)
## Master Work Plan, Progress Tracker & Viva Preparation Guide

**Repository:** https://github.com/latika0128/AI-Smart-Agriculture-DSS  
**Last Updated:** 2026-12-21  
**Purpose:** Single source of truth tracking overall project completion, phase-by-phase work plan, technical decisions & alternatives, change logs, and ready-to-use Viva/presentation Q&A.

---

## 1. Overall Project Progress Dashboard

| Phase | Scope / Deliverable | Weight | Status | Completion |
| :--- | :--- | :---: | :--- | :---: |
| **Phase 0** | Repo Architecture, GitHub Sync & Leakage-Free Data Audit | 10% | **Completed** | **100%** |
| **Phase 1** | **Objective 1:** Real-Field Crop Disease Detection + Calibration + Grad-CAM | 30% | **Completed (`82.67%` Test Acc / `99.11%` Top-3)** | **100%** |
| **Phase 2** | **Objective 2:** Treatment, Prevention & Safety-Gated Advisory KB | 15% | **Completed (27/27 Classes, 7/7 Tests Passed)** | **100%** |
| **Phase 3** | **Objective 3:** Explainable Crop Recommendation (SHAP/LIME) + Yield Analytics | 20% | **Completed (`99.32%` Acc, `92.77%` @ ±15% Noise, `0.927` Yield $R^2$)** | **100%** |
| **Phase 4** | Unified Decision Support System (Streamlit App + Local CPU Integration) | 15% | **Completed (`4` Tabs, `14/14` Tests, `AppTest` 0 Errors)** | **100%** |
| **Phase 5** | Thesis Report Update, Ablation Tables, Figures & Final Viva Deck | 10% | **Final Phase Remaining** | **0%** |
| **TOTAL** | **Overall MTech Project Completion** | **100%** | **Near Complete** | **90.0%** |

> **Where We Stand Today:** **90% Complete!** Phases 0, 1, 2, 3, and 4 are all built, verified (`14/14` unit/integration tests + full 4-tab Streamlit `AppTest` with 0 errors), and pushed to GitHub. Launch your local Viva demo anytime with `.\.venv\Scripts\streamlit.exe run app\streamlit_app.py` (and copy `best_model.pth` from Google Drive into `artifacts/vision/convnext_joint_plantdoc/` to activate live CPU ConvNeXt-Tiny + Grad-CAM). Final milestone: **Phase 5 — Updating your MTech Thesis Report & Final Presentation Deck**!

---

## 2. Master End-to-End Work Plan

### Phase 0: Repository Setup, Data Audit & Leakage Elimination — `[100% DONE]`
- [x] Organize messy root workspace into standard ML layout (`src/`, `data/manifests/`, `data/raw/`, `notebooks/`, `docs/`, `artifacts/`).
- [x] Configure `.gitignore` to keep ~5.8 GB raw datasets & `.pth` weights out of Git.
- [x] Audit raw `PlantDoc` (`2,552` raw → `21` quarantined duplicates/label-conflicts → `1,845 train / 461 val / 225 test`) and `PlantWild` (`18,148` clean / `6,339` matched-27 / `394` excluded).
- [x] Verify 0 MD5 leakage across Train/Val/Test and PlantWild vs. Val/Test, and 0 extraction filename collisions.
- [x] Strip 66 MB embedded outputs from legacy notebook (`66.09 MB → 356 KB`), move mid-review slides to `docs/slides/`, and push to GitHub (`AI-Smart-Agriculture-DSS`).

---

### Phase 1: Objective 1 — Real-Field Crop Disease Detection & Visual XAI — `[100% DONE]`
**Compute:** Trained on **Google Colab Pro (L4 GPU)**; Champion checkpoint persisted in `Google Drive → MyDrive/MTech_Artifacts/vision/convnext_joint_plantdoc/best_model.pth`.

- **1A. Modular Pipeline Engineering & Bug-Free Audit — `[100% DONE]`**
  - [x] Build 11 modular files in `src/vision/` (`constants`, `data_audit`, `dataset`, `models`, `losses`, `train`, `calibrate`, `evaluate`, `gradcam`, `predict`, `compare_runs`).
  - [x] Patch cross-phase checkpoint guard in `train.py` (directly prevented `phase3_plantdoc_polish` at `0.8088` from overwriting `phase2_finetune` Epoch 12 peak at `0.8204`!).
  - [x] Patch MixUp/CutMix sample-weight blending in `dataset.py` & `train.py`.
  - [x] Patch `swin_tiny` Grad-CAM check in `gradcam.py` + `img.draft(768)` / corrupt-EXIF guards for 5–11 MB PlantWild JPEGs.
- **1B. Colab L4 GPU Execution & Verified Benchmark Suite — `[100% DONE]`**
  - [x] Run Step 1 (`data_audit` with Pillow `dHash` enabled): Quarantined `28` PlantDoc entries (`18` MD5 label conflicts, `3` MD5 overlaps, `7` `dHash` near-duplicates) → `1,841 train / 458 val / 225 test`; excluded `486` PlantWild entries (`394` MD5 + `92` `dHash`) → `18,056` clean (`6,270` matched-27).
  - [x] **Model 1 (`resnet18_clean`):** `55.56%` Acc (TTA) / `55.11%` (1x) | Macro-F1 `0.5106` | Top-3 `78.67%` | ECE `0.0814`.
  - [x] **Model 2 (`effnet_b4_clean`, 380px):** `75.56%` Acc (TTA) / `75.11%` (1x) | Macro-F1 `0.7397` | Top-3 `95.11%` | ECE `0.0745`.
  - [x] **Stage-1 (`convnext_plantwild_stage1`, 89 classes):** `78.85%` Val Acc | `0.7536` Val Macro-F1 across 89 real-world classes.
  - [x] **Model 3 (`convnext_pw_to_plantdoc`):** `78.67%` Acc (1x) / `76.89%` (TTA) | Macro-F1 `0.7721` | Top-3 `97.33%` | ECE `0.0389–0.0483`.
  - [x] **Model 4 — Champion (`convnext_joint_plantdoc`):** **`82.67%` Acc (1x & TTA)** | **Macro-F1 `0.8136`** | **Weighted-F1 `0.8271`** | **Top-3 `99.11%` (TTA) / `98.22%` (1x)** | **ECE `0.0681`** ($T = 1.0592$).
  - [x] *Decision Gate 1 Resolved:* Selected `convnext_joint_plantdoc` as deployed Objective 1 champion (skipped optional Step 4 EffNet-B4 Joint to keep local CPU inference single-model & fast and move directly to Objectives 2 & 3).
- **1C. Calibration, Error Analysis & Artifact Sync — `[100% DONE]`**
  - [x] Verified Temperature Scaling ($T = 1.0592$) reduced validation NLL (`0.6065 → 0.6042`) and validation ECE (`0.0625 → 0.0596`).
  - [x] Verified 4 perfect-F1 (`1.00`) classes (`Squash Powdery mildew`, `Strawberry leaf`, `grape leaf`, `grape leaf black rot`) and identified #1 confusion (`Corn leaf blight → Corn Gray leaf spot`, 5/39 errors — biologically similar intra-crop blight lesions).
  - [x] Visually verified `artifacts/vision/gradcam_sample_gallery.png`: Grad-CAM cleanly isolated diseased lesions (including single late-blight leaflet out of 7) and triggered `[UNCERTAIN]` automatically at `52.9%` on a cluttered multi-leaf `Tomato Septoria` field photo.
  - [x] Extracted and committed all 47 lightweight metrics/manifests/plots into GitHub (`artifacts/vision/` & `data/manifests/`).

---

### Phase 2: Objective 2 — Treatment, Prevention & Safety-Gated Advisory KB — `[100% DONE]`
**Compute:** Runs 100% on **Local CPU** (`0.015s` test suite, zero external ML dependencies!).

- [x] Audited `data/raw/treatment/llama2_data.csv` (`1,898` rows) and `Dataset of Tomato Plant Diseases.csv` (`54` rows) — matched **16/17** diseased PlantDoc classes and caught **4 critical raw-data defects**:
  1. Erroneous Copper Oxychloride fungicide suggested for viral `Tomato mosaic virus` in `llama2_data.csv` (corrected to zero-fungicide viral sanitation per `Dataset of Tomato Plant Diseases.csv`).
  2. Orchard tree-pruning / autumn leaf-raking instructions erroneously copy-pasted onto annual `Corn rust` in `llama2_data.csv`.
  3. Corrupted text tokens & taxonomy typos (`Applicat the rateion`, `Trichogramsma`, non-cruciferous Capsicum rotation, `\xa0` non-breaking spaces).
  4. Missing `grape leaf black rot` and all 10 healthy crop preventive protocols (curated with ICAR / Cornell / UC IPM references).
- [x] Built strict, zero-hallucination `src/treatment/` package:
  - `schema.py`: Dataclasses + `validate_knowledge_base()` enforcing 27/27 exact PlantDoc coverage, zero chemicals on healthy leaves, and zero fungicides on viral diseases.
  - `weather_risk.py`: Deterministic temperature + humidity outbreak risk calculator (`High / Moderate / Low / Healthy / Not Provided`).
  - `advisor.py`: `TreatmentAdvisor` wiring `LeafPredictionResult` into 3 safety paths (`CONFIDENT_DISEASED`, `CONFIDENT_HEALTHY`, `UNCERTAIN_REVIEW_REQUIRED` with chemical withholding + Top-2 distinguishing-symptom diagnostic comparator + Markdown export).
  - `kb_builder.py`: Generates & validates `data/knowledge_base/disease_treatment_kb.json` and `artifacts/treatment/kb_audit_summary.json`.
- [x] Verified `tests/test_treatment.py` (**7/7 tests passed** locally).
- [x] *Decision Gate 2 Resolved:* Deterministic, schema-validated curated KB + weather-risk rule engine chosen over unverified LLM generation (100% auditable, zero hallucination risk for agricultural chemical dosages).

---

### Phase 3: Objective 3 — Explainable Crop Recommendation & Yield Analytics — `[100% DONE]`
**Compute:** Runs 100% locally on **CPU** inside Python 3.12 `.venv` (`10/10` unit tests passing across Objectives 2 & 3!).

- [x] Installed Python **3.12.10** side-by-side (`winget`) and created clean project `.venv` with `scikit-learn`, `xgboost`, `lightgbm`, `shap`, `lime`, `matplotlib`, `streamlit`.
- [x] Audited `data/raw/crop/archive.zip` (`Crop_recommendation.csv`: `2,200` rows, 22 balanced crops, 0 dups/nulls) and `Crop yield Data with Soil And Weather Dataset.zip` (`crop_yield.csv`: `19,689` rows across 30 Indian states `1997–2020`, `12/22` recommended crops mapped directly to Indian APY crop names).
- [x] Built complete modular `src/crop/` package (`constants.py`, `data_loader.py`, `train_recommender.py`, `explain.py`, `counterfactual.py`, `yield_estimator.py`, `recommend.py`).
- [x] Benchmarked **5 classifiers** with 5-fold Stratified CV + 20% holdout + **±5% / ±10% / ±15% sensor-noise robustness stress test**:
  - **Champion (`RandomForest`):** `99.38%` CV | **`99.32%` Clean Test Acc** | **`100.00%` Top-3** | **`96.27%` (@ ±10% noise)** | **`92.77%` (@ ±15% noise)** — outperforming `LightGBM` (`85.50%`) and `XGBoost` (`85.18%`) by **+7.3–7.6%** under realistic soil-sensor noise!
- [x] Evaluated **Dual XAI (SHAP vs. LIME)** across 44 held-out samples: **`80.30%` Top-3 feature agreement**, **Spearman $\rho = 0.7906$**, SHAP **`2.7×` faster** (`84.4 ms` vs `224.0 ms`), global top drivers: `Humidity > K > Rainfall > N > P > Temperature > pH`.
- [x] Built **Actionable "What-If" Soil Counterfactuals** (`counterfactual.py`) adjusting only controllable soil nutrients (`N, P, K, pH`) while keeping regional climate fixed and checking climate-envelope feasibility.
- [x] Built **Leakage-Free Regional Yield Estimator** (`yield_estimator.py`): strictly dropped `production` & static 30-row `state_soil_data.csv`, trained on `1997–2016` and evaluated on unseen future `2017–2020` (`3,249` records): `lightgbm_log` achieved **`log_space R² = 0.9273` (`raw R² = 0.9370`)** and `random_forest_log` achieved `log_space R² = 0.9215` (`raw R² = 0.9747`, `MAE = 9.72 t/ha`); exported `995` historical `(crop, state)` summaries.
- [x] Verified `tests/test_crop.py` + `tests/test_treatment.py` (**10/10 tests passed**).
- [x] *Decision Gate 3 Resolved:* Local Python 3.12 `.venv` + full Objective 3 suite (5-model recommender + noise stress test + SHAP/LIME comparison + What-If soil counterfactuals + Regional Yield Estimator) completed and exported to `artifacts/crop/`.

---

### Phase 4: Unified Decision Support System (Streamlit App) — `[100% DONE]`
**Compute:** Runs 100% on **Local CPU** inside `.venv` (`torch 2.16.0+cpu`, `timm 1.0.32`, `streamlit 1.68.0`) for live Viva demo!

- [x] Installed CPU-only `torch`, `torchvision`, and `timm` into Python 3.12 `.venv` (`14/14` unit & integration tests passing).
- [x] Extracted 6 diverse held-out PlantDoc test leaves (`329 KB` total) into `data/sample_leaves/` for 1-click Viva demonstrations.
- [x] Built polished 4-tab unified DSS (`app/streamlit_app.py` + `.streamlit/config.toml`):
  - **Tab 1 — Leaf Diagnosis & IPM (Obj 1 + Obj 2):** Leaf upload / 1-click held-out sample → live CPU `ConvNeXt-Tiny` (4-view TTA + calibrated probabilities + Grad-CAM overlay + adjustable Uncertainty Gate) OR Interactive Safety-Gate Demo Mode when `best_model.pth` is not yet copied locally → connected tiered IPM advisory + Weather Outbreak Risk + Top-2 Candidate Diagnostic Comparator + `.md` report download.
  - **Tab 2 — Treatment KB Explorer (Obj 2):** Browse/filter all 27 validated classes, simulate local weather risk, and inspect the 4 raw-dataset audit fixes.
  - **Tab 3 — Explainable Crop Recommender & Yield (Obj 3):** Soil/weather sliders + agronomic presets → Top-3 recommended crops + side-by-side live **SHAP & LIME** bar charts with latencies + interactive **"What-If" Soil Counterfactual Simulator** + Indian State × Season Yield Context (`1997–2020` historical + LightGBM ML estimate).
  - **Tab 4 — Benchmarks & Audit Transparency (Viva View):** Live display of all Objective 1 & 3 benchmark tables, Grad-CAM gallery, confusion matrices, sensor-noise robustness curve, global SHAP plot, and SHAP vs. LIME quantitative agreement JSON.
- [x] Verified zero exceptions & zero deprecation warnings via `streamlit.testing.v1.AppTest` + `tests/test_integration.py` (**14/14 tests passed**).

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

### Entry 3 — 2026-12-21 (Phase 1 Completed on Colab Pro L4 GPU — `82.67%` Champion Verified!)
- **What Was Done:**
  1. Hardened `src/vision/dataset.py` & `train.py` against 5–11 MB PlantWild JPEGs and corrupt EXIF headers (`LOAD_TRUNCATED_IMAGES=True`, `img.draft("RGB", (768, 768))`, guarded `exif_transpose`, `DataLoader` `timeout=120`), and hardened Colab notebook cells (`cd /content/AI-Smart-Agriculture-DSS &&`).
  2. Completed full Objective 1 benchmark on Colab Pro **L4 GPU**: `resnet18_clean` (`55.56%`) → `effnet_b4_clean` (`75.56%`) → `convnext_plantwild_stage1` (`78.85%` on 89 PlantWild classes) → `convnext_pw_to_plantdoc` (`78.67%`) → **`convnext_joint_plantdoc` (`82.67%` Test Acc | `0.8136` Macro-F1 | `99.11%` Top-3 | `0.0681` ECE)**.
  3. Unpacked all 47 result files (`artifacts/vision/` + `dHash`-audited `data/manifests/`) into the local repository and visually verified `artifacts/vision/gradcam_sample_gallery.png`.
- **Key Technical Verification Wins:**
  - Our cross-phase checkpoint guard in `train.py` directly preserved `phase2_finetune` Epoch 12 (`selection_score=0.8204`) when `phase3_plantdoc_polish` peaked at `0.8088`.
  - Perceptual `dHash` caught **7 extra PlantDoc** + **92 extra PlantWild** near-duplicates missed by exact MD5.
  - Error analysis showed the #1 confusion (`Corn leaf blight → Corn Gray leaf spot`, 5/39 errors) mirrors exact human annotator disagreements found in raw PlantDoc; all top confusions are intra-crop visually similar diseases, and 223/225 test leaves (`99.11%`) contain the true disease in Top-3.

### Entry 4 — 2026-12-21 (Phase 2 / Objective 2 Built, Audited & Verified Locally — 7/7 Tests Passed!)
- **What Was Done:**
  1. Audited `data/raw/treatment/llama2_data.csv` (1,898 rows) and `Dataset of Tomato Plant Diseases.csv` (54 rows) against Section 5.2 & 8.4 of `Project_Report_Smart_Agriculture.docx`.
  2. Built `src/treatment/` (`schema.py`, `weather_risk.py`, `advisor.py`, `kb_builder.py`), generated & schema-validated `data/knowledge_base/disease_treatment_kb.json` (27/27 classes) and `artifacts/treatment/kb_audit_summary.json`.
  3. Built and passed `tests/test_treatment.py` (7/7 unit tests in `0.015s` verifying 27-class coverage, viral/healthy chemical safety invariants, weather-risk scoring, and Top-2 Uncertainty Safety Gate on our #1 confusion pair `Corn leaf blight` vs `Corn Gray leaf spot`).
- **Alternatives Considered:** Live LLM / RAG treatment generation vs. deterministic curated JSON KB + weather-risk rules. We chose a deterministic schema-validated KB because raw agricultural datasets contain real agronomic hazards (e.g., Copper Oxychloride recommended for viral ToMV in `llama2_data.csv`), and LLMs can hallucinate chemical dosages—whereas our curated KB enforces automated safety invariants with traceable sources.

### Entry 5 — 2026-12-21 (Phase 3 / Objective 3 Completed Locally — 99.32% Champion, SHAP vs LIME, Counterfactuals & Yield!)
- **What Was Done:**
  1. Installed Python 3.12.10 via `winget`, created `.venv`, updated `requirements.txt`, and installed all ML/XAI/Streamlit packages.
  2. Built `src/crop/` (`constants.py`, `data_loader.py`, `train_recommender.py`, `explain.py`, `counterfactual.py`, `yield_estimator.py`, `recommend.py`) and `tests/test_crop.py`.
  3. Ran 5-model crop benchmark + ±5%/10%/15% sensor-noise stress test (`RandomForest` won at `99.32%` clean / `92.77%` under ±15% noise vs. `85.50%` LightGBM & `85.18%` XGBoost), SHAP vs. LIME quantitative agreement (`80.3%` Top-3 overlap, Spearman $\rho=0.7906$, SHAP `2.7×` faster), and temporal leakage-free Regional Yield Estimator (`lightgbm_log` `log_space R² = 0.9273` across `3,249` unseen 2017–2020 test rows).
  4. Verified all 10/10 tests (`test_treatment.py` + `test_crop.py`) pass cleanly.
- **Key Scientific Discovery:** Clean accuracy alone cannot separate `RandomForest` (`99.32%`), `LightGBM` (`99.32%`), and `XGBoost` (`99.09%`) on `Crop_recommendation.csv`, but our sensor-noise stress test proved bagging (`RandomForest`) resists noisy farmer soil-testing-kit measurements by **+7.3% to +7.6%** over sequential boosting!

### Entry 6 — 2026-12-21 (Phase 4 / Unified 4-Tab Streamlit DSS Built, Verified & Pushed — 90% Overall!)
- **What Was Done:**
  1. Installed CPU-only `torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`, and `timm 1.0.32` into `.venv`, and extracted 6 held-out PlantDoc sample leaves into `data/sample_leaves/`.
  2. Built `app/streamlit_app.py` (4 tabs unifying Objectives 1, 2, 3, and Viva benchmarks), `.streamlit/config.toml`, and `tests/test_integration.py`.
  3. Ran `unittest` (**14/14 tests passed**) and `streamlit.testing.v1.AppTest` — which caught a duplicate `st.download_button` widget key across Tabs 1 & 2 and a Streamlit 1.68 `use_container_width` deprecation; fixed both and re-verified **0 exceptions** across all 4 tabs (`12` metrics, `4` dataframes).
- **Alternatives Considered:** FastAPI + React frontend vs. Streamlit unified app. Streamlit directly matches Section 5.2/5.3 of the thesis report, natively renders PyTorch PIL/Grad-CAM images and matplotlib SHAP/LIME charts in pure Python, and eliminates cross-origin/build-pipeline fragility during live Viva demos.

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
    - **A:** *"Perturbation-based image explainers like LIME-Image or Score-CAM require 50–500 forward passes per leaf (too slow for interactive farmer use). Grad-CAM requires only a single backward pass through the final spatial layer, runs in milliseconds, and visually verifies whether the model focused on diseased lesions rather than soil/background—as demonstrated in our gallery where Grad-CAM isolated a single late-blight leaflet among six healthy leaflets on the same branch."*
11. **Q: Why did your cleaned ResNet18 baseline (`55.56%`) score lower than your legacy raw ResNet18 (`63.14%`), and what were your champion's hardest error cases?**
    - **A:** *"Removing 28 leaked/conflicting PlantDoc entries (18 MD5 label conflicts, 3 MD5 train–test overlaps, and 7 perceptual dHash near-duplicates) eliminated artificially easy memorized test images, exposing the true 55.56% ResNet18 baseline. Our ConvNeXt-Tiny + PlantWild Joint model achieved a genuine +27.11% gain to 82.67% Top-1 (`0.8136` Macro-F1, `99.11%` Top-3). Across all 225 test leaves, the #1 confusion (5 of 39 errors) was Corn leaf blight vs. Corn Gray leaf spot—two elongated necrotic corn leaf diseases that even raw PlantDoc's human annotators mislabeled identically across 3 duplicate pairs—and all top confusions occurred strictly within the same crop, where our 99.11% Top-3 coverage and Uncertainty Gate protect downstream treatment recommendations."*

### E. Treatment Knowledge Base & Safety Gating (Objective 2)
12. **Q: Why did you build a deterministic curated JSON Knowledge Base instead of using an LLM (like Llama 2 / ChatGPT) to generate treatment recommendations?**
    - **A:** *"In agricultural decision support, hallucinated pesticide dosages or mismatched chemicals directly endanger crops, farmer finances, and soil ecosystems. Even our raw `llama2_data.csv` dataset contained four serious agronomic defects—including recommending Copper Oxychloride fungicide for viral Tomato Mosaic Virus (which fungicides cannot cure) and copy-pasted orchard tree-pruning instructions inside annual Corn rust. Building a schema-validated, agronomically audited JSON KB (`disease_treatment_kb.json`) with automated safety invariants (`validate_knowledge_base()`) guarantees zero hallucination, zero fungicides on viral/healthy leaves, and 100% source traceability."*
13. **Q: How does Objective 2 protect a farmer when Objective 1 is uncertain between two visually similar diseases?**
    - **A:** *"When Objective 1 flags `is_uncertain=True` (calibrated confidence `< 55%` or top1–top2 margin `< 12%`), `TreatmentAdvisor` enters `UNCERTAIN_REVIEW_REQUIRED`: it explicitly sets `chemical_withheld=True` (withholding all chemical prescriptions), surfaces a side-by-side Diagnostic Comparison of the Top-2 candidates' distinguishing visual symptoms (e.g., tapered cigar-shaped lesions for Northern Corn Leaf Blight vs. strictly rectangular vein-bounded lesions for Gray Leaf Spot) alongside their weather-risk match, and recommends only zero-harm cultural sanitation plus photo/agronomist confirmation."*

### F. Explainable Crop Recommendation, Counterfactuals & Yield (Objective 3)
14. **Q: Why did you choose Random Forest over XGBoost and LightGBM when LightGBM tied it at 99.32% clean accuracy and had lower log-loss?**
    - **A:** *"Because `Crop_recommendation.csv` is very clean, Random Forest (`99.32%`), LightGBM (`99.32%`), and XGBoost (`99.09%`) all saturate near 99% on clean test data. However, real farmer soil-testing kits and regional weather stations carry measurement error. Under our ±10% and ±15% Gaussian sensor-noise stress tests, Random Forest's variance-reducing bagging stayed at `96.27%` and `92.77%`, outperforming LightGBM (`91.27%` / `85.50%`) and XGBoost (`91.27%` / `85.18%`) by over +7 percentage points while still supporting exact TreeExplainer SHAP."*
15. **Q: Why evaluate BOTH SHAP and LIME, and what did your comparison show?**
    - **A:** *"Evaluating two distinct XAI families—game-theoretic exact TreeSHAP vs. perturbation-based local linear LIME—cross-validates explanation faithfulness. Across 44 held-out test samples, SHAP and LIME achieved `80.3%` Top-3 feature agreement and Spearman rank correlation $\rho = 0.7906$, confirming strong consensus on which soil/weather factors drive each crop choice, while TreeSHAP ran `2.7×` faster (`84 ms` vs `224 ms`) and is completely deterministic."*
16. **Q: How do your "What-If" soil adjustment counterfactuals avoid giving unrealistic advice?**
    - **A:** *"Our `SoilCounterfactualAdvisor` strictly locks uncontrollable climate variables (`temperature`, `humidity`, `rainfall`) and checks whether the farmer's climate falls inside the desired crop's agronomic envelope first. It then searches only over controllable soil parameters (`N, P, K, pH`) within realistic physical bounds to find the minimum normalized L1 amendment—warning honestly when climate prevents full suitability rather than suggesting impossible weather changes."*
17. **Q: How did you prevent data leakage in the Indian Regional Crop Yield Estimator?**
    - **A:** *"Three strict safeguards: first, we dropped `production` because `yield = production / area` trivially leaks the target; second, we excluded the 30-row static `state_soil_data.csv` because assigning 1 constant soil vector per state across 24 years simply memorizes state IDs; third, we evaluated on a strict temporal split (1997–2016 train → 2017–2020 unseen future test, `3,249` records), where log-transformed LightGBM achieved `0.9273` log-space $R^2$ (`0.9370` raw $R^2$)."*
