"""AI-Based Smart Agriculture Decision Support System (MTech) — Unified Streamlit App.

Unifies all three project objectives into one interactive, transparent dashboard:
  Tab 1: Real-Field Leaf Disease Diagnosis + Grad-CAM + Uncertainty-Gated IPM Advisory (Obj 1 + Obj 2)
  Tab 2: Audited 27-Class Treatment & Prevention Knowledge Base Explorer (Obj 2)
  Tab 3: Explainable Crop Recommendation (SHAP + LIME) + Soil Counterfactuals + Yield (Obj 3)
  Tab 4: Model Benchmarks, Ablations & Data-Quality Audit Dashboard (Viva Presentation View)

Run locally:
    .venv\\Scripts\\streamlit.exe run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.crop.constants import CROP_FEATURES, FEATURE_DISPLAY_NAMES, FEATURE_UNITS
from src.crop.recommend import CropRecommender
from src.treatment.advisor import TreatmentAdvisor
from src.treatment.schema import TreatmentAdvisory

VISION_CHAMPION_DIR = PROJECT_ROOT / "artifacts" / "vision" / "convnext_joint_plantdoc"
VISION_CKPT_PATH = VISION_CHAMPION_DIR / "best_model.pth"
SAMPLE_LEAVES_DIR = PROJECT_ROOT / "data" / "sample_leaves"

st.set_page_config(
    page_title="AI Smart Agriculture DSS (MTech)",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
    .hero-header {
        background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 60%, #388E3C 100%);
        color: #FFFFFF;
        padding: 18px 24px;
        border-radius: 12px;
        margin-bottom: 14px;
        box-shadow: 0 2px 8px rgba(27, 94, 32, 0.14);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 4px 0;
        line-height: 1.25;
    }
    .hero-subtitle {
        font-size: 0.92rem;
        color: #E8F5E9;
        margin: 0 0 10px 0;
    }
    .pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
    .hero-pill {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #FFFFFF;
        padding: 3px 11px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
    }
    .hero-pill-warn {
        background: rgba(255, 243, 224, 0.95);
        border: 1px solid #FFB74D;
        color: #E65100;
        padding: 3px 11px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
    }
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 0.4rem;
    }
    .badge-healthy { background: #E8F5E9; color: #1B5E20; border: 1px solid #81C784; }
    .badge-disease { background: #FFEBEE; color: #B71C1C; border: 1px solid #E57373; }
    .badge-uncertain { background: #FFF8E1; color: #E65100; border: 1px solid #FFB74D; }
    .badge-high { background: #FFEBEE; color: #C62828; border: 1px solid #EF9A9A; }
    .badge-mod { background: #FFF8E1; color: #EF6C00; border: 1px solid #FFCC80; }
    .badge-low { background: #E8F5E9; color: #2E7D32; border: 1px solid #A5D6A7; }
    .card-box {
        background: #F8FBF8;
        border: 1px solid #DCE7DC;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_treatment_advisor() -> TreatmentAdvisor:
    return TreatmentAdvisor()


@st.cache_resource
def load_crop_recommender() -> CropRecommender:
    return CropRecommender()


@st.cache_resource
def load_vision_predictor(
    artifact_dir: str, confidence_threshold: float, margin_threshold: float
):
    from src.vision.predict import LeafDiseasePredictor

    return LeafDiseasePredictor(
        Path(artifact_dir),
        device="cpu",
        confidence_threshold=confidence_threshold,
        margin_threshold=margin_threshold,
    )


def _plot_topk_probs(items: List[Dict[str, Any]], label_key: str, title: str):
    labels = [str(x[label_key]) for x in reversed(items)]
    probs = [float(x["probability"]) * 100.0 for x in reversed(items)]
    fig, ax = plt.subplots(figsize=(5.5, max(2.2, 0.75 * len(labels))))
    colors = ["#90A4AE"] * (len(labels) - 1) + ["#2E7D32"]
    bars = ax.barh(labels, probs, color=colors)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Calibrated Probability (%)")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, probs):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    return fig


def _plot_xai_bars(contributions: List[Dict[str, Any]], val_key: str, title: str, pos_color: str, neg_color: str):
    ordered = list(reversed(contributions))
    labels = [f"{c['display_name']} ({c['value']} {c['unit']})" for c in ordered]
    vals = [float(c[val_key]) for c in ordered]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.barh(labels, vals, color=[pos_color if v >= 0 else neg_color for v in vals])
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Feature Contribution")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def _render_advisory_panel(
    advisory: TreatmentAdvisory, advisor: TreatmentAdvisor, key_prefix: str = "tab1"
) -> None:
    """Render Objective 2 tiered IPM advisory with safety-gate banners and downloadable Markdown."""
    if advisory.status == "UNCERTAIN_REVIEW_REQUIRED":
        st.markdown(
            '<span class="status-badge badge-uncertain">⚠️ SAFETY GATE ACTIVE — CHEMICALS WITHHELD</span>',
            unsafe_allow_html=True,
        )
        st.warning(advisory.chemical_note)
    elif advisory.is_healthy:
        st.markdown(
            '<span class="status-badge badge-healthy">✅ HEALTHY LEAF — NO PESTICIDE REQUIRED</span>',
            unsafe_allow_html=True,
        )
        st.success(advisory.chemical_note)
    else:
        st.markdown(
            f'<span class="status-badge badge-disease">🩺 CONFIRMED DIAGNOSIS — {advisory.severity_level.upper()} SEVERITY</span>',
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Crop", advisory.crop)
    c2.metric("Diagnosis", advisory.disease_name)
    c3.metric("Pathogen Type", advisory.pathogen_type)
    c4.metric("Weather Risk", advisory.weather_risk.risk_level)

    st.caption(f"**Causal Agent:** *{advisory.causal_agent}*")
    risk_lvl = advisory.weather_risk.risk_level
    if risk_lvl == "High":
        st.error(f"**Weather Outbreak Risk ({risk_lvl}):** {advisory.weather_risk.explanation}")
    elif risk_lvl == "Moderate":
        st.warning(f"**Weather Outbreak Risk ({risk_lvl}):** {advisory.weather_risk.explanation}")
    else:
        st.info(f"**Weather Outbreak Risk ({risk_lvl}):** {advisory.weather_risk.explanation}")

    # Side-by-side Top-2 candidate comparison when Uncertainty Gate triggers
    if advisory.is_uncertain and advisory.candidate_comparisons:
        st.subheader("🔍 Top Candidate Diagnostic Comparison (Visual Verification)")
        cols = st.columns(len(advisory.candidate_comparisons))
        for idx, (col, cand) in enumerate(zip(cols, advisory.candidate_comparisons), start=1):
            with col:
                st.markdown(
                    f"""<div class="card-box">
                    <b>Candidate #{idx}: {cand.disease_name}</b> ({cand.probability*100:.1f}%)<br/>
                    <small><b>Crop:</b> {cand.crop} | <b>Pathogen:</b> {cand.pathogen_type} | <b>Weather Fit:</b> {cand.weather_risk.risk_level}</small><br/><br/>
                    <b>Key Distinguishing Visual Cue:</b><br/>{cand.distinguishing_features}
                    </div>""",
                    unsafe_allow_html=True,
                )
                with st.expander(f"Symptoms of {cand.disease_name}"):
                    for sym in cand.key_symptoms:
                        st.markdown(f"- {sym}")

    # Tiered IPM sections
    col_left, col_right = st.columns(2)
    with col_left:
        with st.expander("1. Immediate Actions (First 24 Hours)", expanded=True):
            for item in advisory.immediate_actions:
                st.markdown(f"- {item}")
        with st.expander("2. Cultural & Preventive Management", expanded=True):
            for item in advisory.cultural_preventive:
                st.markdown(f"- {item}")

    with col_right:
        with st.expander("3. Biological & Organic Control", expanded=True):
            for item in advisory.biological_organic:
                st.markdown(f"- {item}")
        with st.expander("4. Chemical Control & Dosage", expanded=not advisory.chemical_withheld):
            if advisory.chemical_control:
                for ch in advisory.chemical_control:
                    st.markdown(
                        f"- **{ch['active_ingredient']}** *({ch['target_role']})*  \n"
                        f"  Dosage/Schedule: {ch['dosage_and_interval']}"
                    )
            st.caption(f"**Advisory Note:** {advisory.chemical_note}")

    with st.expander("🛡️ Safety Precautions & Traceable Sources", expanded=False):
        st.markdown("**Safety Precautions:**")
        for s in advisory.safety_precautions:
            st.markdown(f"- {s}")
        st.markdown("**Traceable Provenance Sources:**")
        for src in advisory.sources:
            st.markdown(f"- `{src}`")

    md_report = advisor.export_advisory_markdown(advisory)
    st.download_button(
        label="⬇️ Download Farmer Advisory Report (.md)",
        data=md_report,
        file_name=f"advisory_{advisory.predicted_class.replace(' ', '_').lower()}.md",
        mime="text/markdown",
        key=f"dl_{key_prefix}_{advisory.predicted_class}",
    )


def render_top_header(advisor: TreatmentAdvisor, recommender: CropRecommender) -> None:
    if VISION_CKPT_PATH.exists():
        vision_pill = '<span class="hero-pill">✅ Obj 1 Vision: Live ConvNeXt-Tiny (82.67% Acc / 99.11% Top-3)</span>'
    else:
        vision_pill = '<span class="hero-pill-warn">⚡ Obj 1 Vision: Demo Mode (add best_model.pth for live CPU Grad-CAM)</span>'

    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-title">🌿 AI-Based Smart Agriculture Decision Support System</div>
            <div class="hero-subtitle">
                MTech Final-Year Project — Real-Field Crop Disease Detection (Grad-CAM), Safety-Gated IPM Treatment Advisory, and Explainable Crop Recommendation (SHAP &amp; LIME)
            </div>
            <div class="pill-row">
                {vision_pill}
                <span class="hero-pill">📚 Obj 2 IPM KB: {len(advisor.kb)}/27 Classes Validated</span>
                <span class="hero-pill">🌱 Obj 3 Crop XAI: {recommender.model_name} (99.32% Acc | 92.77% @ ±15% Noise)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tab1_diagnosis(advisor: TreatmentAdvisor) -> None:
    st.header("🍃 Objective 1 + 2: Real-Field Leaf Disease Diagnosis & IPM Advisory")
    st.write(
        "Upload a field leaf image (or select a held-out PlantDoc test sample) to run calibrated "
        "**ConvNeXt-Tiny** classification, **Grad-CAM** lesion localization, **Uncertainty Safety Gating**, "
        "and tiered **Integrated Pest Management (IPM)** recommendations."
    )

    has_ckpt = VISION_CKPT_PATH.exists()
    if not has_ckpt:
        st.info(
            "**Local Checkpoint Notice:** `artifacts/vision/convnext_joint_plantdoc/best_model.pth` is not yet "
            "copied from Google Drive (`MyDrive/MTech_Artifacts/vision/convnext_joint_plantdoc/best_model.pth`). "
            "Once copied there, live CPU ConvNeXt-Tiny + Grad-CAM inference activates automatically! "
            "Meanwhile, you can test the full **Obj 1 → Obj 2 Safety-Gated Advisory Workflow** in Interactive Demo Mode below."
        )

    col_cfg1, col_cfg2, col_cfg3 = st.columns([2.2, 1, 1])
    with col_cfg1:
        source_mode = st.radio(
            "Leaf Image Input Source",
            [
                "🧪 Select Held-Out Sample Leaf",
                "📁 Upload from Camera Roll / Files",
                "📷 Capture Live from Camera",
            ],
            horizontal=True,
            key="tab1_input_source",
        )
    with col_cfg2:
        use_weather = st.checkbox("Include Local Weather Risk", value=True)
        temp_c = st.slider("Local Temp (°C)", 5.0, 45.0, 24.0, 0.5) if use_weather else None
    with col_cfg3:
        use_tta = st.checkbox("Use 4-View TTA", value=True, disabled=not has_ckpt)
        humidity_pct = st.slider("Relative Humidity (%)", 15.0, 100.0, 82.0, 1.0) if use_weather else None

    pil_img: Optional[Image.Image] = None
    sample_true_label: Optional[str] = None
    sample_map: Dict[str, Path] = {}
    if SAMPLE_LEAVES_DIR.exists():
        for f in sorted(SAMPLE_LEAVES_DIR.glob("*.jpg")):
            # Map back to exact PLANTDOC_CLASSES name (preserving Bell_pepper underscore)
            stem = f.stem
            matched_cls = next(
                (c for c in advisor.list_classes() if c.replace(" ", "_") == stem),
                stem.replace("_", " "),
            )
            sample_map[matched_cls] = f

    if source_mode == "📁 Upload from Camera Roll / Files":
        uploaded = st.file_uploader(
            "Choose a leaf image from your device / camera roll (JPG, PNG, WebP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="tab1_file_uploader",
        )
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
    elif source_mode == "📷 Capture Live from Camera":
        cam_photo = st.camera_input(
            "Take a clear close-up photo of a leaf in good daylight",
            key="tab1_camera_input",
        )
        if cam_photo is not None:
            pil_img = Image.open(cam_photo).convert("RGB")
    else:
        if sample_map:
            chosen_label = st.selectbox(
                "Choose a held-out PlantDoc test image (27 classes)",
                sorted(sample_map.keys()),
                key="tab1_sample_leaf",
            )
            sample_true_label = chosen_label
            pil_img = Image.open(sample_map[chosen_label]).convert("RGB")
        else:
            st.warning("No sample leaves found under `data/sample_leaves/`.")

    if pil_img is None:
        return

    st.divider()

    if has_ckpt:
        col_th1, col_th2 = st.columns(2)
        conf_th = col_th1.slider("Confidence Gate Threshold", 0.30, 0.85, 0.55, 0.05)
        margin_th = col_th2.slider("Top1–Top2 Margin Threshold", 0.05, 0.35, 0.12, 0.02)

        if st.button("🔬 Run Live Disease Diagnosis & Grad-CAM", type="primary"):
            with st.spinner("Running calibrated ConvNeXt-Tiny inference + Grad-CAM on CPU..."):
                predictor = load_vision_predictor(str(VISION_CHAMPION_DIR), conf_th, margin_th)
                pred = predictor.predict(pil_img, top_k=3, use_tta=use_tta)
                advisory = advisor.advise_from_prediction(pred, temp_c=temp_c, humidity_pct=humidity_pct)

            img_col1, img_col2, prob_col = st.columns([1, 1, 1.2])
            img_col1.image(pil_img, caption=f"Original Leaf ({sample_true_label or 'Uploaded'})", width="stretch")
            img_col2.image(
                pred.gradcam_overlay,
                caption=f"Grad-CAM Focus: {pred.predicted_class} ({pred.confidence*100:.1f}%)",
                width="stretch",
            )
            with prob_col:
                fig = _plot_topk_probs(pred.top_k, "class_name", "Top-3 Calibrated Predictions")
                st.pyplot(fig)
                plt.close(fig)
                if pred.is_uncertain:
                    st.warning(f"Uncertainty Gate Triggered: {pred.uncertainty_reason}")

            st.divider()
            _render_advisory_panel(advisory, advisor, key_prefix="tab1_live")
    else:
        # Interactive Demo Mode when best_model.pth is still on Google Drive
        all_classes = advisor.list_classes()
        if source_mode == "🧪 Select Held-Out Sample Leaf" and sample_true_label in all_classes:
            # Single source of truth: sample leaf selector drives BOTH image & simulated diagnosis
            sim_cls = sample_true_label
            display_img = pil_img
            display_caption = f"Held-Out PlantDoc Test Leaf: {sim_cls}"
        else:
            sim_cls = st.selectbox("Simulated Primary Predicted Class", all_classes, key="tab1_demo_custom_cls")
            display_img = pil_img
            src_label = "Camera Photo" if "Camera" in source_mode else "Uploaded Leaf"
            display_caption = f"{src_label} (Demo Mode — place best_model.pth for live AI prediction)"

        col_img, col_sim = st.columns([1, 1.4])
        col_img.image(display_img, caption=display_caption, width="stretch")

        with col_sim:
            st.subheader("Interactive Safety-Gate Demo (Pre-Checkpoint Mode)")
            demo_scenario = st.radio(
                "Simulate Objective 1 Output Scenario",
                [
                    "Confident Prediction (Normal Path)",
                    "Uncertain / Close-Match Prediction (Triggers Safety Gate!)",
                ],
                key="tab1_demo_scenario",
            )
            if demo_scenario.startswith("Confident"):
                sim_pred = {
                    "predicted_class": sim_cls,
                    "confidence": 0.88,
                    "is_uncertain": False,
                    "uncertainty_reason": "",
                    "top_k": [{"class_name": sim_cls, "probability": 0.88}],
                }
            else:
                # Default to a realistic intra-crop confusion pair for vivid demonstration
                default_second = "Corn Gray leaf spot" if sim_cls == "Corn leaf blight" else (
                    "Potato leaf early blight" if sim_cls == "Potato leaf late blight" else (
                        "Apple rust leaf" if sim_cls == "Apple Scab Leaf" else "Tomato Early blight leaf"
                    )
                )
                sec_idx = all_classes.index(default_second) if default_second in all_classes else 1
                sim_cls2 = st.selectbox(
                    "Close Runner-Up Class (Candidate #2)",
                    all_classes,
                    index=sec_idx,
                    key="tab1_demo_runnerup",
                )
                sim_pred = {
                    "predicted_class": sim_cls,
                    "confidence": 0.49,
                    "is_uncertain": True,
                    "uncertainty_reason": f"Close calibrated margin between {sim_cls} (49.0%) and {sim_cls2} (41.0%).",
                    "top_k": [
                        {"class_name": sim_cls, "probability": 0.49},
                        {"class_name": sim_cls2, "probability": 0.41},
                    ],
                }
            fig = _plot_topk_probs(sim_pred["top_k"], "class_name", "Simulated Objective 1 Probabilities")
            st.pyplot(fig)
            plt.close(fig)

        advisory = advisor.advise_from_prediction(sim_pred, temp_c=temp_c, humidity_pct=humidity_pct)
        st.divider()
        _render_advisory_panel(advisory, advisor, key_prefix="tab1_demo")


def render_tab2_kb(advisor: TreatmentAdvisor) -> None:
    st.header("📚 Objective 2: Audited 27-Class Treatment & Prevention Knowledge Base")
    st.write(
        "Browse all **27 PlantDoc classes** (17 diseased + 10 healthy) curated from `llama2_data.csv`, "
        "`Dataset of Tomato Plant Diseases.csv`, and ICAR/Cornell/UC IPM extension references."
    )

    f1, f2, f3 = st.columns([1.2, 1.5, 1.3])
    filter_type = f1.selectbox("Filter Category", ["All (27)", "Diseased Only (17)", "Healthy Only (10)"])
    all_recs = list(advisor.kb.values())
    if filter_type.startswith("Diseased"):
        filtered = [r for r in all_recs if not r["is_healthy"]]
    elif filter_type.startswith("Healthy"):
        filtered = [r for r in all_recs if r["is_healthy"]]
    else:
        filtered = all_recs

    selected_cls = f2.selectbox("Select PlantDoc Class", [r["class_name"] for r in filtered])
    kb_temp = f3.slider("Simulate Temp (°C)", 5.0, 45.0, 22.0, 0.5, key="kb_temp")
    kb_rh = f3.slider("Simulate Humidity (%)", 15.0, 100.0, 85.0, 1.0, key="kb_rh")

    advisory = advisor.lookup_class(selected_cls, temp_c=kb_temp, humidity_pct=kb_rh)
    st.divider()
    _render_advisory_panel(advisory, advisor, key_prefix="tab2_kb")

    audit_path = PROJECT_ROOT / "artifacts" / "treatment" / "kb_audit_summary.json"
    if audit_path.exists():
        with open(audit_path, "r", encoding="utf-8") as f:
            kb_audit = json.load(f)
        with st.expander("🔍 Raw Dataset Audit Log (4 Agronomic Defects Caught & Fixed)"):
            for defect in kb_audit.get("audit_summary", {}).get("raw_data_defects_corrected", []):
                st.markdown(f"- {defect}")


def render_tab3_crop(recommender: CropRecommender) -> None:
    st.header("🌱 Objective 3: Explainable Crop Recommendation, Counterfactuals & Yield")
    st.write(
        "Enter field soil nutrients (`N, P, K, pH`) and local climate (`Temperature, Humidity, Rainfall`) "
        "to get Top-3 crop recommendations, live **SHAP & LIME explanations**, **'What-If' soil adjustment counterfactuals**, "
        "and **Indian state-level yield context**."
    )

    presets = {
        "Custom Input": None,
        "Rice (Monsoon Warm-Humid)": {"N": 90.0, "P": 42.0, "K": 43.0, "temperature": 21.0, "humidity": 82.0, "ph": 6.5, "rainfall": 203.0},
        "Maize (Moderate Loam)": {"N": 78.0, "P": 48.0, "K": 20.0, "temperature": 22.5, "humidity": 65.0, "ph": 6.2, "rainfall": 85.0},
        "Cotton (Warm Semi-Humid)": {"N": 118.0, "P": 46.0, "K": 20.0, "temperature": 24.0, "humidity": 80.0, "ph": 6.9, "rainfall": 80.0},
        "Chickpea (Rabi Dry-Cool)": {"N": 40.0, "P": 68.0, "K": 80.0, "temperature": 18.5, "humidity": 17.0, "ph": 7.3, "rainfall": 80.0},
        "Apple (Cool Temperate)": {"N": 20.0, "P": 134.0, "K": 200.0, "temperature": 22.5, "humidity": 92.0, "ph": 5.9, "rainfall": 112.0},
    }
    preset_choice = st.selectbox("Quick Agronomic Preset (optional)", list(presets.keys()), index=1)
    defaults = presets[preset_choice] or presets["Rice (Monsoon Warm-Humid)"]

    c1, c2, c3, c4 = st.columns(4)
    n_val = c1.number_input("Nitrogen — N (kg/ha)", 0.0, 150.0, float(defaults["N"]), 1.0)
    p_val = c2.number_input("Phosphorus — P (kg/ha)", 0.0, 150.0, float(defaults["P"]), 1.0)
    k_val = c3.number_input("Potassium — K (kg/ha)", 0.0, 210.0, float(defaults["K"]), 1.0)
    ph_val = c4.number_input("Soil pH", 3.5, 9.5, float(defaults["ph"]), 0.1)

    w1, w2, w3 = st.columns(3)
    temp_val = w1.number_input("Temperature (°C)", 5.0, 50.0, float(defaults["temperature"]), 0.5)
    hum_val = w2.number_input("Relative Humidity (%)", 5.0, 100.0, float(defaults["humidity"]), 1.0)
    rain_val = w3.number_input("Rainfall (mm)", 10.0, 350.0, float(defaults["rainfall"]), 2.0)

    s1, s2, s3 = st.columns([1.2, 1.0, 1.3])
    states_list = ["(All-India Summary)"] + (recommender.yield_bundle["states"] if recommender.yield_bundle else [])
    sel_state = s1.selectbox("Indian State (for Yield Context)", states_list, index=1 if len(states_list) > 1 else 0)
    seasons_list = ["Kharif", "Rabi", "Whole Year", "Summer", "Autumn", "Winter"]
    sel_season = s2.selectbox("Cropping Season", seasons_list, index=0)
    desired_crop = s3.selectbox(
        "What-If Target Crop (Soil Counterfactual)",
        ["(None)"] + recommender.class_names,
        index=(recommender.class_names.index("maize") + 1) if "maize" in recommender.class_names else 0,
    )

    include_lime = st.checkbox("Compute LIME Side-by-Side Comparison (~220 ms)", value=True)

    soil_weather = {
        "N": n_val,
        "P": p_val,
        "K": k_val,
        "temperature": temp_val,
        "humidity": hum_val,
        "ph": ph_val,
        "rainfall": rain_val,
    }

    res = recommender.recommend(
        soil_weather,
        top_k=3,
        include_lime=include_lime,
        desired_crop=None if desired_crop == "(None)" else desired_crop,
        state=None if sel_state == "(All-India Summary)" else sel_state,
        season=sel_season,
    )

    st.divider()
    top_col1, top_col2 = st.columns([1.1, 1.1])
    with top_col1:
        st.subheader(f"🏆 Recommended Crop: **{res.recommended_crop.title()}** ({res.confidence*100:.1f}%)")
        fig_top = _plot_topk_probs(res.top_k, "crop", "Top-3 Suitable Crops")
        st.pyplot(fig_top)
        plt.close(fig_top)

    with top_col2:
        st.subheader("🌾 Regional Indian Yield Context (1997–2020)")
        yctx = res.regional_yield_context or {}
        if yctx.get("available"):
            if "ml_estimated_yield_t_per_ha" in yctx:
                st.metric(
                    f"ML-Estimated Yield ({yctx['apy_crop_name']} in {yctx['state']}, {yctx['season_used']})",
                    f"{yctx['ml_estimated_yield_t_per_ha']:.2f} t/ha",
                )
            hist = yctx.get("historical")
            if hist:
                st.markdown(
                    f"""<div class="card-box">
                    <b>Historical State Benchmark ({hist['crop']} — {hist['state']}):</b><br/>
                    Median Yield: <b>{hist['median_yield']:.2f} t/ha</b> (IQR: {hist['p25_yield']:.2f}–{hist['p75_yield']:.2f} t/ha across {hist['records']} records)<br/>
                    Typical State Climate: {hist['avg_temp_c']}°C | {hist['avg_rainfall_mm']} mm/yr | {hist['avg_humidity_pct']}% RH
                    </div>""",
                    unsafe_allow_html=True,
                )
            elif "median_yield_t_per_ha" in yctx:
                st.metric(
                    f"All-India Median ({yctx['apy_crop_name']})",
                    f"{yctx['median_yield_t_per_ha']:.2f} t/ha",
                )
        else:
            st.info(yctx.get("reason", "Yield context unavailable for this crop."))

    # Dual XAI Charts
    st.subheader("🔎 Why This Crop? — Feature-Level Explainability (SHAP vs. LIME)")
    if res.lime_explanation is not None:
        x1, x2 = st.columns(2)
        with x1:
            fig_s = _plot_xai_bars(
                res.shap_explanation["contributions"],
                "shap_value",
                f"SHAP TreeExplainer ({res.shap_explanation['latency_ms']:.1f} ms)",
                "#2E7D32",
                "#C62828",
            )
            st.pyplot(fig_s)
            plt.close(fig_s)
        with x2:
            fig_l = _plot_xai_bars(
                res.lime_explanation["contributions"],
                "lime_weight",
                f"LIME Local Surrogate ({res.lime_explanation['latency_ms']:.1f} ms)",
                "#1565C0",
                "#D84315",
            )
            st.pyplot(fig_l)
            plt.close(fig_l)
    else:
        fig_s = _plot_xai_bars(
            res.shap_explanation["contributions"],
            "shap_value",
            f"SHAP TreeExplainer ({res.shap_explanation['latency_ms']:.1f} ms)",
            "#2E7D32",
            "#C62828",
        )
        st.pyplot(fig_s)
        plt.close(fig_s)

    # What-If Counterfactual Section
    if res.counterfactual is not None:
        cf = res.counterfactual
        st.divider()
        st.subheader(f"🧪 'What-If' Soil Adjustment Advisor → Target: **{cf.target_crop.title()}**")
        st.write(cf.summary)
        m1, m2, m3 = st.columns(3)
        m1.metric("Current Suitability", f"{cf.current_probability*100:.1f}%")
        m2.metric("Projected After Soil Fix", f"{cf.projected_probability*100:.1f}%")
        m3.metric("Local Climate Compatible?", "Yes ✅" if cf.weather_compatible else "Limited ⚠️")

        for w in cf.weather_warnings:
            st.warning(f"Climate Constraint (Uncontrollable): {w}")
        if cf.adjustments:
            st.markdown("**Minimum Recommended Soil Amendments (Weather Strictly Fixed):**")
            st.dataframe(pd.DataFrame(cf.adjustments)[["display_name", "current_value", "suggested_value", "delta", "unit", "action"]], width="stretch", hide_index=True)


def render_tab4_benchmarks() -> None:
    st.header("📊 System Benchmarks, Ablations & Audit Transparency (Viva View)")

    st.subheader("1. Objective 1 — Real-Field Crop Disease Detection (Leakage-Free PlantDoc Test, n = 225)")
    v_comp_path = PROJECT_ROOT / "artifacts" / "vision" / "final_model_comparison.csv"
    if v_comp_path.exists():
        st.dataframe(pd.read_csv(v_comp_path), width="stretch", hide_index=True)

    vc1, vc2 = st.columns(2)
    gal_path = PROJECT_ROOT / "artifacts" / "vision" / "gradcam_sample_gallery.png"
    cm_path = PROJECT_ROOT / "artifacts" / "vision" / "convnext_joint_plantdoc" / "test_1x_confusion_matrix.png"
    if gal_path.exists():
        vc1.image(str(gal_path), caption="Grad-CAM Lesion Localization & Uncertainty Gate Gallery", width="stretch")
    if cm_path.exists():
        vc2.image(str(cm_path), caption="Champion ConvNeXt-Tiny (82.67%) Confusion Matrix", width="stretch")

    st.divider()
    st.subheader("2. Objective 3 — Crop Classifier, Sensor-Noise Stress Test, SHAP vs. LIME & Yield")
    c_comp_path = PROJECT_ROOT / "artifacts" / "crop" / "crop_model_comparison.csv"
    if c_comp_path.exists():
        st.dataframe(pd.read_csv(c_comp_path), width="stretch", hide_index=True)

    cc1, cc2 = st.columns(2)
    noise_img = PROJECT_ROOT / "artifacts" / "crop" / "noise_robustness_curve.png"
    shap_img = PROJECT_ROOT / "artifacts" / "crop" / "shap_global_importance.png"
    if noise_img.exists():
        cc1.image(str(noise_img), caption="Sensor-Noise Robustness Stress Test (±5%–15% Jitter)", width="stretch")
    if shap_img.exists():
        cc2.image(str(shap_img), caption="Global SHAP Feature Importance (Random Forest Champion)", width="stretch")

    xai_path = PROJECT_ROOT / "artifacts" / "crop" / "xai_shap_vs_lime_comparison.json"
    y_comp_path = PROJECT_ROOT / "artifacts" / "crop" / "yield_model_comparison.csv"
    xc1, xc2 = st.columns(2)
    if xai_path.exists():
        with open(xai_path, "r", encoding="utf-8") as f:
            xc1.markdown("**SHAP vs. LIME Quantitative Agreement (44 Test Samples)**")
            xc1.json(json.load(f))
    if y_comp_path.exists():
        xc2.markdown("**Leakage-Free Regional Yield Benchmark (Temporal Split 1997–2016 → 2017–2020)**")
        xc2.dataframe(pd.read_csv(y_comp_path), width="stretch", hide_index=True)


def main() -> None:
    advisor = load_treatment_advisor()
    recommender = load_crop_recommender()
    render_top_header(advisor, recommender)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🍃 Leaf Diagnosis & IPM (Obj 1+2)",
            "📚 Treatment KB Explorer (Obj 2)",
            "🌱 Crop Recommender & XAI (Obj 3)",
            "📊 Benchmarks & Audit (Viva)",
        ]
    )
    with tab1:
        render_tab1_diagnosis(advisor)
    with tab2:
        render_tab2_kb(advisor)
    with tab3:
        render_tab3_crop(recommender)
    with tab4:
        render_tab4_benchmarks()


if __name__ == "__main__":
    main()
