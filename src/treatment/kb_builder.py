"""Build, audit, and validate the 27-class Objective 2 Treatment & Prevention Knowledge Base.

Usage:
    python -m src.treatment.kb_builder
"""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from src.vision.constants import PLANTDOC_CLASSES, PLANTDOC_CROP_MAP

from .schema import validate_knowledge_base

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KB_OUT = PROJECT_ROOT / "data" / "knowledge_base" / "disease_treatment_kb.json"
DEFAULT_AUDIT_OUT = PROJECT_ROOT / "artifacts" / "treatment" / "kb_audit_summary.json"

STANDARD_PPE_SAFETY = [
    "Wear protective gloves, long sleeves, goggles, and a mask when mixing or spraying any crop-protection product.",
    "Follow the product label's Pre-Harvest Interval (PHI) and avoid spraying during strong winds or active bee foraging hours.",
    "Rotate active ingredients across different FRAC/IRAC mode-of-action groups to prevent pathogen or pest resistance.",
]

HEALTHY_SAFETY = [
    "Do NOT apply preventive chemical pesticides on confirmed healthy foliage — unnecessary spraying harms pollinators, raises cost, and builds resistance.",
    "Continue weekly field scouting on both upper and lower leaf surfaces, especially after rain or high-humidity spells.",
]


def _make_healthy_record(
    class_name: str,
    crop: str,
    focus_diseases: str,
    care_tips: List[str],
    bio_tips: List[str],
) -> Dict[str, Any]:
    return {
        "class_name": class_name,
        "crop": crop,
        "disease_name": f"Healthy {crop} Leaf",
        "is_healthy": True,
        "pathogen_type": "None (Healthy)",
        "causal_agent": "None — no visible foliar disease symptoms detected",
        "severity_level": "None",
        "key_symptoms": [
            f"Uniform green {crop.lower()} leaf lamina without necrotic spots, powdery coating, rust pustules, or mosaic mottling.",
            "Intact leaf margins and normal turgor/vein coloration.",
        ],
        "distinguishing_features": (
            f"Healthy {crop.lower()} leaf tissue shows uniform pigmentation without lesions, halos, or sporulation; "
            f"re-inspect undersides if early {focus_diseases} is active nearby."
        ),
        "favorable_weather": {
            "summary": f"Routine scouting advised during warm, humid, or rainy periods when {focus_diseases} can emerge.",
            "temp_min_c": None,
            "temp_max_c": None,
            "humidity_min_pct": None,
            "spread_mechanism": "None (healthy tissue)",
        },
        "immediate_actions": [
            f"No disease treatment required — your {crop.lower()} leaf appears healthy.",
            f"Inspect older lower leaves and leaf undersides weekly for early signs of {focus_diseases}.",
        ],
        "cultural_preventive": care_tips,
        "biological_organic": bio_tips,
        "chemical_control": [],
        "chemical_note": "Healthy leaf confirmed — no chemical fungicide, bactericide, or insecticide is recommended.",
        "safety_precautions": list(HEALTHY_SAFETY),
        "sources": [
            "Curated Integrated Pest Management (IPM) Preventive Care Protocol (ICAR / UC IPM Extension Guidelines)",
            "Cross-checked against PlantDoc healthy class taxonomy (src/vision/constants.py)",
        ],
    }


def build_curated_records() -> Dict[str, Dict[str, Any]]:
    """Return the complete, agronomically audited 27-class PlantDoc treatment KB."""
    records: Dict[str, Dict[str, Any]] = {
        # ---------------------- 1. APPLE (3 classes) ----------------------
        "Apple Scab Leaf": {
            "class_name": "Apple Scab Leaf",
            "crop": "Apple",
            "disease_name": "Apple Scab",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Venturia inaequalis",
            "severity_level": "High",
            "key_symptoms": [
                "Olive-green to dark-brown velvety circular spots on upper and lower leaf surfaces.",
                "Lesions turn dark, leathery, and corky; severely affected leaves yellow and drop prematurely.",
            ],
            "distinguishing_features": (
                "Olive-to-black velvety scabby patches without the bright orange-yellow pustules seen in Apple rust."
            ),
            "favorable_weather": {
                "summary": "Cool to mild wet spring weather (16–24°C) with prolonged leaf wetness / RH >= 80%.",
                "temp_min_c": 16.0,
                "temp_max_c": 24.0,
                "humidity_min_pct": 80.0,
                "spread_mechanism": "Ascospores ejected from overwintered fallen leaves during rain + rain-splashed conidia.",
            },
            "immediate_actions": [
                "Prune dense interior shoots to improve orchard canopy airflow and speed leaf drying.",
                "Initiate protectant fungicide coverage before forecasted rain events during active infection periods.",
            ],
            "cultural_preventive": [
                "Rake and destroy or shred fallen apple leaves after autumn leaf drop to break overwintering inoculum.",
                "Plant scab-resistant cultivars (e.g., Liberty, Enterprise, Freedom) in new plantings.",
                "Avoid overhead irrigation; irrigate early morning at the root zone so foliage dries quickly.",
                "Apply a post-harvest foliar urea spray (5%) before leaf fall to accelerate leaf decomposition.",
            ],
            "biological_organic": [
                "Wettable sulfur (0.2%–0.3%) or potassium bicarbonate sprays as organic protectants.",
                "Bacillus subtilis or Trichoderma-based bio-fungicides applied preventively at 7–10 day intervals.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Captan 50% WP or Mancozeb 75% WP",
                    "dosage_and_interval": "2.0–2.5 g/L water at 10–14 day intervals from green-tip through petal fall.",
                    "target_role": "Broad-spectrum protectant fungicide (FRAC M04/M03)",
                },
                {
                    "active_ingredient": "Difenoconazole 25% EC or Myclobutanil 10% WP",
                    "dosage_and_interval": "0.5 mL/L (Difenoconazole) or 0.4 g/L (Myclobutanil) rotated with protectants during high pressure.",
                    "target_role": "Systemic/curative DMI fungicide (FRAC 3)",
                },
            ],
            "chemical_note": "Always tank-mix or alternate systemic DMI fungicides with multi-site protectants (Captan/Mancozeb) to delay resistance.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/llama2_data.csv (Record: Apple | Scab — cultural & sanitation protocol)",
                "ICAR-CITH / Cornell Apple IPM Guidelines (Venturia inaequalis fungicide rotation)",
            ],
        },
        "Apple leaf": _make_healthy_record(
            "Apple leaf",
            "Apple",
            "Apple Scab and Cedar Apple Rust",
            [
                "Maintain open-center canopy pruning for rapid post-rain leaf drying.",
                "Remove fallen orchard leaf litter after autumn harvest to keep fungal inoculum low.",
                "Apply balanced soil nutrition avoiding excessive late-season nitrogen flushes.",
            ],
            [
                "Encourage beneficial orchard predators and apply compost/mulch around drip lines (away from trunk).",
            ],
        ),
        "Apple rust leaf": {
            "class_name": "Apple rust leaf",
            "crop": "Apple",
            "disease_name": "Cedar Apple Rust",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Gymnosporangium juniperi-virginianae",
            "severity_level": "Moderate",
            "key_symptoms": [
                "Bright yellow-orange circular spots on upper leaf surfaces, often ringed with a reddish border.",
                "Tiny black dots (pycnia) in lesion centers and hair-like spore tubes (aecia) on leaf undersides.",
            ],
            "distinguishing_features": (
                "Distinctive bright orange-yellow spots with tubular underside aecia, unlike dark olive-black Apple Scab."
            ),
            "favorable_weather": {
                "summary": "Mild wet spring rains (10–24°C, RH >= 80%) when nearby cedar/juniper galls release teliospores.",
                "temp_min_c": 10.0,
                "temp_max_c": 24.0,
                "humidity_min_pct": 80.0,
                "spread_mechanism": "Wind-borne basidiospores carried from gelatinous galls on nearby eastern red cedar / juniper trees.",
            },
            "immediate_actions": [
                "Inspect nearby cedar/juniper ornamentals within 100–300 m and prune out brownish woody galls before spring rain.",
                "Apply a protectant fungicide during pink-bud through first-cover stages when spring rain occurs.",
            ],
            "cultural_preventive": [
                "Rake and dispose of fallen orchard debris and thin congested branches to improve canopy airflow.",
                "Remove or distance alternate juniper/cedar hosts where practical.",
                "Select rust-resistant apple cultivars for new orchard blocks.",
            ],
            "biological_organic": [
                "Preventive wettable sulfur (2 g/L water) or copper-based organic sprays at 7–10 day intervals during spring spore flights.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Azoxystrobin 23% SC",
                    "dosage_and_interval": "1.0 mL/L water at pink-bud to petal-fall stages (max 2 sequential sprays).",
                    "target_role": "Strobilurin protectant fungicide (FRAC 11)",
                },
                {
                    "active_ingredient": "Mancozeb 75% WP or Myclobutanil 10% WP",
                    "dosage_and_interval": "2.0 g/L (Mancozeb) or 0.4 g/L (Myclobutanil) on a 10–14 day spring schedule.",
                    "target_role": "Protectant / DMI rust-active fungicide (FRAC M03 / FRAC 3)",
                },
            ],
            "chemical_note": "Rust infections occur strictly in spring from juniper galls; summer leaf-to-leaf spread does not occur on apple.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/llama2_data.csv (Record: Apple | Cedar apple rust — sanitation & Azoxystrobin protocol)",
                "Cornell / Penn State Tree Fruit IPM Guide (Gymnosporangium juniperi-virginianae)",
            ],
        },
        # ---------------------- 2. BELL PEPPER (2 classes) ----------------------
        "Bell_pepper leaf": _make_healthy_record(
            "Bell_pepper leaf",
            "Bell pepper",
            "Bacterial Leaf Spot and Cercospora Leaf Spot",
            [
                "Use drip irrigation instead of overhead watering to keep pepper canopies dry.",
                "Rotate away from Solanaceous crops (tomato, potato, chilli, brinjal) for 2–3 seasons.",
                "Maintain wide row spacing and weed-free borders.",
            ],
            [
                "Seed treatment with Pseudomonas fluorescens (5–10 g/kg seed) before nursery sowing.",
            ],
        ),
        "Bell_pepper leaf spot": {
            "class_name": "Bell_pepper leaf spot",
            "crop": "Bell pepper",
            "disease_name": "Bell Pepper Bacterial / Cercospora Leaf Spot",
            "is_healthy": False,
            "pathogen_type": "Bacterium",
            "causal_agent": "Xanthomonas campestris pv. vesicatoria (primary) / Cercospora capsici",
            "severity_level": "High",
            "key_symptoms": [
                "Small, dark, water-soaked spots on leaves that turn dark brown/black with pale or yellow halos.",
                "Spots coalesce causing leaf yellowing, ragged margins, and severe defoliation exposing fruit to sunscald.",
            ],
            "distinguishing_features": (
                "Angular dark water-soaked bacterial spots (often greasy underside) vs. circular frog-eye tan centers if Cercospora."
            ),
            "favorable_weather": {
                "summary": "Warm, humid, rainy weather (24–30°C, RH >= 75%) with wind-driven rain splash.",
                "temp_min_c": 24.0,
                "temp_max_c": 30.0,
                "humidity_min_pct": 75.0,
                "spread_mechanism": "Infected seed/transplants, rain splash, overhead irrigation, and handling wet foliage.",
            },
            "immediate_actions": [
                "Stop overhead irrigation immediately and avoid working in the crop while leaves are wet.",
                "Remove and destroy heavily spotted lower leaves to reduce bacterial splash.",
            ],
            "cultural_preventive": [
                "Use certified pathogen-free seeds/transplants and 2–3 year crop rotation with non-Solanaceous crops (corrected from raw CSV typo).",
                "Provide wide plant spacing and mulching to prevent soil-to-leaf splash.",
                "Plow under or burn infected crop residue immediately after final harvest.",
            ],
            "biological_organic": [
                "Seed treatment with Pseudomonas fluorescens 1.5% WP at 5–10 g/kg seed prior to sowing.",
                "Foliar spray of Bacillus subtilis or copper-soap organic formulations at first symptom appearance.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Copper Oxychloride 50% WP or Copper Hydroxide",
                    "dosage_and_interval": "2.5 g/L water (500 g/acre) every 7–10 days during wet weather.",
                    "target_role": "Protectant bactericide/fungicide (FRAC M01)",
                },
                {
                    "active_ingredient": "Copper + Mancozeb 75% WP (tank mix)",
                    "dosage_and_interval": "Mancozeb 2.0 g/L combined with Copper Oxychloride improves efficacy against copper-tolerant strains and Cercospora.",
                    "target_role": "Broad-spectrum protectant synergy (FRAC M01 + M03)",
                },
            ],
            "chemical_note": "Copper sprays protect healthy new foliage; combine with Mancozeb if Cercospora frog-eye spots co-occur.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/llama2_data.csv (Records: Capsicum | Cercospora leaf spot & Green Chilli | Bacterial leaf spot — curated & Solanaceous rotation corrected)",
                "ICAR-IIHR Pepper Disease Management Guide",
            ],
        },
        # ---------------------- 3. BLUEBERRY & CHERRY (2 healthy classes) ----------------------
        "Blueberry leaf": _make_healthy_record(
            "Blueberry leaf",
            "Blueberry",
            "Mummy Berry, Anthracnose, and Leaf Spot",
            [
                "Maintain acidic well-drained soil (pH 4.5–5.5) with pine-bark or sawdust mulch.",
                "Prune older woody canes annually to promote airflow and sunlight penetration.",
                "Use drip irrigation and avoid wetting foliage late in the evening.",
            ],
            [
                "Encourage soil mycorrhizae and apply organic acidic mulch to suppress overwintering spores.",
            ],
        ),
        "Cherry leaf": _make_healthy_record(
            "Cherry leaf",
            "Cherry",
            "Cherry Leaf Spot and Powdery Mildew",
            [
                "Rake and remove fallen cherry leaves in autumn to minimize overwintering leaf-spot inoculum.",
                "Prune canopies for airflow and avoid overhead sprinkler wetting of leaves.",
                "Monitor leaf undersides for small purple-red spots during wet spring weeks.",
            ],
            [
                "Maintain orchard floor sanitation and beneficial insect habitat around tree rows.",
            ],
        ),
        # ---------------------- 4. CORN / MAIZE (3 diseased classes) ----------------------
        "Corn Gray leaf spot": {
            "class_name": "Corn Gray leaf spot",
            "crop": "Corn",
            "disease_name": "Corn Gray Leaf Spot (GLS)",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Cercospora zeae-maydis",
            "severity_level": "High",
            "key_symptoms": [
                "Small tan pinpoint spots with yellow halos that elongate into narrow, strictly rectangular gray-to-tan lesions.",
                "Lesions are sharply bounded by parallel leaf veins (blocky/rectangular edges) starting on lower leaves.",
            ],
            "distinguishing_features": (
                "Narrow, strictly rectangular gray-tan lesions confined between parallel veins (unlike the longer tapered cigar-shaped lesions of Northern Corn Leaf Blight)."
            ),
            "favorable_weather": {
                "summary": "Warm, very humid weather (22–30°C) with prolonged dew/fog (RH >= 90% for >12 hrs/day).",
                "temp_min_c": 22.0,
                "temp_max_c": 30.0,
                "humidity_min_pct": 85.0,
                "spread_mechanism": "Conidia splashed and wind-blown from infested corn stover left on the soil surface.",
            },
            "immediate_actions": [
                "Scout the ear leaf and leaves below it at VT–R1 (tasseling/silking); spray if lesions reach the ear leaf on susceptible hybrids.",
                "Assess field humidity/fog persistence—GLS accelerates rapidly in continuous-corn no-till fields.",
            ],
            "cultural_preventive": [
                "Rotate corn with non-host crops (soybean, wheat, legumes) for 1–2 years.",
                "Bury or manage infected corn crop residues after harvest to speed stover decomposition.",
                "Plant GLS-tolerant/resistant maize hybrids in humid river-bottom or fog-prone fields.",
            ],
            "biological_organic": [
                "Residue-decomposing microbial consortia (Trichoderma spp.) applied to post-harvest stover to reduce overwintering inoculum.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Azoxystrobin 18.2% + Cyproconazole 7.3% SC (or Azoxystrobin + Propiconazole)",
                    "dosage_and_interval": "1.5–2.0 mL/L water (200 mL/acre) applied at VT–R1 (tasseling to silking) if threshold is met.",
                    "target_role": "Dual-mode QoI + DMI foliar fungicide (FRAC 11 + FRAC 3)",
                },
                {
                    "active_ingredient": "Pyraclostrobin 13.3% + Epoxiconazole 5% SE",
                    "dosage_and_interval": "1.5 mL/L water as a single well-timed VT–R1 application under high disease pressure.",
                    "target_role": "Dual-mode strobilurin + triazole fungicide (FRAC 11 + FRAC 3)",
                },
            ],
            "chemical_note": "Economic return from foliar fungicides is highest at VT–R1 when protecting the ear leaf; avoid late R4+ sprays.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/llama2_data.csv (Record: Sweet Corn | Gray leaf spot — residue burial, rotation & Azoxystrobin+Cyproconazole)",
                "ICAR-IIMR / Purdue Extension Corn Disease Management Guide (Cercospora zeae-maydis)",
            ],
        },
        "Corn leaf blight": {
            "class_name": "Corn leaf blight",
            "crop": "Corn",
            "disease_name": "Northern Corn Leaf Blight (NCLB)",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Exserohilum turcicum (Setosphaeria turcica)",
            "severity_level": "High",
            "key_symptoms": [
                "Large, elongated, boat- or cigar-shaped grayish-green to tan lesions (2.5–15 cm long) on leaves.",
                "Dark olive-gray dusty fungal sporulation develops inside mature lesions during humid mornings.",
            ],
            "distinguishing_features": (
                "Large tapered cigar-shaped lesions (2.5–15 cm) that cross leaf veins, whereas Corn Gray Leaf Spot stays strictly rectangular and vein-bounded."
            ),
            "favorable_weather": {
                "summary": "Moderate temperatures (18–27°C) with heavy dew, fog, or frequent rain (RH >= 80%).",
                "temp_min_c": 18.0,
                "temp_max_c": 27.0,
                "humidity_min_pct": 80.0,
                "spread_mechanism": "Wind-borne and rain-splashed conidia from overwintered corn residue.",
            },
            "immediate_actions": [
                "Evaluate lesion severity on the upper canopy at VT–R1; protect the ear leaf if blight is advancing upward.",
                "Ensure balanced nitrogen/potassium nutrition—potassium deficiency worsens blight necrosis.",
            ],
            "cultural_preventive": [
                "Remove, bury, or incorporate infected maize crop debris after harvest.",
                "Practice 1–2 year crop rotation away from maize.",
                "Select resistant maize hybrids carrying Ht genes or high polygenic NCLB tolerance.",
            ],
            "biological_organic": [
                "Trichoderma viride or Bacillus subtilis foliar/residue treatments as preventive IPM supplements.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Kresoxim-methyl 44.3% SC",
                    "dosage_and_interval": "1.0 mL/L water applied at disease onset / VT–R1 stage.",
                    "target_role": "Strobilurin foliar fungicide (FRAC 11)",
                },
                {
                    "active_ingredient": "Pyraclostrobin 133 g/L + Epoxiconazole 50 g/L SE (or Mancozeb 75% WP)",
                    "dosage_and_interval": "1.5 mL/L (Pyraclostrobin+Epoxiconazole) or 2.5 g/L (Mancozeb) at 10–14 day interval if pressure remains high.",
                    "target_role": "Dual-mode systemic / protectant fungicide (FRAC 11+3 / M03)",
                },
            ],
            "chemical_note": "Dual-mode (QoI + DMI) sprays at tasseling protect grain fill; avoid spraying if lesions remain confined below the ear leaf after R3.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/llama2_data.csv (Record: Maize (Corn) | Northern corn blight — Kresoxim-methyl & Pyraclostrobin+Epoxiconazole)",
                "ICAR-IIMR Maize Pathology Extension Guide (Exserohilum turcicum)",
            ],
        },
        "Corn rust leaf": {
            "class_name": "Corn rust leaf",
            "crop": "Corn",
            "disease_name": "Corn Common Rust",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Puccinia sorghi",
            "severity_level": "Moderate",
            "key_symptoms": [
                "Small, elongated cinnamon-brown powdery pustules (uredinia) scattered on BOTH upper and lower leaf surfaces.",
                "Pustules rupture the leaf epidermis and leave brick-red/rust dust when rubbed with a finger.",
            ],
            "distinguishing_features": (
                "Raised powdery cinnamon-brown pustules on both leaf surfaces that rub off as rust dust (unlike flat necrotic tan/gray blight lesions)."
            ),
            "favorable_weather": {
                "summary": "Cool-to-mild humid conditions (16–23°C) with >6 hours of dew/leaf wetness (RH >= 80%).",
                "temp_min_c": 16.0,
                "temp_max_c": 23.0,
                "humidity_min_pct": 80.0,
                "spread_mechanism": "Long-distance wind-blown urediniospores arriving from warmer southern regions.",
            },
            "immediate_actions": [
                "Check hybrid susceptibility and growth stage—fungicide is rarely needed on resistant field corn but critical on sweet corn or seed-production plots.",
                "Trigger spray if >5–10% leaf area on upper leaves is covered before silking (VT/R1).",
            ],
            "cultural_preventive": [
                "Plant rust-resistant maize hybrids (primary and most cost-effective control).",
                "Avoid late planting, which exposes young susceptible foliage to peak seasonal wind-borne spore loads.",
                "Destroy volunteer maize plants and manage weeds (note: audited to remove erroneous tree-pruning text present in raw llama2_data.csv).",
            ],
            "biological_organic": [
                "Preventive wettable sulfur or neem-based bio-protectants in organic sweet-corn plots (monitor for phytotoxicity in high heat).",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Kresoxim-methyl 44.3% SC or Azoxystrobin 23% SC",
                    "dosage_and_interval": "1.0 mL/L water at early pustule emergence (pre-tassel / VT stage).",
                    "target_role": "Strobilurin rust fungicide (FRAC 11)",
                },
                {
                    "active_ingredient": "Mancozeb 75% WP or Propiconazole 25% EC",
                    "dosage_and_interval": "2.5 g/L (Mancozeb) or 1.0 mL/L (Propiconazole) repeated after 10–14 days only if cool wet weather persists.",
                    "target_role": "Protectant / triazole fungicide (FRAC M03 / FRAC 3)",
                },
            ],
            "chemical_note": "Hot dry weather (>29°C) naturally suppresses Common Rust; do not spray during sustained hot dry spells.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/llama2_data.csv (Record: Maize (Corn) | Corn rust — Kresoxim-methyl dosage; erroneous orchard-pruning text audited & corrected)",
                "ICAR-IIMR / Iowa State Extension Corn Common Rust IPM Guide (Puccinia sorghi)",
            ],
        },
        # ---------------------- 5. PEACH (1 healthy class) ----------------------
        "Peach leaf": _make_healthy_record(
            "Peach leaf",
            "Peach",
            "Peach Leaf Curl, Bacterial Spot, and Brown Rot",
            [
                "Maintain open-vase pruning for sunlight and rapid leaf drying.",
                "Apply dormant-season orchard sanitation (remove mummified fruit and fallen leaves).",
                "Avoid overhead wetting of foliage and monitor spring flushes for leaf puckering/reddening.",
            ],
            [
                "Apply well-rotted compost mulch and protect beneficial predatory mites/insects.",
            ],
        ),
        # ---------------------- 6. POTATO (2 diseased classes) ----------------------
        "Potato leaf early blight": {
            "class_name": "Potato leaf early blight",
            "crop": "Potato",
            "disease_name": "Potato Early Blight",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Alternaria solani",
            "severity_level": "Moderate",
            "key_symptoms": [
                "Dark brown circular-to-angular spots on older lower leaves displaying concentric target-board rings.",
                "Yellow chlorotic halos surround expanding spots; leaves eventually brown, dry, and drop from the base upward.",
            ],
            "distinguishing_features": (
                "Dry brown lesions with distinct concentric 'bullseye/target-ring' patterns on older lower leaves—no white fuzzy underside mold (unlike Late Blight)."
            ),
            "favorable_weather": {
                "summary": "Warm temperatures (24–29°C) with alternating wet/dry cycles, heavy dew, or RH >= 70%.",
                "temp_min_c": 24.0,
                "temp_max_c": 29.0,
                "humidity_min_pct": 70.0,
                "spread_mechanism": "Wind and rain-splashed spores surviving in infected potato/tomato debris and soil.",
            },
            "immediate_actions": [
                "Maintain adequate soil moisture and balanced nitrogen/potassium—nutrient-stressed plants succumb much faster to Early Blight.",
                "Start protectant fungicide sprays when spots appear on lower foliage during tuber bulking.",
            ],
            "cultural_preventive": [
                "Practice 2–3 year crop rotation with non-Solanaceous crops (cereals, pulses).",
                "Collect and destroy/burn infected potato haulms and crop debris after harvest.",
                "Plant tolerant cultivars (e.g., Kufri Naveen, Kufri Sindhuri, Kufri Jeevan).",
                "Use drip or furrow irrigation rather than evening overhead sprinklers.",
            ],
            "biological_organic": [
                "Apply Bacillus subtilis at 1 kg/acre or Trichoderma harzianum (corrected from raw CSV typo 'Trichogramsma') at 1 kg/acre in soil/foliar IPM.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Azoxystrobin 11% + Tebuconazole 18.3% SC",
                    "dosage_and_interval": "1.0–1.5 mL/L water at 10–14 day intervals during active disease spread.",
                    "target_role": "Dual-mode QoI + DMI fungicide (FRAC 11 + FRAC 3)",
                },
                {
                    "active_ingredient": "Mancozeb 75% WP or Chlorothalonil 75% WP",
                    "dosage_and_interval": "2.0–2.5 g/L water on a 7–10 day protectant rotation.",
                    "target_role": "Multi-site protectant fungicide (FRAC M03 / M05)",
                },
            ],
            "chemical_note": "Avoid more than 2 consecutive strobilurin (Azoxystrobin) sprays; alternate with Mancozeb or Chlorothalonil.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/llama2_data.csv (Record: Potato | Early blight — Kufri cultivars, bio-agents & Azoxystrobin+Tebuconazole; corrected biological spelling)",
                "ICAR-CPRI Shimla Potato Disease Management Guidelines (Alternaria solani)",
            ],
        },
        "Potato leaf late blight": {
            "class_name": "Potato leaf late blight",
            "crop": "Potato",
            "disease_name": "Potato Late Blight",
            "is_healthy": False,
            "pathogen_type": "Oomycete",
            "causal_agent": "Phytophthora infestans",
            "severity_level": "Critical",
            "key_symptoms": [
                "Large, irregular, water-soaked pale-green to dark brown/black blotches starting at leaf tips or margins.",
                "Delicate white cottony mold growth appears around lesion edges on the underside during cool humid mornings.",
            ],
            "distinguishing_features": (
                "Fast-expanding irregular water-soaked black-brown blotches with white cottony underside growth in cool wet weather—lacks Early Blight's concentric target rings."
            ),
            "favorable_weather": {
                "summary": "Cool, wet, overcast weather (12–23°C, peak 15–22°C) with high humidity (RH >= 85%) or fog/rain.",
                "temp_min_c": 12.0,
                "temp_max_c": 23.0,
                "humidity_min_pct": 85.0,
                "spread_mechanism": "Airborne sporangia traveling kilometers in cool humid winds + infected seed tubers and cull piles.",
            },
            "immediate_actions": [
                "ACT IMMEDIATELY — Late Blight can defoliate an entire potato field within 5–7 days under cool wet weather.",
                "Apply a translaminar/oomycete-specific fungicide immediately and stop overhead irrigation.",
                "Destroy nearby cull piles and volunteer potato plants that act as primary inoculum.",
            ],
            "cultural_preventive": [
                "Use certified blight-free seed tubers and well-drained fields with high ridges during earthing-up to shield tubers from spores.",
                "Avoid excessive nitrogen fertilization and waterlogging.",
                "Do not grow potatoes adjacent to tomatoes; rotate 2–3 years with non-Solanaceous crops.",
                "Dehaulm (kill vines) 10–14 days before harvest if foliage is infected to prevent tuber rot.",
            ],
            "biological_organic": [
                "Preventive soil/foliar application of Bacillus subtilis (1 kg/acre) or Pseudomonas fluorescens (2 kg/acre) alongside copper protectants in organic systems.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Cymoxanil 8% + Mancozeb 64% WP (or Metalaxyl-M + Mancozeb)",
                    "dosage_and_interval": "2.5–3.0 g/L water immediately at first blight forecast/symptom, repeated every 7 days in wet spells.",
                    "target_role": "Curative/systemic oomycete + protectant combo (FRAC 27/4 + M03)",
                },
                {
                    "active_ingredient": "Dimethomorph 50% WP + Mancozeb (or Amisulbrom 20% SC)",
                    "dosage_and_interval": "1.0 g/L Dimethomorph + 2.0 g/L Mancozeb (or Amisulbrom 0.75 mL/L) rotated every 7–10 days.",
                    "target_role": "Anti-sporulant oomycete fungicide (FRAC 40 / FRAC 21)",
                },
            ],
            "chemical_note": "Standard triazole fungicides do NOT control oomycetes like Phytophthora infestans — always use oomycete-active formulations.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/llama2_data.csv (Record: Potato | Late blight — high ridging, bio-agents & oomycete control)",
                "ICAR-CPRI Late Blight Advisory & Cornell Vegetable IPM (Phytophthora infestans)",
            ],
        },
        # ---------------------- 7. RASPBERRY & SOYABEAN (2 healthy classes) ----------------------
        "Raspberry leaf": _make_healthy_record(
            "Raspberry leaf",
            "Raspberry",
            "Anthracnose, Spur Blight, and Leaf Rust",
            [
                "Remove spent floricanes right after harvest and thin primocanes to maximize airflow.",
                "Use drip irrigation and control weeds along the cane row.",
                "Keep plantings away from wild brambles that harbor viruses and rust.",
            ],
            [
                "Maintain organic straw/woodchip mulch and monitor canes for purple-rimmed lesions.",
            ],
        ),
        "Soyabean leaf": _make_healthy_record(
            "Soyabean leaf",
            "Soybean",
            "Soybean Rust, Frogeye Leaf Spot, and Bacterial Blight",
            [
                "Rotate soybean with maize or cereal crops to prevent residue-borne foliar pathogens.",
                "Use certified fungicide/Rhizobium-treated seed and well-drained fields.",
                "Scout lower canopy leaves around R1–R3 flowering/pod-set during humid weather.",
            ],
            [
                "Inoculate seeds with Bradyrhizobium japonicum and Trichoderma viride for root vigor.",
            ],
        ),
        # ---------------------- 8. SQUASH (1 diseased class) ----------------------
        "Squash Powdery mildew leaf": {
            "class_name": "Squash Powdery mildew leaf",
            "crop": "Squash",
            "disease_name": "Squash Powdery Mildew",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Podosphaera xanthii / Erysiphe cichoracearum",
            "severity_level": "Moderate",
            "key_symptoms": [
                "White, talcum-powder-like circular fungal patches appearing on both upper and lower leaf surfaces and petioles.",
                "Infected leaves turn yellow, wither, and dry prematurely, reducing fruit size and sugar quality.",
            ],
            "distinguishing_features": (
                "Unmistakable white powdery surface coating on upper/lower leaves (unlike angular wet underside patches of Downy Mildew)."
            ),
            "favorable_weather": {
                "summary": "Warm, dry-day / humid-night conditions (20–30°C, RH >= 50–70% — thrives even WITHOUT free leaf rain!).",
                "temp_min_c": 20.0,
                "temp_max_c": 30.0,
                "humidity_min_pct": 55.0,
                "spread_mechanism": "Airborne conidia dispersed by wind; dense shaded foliage accelerates outbreaks.",
            },
            "immediate_actions": [
                "Ensure spray coverage reaches the UNDERSIDES of older shaded leaves where colonies start.",
                "Remove heavily whitened senescent basal leaves to reduce airborne spore clouds.",
            ],
            "cultural_preventive": [
                "Avoid overhead watering and overcrowded planting; maximize sun and airflow through the vine canopy.",
                "Grow powdery-mildew-resistant squash varieties.",
                "Remove cucurbit weeds and destroy vine debris promptly after harvest.",
            ],
            "biological_organic": [
                "Ampelomyces quisqualis (microbial mycoparasite powder 1 kg/acre or liquid 1 L/acre — spelling corrected from raw CSV).",
                "Neem oil (0.5%) or potassium bicarbonate (3–5 g/L water) sprayed early morning/evening.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Wettable Sulfur 80% WP",
                    "dosage_and_interval": "2.0 g/L water (0.2%) every 7–10 days (do NOT spray when temperatures exceed 32°C to avoid leaf burn).",
                    "target_role": "Contact protectant/eradicant fungicide (FRAC M02)",
                },
                {
                    "active_ingredient": "Myclobutanil 10% WP or Azoxystrobin 23% SC",
                    "dosage_and_interval": "0.5 g/L (Myclobutanil) or 1.0 mL/L (Azoxystrobin) rotated every 10–14 days for systemic underside protection.",
                    "target_role": "Systemic DMI / QoI fungicide (FRAC 3 / FRAC 11)",
                },
            ],
            "chemical_note": "Avoid spraying sulfur on cucurbits in temperatures >32°C or within 14 days of oil sprays to prevent phytotoxic scorching.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/llama2_data.csv (Record: Squash | Powdery mildew — Ampelomyces quisqualis & Wettable sulfur 0.2%)",
                "Cornell Cucurbit IPM Guidelines (Podosphaera xanthii)",
            ],
        },
        # ---------------------- 9. STRAWBERRY (1 healthy class) ----------------------
        "Strawberry leaf": _make_healthy_record(
            "Strawberry leaf",
            "Strawberry",
            "Common Leaf Spot, Leaf Scorch, and Gray Mold",
            [
                "Use raised plastic-mulched beds with drip irrigation to keep foliage and berries dry.",
                "Renovate beds post-harvest and remove dead overwintered leaves.",
                "Maintain proper plant spacing for rapid morning dew evaporation.",
            ],
            [
                "Apply Trichoderma-enriched compost during bed preparation to suppress soil-borne fungi.",
            ],
        ),
        # ---------------------- 10. TOMATO (8 classes: 7 diseased + 1 healthy) ----------------------
        "Tomato Early blight leaf": {
            "class_name": "Tomato Early blight leaf",
            "crop": "Tomato",
            "disease_name": "Tomato Early Blight",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Alternaria solani",
            "severity_level": "High",
            "key_symptoms": [
                "Roughly round dark-brown spots on lower older leaves expanding into concentric target-board rings.",
                "Distinct yellow halos form around lesions; lower leaves progressively yellow, dry, and defoliate.",
            ],
            "distinguishing_features": (
                "Large dark-brown lesions with concentric target rings and yellow halos (larger and ringed, unlike tiny pinhead gray-centered Septoria spots or greasy Bacterial spot)."
            ),
            "favorable_weather": {
                "summary": "Warm, humid weather (23–29°C) with frequent dew/rain splash (RH >= 70%).",
                "temp_min_c": 23.0,
                "temp_max_c": 29.0,
                "humidity_min_pct": 70.0,
                "spread_mechanism": "Rain-splashed and wind-borne spores from soil debris and infected lower leaves.",
            },
            "immediate_actions": [
                "Prune lower leaves and stems touching the soil surface to break soil-to-canopy splash.",
                "Switch from overhead watering to drip/furrow irrigation and mulch beneath plants.",
            ],
            "cultural_preventive": [
                "Use certified disease-free seeds and stake/space tomato rows for sunlight and airflow.",
                "Rotate 2–3 years with non-Solanaceous crops (avoid following potato/eggplant/pepper).",
                "Remove and destroy infected crop residues at end of season.",
            ],
            "biological_organic": [
                "Soil application of Pseudomonas fluorescens (1 kg/acre) or Trichoderma viride (1 kg/acre) mixed with 20 kg FYM at 30 days after transplanting.",
                "Foliar Bacillus subtilis or organic copper-hydroxide sprays on a 7–10 day schedule.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Chlorothalonil 75% WP or Mancozeb 75% WP",
                    "dosage_and_interval": "2.0–2.5 g/L water every 7–10 days starting at first blight spot.",
                    "target_role": "Multi-site protectant fungicide (FRAC M05 / M03)",
                },
                {
                    "active_ingredient": "Azoxystrobin 23% SC (or Copper Hydroxide)",
                    "dosage_and_interval": "1.0 mL/L (Azoxystrobin, max 2 consecutive sprays) or Copper Hydroxide on a 10-day rotation.",
                    "target_role": "Strobilurin / protectant fungicide (FRAC 11 / M01)",
                },
            ],
            "chemical_note": "Never apply more than two consecutive sprays of Azoxystrobin (FRAC 11) before rotating to Chlorothalonil or Mancozeb.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/Dataset of Tomato Plant Diseases.csv (Record: Early Blight — symptoms, 24–29°C window, copper/chlorothalonil/azoxystrobin)",
                "data/raw/treatment/llama2_data.csv (Record: Tomato Country | Early blight — Trichoderma viride & Pseudomonas fluorescens)",
            ],
        },
        "Tomato Septoria leaf spot": {
            "class_name": "Tomato Septoria leaf spot",
            "crop": "Tomato",
            "disease_name": "Tomato Septoria Leaf Spot",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Septoria lycopersici",
            "severity_level": "High",
            "key_symptoms": [
                "Numerous small (1–3 mm) circular spots with dark-brown margins and light gray/tan centers on lower leaves.",
                "Tiny black pepper-like dots (pycnidia fruiting bodies) visible inside mature gray spot centers.",
            ],
            "distinguishing_features": (
                "Many small circular spots with pale gray centers containing tiny black dots (pycnidia)—unlike concentric rings of Early Blight or dark angular greasy Bacterial Spot."
            ),
            "favorable_weather": {
                "summary": "Warm, wet weather (20–25°C) with frequent rain splash or overhead irrigation (RH >= 75%).",
                "temp_min_c": 20.0,
                "temp_max_c": 25.0,
                "humidity_min_pct": 75.0,
                "spread_mechanism": "Water-splashed spores from overwintered tomato debris, stakes, and Solanaceous weeds (e.g., horsenettle).",
            },
            "immediate_actions": [
                "Prune and bag heavily spotted lower leaves immediately (work only when foliage is completely dry).",
                "Apply straw or plastic mulch to stop rain from splashing soil spores onto leaves.",
            ],
            "cultural_preventive": [
                "Rotate 2–3 years away from tomatoes and eliminate Solanaceous weeds around field borders.",
                "Stake plants upright and use drip irrigation instead of overhead watering.",
                "Sanitize cages/stakes between seasons and burn/bury crop debris after harvest.",
            ],
            "biological_organic": [
                "Soil application of Trichoderma viride (1 kg/acre) or Pseudomonas fluorescens (1 kg/acre) with 20 kg FYM.",
                "Organic copper-based protectants sprayed every 7–10 days during wet weather.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Chlorothalonil 75% WP or Mancozeb 75% WP",
                    "dosage_and_interval": "2.0–2.5 g/L water on a 7–10 day protectant schedule covering lower and mid canopy.",
                    "target_role": "Multi-site protectant fungicide (FRAC M05 / M03)",
                },
                {
                    "active_ingredient": "Azoxystrobin 23% SC or Copper Oxychloride 50% WP",
                    "dosage_and_interval": "1.0 mL/L (Azoxystrobin) or 2.5 g/L (Copper) rotated with Chlorothalonil.",
                    "target_role": "Strobilurin / copper protectant (FRAC 11 / M01)",
                },
            ],
            "chemical_note": "Septoria rarely infects tomato fruit directly, but severe defoliation causes sunscald and yield loss—protect foliage early.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/Dataset of Tomato Plant Diseases.csv (Record: Septoria — symptoms & pycnidia features)",
                "data/raw/treatment/llama2_data.csv (Record: Tomato Country | Septoria leaf spot — Trichoderma/Pseudomonas IPM)",
            ],
        },
        "Tomato leaf": _make_healthy_record(
            "Tomato leaf",
            "Tomato",
            "Early Blight, Septoria, Late Blight, and Leaf Curl Virus",
            [
                "Stake/trellis plants, prune bottom leaves touching soil, and apply mulch.",
                "Use drip irrigation at the root zone and rotate away from Solanaceous crops for 2–3 years.",
                "Install yellow sticky traps to monitor whiteflies and aphids early.",
            ],
            [
                "Enrich soil with Trichoderma viride + Pseudomonas fluorescens in well-decomposed FYM at transplanting.",
            ],
        ),
        "Tomato leaf bacterial spot": {
            "class_name": "Tomato leaf bacterial spot",
            "crop": "Tomato",
            "disease_name": "Tomato Bacterial Spot",
            "is_healthy": False,
            "pathogen_type": "Bacterium",
            "causal_agent": "Xanthomonas perforans / X. euvesicatoria / X. vesicatoria",
            "severity_level": "High",
            "key_symptoms": [
                "Small, irregular-to-angular dark brown/black water-soaked spots (<3 mm) appearing greasy on undersides.",
                "Spots lack concentric rings and pycnidia; heavy infection causes blighted scorched leaf margins and raised scabby fruit specks.",
            ],
            "distinguishing_features": (
                "Small angular greasy dark-black spots without gray centers/black dots (Septoria) or concentric target rings (Early Blight)."
            ),
            "favorable_weather": {
                "summary": "Warm-to-hot rainy weather (24–32°C, RH >= 80%) with wind-driven rain or overhead irrigation.",
                "temp_min_c": 24.0,
                "temp_max_c": 32.0,
                "humidity_min_pct": 80.0,
                "spread_mechanism": "Contaminated seed/transplants, rain splash, aerosols, and hands/tools working in wet fields.",
            },
            "immediate_actions": [
                "Stay out of wet tomato fields to prevent rapid mechanical spread down rows.",
                "Switch immediately to fixed copper + Mancozeb protectant tank-mixes (standard fungicides alone do NOT kill bacteria).",
            ],
            "cultural_preventive": [
                "Use certified pathogen-free seeds/seedlings (hot-water seed treatment at 50°C for 25 min if saving seed).",
                "Rotate 2–3 years with non-Solanaceous crops and remove volunteer tomato/pepper plants.",
                "Disinfect pruning shears and stakes with 1% bleach or 70% ethanol.",
            ],
            "biological_organic": [
                "Pseudomonas fluorescens seed/nursery treatment and Bacillus amyloliquefaciens foliar bio-bactericides.",
                "Copper-based organic bactericides applied preventively before rain.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Copper Hydroxide / Copper Oxychloride 50% WP + Mancozeb 75% WP",
                    "dosage_and_interval": "Copper 2.5 g/L + Mancozeb 2.0 g/L tank-mixed every 7 days during warm rainy weather.",
                    "target_role": "Synergistic bactericide + protectant (FRAC M01 + M03)",
                },
                {
                    "active_ingredient": "Streptocycline (where locally permitted; nursery/early stage only)",
                    "dosage_and_interval": "100 ppm seed dip (30 min) or 0.1 g/L foliar only as per local agricultural regulation — avoid overuse due to resistance.",
                    "target_role": "Targeted agricultural bactericide",
                },
            ],
            "chemical_note": "Regular systemic fungicides (Azoxystrobin, Tebuconazole) do NOT treat bacterial spot—use Copper + Mancozeb tank-mixes.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/llama2_data.csv (Record: Tomato Country | Bacterial leaf spot — seed/sanitation protocol; audited to remove corrupted dosage typos)",
                "ICAR-IIHR / UF-IFAS Tomato Bacterial Spot IPM Guide (Xanthomonas spp.)",
            ],
        },
        "Tomato leaf late blight": {
            "class_name": "Tomato leaf late blight",
            "crop": "Tomato",
            "disease_name": "Tomato Late Blight",
            "is_healthy": False,
            "pathogen_type": "Oomycete",
            "causal_agent": "Phytophthora infestans",
            "severity_level": "Critical",
            "key_symptoms": [
                "Large, irregular water-soaked pale-green to dark brown/black blotches on leaves and dark stem lesions.",
                "White fuzzy fungal-like sporulation rings appear on leaf undersides in cool, humid conditions; rapidly rots stems and green fruit.",
            ],
            "distinguishing_features": (
                "Rapidly expanding dark greasy blotches with white cottony underside growth and blackened stems in cool wet weather—unlike dry concentric Early Blight."
            ),
            "favorable_weather": {
                "summary": "Cool, wet, cloudy weather (12–23°C, fastest spread at 18–23°C) with RH >= 85% or persistent dew/rain.",
                "temp_min_c": 12.0,
                "temp_max_c": 23.0,
                "humidity_min_pct": 85.0,
                "spread_mechanism": "Wind-borne sporangia spreading rapidly from infected potato or tomato fields.",
            },
            "immediate_actions": [
                "ACT IMMEDIATELY — remove and bag severely blighted plants/leaves and apply an oomycete-specific fungicide.",
                "Avoid overhead watering and ensure field drainage to prevent waterlogging.",
            ],
            "cultural_preventive": [
                "Never cultivate tomatoes adjacent to potatoes; maintain 2–3 year rotation with non-Solanaceous crops.",
                "Use late-blight-resistant tomato cultivars and balanced silicate/potassium fertilization.",
                "Remove and destroy all crop debris and volunteer Solanaceous plants post-harvest.",
            ],
            "biological_organic": [
                "Soil application of Trichoderma viride / Bacillus subtilis and preventive copper sprays in organic production (protectant only).",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Ametoctradin 27% + Dimethomorph 20.27% SC (or Cymoxanil 8% + Mancozeb 64% WP)",
                    "dosage_and_interval": "2.0 mL/L (Ametoctradin+Dimethomorph) or 2.5 g/L (Cymoxanil+Mancozeb) every 7 days during cool wet periods.",
                    "target_role": "Oomycete-specific translaminar + protectant (FRAC 45+40 / 27+M03)",
                },
                {
                    "active_ingredient": "Mancozeb 75% WP or Azoxystrobin 8.3% + Mancozeb 66.7% WG",
                    "dosage_and_interval": "2.5 g/L water on a 7-day preventive schedule rotated with Dimethomorph/Cymoxanil.",
                    "target_role": "Protectant oomycete fungicide (FRAC M03 / 11+M03)",
                },
            ],
            "chemical_note": "Use oomycete-specific fungicides (Dimethomorph, Cymoxanil, Mancozeb); avoid relying solely on copper once blight is actively spreading.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/Dataset of Tomato Plant Diseases.csv (Record: Late Blight — 12–23°C window, Ametoctradin+Dimethomorph, potato separation)",
                "data/raw/treatment/llama2_data.csv (Record: Tomato Country | Late blight — Mancozeb 75% WP 2.5 g/L & drainage)",
            ],
        },
        "Tomato leaf mosaic virus": {
            "class_name": "Tomato leaf mosaic virus",
            "crop": "Tomato",
            "disease_name": "Tomato Mosaic Virus (ToMV)",
            "is_healthy": False,
            "pathogen_type": "Virus",
            "causal_agent": "Tomato mosaic virus (Tobamovirus)",
            "severity_level": "High",
            "key_symptoms": [
                "Alternating light-green and dark-green mosaic mottling across leaflets.",
                "Distorted, narrowed ('fern-leaf' / shoestring) or curled leaves with overall plant stunting and uneven fruit ripening.",
            ],
            "distinguishing_features": (
                "Light/dark green mosaic patchwork and narrow distorted leaves WITHOUT powdery mold or necrotic target spots; unlike TYLCV, leaves show crisp green mottling rather than upward cup-curling with yellow margins."
            ),
            "favorable_weather": {
                "summary": "Temperature-independent mechanical spread — transmits rapidly via hands, tools, clothing, seed coats, and tobacco contact.",
                "temp_min_c": None,
                "temp_max_c": None,
                "humidity_min_pct": None,
                "spread_mechanism": "Mechanical contact (hands, pruning tools, clothing, plant-to-plant rubbing) and contaminated seed/soil debris.",
            },
            "immediate_actions": [
                "NO CHEMICAL CURE EXISTS — immediately uproot and bag infected plants before touching healthy neighbors.",
                "Wash hands thoroughly with soap/milk powder solution and dip pruning tools in 10% trisodium phosphate (TSP) or 1% bleach between plants.",
            ],
            "cultural_preventive": [
                "Plant ToMV-resistant tomato varieties (carrying Tm-2^2 resistance gene) and certified virus-free seed.",
                "Prohibit smoking/chewing tobacco near tomato nurseries and fields (tobacco carries closely related TMV).",
                "Treat suspect saved seed in 10% trisodium phosphate (Na3PO4) for 15 min or 1% sodium hypochlorite for 10 min, then rinse thoroughly.",
                "Rotate away from Solanaceous crops for 2+ years and remove all root/stem debris.",
            ],
            "biological_organic": [
                "Skim-milk spray (10%–20% milk in water) on hands/tools and seedlings before transplanting helps inactivate surface tobamovirus particles.",
            ],
            "chemical_control": [],
            "chemical_note": (
                "NO FUNGICIDE OR PESTICIDE CURES VIRAL INFECTIONS. (Audited & corrected: raw llama2_data.csv erroneously suggested Copper Oxychloride, "
                "which is completely ineffective against Tomato Mosaic Virus; focus strictly on rogueing, tool sanitation, and resistant cultivars.)"
            ),
            "safety_precautions": [
                "Do NOT waste money spraying copper or chemical fungicides on viral mosaic — they cannot cure ToMV.",
                "Wear disposable gloves when removing infected plants and avoid brushing healthy rows afterward.",
            ],
            "sources": [
                "data/raw/treatment/Dataset of Tomato Plant Diseases.csv (Record: Mosaic Virus — confirmed 'Fungicides will NOT treat this viral disease', 10% Na3PO4 / 1% NaOCl seed sanitation)",
                "Audit Correction Note: Removed erroneous Copper Oxychloride spray from raw data/raw/treatment/llama2_data.csv (Tomato Country | Tomato mosaic virus)",
            ],
        },
        "Tomato leaf yellow virus": {
            "class_name": "Tomato leaf yellow virus",
            "crop": "Tomato",
            "disease_name": "Tomato Yellow Leaf Curl Virus (TYLCV)",
            "is_healthy": False,
            "pathogen_type": "Virus",
            "causal_agent": "Tomato yellow leaf curl virus (Begomovirus, vectored by silverleaf whitefly Bemisia tabaci)",
            "severity_level": "Critical",
            "key_symptoms": [
                "New upper leaves are small, severely curled upward (cup-shaped) with pronounced yellowing along margins and between veins.",
                "Plants become stunted and bushy with severe flower drop and minimal fruit set if infected early.",
            ],
            "distinguishing_features": (
                "Upward spoon/cup-shaped curling and yellow margins concentrated on stunted new top growth, typically accompanied by tiny whiteflies under leaves."
            ),
            "favorable_weather": {
                "summary": "Warm-to-hot, dry tropical/subtropical weather (25–38°C) that triggers rapid whitefly (Bemisia tabaci) population booms.",
                "temp_min_c": 25.0,
                "temp_max_c": 38.0,
                "humidity_min_pct": 30.0,
                "spread_mechanism": "Transmitted exclusively by silverleaf whiteflies (Bemisia tabaci); NOT spread by hand contact or rain.",
            },
            "immediate_actions": [
                "NO CURE FOR INFECTED PLANTS — immediately uproot and bag early-infected plants to remove virus reservoirs.",
                "Deploy yellow sticky traps (15–20/acre) immediately and begin whitefly vector suppression on remaining healthy plants.",
            ],
            "cultural_preventive": [
                "Grow TYLCV-resistant tomato hybrids carrying Ty-1 / Ty-2 / Ty-3 resistance genes.",
                "Raise seedlings inside 40–50 mesh insect-proof nylon net houses and use reflective silver mulch to repel whiteflies.",
                "Remove alternate weed hosts (e.g., Abutilon indicum, Datura, Solanum nigrum) around field borders.",
                "Maintain a 3–4 week tomato-free break between cropping cycles.",
            ],
            "biological_organic": [
                "Foliar spray of Lecanicillium (Verticillium) lecanii at 2–3 mL/L water during humid evenings to parasitize whiteflies.",
                "Azadirachtin (Neem oil 1500 ppm at 3 mL/L) + insecticidal soap targeting leaf undersides.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Imidacloprid 17.8% SL or Thiamethoxam 25% WG (vector control ONLY)",
                    "dosage_and_interval": "0.5 mL/L (Imidacloprid) or 0.5 g/L (Thiamethoxam) in nursery/early vegetative stage to suppress whitefly vectors.",
                    "target_role": "Whitefly vector insecticide (IRAC 4A — does NOT cure virus)",
                },
                {
                    "active_ingredient": "Spiromesifen 22.9% SC or Diafenthiuron 50% WP (vector rotation)",
                    "dosage_and_interval": "1.0 mL/L (Spiromesifen) rotated with neonicotinoids to prevent whitefly resistance.",
                    "target_role": "Whitefly nymph/adult vector control (IRAC 23 / 12A)",
                },
            ],
            "chemical_note": "Insecticides target ONLY the whitefly vector (Bemisia tabaci) to protect uninfected plants — fungicides do NOT work and infected plants cannot be cured.",
            "safety_precautions": [
                "Do NOT spray neonicotinoids (Imidacloprid/Thiamethoxam) during tomato flowering when bees are actively foraging.",
                *STANDARD_PPE_SAFETY,
            ],
            "sources": [
                "data/raw/treatment/Dataset of Tomato Plant Diseases.csv (Record: Yellow Leaf Curl Virus — Ty-1/2/3 cultivars, whitefly nets, vector management)",
                "data/raw/treatment/llama2_data.csv (Record: Tomato Country | Leaf curl virus — rogueing, weed removal & Verticillium lecanii)",
            ],
        },
        "Tomato mold leaf": {
            "class_name": "Tomato mold leaf",
            "crop": "Tomato",
            "disease_name": "Tomato Leaf Mold",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Passalora fulva (formerly Fulvia fulva / Cladosporium fulvum)",
            "severity_level": "Moderate",
            "key_symptoms": [
                "Pale greenish-yellow spots (<6 mm) with indistinct margins appear on upper surfaces of older leaves.",
                "Corresponding dense olive-green to purplish-brown velvety mold patches grow directly underneath on the lower leaf surface.",
            ],
            "distinguishing_features": (
                "Olive-green to purple velvety felt patches strictly on the LEAF UNDERSIDE opposite pale yellow upper spots (especially in greenhouses/polyhouses with >85% RH)."
            ),
            "favorable_weather": {
                "summary": "Moderate temperatures (21–26°C) with very high humidity (RH >= 85%) — classic greenhouse/polyhouse disease.",
                "temp_min_c": 21.0,
                "temp_max_c": 26.0,
                "humidity_min_pct": 85.0,
                "spread_mechanism": "Air currents, water splash, clothing/tools, and contaminated seed in humid enclosed canopies.",
            },
            "immediate_actions": [
                "Ventilate greenhouses/polyhouses aggressively and prune dense lower foliage to drop relative humidity below 80%.",
                "Remove and bag affected lower leaves carefully (avoid shaking spores onto neighboring plants).",
            ],
            "cultural_preventive": [
                "Use certified disease-free seed and resistant cultivars carrying Cf resistance genes.",
                "Use drip irrigation and water only in the morning so humidity drops before nightfall.",
                "Sanitize greenhouse structures, wires, and tools between crop cycles and destroy all crop debris.",
            ],
            "biological_organic": [
                "Bio-fungicides (Bacillus subtilis / Trichoderma spp.) and organic copper sprays applied to both upper and lower leaf surfaces.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Azoxystrobin 18.2% + Difenoconazole 11.4% SC (or Hexaconazole 5% EC)",
                    "dosage_and_interval": "1.0 mL/L water directed especially to leaf undersides at 10–14 day intervals.",
                    "target_role": "Systemic QoI + DMI fungicide (FRAC 11 + FRAC 3)",
                },
                {
                    "active_ingredient": "Mancozeb 75% WP or Captan 70% WP (or Copper formulations)",
                    "dosage_and_interval": "2.0–2.5 g/L water rotated with systemic sprays every 7–10 days.",
                    "target_role": "Multi-site protectant fungicide (FRAC M03 / M04)",
                },
            ],
            "chemical_note": "Humidity reduction (<85% RH) is essential—fungicides alone struggle inside poorly ventilated wet polyhouses.",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "data/raw/treatment/Dataset of Tomato Plant Diseases.csv (Record: leaf mold — RH > 85% trigger, olive-green underside mold, azoxystrobin+difenoconazole / captan / mancozeb)",
                "Cornell Greenhouse Tomato IPM Guide (Passalora fulva)",
            ],
        },
        # ---------------------- 11. GRAPE (2 classes) ----------------------
        "grape leaf": _make_healthy_record(
            "grape leaf",
            "Grape",
            "Grape Black Rot, Downy Mildew, and Powdery Mildew",
            [
                "Maintain trellis shoot positioning and selective leaf pulling around fruit clusters for airflow.",
                "Remove mummified berries and prunings during winter dormancy.",
                "Use drip irrigation and scout leaves right after warm spring rains.",
            ],
            [
                "Apply compost mulch and support vineyard canopy biodiversity.",
            ],
        ),
        "grape leaf black rot": {
            "class_name": "grape leaf black rot",
            "crop": "Grape",
            "disease_name": "Grape Black Rot",
            "is_healthy": False,
            "pathogen_type": "Fungus",
            "causal_agent": "Guignardia bidwellii (Phyllosticta ampelicida)",
            "severity_level": "High",
            "key_symptoms": [
                "Small circular reddish-brown to tan leaf spots bounded by a sharp dark brown/black border.",
                "Tiny black pinhead fruiting bodies (pycnidia) arranged in a ring inside the tan spot center; berries later shrivel into hard black 'mummies'.",
            ],
            "distinguishing_features": (
                "Sharply dark-bordered reddish-tan circular spots containing a neat ring of tiny black pycnidia dots (unlike oily yellow Downy Mildew patches or white Powdery Mildew)."
            ),
            "favorable_weather": {
                "summary": "Warm, wet spring/early-summer rain (20–30°C, peak ~26°C) with >=6 hours of leaf wetness (RH >= 80%).",
                "temp_min_c": 20.0,
                "temp_max_c": 30.0,
                "humidity_min_pct": 80.0,
                "spread_mechanism": "Ascospores and conidia splashed by rain from overwintered black berry mummies on vines or vineyard floor.",
            },
            "immediate_actions": [
                "Remove and destroy all shriveled black berry mummies hanging on trellis wires or lying under vines.",
                "Apply protectant fungicide from immediate pre-bloom through 4–5 weeks post-bloom (the critical berry susceptibility window).",
            ],
            "cultural_preventive": [
                "Prune vines cleanly during dormancy, position shoots upright, and pull basal leaves around clusters to accelerate post-rain drying.",
                "Bury or mulch over fallen mummified berries before spring budbreak.",
                "Control vineyard weeds to keep canopy airflow high.",
            ],
            "biological_organic": [
                "Organic copper-based protectants or wettable sulfur (note: sulfur is less effective than copper/synthetic fungicides under heavy Black Rot pressure).",
                "Strict mummy sanitation is the single strongest organic control.",
            ],
            "chemical_control": [
                {
                    "active_ingredient": "Mancozeb 75% WP or Captan 50% WP",
                    "dosage_and_interval": "2.5 g/L water every 10–14 days from shoot length 15 cm through fruit set (observe 66-day PHI for Mancozeb on grapes).",
                    "target_role": "Multi-site protectant fungicide (FRAC M03 / M04)",
                },
                {
                    "active_ingredient": "Myclobutanil 10% WP or Azoxystrobin 23% SC",
                    "dosage_and_interval": "0.5 g/L (Myclobutanil) or 1.0 mL/L (Azoxystrobin) rotated during immediate pre-bloom to 4 weeks post-bloom.",
                    "target_role": "Systemic DMI / QoI eradicant-protectant (FRAC 3 / FRAC 11)",
                },
            ],
            "chemical_note": "Strictly respect grape Pre-Harvest Intervals (Mancozeb PHI is up to 66 days; switch to Captan/Azoxystrobin closer to harvest).",
            "safety_precautions": list(STANDARD_PPE_SAFETY),
            "sources": [
                "Curated Extension IPM Protocol (missing in raw llama2_data.csv): Cornell Grape IPM & ICAR-NRCG Pune Guidelines (Guignardia bidwellii)",
            ],
        },
    }
    return records


def audit_raw_sources() -> Dict[str, Any]:
    """Summarize raw CSV row counts and document exact data defects audited & fixed."""
    llama_path = PROJECT_ROOT / "data" / "raw" / "treatment" / "llama2_data.csv"
    tomato_path = PROJECT_ROOT / "data" / "raw" / "treatment" / "Dataset of Tomato Plant Diseases.csv"

    llama_rows = 0
    if llama_path.exists():
        with open(llama_path, encoding="utf-8", errors="replace") as f:
            llama_rows = sum(1 for _ in csv.DictReader(f))

    tomato_rows = 0
    if tomato_path.exists():
        with open(tomato_path, encoding="utf-8", errors="replace") as f:
            tomato_rows = sum(1 for r in csv.DictReader(f) if any(v.strip() for v in r.values()))

    return {
        "raw_sources_inspected": {
            "llama2_data.csv": {"present": llama_path.exists(), "rows": llama_rows},
            "Dataset of Tomato Plant Diseases.csv": {"present": tomato_path.exists(), "rows": tomato_rows},
        },
        "plantdoc_coverage_in_raw_csvs": {
            "total_plantdoc_classes": len(PLANTDOC_CLASSES),
            "diseased_classes": 17,
            "healthy_classes": 10,
            "diseased_matched_in_raw_csvs": 16,
            "diseased_missing_in_raw_csvs": ["grape leaf black rot"],
            "healthy_missing_in_raw_csvs": 10,
        },
        "raw_data_defects_corrected": [
            "Removed erroneous Copper Oxychloride fungicide recommendation for viral Tomato Mosaic Virus (ToMV) present in llama2_data.csv; aligned with Dataset of Tomato Plant Diseases.csv stating fungicides do NOT treat viruses.",
            "Removed copy-pasted orchard tree-pruning / autumn leaf-raking instructions erroneously attached to annual Maize (Corn) rust in llama2_data.csv.",
            "Corrected Solanaceous vs. Cruciferous crop-rotation typo in Capsicum leaf spot and fixed corrupted token/spelling artifacts ('Applicat the rateion', 'Trichogramsma harzianum' -> 'Trichoderma harzianum', non-breaking spaces '\\xa0').",
            "Curated missing Grape Black Rot (Guignardia bidwellii) and all 10 healthy crop preventive protocols from ICAR/Cornell/UC IPM extension references.",
        ],
    }


def main() -> None:
    records = build_curated_records()
    errors = validate_knowledge_base(records)
    if errors:
        raise RuntimeError(f"KB validation failed with {len(errors)} errors:\n" + "\n".join(errors))

    audit_info = audit_raw_sources()
    payload = {
        "metadata": {
            "version": "1.0.0",
            "last_updated": str(date.today()),
            "total_classes": len(records),
            "diseased_classes": sum(1 for r in records.values() if not r["is_healthy"]),
            "healthy_classes": sum(1 for r in records.values() if r["is_healthy"]),
            "validation_status": "PASSED (0 schema or safety invariant errors)",
            "audit_summary": audit_info,
        },
        "records": {cls: records[cls] for cls in PLANTDOC_CLASSES},
    }

    DEFAULT_KB_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_KB_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    DEFAULT_AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_AUDIT_OUT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "kb_path": str(DEFAULT_KB_OUT.relative_to(PROJECT_ROOT)),
                "validation_errors": errors,
                **payload["metadata"],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"[KB Built & Validated] {len(records)}/27 classes "
        f"({payload['metadata']['diseased_classes']} diseased, {payload['metadata']['healthy_classes']} healthy) "
        f"-> {DEFAULT_KB_OUT}"
    )


if __name__ == "__main__":
    main()
