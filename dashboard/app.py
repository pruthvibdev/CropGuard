"""
CropGuard Multi-Page Streamlit Dashboard.

Features:
1. Farmer Page:
   - Select crop (Tomato, Potato, Pepper, Ragi) and Karnataka district.
   - Language toggle: English / Kannada.
   - Upload leaf image or take camera photo with client-side PIL resize (max 800px).
   - Display diagnosis, calibrated confidence, explicit 'NOT SURE' state when abstaining.
   - Weather risk level and reasoning from backend.
   - Treatment advice and unverified agronomy notices.
   - Fixed disclaimer: "Prototype trained on public datasets; not a substitute for an agricultural officer."
2. Officer Page:
   - Table of recent cases fetched from FastAPI backend.
   - Case count aggregated by disease and district.
   - Geographic distribution map of district case counts.
   - "Confirm / Correct Diagnosis" interface appending to data/corrections.csv.
"""

import io
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from PIL import Image

# Backend API Configuration
API_URL = "http://127.0.0.1:8000"
DISTRICTS_FILE = Path("config/districts.json")
CORRECTIONS_FILE = Path("data/corrections.csv")

st.set_page_config(
    page_title="CropGuard 🌾🛡️",
    page_icon="🌾",
    layout="wide",
)

# Load Karnataka districts
def get_karnataka_districts():
    if DISTRICTS_FILE.exists():
        with open(DISTRICTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return sorted([v["name"] for v in data.values()])
    return ["Mandya", "Mysuru", "Bengaluru", "Kolar", "Hassan", "Dharwad", "Raichur"]

def resize_image_max_800(image_bytes: bytes) -> bytes:
    """Resize image to maximum 800px along longest dimension."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        img.thumbnail((800, 800), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


# Sidebar Navigation & Language
st.sidebar.title("🌾 CropGuard")
nav_choice = st.sidebar.radio(
    "Navigation / ಸಂಚರಣೆ",
    ["Farmer Page / ರೈತರ ಪುಟ", "Officer Analytics / ಅಧಿಕಾರಿ ವಿಶ್ಲೇಷಣೆ"]
)

lang_choice = st.sidebar.selectbox("Language / ಭಾಷೆ", ["English", "ಕನ್ನಡ (Kannada)"])
is_kannada = lang_choice == "ಕನ್ನಡ (Kannada)"
lang_code = "kn" if is_kannada else "en"

# ==============================================================================
# FARMER PAGE
# ==============================================================================
if "Farmer" in nav_choice:
    if is_kannada:
        st.title("🌾 ಕ್ರಾಪ್‌ಗಾರ್ಡ್ — ಸ್ಮಾರ್ಟ್ ಕೃಷಿ ಸಹಾಯಕ")
        st.markdown("*ರೋಗ ತಪಾಸಣೆ, ಹವಾಮಾನ ಮುನ್ನೆಚ್ಚರಿಕೆ ಮತ್ತು ಸೂಕ್ತ ಸಲಹೆಗಳು*")
    else:
        st.title("🌾 CropGuard — Smart Farming Assistant")
        st.markdown("*Early Crop Disease Detection, Weather Advisories, and Management Guidance*")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("1. " + ("ಬೆಳೆ ಮತ್ತು ಜಿಲ್ಲೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ" if is_kannada else "Select Crop & District"))
        crop_options = ["tomato", "potato", "pepper", "ragi"]
        crop_labels = {
            "tomato": "Tomato / ಟೊಮ್ಯಾಟೊ",
            "potato": "Potato / ಆಲೂಗಡ್ಡೆ",
            "pepper": "Pepper (Bell) / ದಪ್ಪ ಮೆಣಸಿನಕಾಯಿ",
            "ragi": "Ragi (Finger Millet) / ರಾಗಿ"
        }
        selected_crop = st.selectbox(
            "Crop / ಬೆಳೆ:",
            crop_options,
            format_func=lambda x: crop_labels.get(x, x)
        )

        districts = get_karnataka_districts()
        selected_district = st.selectbox(
            "District / ಜಿಲ್ಲೆ:",
            districts,
            index=districts.index("Mandya") if "Mandya" in districts else 0
        )

        st.subheader("2. " + ("ಎಲೆಯ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ" if is_kannada else "Provide Leaf Photograph"))
        upload_mode = st.radio(
            "Input Mode:" if not is_kannada else "ಚಿತ್ರ ವಿಧಾನ:",
            ["Upload File" if not is_kannada else "ಫೈಲ್ ಅಪ್‌ಲೋಡ್", "Take Photo" if not is_kannada else "ಕ್ಯಾಮೆರಾ ಫೋಟೋ"]
        )

        uploaded_file = None
        if "Upload" in upload_mode or "ಅಪ್‌ಲೋಡ್" in upload_mode:
            uploaded_file = st.file_uploader(
                "Upload a clear leaf photo (JPEG/PNG):" if not is_kannada else "ಎಲೆಯ ಸ್ಪಷ್ಟ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ:",
                type=["jpg", "jpeg", "png", "webp"]
            )
        else:
            uploaded_file = st.camera_input("Take a photo of the affected leaf:" if not is_kannada else "ಪೀಡಿತ ಎಲೆಯ ಫೋಟೋ ಸೆರೆಹಿಡಿಯಿರಿ:")

        if uploaded_file:
            raw_bytes = uploaded_file.getvalue()
            # Client-side resize to max 800px before sending to API
            resized_bytes = resize_image_max_800(raw_bytes)
            st.image(resized_bytes, caption="Uploaded Leaf (Optimized ≤ 800px)", width=320)

            diagnose_btn = st.button("🔍 " + ("ರೋಗ ಪರೀಕ್ಷಿಸಿ / Diagnose" if is_kannada else "Analyze & Diagnose"))
            if diagnose_btn:
                with st.spinner("Analyzing with calibrated model..." if not is_kannada else "ವಿಶ್ಲೇಷಿಸಲಾಗುತ್ತಿದೆ..."):
                    try:
                        files = {"image": ("leaf.jpg", resized_bytes, "image/jpeg")}
                        data = {
                            "crop": selected_crop,
                            "language": lang_code,
                            "region": selected_district
                        }
                        resp = requests.post(f"{API_URL}/diagnose", files=files, data=data, timeout=15)
                        if resp.status_code == 200:
                            st.session_state["last_result"] = resp.json()
                        else:
                            st.error(f"Backend API error: {resp.text}")
                    except Exception as e:
                        st.error(f"Failed to connect to CropGuard API: {e}")

    with col2:
        st.subheader("3. " + ("ಪರಿಣಾಮ ಮತ್ತು ಸಲಹೆಗಳು" if is_kannada else "Diagnosis & Field Advisory"))
        result = st.session_state.get("last_result")

        if result:
            diag = result.get("diagnosis", {})
            is_uncertain = diag.get("is_uncertain", False)
            is_healthy = diag.get("is_healthy", False)
            disease_name = diag.get("disease_name") or "Healthy"
            conf = diag.get("confidence", 0.0)

            # 1. Prediction Banner & Abstention State
            if is_uncertain:
                st.warning("⚠️ **EXPLICIT NOT SURE (ಕಡಿಮೆ ವಿಶ್ವಾಸಾರ್ಹತೆ)**")
                st.error(
                    "Model Confidence is low (" + f"{conf*100:.1f}%)" +
                    ". We abstain from guessing to prevent wrong chemical application.\n\n"
                    "👉 **Recommendation**: " + result.get("advice", "Please consult your local Raitha Samparka Kendra.")
                )
            elif is_healthy:
                st.success(f"🌱 **{('ಬೆಳೆ ಆರೋಗ್ಯಕರವಾಗಿದೆ' if is_kannada else 'Crop is Healthy')}** (Confidence: {conf*100:.1f}%)")
            else:
                st.error(f"🚨 **Detected: {disease_name.replace('_', ' ').title()}** (Confidence: {conf*100:.1f}%)")

            # 2. Top-3 Probabilities
            top_3 = diag.get("top_3", [])
            if top_3:
                with st.expander("📊 " + ("ಟಾಪ್-3 ವಿಶ್ಲೇಷಣೆ" if is_kannada else "Top-3 Calibrated Probabilities")):
                    for t in top_3:
                        st.progress(min(1.0, t["confidence"]), text=f"{t['condition'].replace('_', ' ').title()}: {t['confidence']*100:.1f}%")

            # 3. Weather Risk Level & Reasoning
            risk_score = result.get("risk_score")
            risk_level = (result.get("risk_level") or "low").upper()
            if risk_score is not None:
                st.markdown(f"**Weather Disease Risk**: `{risk_level}` (Score: {risk_score}/100)")
                if risk_level in ("HIGH", "CRITICAL"):
                    st.info(f"Favorable micro-climate detected in {selected_district}. Humidity and temperature promote pathogen proliferation.")

            # 4. Treatment & Prevention Advice
            st.markdown("### 📋 " + ("ಚಿಕಿತ್ಸಾ ಕ್ರಮಗಳು" if is_kannada else "Recommended Advice"))
            st.write(result.get("advice", "No treatment required."))

            # 5. Unverified Agronomy Notes
            unverified_notes = result.get("unverified_notes", [])
            if unverified_notes:
                for note in unverified_notes:
                    st.caption(f"ℹ️ {note}")
        else:
            st.info("Upload a photo and click 'Analyze' to inspect diagnosis and risk scores." if not is_kannada else "ರೋಗ ಪತ್ತೆಹಚ್ಚಲು ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ 'ರೋಗ ಪರೀಕ್ಷಿಸಿ' ಒತ್ತಿ.")

    st.markdown("---")
    st.caption("🛡️ **Disclaimer**: Prototype trained on public datasets; not a substitute for an agricultural officer. | ಕ್ರಾಪ್‌ಗಾರ್ಡ್ ಮಾದರಿಯಾಗಿದ್ದು ಕೃಷಿ ಅಧಿಕಾರಿಗೆ ಪರ್ಯಾಯವಲ್ಲ.")

# ==============================================================================
# OFFICER PAGE
# ==============================================================================
else:
    st.title("🏛️ Agricultural Officer Analytics & Surveillance")
    st.markdown("*Real-time incidence monitoring, district breakdown, and diagnosis verification*")

    # Fetch recent diagnoses from backend
    cases_data = []
    try:
        r = requests.get(f"{API_URL}/diagnose/recent?limit=100", timeout=5)
        if r.status_code == 200:
            cases_data = r.json()
    except Exception as e:
        st.warning(f"Could not load live records from API ({e}). Showing local cache.")

    df_cases = pd.DataFrame(cases_data)

    if not df_cases.empty:
        colA, colB, colC = st.columns(3)
        colA.metric("Total Diagnoses Recorded", len(df_cases))
        colB.metric("Active Outbreaks (High/Crit)", len(df_cases[df_cases["risk_level"].isin(["high", "critical"])]))
        colC.metric("Abstained / Uncertain Cases", len(df_cases[df_cases["is_uncertain"] == True]))

        st.markdown("### 🗺️ Geographic Distribution of Cases")
        # Map districts
        if DISTRICTS_FILE.exists():
            with open(DISTRICTS_FILE, "r") as f:
                d_coords = json.load(f)
            
            map_points = []
            for d_name, d_val in d_coords.items():
                count = len(df_cases[df_cases["region"].str.lower() == d_val["name"].lower()]) if "region" in df_cases else 0
                if count > 0:
                    map_points.append({
                        "district": d_val["name"],
                        "lat": d_val["latitude"],
                        "lon": d_val["longitude"],
                        "cases": count
                    })
            if map_points:
                st.map(pd.DataFrame(map_points), latitude="lat", longitude="lon", size="cases")

        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("### 📊 Cases by Disease")
            disease_counts = df_cases["disease_name"].value_counts()
            st.bar_chart(disease_counts)

        with col2:
            st.markdown("### 📍 Cases by District")
            district_counts = df_cases["region"].fillna("Unknown").value_counts()
            st.bar_chart(district_counts)

        st.markdown("### 📋 Recent Field Diagnoses")
        st.dataframe(df_cases, use_container_width=True)

        # Confirm / Correct Diagnosis Feature
        st.markdown("---")
        st.subheader("✍️ Confirm or Correct a Diagnosis")
        st.markdown("Help improve field accuracy by submitting official ground truth verifications.")

        case_ids = df_cases["id"].tolist()
        selected_id = st.selectbox("Select Case ID to Review:", case_ids)
        target_case = df_cases[df_cases["id"] == selected_id].iloc[0]

        st.write(f"**Current System Classification**: `{target_case['crop']}` → `{target_case['disease_name']}` (Confidence: {target_case['confidence']*100:.1f}%)")

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            action = st.radio("Officer Decision:", ["Confirm Diagnosis as Correct", "Correct Disease Name"])
        with col_c2:
            corrected_disease = st.text_input(
                "Enter Corrected Disease Name:",
                value=target_case["disease_name"] if action == "Confirm Diagnosis as Correct" else ""
            )
            officer_notes = st.text_input("Officer Notes / Field Symptoms:", placeholder="e.g. Verified early blight lesions on lower canopy")

        if st.button("Submit Official Verification"):
            CORRECTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
            correction_row = {
                "timestamp": str(datetime.now()),
                "case_id": selected_id,
                "crop": target_case["crop"],
                "model_disease": target_case["disease_name"],
                "model_confidence": target_case["confidence"],
                "verified_disease": target_case["disease_name"] if "Confirm" in action else corrected_disease,
                "is_corrected": "Correct" in action,
                "officer_notes": officer_notes,
                "district": target_case["region"],
            }
            df_new = pd.DataFrame([correction_row])
            if CORRECTIONS_FILE.exists():
                df_new.to_csv(CORRECTIONS_FILE, mode="a", header=False, index=False)
            else:
                df_new.to_csv(CORRECTIONS_FILE, mode="w", header=True, index=False)

            st.success(f"Verification recorded successfully for Case #{selected_id} in {CORRECTIONS_FILE}!")
    else:
        st.info("No field diagnoses recorded yet. Try diagnosing an image on the Farmer page first!")

    st.markdown("---")
    st.caption("🛡️ **CropGuard Surveillance Portal** | Department of Agriculture, Karnataka")
