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
import streamlit.components.v1 as components
from PIL import Image

# Backend API Configuration
API_URL = "http://127.0.0.1:8000"
DISTRICTS_FILE = Path("config/districts.json")
CORRECTIONS_FILE = Path("data/corrections.csv")

def check_backend_alive() -> bool:
    """Check if FastAPI backend is reachable on port 8000."""
    try:
        r = requests.get(f"{API_URL}/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False

# Comprehensive bilingual string catalog
STRINGS = {
    "app_title": {"en": "🌾 CropGuard — Smart Farming Assistant", "kn": "🌾 ಕ್ರಾಪ್‌ಗಾರ್ಡ್ — ಸ್ಮಾರ್ಟ್ ಕೃಷಿ ಸಹಾಯಕ"},
    "app_sub": {"en": "Early Crop Disease Detection, Weather Advisories, and Management Guidance", "kn": "ಬೆಳೆ ರೋಗ ತಪಾಸಣೆ, ಹವಾಮಾನ ಮುನ್ನೆಚ್ಚರಿಕೆ ಮತ್ತು ಸೂಕ್ತ ಸಲಹೆಗಳು"},
    "select_crop_dist": {"en": "1. Select Crop & District", "kn": "1. ಬೆಳೆ ಮತ್ತು ಜಿಲ್ಲೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ"},
    "crop_label": {"en": "Target Crop:", "kn": "ಗುರಿ ಬೆಳೆ:"},
    "dist_label": {"en": "District:", "kn": "ಜಿಲ್ಲೆ:"},
    "dist_caption": {"en": "📍 District coordinates are used for micro-climate fungal risk calculation.", "kn": "📍 ಜಿಲ್ಲೆಯ ಹವಾಮಾನ ಮಾಹಿತಿಯನ್ನು ಶಿಲೀಂಧ್ರ ರೋಗದ ಅಪಾಯ ಲೆಕ್ಕಾಚಾರಕ್ಕೆ ಬಳಸಲಾಗುತ್ತದೆ."},
    "provide_photo": {"en": "2. Provide Leaf Photograph", "kn": "2. ಎಲೆಯ ಛಾಯಾಚಿತ್ರ ಒದಗಿಸಿ"},
    "input_mode": {"en": "Input Mode:", "kn": "ಚಿತ್ರ ವಿಧಾನ:"},
    "upload_file": {"en": "Upload File", "kn": "ಫೈಲ್ ಅಪ್‌ಲೋಡ್"},
    "take_photo": {"en": "Take Photo", "kn": "ಕ್ಯಾಮೆರಾ ಫೋಟೋ"},
    "upload_help": {"en": "Upload a clear leaf photo (JPEG/PNG):", "kn": "ಎಲೆಯ ಸ್ಪಷ್ಟ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ (JPEG/PNG):"},
    "camera_help": {"en": "Take a photo of the affected leaf:", "kn": "ಪೀಡಿತ ಎಲೆಯ ಫೋಟೋ ಸೆರೆಹಿಡಿಯಿರಿ:"},
    "diagnose_btn": {"en": "🔍 Analyze & Diagnose", "kn": "🔍 ರೋಗ ಪರೀಕ್ಷಿಸಿ"},
    "analyzing": {"en": "Analyzing with calibrated model...", "kn": "ಮಾದರಿಯೊಂದಿಗೆ ವಿಶ್ಲೇಷಿಸಲಾಗುತ್ತಿದೆ..."},
    "diag_advisory": {"en": "3. Diagnosis & Field Advisory", "kn": "3. ರೋಗ ನಿರ್ಣಯ ಮತ್ತು ಸಲಹೆಗಳು"},
    "weather_risk": {"en": "Weather Pathogen Risk", "kn": "ಹವಾಮಾನ ರೋಗದ ಅಪಾಯ"},
    "favorable_weather": {"en": "Favorable micro-climate detected in district. High humidity/temperature promote pathogen proliferation.", "kn": "ಜಿಲ್ಲೆಯಲ್ಲಿ ರೋಗ ಹರಡಲು ಪೂರಕ ಹವಾಮಾನವಿದೆ. ಹೆಚ್ಚಿನ ತೇವಾಂಶ ಮತ್ತು ತಾಪಮಾನದಿಂದ ರೋಗ ಹರಡುವ ಸಾಧ್ಯತೆ ಹೆಚ್ಚು."},
    "rec_advice": {"en": "Recommended Advice & Management", "kn": "ಶಿಫಾರಸು ಮಾಡಿದ ಚಿಕಿತ್ಸೆ ಮತ್ತು ನಿರ್ವಹಣೆ"},
    "no_treatment": {"en": "No treatment required. Crop is healthy.", "kn": "ಯಾವುದೇ ಚಿಕಿತ್ಸೆ ಅಗತ್ಯವಿಲ್ಲ. ಬೆಳೆ ಆರೋಗ್ಯಕರವಾಗಿದೆ."},
    "top3_title": {"en": "Top-3 Calibrated Probabilities", "kn": "ಟಾಪ್-3 ಸಂಭವನೀಯ ರೋಗಗಳು"},
    "empty_prompt": {"en": "Upload a photo and click 'Analyze' to inspect diagnosis and risk scores.", "kn": "ರೋಗ ಪತ್ತೆಹಚ್ಚಲು ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ 'ರೋಗ ಪರೀಕ್ಷಿಸಿ' ಒತ್ತಿ."},
    "disclaimer": {"en": "🛡️ Disclaimer: Prototype trained on public datasets; not a substitute for an agricultural officer.", "kn": "🛡️ ಎಚ್ಚರಿಕೆ: ಇದು ಸಾರ್ವಜನಿಕ ದತ್ತಾಂಶದಿಂದ ತರಬೇತಿ ಪಡೆದ ಮಾದರಿಯಾಗಿದ್ದು, ಕೃಷಿ ಅಧಿಕಾರಿಗೆ ಪರ್ಯಾಯವಲ್ಲ."},
    "symptom_assistant_title": {"en": "💬 CropGuard Pest & Soil Symptom Assistant", "kn": "💬 ಕ್ರಾಪ್‌ಗಾರ್ಡ್ ಕೀಟ ಮತ್ತು ಮಣ್ಣಿನ ರೋಗ ಲಕ್ಷಣ ಸಹಾಯಕ"},
    "symptom_assistant_sub": {"en": "Grounded agronomic guidance based on observed field symptoms without an image", "kn": "ಫೋಟೋ ಇಲ್ಲದೆಯೂ ರೋಗ ಲಕ್ಷಣಗಳನ್ನು ವಿವರಿಸಿ ಕೃಷಿ ವಿಜ್ಞಾನ ಸಲಹೆ ಪಡೆಯಿರಿ"},
    "describe_symptoms": {"en": "1. Describe Symptoms", "kn": "1. ರೋಗ ಲಕ್ಷಣಗಳನ್ನು ವಿವರಿಸಿ"},
    "sample_symptoms": {"en": "Sample Symptoms:", "kn": "ಮಾದರಿ ಲಕ್ಷಣಗಳು:"},
    "type_own": {"en": "-- Type your own or speak below --", "kn": "-- ನಿಮ್ಮದೇ ಆದ ಲಕ್ಷಣಗಳನ್ನು ಬರೆಯಿರಿ ಅಥವಾ ಮಾತನಾಡಿ --"},
    "voice_input_label": {"en": "🎙️ Speak to CropGuard (Voice Input):", "kn": "🎙️ ಧ್ವನಿ ಮೂಲಕ ಮಾತನಾಡಿ (ಕನ್ನಡ ಧ್ವನಿ ಇನ್‌ಪುಟ್):"},
    "symptoms_input_label": {"en": "What do you observe on the plant or leaves?:", "kn": "ಗಿಡ, ಎಲೆ ಅಥವಾ ಮಣ್ಣಿನಲ್ಲಿ ಏನು ಕಂಡುಬರುತ್ತಿದೆ?:"},
    "symptoms_placeholder": {"en": "e.g. Concentric rings with yellow margin on tomato leaves...", "kn": "ಉದಾ: ಎಲೆಗಳ ಮೇಲೆ ಕಪ್ಪು ಸುಟ್ಟ ಕಲೆಗಳು, ಉಂಗುರದಂತಹ ಚುಕ್ಕೆಗಳು..."},
    "consult_kb_btn": {"en": "🌱 Consult Symptom Knowledge Base", "kn": "🌱 ಸಲಹೆ ಪಡೆಯಿರಿ"},
    "searching_kb": {"en": "Searching UAS Bangalore & ICAR agronomy guides...", "kn": "ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯ ಮತ್ತು ICAR ಮಾರ್ಗದರ್ಶಿಗಳನ್ನು ಪರಿಶೀಲಿಸಲಾಗುತ್ತಿದೆ..."},
    "agronomic_assessment": {"en": "2. Agronomic Assessment", "kn": "2. ಕೃಷಿ ತಜ್ಞರ ಮಾರ್ಗದರ್ಶನ"},
    "inconclusive_title": {"en": "Inconclusive Symptoms (Uncertain Match)", "kn": "ಸ್ಪಷ್ಟ ರೋಗ ಲಕ್ಷಣ ಕಂಡುಬಂದಿಲ್ಲ"},
    "rec_treatment_dosage": {"en": "Recommended Treatment & Dosage", "kn": "ಶಿಫಾರಸು ಮಾಡಿದ ಚಿಕಿತ್ಸಾ ಕ್ರಮಗಳು"},
    "spray_action": {"en": "Chemical / Spray Action:", "kn": "ಸಿಂಪಡಿಸಬೇಕಾದ ಔಷಧಿ / ಕ್ರಮ:"},
    "prevention_practices": {"en": "Prevention & Cultural Practices:", "kn": "ತಡೆಗಟ್ಟುವಿಕೆ ಮತ್ತು ಬೆಳೆ ಪದ್ಧತಿಗಳು:"},
    "source_label": {"en": "Source:", "kn": "ಮೂಲ:"},
    "symptom_empty_hint": {"en": "Describe observed leaf spots, wilting, or discolorations on the left or speak via mic.", "kn": "ಎಲೆಗಳ ಮೇಲಿನ ಚುಕ್ಕೆಗಳು, ಬಾಡುವಿಕೆ ಮುಂತಾದ ಲಕ್ಷಣಗಳನ್ನು ಎಡಭಾಗದಲ್ಲಿ ಬರೆಯಿರಿ ಅಥವಾ ಮೈಕ್ ಮೂಲಕ ಮಾತನಾಡಿ."},
    "officer_title": {"en": "🏛️ Agricultural Officer Analytics & Surveillance", "kn": "🏛️ ಕೃಷಿ ಅಧಿಕಾರಿ ವಿಶ್ಲೇಷಣೆ ಮತ್ತು ಕಣ್ಗಾವಲು"},
    "officer_sub": {"en": "Real-time incidence monitoring, district breakdown, and diagnosis verification", "kn": "ನೈಜ-ಸಮಯದ ರೋಗ ಹರಡುವಿಕೆ ಪರಿಶೀಲನೆ, ಜಿಲ್ಲಾವಾರು ವಿವರ ಮತ್ತು ರೋಗ ದೃಢೀಕರಣ"},
    "total_diag": {"en": "Total Diagnoses Recorded", "kn": "ಒಟ್ಟು ದಾಖಲಾದ ಪ್ರಕರಣಗಳು"},
    "active_outbreaks": {"en": "Active High/Critical Risks", "kn": "ಹೆಚ್ಚಿನ ಅಪಾಯದ ಪ್ರಕರಣಗಳು"},
    "uncertain_cases": {"en": "Abstained / Uncertain Cases", "kn": "ಕಡಿಮೆ ವಿಶ್ವಾಸಾರ್ಹತೆಯ ಪ್ರಕರಣಗಳು"},
    "geo_map": {"en": "🗺️ Geographic Distribution of Cases", "kn": "🗺️ ಪ್ರಕರಣಗಳ ಭೌಗೋಳಿಕ ನಕ್ಷೆ"},
    "cases_disease": {"en": "📊 Cases by Disease", "kn": "📊 ರೋಗವಾರು ಪ್ರಕರಣಗಳು"},
    "cases_district": {"en": "📍 Cases by District", "kn": "📍 ಜಿಲ್ಲಾವಾರು ಪ್ರಕರಣಗಳು"},
    "recent_cases": {"en": "📋 Recent Field Diagnoses", "kn": "📋 ಇತ್ತೀಚಿನ ರೋಗ ತಪಾಸಣೆಗಳು"},
    "verify_title": {"en": "✍️ Confirm or Correct a Diagnosis", "kn": "✍️ ರೋಗ ನಿರ್ಣಯವನ್ನು ದೃಢೀಕರಿಸಿ ಅಥವಾ ತಿದ್ದಿ"},
    "verify_sub": {"en": "Help improve field accuracy by submitting official ground truth verifications.", "kn": "ಅಧಿಕೃತ ಪರಿಶೀಲನೆಗಳನ್ನು ಸಲ್ಲಿಸುವ ಮೂಲಕ ಕ್ಷೇತ್ರ ನಿಖರತೆಯನ್ನು ಹೆಚ್ಚಿಸಲು ನೆರವಾಗಿ."},
    "select_case": {"en": "Select Case ID to Review:", "kn": "ಪರಿಶೀಲಿಸಲು ಪ್ರಕರಣ ಸಂಖ್ಯೆ ಆಯ್ಕೆಮಾಡಿ:"},
    "officer_decision": {"en": "Officer Decision:", "kn": "ಅಧಿಕಾರಿಯ ನಿರ್ಧಾರ:"},
    "decision_confirm": {"en": "Confirm Diagnosis as Correct", "kn": "ರೋಗ ನಿರ್ಣಯ ಸರಿಯಾಗಿದೆ ಎಂದು ದೃಢೀಕರಿಸಿ"},
    "decision_correct": {"en": "Correct Disease Name", "kn": "ಸರಿಯಾದ ರೋಗದ ಹೆಸರು ನಮೂದಿಸಿ"},
    "enter_corrected": {"en": "Enter Corrected Disease Name:", "kn": "ತಿದ್ದುಪಡಿ ರೋಗದ ಹೆಸರು:"},
    "officer_notes_label": {"en": "Officer Notes / Field Symptoms:", "kn": "ಅಧಿಕಾರಿಯ ಟಿಪ್ಪಣಿ / ಲಕ್ಷಣಗಳು:"},
    "submit_verify_btn": {"en": "Submit Official Verification", "kn": "ಅಧಿಕೃತ ಪರಿಶೀಲನೆ ಸಲ್ಲಿಸಿ"},
    "no_cases_yet": {"en": "No field diagnoses recorded yet. Try diagnosing an image on the Farmer page first!", "kn": "ಇನ್ನೂ ಯಾವುದೇ ತಪಾಸಣೆಗಳು ದಾಖಲಾಗಿಲ್ಲ. ಮೊದಲು ರೈತರ ಪುಟದಲ್ಲಿ ತಪಾಸಣೆ ಮಾಡಿ!"},
}

def t(key: str, lang: str = "en") -> str:
    """Return localized UI text string."""
    item = STRINGS.get(key, {})
    return item.get(lang, item.get("en", key))


DISEASE_NAMES_KN = {
    "early_blight": "ಮುಂಚಿನ ಕರಗು ರೋಗ (Early Blight)",
    "late_blight": "ತಡವಾದ ಕರಗು ರೋಗ (Late Blight)",
    "bacterial_spot": "ದುಂಡಾಣು ಚುಕ್ಕೆ ರೋಗ (Bacterial Spot)",
    "blast": "ಬೆಂಕಿ ರೋಗ / ಬ್ಲಾಸ್ಟ್ (Blast)",
    "healthy": "ಆರೋಗ್ಯಕರ ಬೆಳೆ (Healthy)",
}

RISK_LEVEL_KN = {
    "LOW": "ಕಡಿಮೆ (LOW)",
    "MEDIUM": "ಮಧ್ಯಮ (MEDIUM)",
    "HIGH": "ಹೆಚ್ಚು (HIGH)",
    "CRITICAL": "ಅಪಾಯಕಾರಿ (CRITICAL)",
}

st.set_page_config(
    page_title="CropGuard — Eco-Friendly Smart Farming",
    page_icon="🌿",
    layout="wide",
)

# Eco-Friendly Green Theme CSS
ECO_CSS = """
<style>
.stApp {
    background: linear-gradient(180deg, #f7fbf7 0%, #eaf4ec 100%);
    color: #1b4332;
}
.eco-card {
    background-color: #ffffff;
    border: 1px solid #b7e4c7;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 0 4px 12px rgba(45, 106, 79, 0.08);
}
.eco-header {
    background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 100%);
    color: #ffffff !important;
    padding: 24px;
    border-radius: 14px;
    margin-bottom: 24px;
    box-shadow: 0 6px 16px rgba(27, 67, 50, 0.18);
}
.eco-header h1, .eco-header h2, .eco-header h3, .eco-header p {
    color: #ffffff !important;
}
div.stButton > button {
    background: linear-gradient(90deg, #2d6a4f, #40916c);
    color: white !important;
    font-weight: 600;
    border-radius: 8px;
    border: none;
    padding: 0.5rem 1.2rem;
    transition: all 0.2s ease-in-out;
}
div.stButton > button:hover {
    background: linear-gradient(90deg, #1b4332, #2d6a4f);
    box-shadow: 0 4px 12px rgba(45, 106, 79, 0.25);
}
</style>
"""
st.markdown(ECO_CSS, unsafe_allow_html=True)


def render_audio_speaker(text_to_speak: str, lang: str = "kn"):
    """Render an in-browser Web Speech API audio button for spoken guidance with Kannada voice selection."""
    lang_code = "kn-IN" if lang == "kn" else "en-IN"
    btn_label = "🔊 ಧ್ವನಿಯಲ್ಲಿ ಆಲಿಸಿ (ಕನ್ನಡ ಧ್ವನಿ)" if lang == "kn" else "🔊 Listen Aloud (Voice Guidance)"
    safe_text = text_to_speak.replace("'", " ").replace('"', " ").replace("\n", " ").replace("\r", " ")
    
    html_code = f"""
    <div style="margin: 10px 0;">
        <button id="speakBtn" style="
            background: #2d6a4f;
            color: #ffffff;
            border: none;
            padding: 9px 18px;
            border-radius: 20px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            box-shadow: 0 2px 6px rgba(0,0,0,0.15);
            display: inline-flex;
            align-items: center;
            gap: 6px;
        ">
            {btn_label}
        </button>
        <span id="speechStatus" style="font-size: 13px; margin-left: 10px; color: #1b4332; font-weight: 500;"></span>
    </div>

    <script>
        const btn = document.getElementById("speakBtn");
        const status = document.getElementById("speechStatus");

        btn.addEventListener("click", () => {{
            if (!('speechSynthesis' in window)) {{
                status.innerText = "❌ Browser does not support speech synthesis";
                return;
            }}

            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance("{safe_text}");
            utterance.lang = "{lang_code}";
            utterance.rate = 0.85; // slightly slower for clearer farmer understanding
            utterance.pitch = 1.0;

            // Search for available Kannada or Indian locale voice
            const findAndSetVoice = () => {{
                const voices = window.speechSynthesis.getVoices();
                if (voices && voices.length > 0) {{
                    // Look for Kannada voice first (kn, kn-IN)
                    const knVoice = voices.find(v => v.lang.toLowerCase().replace('_', '-').startsWith("kn"));
                    if (knVoice) {{
                        utterance.voice = knVoice;
                    }}
                }}
            }};
            findAndSetVoice();
            if (window.speechSynthesis.onvoiceschanged !== undefined) {{
                window.speechSynthesis.onvoiceschanged = findAndSetVoice;
            }}

            utterance.onstart = () => {{
                status.innerText = "{'ಧ್ವನಿ ಪ್ಲೇ ಆಗುತ್ತಿದೆ...' if lang == 'kn' else 'Speaking...'}";
                btn.style.background = "#1b4332";
            }};
            utterance.onend = () => {{
                status.innerText = "{'ಧ್ವನಿ ಮುಕ್ತಾಯವಾಗಿದೆ ✓' if lang == 'kn' else 'Audio complete ✓'}";
                btn.style.background = "#2d6a4f";
            }};
            utterance.onerror = (e) => {{
                status.innerText = "Audio ready";
                btn.style.background = "#2d6a4f";
            }};

            window.speechSynthesis.speak(utterance);
        }});
    </script>
    """
    components.html(html_code, height=60)


def render_speech_recognizer(lang: str = "kn"):
    """Render browser Web Speech API speech-to-text allowing farmers to talk to the app."""
    lang_code = "kn-IN" if lang == "kn" else "en-IN"
    btn_label = "🎙️ ಮಾತನಾಡಿ (ಕನ್ನಡ ಧ್ವನಿ ಇನ್‌ಪುಟ್ - Speak in Kannada)" if lang == "kn" else "🎙️ Speak Symptoms (Voice Input)"

    html_code = f"""
    <div style="margin: 12px 0 16px 0; background: #eaf4ec; padding: 12px; border-radius: 10px; border: 1px dashed #2d6a4f;">
        <button id="recordBtn" type="button" style="
            background: #2d6a4f;
            color: #ffffff;
            border: none;
            padding: 9px 18px;
            border-radius: 20px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            box-shadow: 0 2px 6px rgba(0,0,0,0.15);
            display: inline-flex;
            align-items: center;
            gap: 6px;
        ">
            {btn_label}
        </button>
        <span id="recordStatus" style="font-size: 13px; margin-left: 10px; color: #1b4332; font-weight: 500;">
            {'ಮೈಕ್ ಒತ್ತಿ ರೋಗ ಲಕ್ಷಣಗಳನ್ನು ಮಾತನಾಡಿ' if lang == 'kn' else 'Click mic and speak observed symptoms'}
        </span>
        <div id="transcriptBox" style="margin-top: 8px; font-size: 14px; color: #1b4332; font-style: italic; min-height: 20px;"></div>
    </div>

    <script>
        const rBtn = document.getElementById("recordBtn");
        const rStatus = document.getElementById("recordStatus");
        const tBox = document.getElementById("transcriptBox");

        const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;

        if (!SpeechRec) {{
            rStatus.innerText = "⚠️ Voice recording not supported in this browser. Please use Chrome/Edge.";
            rBtn.disabled = true;
            rBtn.style.opacity = "0.6";
        }} else {{
            const recognizer = new SpeechRec();
            recognizer.continuous = false;
            recognizer.interimResults = true;
            recognizer.lang = "{lang_code}";

            let isRecording = false;

            rBtn.addEventListener("click", () => {{
                if (isRecording) {{
                    recognizer.stop();
                    return;
                }}
                try {{
                    recognizer.start();
                    isRecording = true;
                    rBtn.style.background = "#d90429";
                    rBtn.innerText = "⏹️ ನಿಲ್ಲಿಸಿ (Stop Recording)";
                    rStatus.innerText = "{'ಆಲಿಸಲಾಗುತ್ತಿದೆ... ಮಾತನಾಡಿ' if lang == 'kn' else 'Listening... please speak'}";
                }} catch (e) {{
                    rStatus.innerText = "Mic error: " + e.message;
                }}
            }});

            recognizer.onresult = (event) => {{
                let transcript = "";
                for (let i = event.resultIndex; i < event.results.length; ++i) {{
                    transcript += event.results[i][0].transcript;
                }}
                tBox.innerText = '🗣️ "' + transcript + '"';
                
                // Copy transcript to clipboard so farmer can paste with one touch
                if (event.results[0].isFinal) {{
                    navigator.clipboard.writeText(transcript).catch(() => {{}});
                    rStatus.innerText = "{'ಮಾತು ದಾಖಲಾಗಿದೆ! ಕೆಳಗಿನ ಪೆಟ್ಟಿಗೆಯಲ್ಲಿ ನಕಲಿಸಿ ಪರೀಕ್ಷಿಸಿ' if lang == 'kn' else 'Voice captured! Copied to clipboard.'}";
                }}
            }};

            recognizer.onend = () => {{
                isRecording = false;
                rBtn.style.background = "#2d6a4f";
                rBtn.innerText = "{btn_label}";
            }};

            recognizer.onerror = (e) => {{
                isRecording = false;
                rBtn.style.background = "#2d6a4f";
                rBtn.innerText = "{btn_label}";
                rStatus.innerText = "Mic error / ಅನುಮತಿ ನಿರಾಕರಿಸಲಾಗಿದೆ";
            }};
        }}
    </script>
    """
    components.html(html_code, height=120)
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


# Session State for Authentication
if "auth_role" not in st.session_state:
    st.session_state["auth_role"] = None
if "user_name" not in st.session_state:
    st.session_state["user_name"] = "Guest Farmer"
if "user_district" not in st.session_state:
    st.session_state["user_district"] = "Mandya"
if "user_lang" not in st.session_state:
    st.session_state["user_lang"] = "kn"

st.sidebar.markdown("""
<div style="text-align: center; padding: 10px 0;">
    <h2 style="color: #1b4332; margin-bottom: 0;">🌿 CropGuard</h2>
    <span style="color: #40916c; font-size: 13px;">Eco-Friendly Agritech</span>
</div>
""", unsafe_allow_html=True)

if st.session_state["auth_role"]:
    role_title = "👨‍🌾 Farmer" if st.session_state["auth_role"] == "farmer" else "🏛️ Agri Officer"
    st.sidebar.success(f"**Logged In**: {st.session_state['user_name']} ({role_title})")
    if st.sidebar.button("🚪 Logout / ಬದಲಾಯಿಸಿ"):
        st.session_state["auth_role"] = None
        st.session_state["last_result"] = None
        st.rerun()

lang_choice = st.sidebar.selectbox("Language / ಭಾಷೆ", ["ಕನ್ನಡ (Kannada)", "English"], index=0 if st.session_state["user_lang"] == "kn" else 1)
is_kannada = "ಕನ್ನಡ" in lang_choice
lang_code = "kn" if is_kannada else "en"
st.session_state["user_lang"] = lang_code

# Check backend connectivity
is_api_online = check_backend_alive()

# If not authenticated, render Login Page
if st.session_state["auth_role"] is None:
    st.markdown("""
    <div class="eco-header">
        <h1>🌿 CropGuard Karnataka / ಕ್ರಾಪ್‌ಗಾರ್ಡ್</h1>
        <p>Eco-Friendly Agricultural Assistant for Early Disease Detection & Field Guidance</p>
    </div>
    """, unsafe_allow_html=True)

    if not is_api_online:
        st.warning(
            "⚠️ **CropGuard Backend API (FastAPI) is not running on port 8000.**\n\n"
            "To enable live model diagnosis and real-time database persistence, start the backend in a terminal:\n"
            "```powershell\n"
            "uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload\n"
            "```\n"
            "*(Or run `.\\run_demo.ps1` to launch both backend and frontend together automatically.)*"
        )

    st.markdown("### 🔑 " + ("ಪ್ರವೇಶ ವಿಧಾನವನ್ನು ಆಯ್ಕೆಮಾಡಿ (Select Login Portal)" if is_kannada else "Select Login Portal"))
    
    login_mode = st.radio(
        "Choose your role / ನಿಮ್ಮ ಪಾತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ:",
        [
            "👨‍🌾 Farmer Portal (ರೈತರ ಪ್ರವೇಶ)",
            "🏛️ Agricultural Officer Portal (ಕೃಷಿ ಅಧಿಕಾರಿ ಪ್ರವೇಶ)"
        ],
        horizontal=True
    )

    if "Farmer" in login_mode:
        st.markdown("""
        <div class="eco-card">
            <h3>👨‍🌾 Farmer Access / ರೈತರ ಪ್ರವೇಶ</h3>
            <p>Direct access to plant health diagnosis, weather advisories, voice guidance, and pest Q&A.</p>
        </div>
        """, unsafe_allow_html=True)
        with st.form("farmer_login_form"):
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                farmer_name = st.text_input("Farmer Name / ರೈತರ ಹೆಸರು:", value="Basavaraj Patil")
                farmer_phone = st.text_input("Mobile Number / ಮೊಬೈಲ್ ಸಂಖ್ಯೆ (Optional):", value="9876543210")
            with col_f2:
                districts = get_karnataka_districts()
                farmer_district = st.selectbox("District / ಜಿಲ್ಲೆ:", districts, index=districts.index("Mandya") if "Mandya" in districts else 0)
                st.caption("📍 District coordinates are used for micro-climate fungal risk calculation.")

            if st.form_submit_button("🌱 Continue to Farmer Dashboard / ಮುಂದುವರಿಯಿರಿ"):
                try:
                    resp = requests.post(f"{API_URL}/api/auth/farmer-login", json={"name": farmer_name, "phone": farmer_phone, "district": farmer_district, "language": lang_code}, timeout=5)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state["auth_role"] = "farmer"
                        st.session_state["user_name"] = data["name"]
                        st.session_state["user_district"] = data["district"]
                        st.rerun()
                except Exception:
                    st.session_state["auth_role"] = "farmer"
                    st.session_state["user_name"] = farmer_name
                    st.session_state["user_district"] = farmer_district
                    st.rerun()

    else:
        st.markdown("""
        <div class="eco-card">
            <h3>🏛️ Agricultural Officer Portal / ಕೃಷಿ ಅಧಿಕಾರಿ</h3>
            <p>Access district disease surveillance maps, case analytics, and verify ground diagnoses.</p>
        </div>
        """, unsafe_allow_html=True)
        with st.form("officer_login_form"):
            col_o1, col_o2 = st.columns(2)
            with col_o1:
                officer_id = st.text_input("Officer ID / ಇಮೇಲ್:", value="KA_AGRI_MANDYA")
            with col_o2:
                officer_pin = st.text_input("Security PIN / ಪಾಸ್‌ವರ್ಡ್:", type="password", value="karnataka_agri_2026")
                st.caption("🔒 Default demo PIN: `karnataka_agri_2026` or `1234`")

            if st.form_submit_button("🛡️ Verify & Login to Surveillance Portal"):
                try:
                    resp = requests.post(f"{API_URL}/api/auth/officer-login", json={"officer_id": officer_id, "pin": officer_pin}, timeout=5)
                    if resp.status_code == 200:
                        st.session_state["auth_role"] = "officer"
                        st.session_state["user_name"] = f"Officer {officer_id}"
                        st.rerun()
                    else:
                        st.error("Invalid Officer PIN! (Hint: karnataka_agri_2026)")
                except Exception as e:
                    if officer_pin in ("karnataka_agri_2026", "1234"):
                        st.session_state["auth_role"] = "officer"
                        st.session_state["user_name"] = f"Officer {officer_id}"
                        st.rerun()
                    else:
                        st.error(f"Authentication failed: {e}")

    st.markdown("---")
    st.caption("🌿 CropGuard Prototype • Eco-friendly Agriculture for Karnataka • Not a substitute for an agricultural officer.")
    st.stop()

# Authenticated navigation
if st.session_state["auth_role"] == "farmer":
    nav_options = [
        "Farmer Page / ರೈತರ ಪುಟ",
        "💬 Symptom & Soil Assistant / ರೋಗ ಲಕ್ಷಣ ಸಹಾಯಕ"
    ]
else:
    nav_options = [
        "Officer Analytics / ಅಧಿಕಾರಿ ವಿಶ್ಲೇಷಣೆ",
        "Farmer Page / ರೈತರ ಪುಟ",
        "💬 Symptom & Soil Assistant / ರೋಗ ಲಕ್ಷಣ ಸಹಾಯಕ"
    ]

nav_choice = st.sidebar.radio("Navigation / ಸಂಚರಣೆ", nav_options)

# ==============================================================================
# FARMER PAGE
# ==============================================================================
if "Farmer" in nav_choice or "ರೈತ" in nav_choice:
    st.title(t("app_title", lang_code))
    st.markdown(f"*{t('app_sub', lang_code)}*")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader(t("select_crop_dist", lang_code))
        # Ragi image diagnosis is not covered by the trained model yet; it is
        # available through the text-based Symptom Assistant only.
        crop_options = ["tomato", "potato", "pepper"]
        crop_labels = {
            "tomato": "Tomato / ಟೊಮ್ಯಾಟೊ" if is_kannada else "Tomato",
            "potato": "Potato / ಆಲೂಗಡ್ಡೆ" if is_kannada else "Potato",
            "pepper": "Pepper (Bell) / ದಪ್ಪ ಮೆಣಸಿನಕಾಯಿ" if is_kannada else "Pepper (Bell)",
        }
        selected_crop = st.selectbox(
            t("crop_label", lang_code),
            crop_options,
            format_func=lambda x: crop_labels.get(x, x)
        )
        st.caption(
            "ರಾಗಿ ಚಿತ್ರ ವಿಶ್ಲೇಷಣೆ ಇನ್ನೂ ಲಭ್ಯವಿಲ್ಲ — ದಯವಿಟ್ಟು ರೋಗ ಲಕ್ಷಣ ಸಹಾಯಕವನ್ನು ಬಳಸಿ."
            if is_kannada
            else "Ragi image diagnosis is not in the model yet — use the Symptom Assistant for ragi."
        )

        districts = get_karnataka_districts()
        selected_district = st.selectbox(
            t("dist_label", lang_code),
            districts,
            index=districts.index("Mandya") if "Mandya" in districts else 0
        )
        st.caption(t("dist_caption", lang_code))

        st.subheader(t("provide_photo", lang_code))
        upload_mode = st.radio(
            t("input_mode", lang_code),
            [t("upload_file", lang_code), t("take_photo", lang_code)]
        )

        uploaded_file = None
        if upload_mode == t("upload_file", lang_code):
            uploaded_file = st.file_uploader(
                t("upload_help", lang_code),
                type=["jpg", "jpeg", "png", "webp"]
            )
        else:
            uploaded_file = st.camera_input(t("camera_help", lang_code))

        if uploaded_file:
            raw_bytes = uploaded_file.getvalue()
            resized_bytes = resize_image_max_800(raw_bytes)
            st.image(resized_bytes, caption="Uploaded Leaf (Optimized ≤ 800px)", width=320)

            diagnose_btn = st.button(t("diagnose_btn", lang_code))
            if diagnose_btn:
                with st.spinner(t("analyzing", lang_code)):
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
                    except requests.exceptions.ConnectionError:
                        st.error(
                            "❌ **Unable to connect to CropGuard API server (127.0.0.1:8000)**\n\n"
                            "The FastAPI backend is not currently running. Please start it with:\n"
                            "```powershell\n"
                            "uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload\n"
                            "```\n"
                            "Or run `.\\run_demo.ps1` to launch both backend & frontend together."
                        )
                    except Exception as e:
                        st.error(f"Failed to connect to CropGuard API: {e}")

    with col2:
        st.subheader(t("diag_advisory", lang_code))
        result = st.session_state.get("last_result")

        if result:
            diag = result.get("diagnosis", {})
            is_uncertain = diag.get("is_uncertain", False)
            is_healthy = diag.get("is_healthy", False)
            disease_name = diag.get("disease_name") or "Healthy"
            conf = diag.get("confidence", 0.0)

            if diag.get("demo_mode"):
                st.caption(
                    "🧪 **Demo mode / ಡೆಮೊ ಮೋಡ್**: trained model weights are not loaded, so this result "
                    "is scripted for the bundled demo images. Add `models/best_model.pth` for real inference."
                )

            # 1. Prediction Banner & Abstention State
            speech_text = ""
            if is_uncertain:
                st.warning("⚠️ **EXPLICIT NOT SURE (ಕಡಿಮೆ ವಿಶ್ವಾಸಾರ್ಹತೆ)**" if is_kannada else "⚠️ **EXPLICIT NOT SURE (Low Confidence)**")
                adv = result.get("advice", "Please consult your local Raitha Samparka Kendra.")
                
                if is_kannada:
                    st.error(
                        f"ಮಾದರಿಯ ವಿಶ್ವಾಸಾರ್ಹತೆ ಕಡಿಮೆಯಾಗಿದೆ ({conf*100:.1f}%).\n"
                        "ತಪ್ಪು ರಾಸಾಯನಿಕ ಬಳಕೆಯನ್ನು ತಡೆಗಟ್ಟಲು ನಾವು ಊಹಿಸದೆ ಮುಂದೂಡುತ್ತಿದ್ದೇವೆ.\n\n"
                        f"👉 **ಶಿಫಾರಸು**: {adv}"
                    )
                    speech_text = f"ಮಾದರಿಯ ವಿಶ್ವಾಸಾರ್ಹತೆ ಕಡಿಮೆಯಾಗಿದೆ. {adv}"
                else:
                    st.error(
                        f"Model Confidence is low ({conf*100:.1f}%). We abstain from guessing to prevent wrong chemical application.\n\n"
                        f"👉 **Recommendation**: {adv}"
                    )
                    speech_text = f"Model confidence is low. {adv}"

            elif is_healthy:
                healthy_msg = "ಬೆಳೆ ಆರೋಗ್ಯಕರವಾಗಿದೆ" if is_kannada else "Crop is Healthy"
                st.success(f"🌱 **{healthy_msg}** ({'ವಿಶ್ವಾಸಾರ್ಹತೆ' if is_kannada else 'Confidence'}: {conf*100:.1f}%)")
                speech_text = "ಬೆಳೆ ಆರೋಗ್ಯಕರವಾಗಿದೆ. ಯಾವುದೇ ರೋಗ ಕಂಡುಬಂದಿಲ್ಲ." if is_kannada else "The crop is healthy. No disease detected."
            else:
                d_display = DISEASE_NAMES_KN.get(disease_name.lower(), disease_name.replace('_', ' ').title()) if is_kannada else disease_name.replace('_', ' ').title()
                st.error(f"🚨 **{'ಪತ್ತೆಯಾದ ರೋಗ' if is_kannada else 'Detected'}: {d_display}** ({'ವಿಶ್ವಾಸಾರ್ಹತೆ' if is_kannada else 'Confidence'}: {conf*100:.1f}%)")
                adv = result.get("advice", "")
                if is_kannada:
                    speech_text = f"ಪತ್ತೆಯಾದ ರೋಗ: {d_display}. ವಿಶ್ವಾಸಾರ್ಹತೆ {conf*100:.0f} ಪ್ರತಿಶತ. {adv}"
                else:
                    speech_text = f"Detected disease: {d_display}. Confidence {conf*100:.0f} percent. {adv}"

            # Voice Speaker Button
            if speech_text:
                render_audio_speaker(speech_text, lang=lang_code)

            # 2. Top-3 Probabilities
            top_3 = diag.get("top_3", [])
            if top_3:
                with st.expander("📊 " + t("top3_title", lang_code)):
                    for t_item in top_3:
                        cond_name = t_item['condition']
                        c_display = DISEASE_NAMES_KN.get(cond_name.lower(), cond_name.replace('_', ' ').title()) if is_kannada else cond_name.replace('_', ' ').title()
                        st.progress(min(1.0, t_item["confidence"]), text=f"{c_display}: {t_item['confidence']*100:.1f}%")

            # 3. Weather Risk Level & Reasoning
            risk_score = result.get("risk_score")
            risk_level = (result.get("risk_level") or "low").upper()
            if risk_score is not None:
                risk_lvl_disp = RISK_LEVEL_KN.get(risk_level, risk_level) if is_kannada else risk_level
                risk_title = t("weather_risk", lang_code)
                score_label = "ಅಂಕ" if is_kannada else "Score"
                st.markdown(f"**{risk_title}**: `{risk_lvl_disp}` ({score_label}: {risk_score}/100)")
                if risk_level in ("HIGH", "CRITICAL"):
                    st.info(t("favorable_weather", lang_code))

            # 4. Treatment & Prevention Advice
            st.markdown("### 📋 " + t("rec_advice", lang_code))
            st.write(result.get("advice", t("no_treatment", lang_code)))

            # 5. Unverified Agronomy Notes
            unverified_notes = result.get("unverified_notes", [])
            if unverified_notes:
                for note in unverified_notes:
                    st.caption(f"ℹ️ {note}")
        else:
            st.info(t("empty_prompt", lang_code))

    st.markdown("---")
    st.caption(t("disclaimer", lang_code))

# ==============================================================================
# PEST & SOIL SYMPTOM ASSISTANT PAGE
# ==============================================================================
elif "Symptom" in nav_choice or "ಸಹಾಯಕ" in nav_choice:
    header_title = t("symptom_assistant_title", lang_code)
    header_sub = t("symptom_assistant_sub", lang_code)

    st.markdown(f"""
    <div class="eco-header">
        <h1>{header_title}</h1>
        <p>{header_sub}</p>
    </div>
    """, unsafe_allow_html=True)

    col_s1, col_s2 = st.columns([1, 1])

    with col_s1:
        st.subheader(t("describe_symptoms", lang_code))
        symptom_crop = st.selectbox(
            t("crop_label", lang_code),
            ["tomato", "potato", "pepper", "ragi"],
            format_func=lambda x: {"tomato": "Tomato / ಟೊಮ್ಯಾಟೊ", "potato": "Potato / ಆಲೂಗಡ್ಡೆ", "pepper": "Pepper / ಮೆಣಸಿನಕಾಯಿ", "ragi": "Ragi / ರಾಗಿ"}.get(x, x)
        )

        symptom_examples = [
            "Concentric dark brown rings target spots on older leaves",
            "Water-soaked dark lesions with white fungal growth underneath",
            "Small water-soaked spots with yellow halos",
            "Spindle-shaped lesions with grey centres on leaves",
            "ಎಲೆಗಳ ಮೇಲೆ ಕಪ್ಪು ಸುಟ್ಟ ಕಲೆಗಳು ಮತ್ತು ಉಂಗುರ"
        ] if not is_kannada else [
            "ಎಲೆಗಳ ಮೇಲೆ ಕಪ್ಪು ಸುಟ್ಟ ಕಲೆಗಳು ಮತ್ತು ಉಂಗುರ",
            "ಎಲೆಗಳ ಕೆಳಭಾಗದಲ್ಲಿ ಬಿಳಿ ಶಿಲೀಂಧ್ರ ಮತ್ತು ನೀರಿನ ಕಲೆಗಳು",
            "ಹಳದಿ ಅಂಚಿನ ಸಣ್ಣ ಕಪ್ಪು ಚುಕ್ಕೆಗಳು",
            "ಎಲೆಗಳ ಮೇಲೆ ಕಂದು ಬಣ್ಣದ ಉದ್ದನೆಯ ಚುಕ್ಕೆಗಳು"
        ]
        sample_q = st.selectbox(t("sample_symptoms", lang_code), [t("type_own", lang_code)] + symptom_examples)
        default_val = "" if sample_q == t("type_own", lang_code) else sample_q

        # Voice Input for Farmers (Speech Recognition in Kannada)
        st.markdown(f"**{t('voice_input_label', lang_code)}**")
        render_speech_recognizer(lang=lang_code)

        symptoms_input = st.text_area(
            t("symptoms_input_label", lang_code),
            value=default_val,
            placeholder=t("symptoms_placeholder", lang_code)
        )

        query_btn = st.button(t("consult_kb_btn", lang_code))
        if query_btn and symptoms_input.strip():
            with st.spinner(t("searching_kb", lang_code)):
                try:
                    resp = requests.post(
                        f"{API_URL}/assistant/chat",
                        json={
                            "crop": symptom_crop,
                            "symptoms": symptoms_input,
                            "language": lang_code,
                        },
                        timeout=10
                    )
                    if resp.status_code == 200:
                        st.session_state["symptom_result"] = resp.json()
                    else:
                        st.error(f"Error from Assistant API: {resp.text}")
                except Exception as e:
                    st.error(f"Connection error: {e}")

    with col_s2:
        st.subheader(t("agronomic_assessment", lang_code))
        s_res = st.session_state.get("symptom_result")

        if s_res:
            is_unc = s_res.get("is_uncertain", False)
            guidance = s_res.get("guidance", "")
            matches = s_res.get("matches", [])

            if is_unc:
                st.warning("⚠️ " + t("inconclusive_title", lang_code))
                st.info(guidance)
                render_audio_speaker(guidance, lang=lang_code)
            else:
                top_m = matches[0]
                match_label = "ಹೊಂದಾಣಿಕೆ" if is_kannada else "Relevance"
                st.success(f"🎯 **{top_m['disease_name']}** ({match_label}: {top_m['confidence_score']*100:.0f}%)")
                st.markdown(f"**{'ಮಾರ್ಗದರ್ಶನ' if is_kannada else 'Guidance'}**: {guidance}")
                
                audio_text = f"{top_m['disease_name']}. {top_m['treatment']}"
                render_audio_speaker(audio_text, lang=lang_code)

                with st.expander("🧪 " + t("rec_treatment_dosage", lang_code), expanded=True):
                    st.write(f"**{t('spray_action', lang_code)}** {top_m['treatment']}")
                    st.write(f"**{t('prevention_practices', lang_code)}** {top_m['prevention']}")
                    st.caption(f"📚 **{t('source_label', lang_code)}** {top_m['source']}")

            st.caption(f"🛡️ {s_res.get('disclaimer', '')}")
        else:
            st.info(t("symptom_empty_hint", lang_code))

    st.markdown("---")
    st.caption("🛡️ " + t("disclaimer", lang_code))

# ==============================================================================
# OFFICER PAGE
# ==============================================================================
elif "Officer" in nav_choice or "ಅಧಿಕಾರಿ" in nav_choice:
    st.markdown(f"""
    <div class="eco-header">
        <h1>{t("officer_title", lang_code)}</h1>
        <p>{t("officer_sub", lang_code)}</p>
    </div>
    """, unsafe_allow_html=True)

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
        colA.metric(t("total_diag", lang_code), len(df_cases))
        colB.metric(t("active_outbreaks", lang_code), len(df_cases[df_cases["risk_level"].isin(["high", "critical"])]))
        colC.metric(t("uncertain_cases", lang_code), len(df_cases[df_cases["is_uncertain"] == True]))

        st.markdown(f"### {t('geo_map', lang_code)}")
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
            st.markdown(f"### {t('cases_disease', lang_code)}")
            disease_counts = df_cases["disease_name"].value_counts()
            st.bar_chart(disease_counts)

        with col2:
            st.markdown(f"### {t('cases_district', lang_code)}")
            district_counts = df_cases["region"].fillna("Unknown").value_counts()
            st.bar_chart(district_counts)

        st.markdown(f"### {t('recent_cases', lang_code)}")
        st.dataframe(df_cases, use_container_width=True)

        # Confirm / Correct Diagnosis Feature
        st.markdown("---")
        st.subheader(t("verify_title", lang_code))
        st.markdown(t("verify_sub", lang_code))

        case_ids = df_cases["id"].tolist()
        selected_id = st.selectbox(t("select_case", lang_code), case_ids)
        target_case = df_cases[df_cases["id"] == selected_id].iloc[0]

        curr_class_label = "ಪ್ರಸ್ತುತ ಮಾದರಿ ವರ್ಗೀಕರಣ" if is_kannada else "Current System Classification"
        conf_label = "ವಿಶ್ವಾಸಾರ್ಹತೆ" if is_kannada else "Confidence"
        st.write(f"**{curr_class_label}**: `{target_case['crop']}` → `{target_case['disease_name']}` ({conf_label}: {target_case['confidence']*100:.1f}%)")

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            decision_opts = [t("decision_confirm", lang_code), t("decision_correct", lang_code)]
            action = st.radio(t("officer_decision", lang_code), decision_opts)
        with col_c2:
            is_confirm = action == t("decision_confirm", lang_code)
            corrected_disease = st.text_input(
                t("enter_corrected", lang_code),
                value=target_case["disease_name"] if is_confirm else ""
            )
            placeholder_notes = "ಉದಾ: ಎಲೆಗಳ ಮೇಲೆ ಮುಂಚಿನ ಕರಗು ರೋಗದ ಲಕ್ಷಣಗಳು ದೃಢಪಟ್ಟಿವೆ" if is_kannada else "e.g. Verified early blight lesions on lower canopy"
            officer_notes = st.text_input(t("officer_notes_label", lang_code), placeholder=placeholder_notes)

        if st.button(t("submit_verify_btn", lang_code)):
            CORRECTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
            correction_row = {
                "timestamp": str(datetime.now()),
                "case_id": selected_id,
                "crop": target_case["crop"],
                "model_disease": target_case["disease_name"],
                "model_confidence": target_case["confidence"],
                "verified_disease": target_case["disease_name"] if is_confirm else corrected_disease,
                "is_corrected": not is_confirm,
                "officer_notes": officer_notes,
                "district": target_case["region"],
            }
            df_new = pd.DataFrame([correction_row])
            if CORRECTIONS_FILE.exists():
                df_new.to_csv(CORRECTIONS_FILE, mode="a", header=False, index=False)
            else:
                df_new.to_csv(CORRECTIONS_FILE, mode="w", header=True, index=False)

            success_msg = f"ಪ್ರಕರಣ #{selected_id} ರ ಪರಿಶೀಲನೆ ಯಶಸ್ವಿಯಾಗಿ ದಾಖಲಾಗಿದೆ!" if is_kannada else f"Verification recorded successfully for Case #{selected_id} in {CORRECTIONS_FILE}!"
            st.success(success_msg)
    else:
        st.info(t("no_cases_yet", lang_code))

    st.markdown("---")
    st.caption("🛡️ " + t("disclaimer", lang_code))
