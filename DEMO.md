# CropGuard 🌾🛡️ — 5-Minute Live Demonstration Script

This document provides a minute-by-minute demonstration walkthrough for project evaluators, guides, and hackathon judges.

---

## Pre-Demo Preparation (30 Seconds Before Demo)

1. Open PowerShell in the project directory: `d:\Mini Proj\cropguard`.
2. Launch the application stack:
   ```powershell
   .\run_demo.ps1
   ```
3. Verify that your browser automatically opens to `http://localhost:8501`.
4. Ensure the 3 pre-generated demonstration images are ready in [`data/demo_images/`](file:///d:/Mini%20Proj/cropguard/data/demo_images/):
   - `demo_early_blight_tomato.jpg` (Diseased tomato leaf)
   - `demo_healthy_tomato.jpg` (Healthy tomato leaf)
   - `demo_ambiguous_abstain.jpg` (Ambiguous image triggering the safety abstain state)

   > **These images are illustrative, not used as evidence of accuracy.** They are
   > demo fixtures, not a held-out evaluation set.

   | Demo image | Illustrates | Presence in the dataset (split audit, check 4) |
   |---|---|---|
   | `demo_early_blight_tomato.jpg` | Diseased tomato leaf | Not in the corpus. Nearest image is in `train` (dHash distance 12/64), so it is not a val/test image. |
   | `demo_healthy_tomato.jpg` | Healthy tomato leaf | Not in the corpus. Nearest image is in `train` (dHash distance 8/64). |
   | `demo_ambiguous_abstain.jpg` | Ambiguous image, abstain state | Not in the corpus. Nearest image is in `train` (dHash distance 18/64). |

5. **If `models/best_model.pth` is absent** (no trained weights), the API serves a clearly-labelled **demo-mode** result for these three images. The dashboard shows a "🧪 Demo mode" caption. Say so honestly if asked — the numbers are scripted, not live inference. Real inference requires training the model and installing `timm`.

---

## Minute-by-Minute Demonstration Schedule

### ⏱️ Minute 0:00 – 1:00: Problem & Architecture Introduction
- **What to say**:
  > *"Good morning. Today we present CropGuard, an AI-powered smart farming assistant built to detect and manage foliar crop diseases for Karnataka farmers across Tomato, Potato, and Pepper, with a text-based symptom assistant that also covers Ragi.*
  > *Most plant AI models return a confident class for almost any image, their confidence estimates are uncalibrated, and they ignore the local microclimate. CropGuard pairs crop-masked temperature-scaled inference with a measured abstain threshold and live Open-Meteo weather risk modeling — and reports its real error rates, which are still far from production quality."*
- **What to show**:
  - Point out the clean UI layout, the language toggle in the sidebar (English / Kannada), and the crop/district selectors.

---

### ⏱️ Minute 1:00 – 2:15: Case 1 — Definite Disease Detection & Weather Risk
- **Goal**: Demonstrate foliar disease diagnosis, calibrated probabilities, and live weather risk weighting.
- **Action**:
  1. Set **Crop**: `Tomato / ಟೊಮ್ಯಾಟೊ`.
  2. Set **District**: `Mandya`.
  3. Under **Input Mode**, choose **Upload File**.
  4. Select `data/demo_images/demo_early_blight_tomato.jpg`.
  5. Click **"Analyze & Diagnose"**.
- **What to observe**:
  - **Detection Card**: Renders `🚨 Detected: Early Blight` with high confidence.
  - **Top-3 Breakdown**: Expands to show calibrated probabilities exclusively masked to Tomato classes.
  - **Weather Disease Risk**: Shows `HIGH` or `CRITICAL` risk with explanation derived from live Open-Meteo humidity/temperature in Mandya.
  - **Agronomy Advice**: Recommends Mancozeb spray and cultural hygiene practices with the source recorded in `kb/diseases.json` (not agronomist-validated).
- **What to say**:
  > *"Notice how the model does not just spit out a class. It loads live meteorological conditions for Mandya. High humidity in the region raises the risk score, and the card names the weather variable that drove it. It does not prescribe spray intervals — those are not modelled."*
  >
  > *"Be honest about quality if asked: on the PlantDoc field-proxy test split this baseline is 46.0% accurate at the abstain threshold, and 10 of 21 diseased pepper leaves are called healthy. Those numbers are in docs/results.md, generated from the run artifacts."*

---

### ⏱️ Minute 2:15 – 3:30: Case 2 — Explicit Safety Abstention ("Not Sure" State)
- **Goal**: Demonstrate how CropGuard avoids catastrophic false positive chemical recommendations.
- **Action**:
  1. Leave **Crop** as `Tomato`.
  2. Select `data/demo_images/demo_ambiguous_abstain.jpg`.
  3. Click **"Analyze & Diagnose"**.
- **What to observe**:
  - The UI turns yellow/red with an explicit banner:  
    `⚠️ EXPLICIT NOT SURE (ಕಡಿಮೆ ವಿಶ್ವಾಸಾರ್ಹತೆ)`
  - Displays: *"Model Confidence is low. We abstain from guessing to prevent wrong chemical application."*
  - Directs the farmer to the nearest **Raitha Samparka Kendra**.
- **What to say**:
  > *"This is a key safety differentiator. When an ambiguous, blurry, or unseen pattern is uploaded, traditional classifiers will still make a wild, uncalibrated guess. CropGuard applies temperature scaling and an abstain threshold selected on the validation split (τ = 0.65 for exp1, recorded in runs/eval1/evaluation_results.json). If confidence is below this threshold, it explicitly abstains."*

---

### ⏱️ Minute 3:30 – 4:15: Case 3 — Bilingual Localization (Kannada Support)
- **Goal**: Demonstrate rural accessibility and translation verification guardrails.
- **Action**:
  1. In the sidebar, change **Language** from `English` to `ಕನ್ನಡ (Kannada)`.
  2. Select `data/demo_images/demo_healthy_tomato.jpg`.
  3. Click **"ರೋಗ ಪರೀಕ್ಷಿಸಿ"**.
- **What to observe**:
  - The entire interface transitions to Kannada.
  - Diagnosis shows: `🌱 ನಿಮ್ಮ ಬೆಳೆ ಆರೋಗ್ಯಕರವಾಗಿದೆ!`.
  - Point out that any unverified translation key displays: `[ಅನಧಿಕೃತ ಅನುವಾದ / Unverified translation, please confirm with an agricultural officer]`.
- **What to say**:
  > *"Agronomy advice in rural Karnataka must be in Kannada. However, unverified machine translations can lead to toxic chemical dosages. CropGuard stores every Kannada entry as unverified, flags it with an explicit notice, and falls back to English when an entry is missing until an agricultural officer reviews it."*

---

### ⏱️ Minute 4:15 – 5:00: Extension Officer Analytics & Ground-Truth Verification
- **Goal**: Showcase regional surveillance and human-in-the-loop ML refinement.
- **Action**:
  1. In the sidebar radio button, switch to **Officer Analytics / ಅಧಿಕಾರಿ ವಿಶ್ಲೇಷಣೆ**.
  2. Log in with your Officer ID and the `OFFICER_PIN` configured on the API server (there is no default PIN).
- **What to observe**:
  - **KPI Cards**: Shows total cases, active severe outbreaks, and abstained cases logged anonymously into SQLite.
  - **Geographic Map**: Pinpoints case densities across Karnataka district coordinates.
  - **Disease & District Charts**: Visual distribution of field infections.
  - **Ground Truth Verification**:
    - Select the recent case from the dropdown.
    - Choose **"Confirm Diagnosis as Correct"** or **"Correct Disease Name"**.
    - Add officer notes: `"Field lesions verified by extension officer."`
    - Click **"Submit Official Verification"**.
    - Appends record directly to `data/corrections.csv`.
- **What to say**:
  > *"Finally, every diagnosis is logged anonymously without tracking farmer identities or GPS coordinates. Agricultural officers can monitor regional outbreak trends on this live map and record a manual correction in data/corrections.csv for later review. Nothing is retrained automatically from those rows."*

---

## Demo Checklist & Summary

**All three images are illustrative, not used as evidence of accuracy.**

| Test Image File | Target Condition | Key Behavior to Highlight | Presence in dataset (audit check 4) |
|---|---|---|---|
| `demo_early_blight_tomato.jpg` | Early Blight | High confidence detection, crop masking, live Mandya weather risk integration. | Not in corpus; nearest `train` (d=12) |
| `demo_ambiguous_abstain.jpg` | Noisy / Ambiguous | Explicit abstention banner, `is_uncertain=True`, Raitha Samparka Kendra advisory. | Not in corpus; nearest `train` (d=18) |
| `demo_healthy_tomato.jpg` | Healthy Plant | Healthy classification, Kannada localized interface, zero chemical spray advice. | Not in corpus; nearest `train` (d=8) |
