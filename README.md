# CropGuard 🌾🛡️

Early detection and prevention of crop diseases for Karnataka farmers using AI-powered image analysis and localized microclimate risk forecasting.

Built as an engineering mini project based on SIH26131, initially targeting the Solanaceae crop family (**Tomato**, **Potato**, **Pepper**) and **Ragi**.

---

## Key Features

1. **AI Folia Disease Diagnosis**:
   - Model inference with crop masking to eliminate cross-crop misclassification.
   - Temperature scaling calibration for accurate confidence estimates.
   - **Explicit Abstention Policy**: Automatically marks low-confidence predictions as uncertain and advises consulting the local Raitha Samparka Kendra.
2. **Microclimate Environmental Risk Engine**:
   - Live meteorological data from Open-Meteo API across Karnataka districts (cached 30 minutes).
   - Crop disease susceptibility scoring based on temperature, relative humidity, and rainfall.
   - Enforces strict agronomy source verification (`TODO_VERIFY` exclusion for unsourced parameters).
3. **Multilingual Support**:
   - English & Kannada (`kn`) localized interfaces.
   - Any unverified Kannada string is explicitly flagged with an agricultural officer review notice.
4. **Anonymous Disease Surveillance**:
   - Stores diagnostics in SQLite without collecting user identities or precise GPS coordinates.
5. **Officer Surveillance & Ground-Truth Verification**:
   - Outbreak monitoring, district case distribution map, and official diagnosis confirmation/correction interface.

---

## Quickstart & Launching Demo

### 1. Requirements & Setup
Make sure Python 3.11+ is installed. Install base requirements:
```bash
pip install -r requirements.txt
```
*(Optional for model retraining & evaluation: `pip install -r requirements-ml.txt`)*

### 2. Run Everything with One Command
Execute the demo script to launch both the FastAPI backend and Streamlit dashboard:
```powershell
.\run_demo.ps1
```

Or run manually in separate terminals:
- **FastAPI Backend**:
  ```bash
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```
- **Streamlit Dashboard**:
  ```bash
  streamlit run dashboard/app.py
  ```

---

## Testing
Run the complete unit and integration test suite:
```bash
python -m pytest tests -v
```
All 23 tests should pass.
