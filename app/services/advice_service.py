"""
Treatment and prevention advice service.

Loads agronomy facts from kb/diseases.json and translations from kb/translations/{en,kn}.json.
Rules:
- Advice is looked up per crop: a potato leaf never receives tomato treatment text.
- Every Kannada string without "verified": true is shown with an
  'Unverified translation, please confirm with an agricultural officer' notice.
- A missing Kannada string falls back to the correct crop's English text plus a
  notice that no Kannada translation exists. Nothing is machine-translated here.
"""

import json
from pathlib import Path
from typing import Dict, Optional

from app.schemas.advice import AdviceResponse

KB_DIR = Path("kb")
DISEASES_FILE = KB_DIR / "diseases.json"
TRANSLATIONS_DIR = KB_DIR / "translations"
UNVERIFIED_NOTICE_KN = " [ಅನಧಿಕೃತ ಅನುವಾದ / Unverified translation, please confirm with an agricultural officer]"
NO_KANNADA_NOTICE = " [Kannada translation not available; showing English text]"
GENERIC_TREATMENT = "Consult your local agricultural officer (Raitha Samparka Kendra)."
GENERIC_PREVENTION = "Maintain field sanitation and proper drainage."


def load_diseases_catalog() -> list:
    """Load disease entries from knowledge base."""
    if not DISEASES_FILE.exists():
        return []
    with open(DISEASES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def load_translations(language: str) -> dict:
    """Load language dictionary for the target language."""
    trans_file = TRANSLATIONS_DIR / f"{language}.json"
    if not trans_file.exists():
        trans_file = TRANSLATIONS_DIR / "en.json"
    if not trans_file.exists():
        return {}
    with open(trans_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _render(value, default: str, language: str) -> str:
    """Render one translation value, applying the unverified notice for Kannada."""
    if isinstance(value, dict):
        text = value.get("text", default)
        verified = value.get("verified", False)
    elif isinstance(value, str):
        text = value
        verified = False
    else:
        return str(value)
    if language == "kn" and not verified:
        return f"{text}{UNVERIFIED_NOTICE_KN}"
    return text


def get_localized_string(key: str, language: str = "en", default: str = "") -> str:
    """
    Retrieve a generic localized string.
    If language is 'kn' and entry is not marked verified: true, append unverified notice.
    """
    trans = load_translations(language)
    if key not in trans:
        return default
    return _render(trans[key], default, language)


def get_localized_disease_string(
    disease: str,
    crop: str,
    field: Optional[str],
    language: str,
    default: str,
) -> str:
    """Localized disease name (field=None) or crop-scoped advice text.

    Advice keys are crop-scoped (``disease_<crop>_<disease>_treatment``) so one
    crop can never display another crop's treatment. Disease names stay shared
    (``disease_<disease>``). A missing Kannada entry returns the crop's English
    text with a notice instead of borrowing another crop's sentence.
    """
    if language != "kn":
        return default

    if field is None:
        key = f"disease_{disease}"
    else:
        key = f"disease_{crop}_{disease}_{field}"

    trans = load_translations("kn")
    if key not in trans:
        return f"{default}{NO_KANNADA_NOTICE}"
    return _render(trans[key], default, language)


def _disease_key(disease_name: str) -> str:
    key = disease_name.lower().strip().replace(" ", "_")
    if "__" in key:
        key = key.split("__", 1)[1]
    return key


def _name_key(name: str) -> str:
    """'Early Blight (Alternaria solani)' -> 'early_blight'."""
    return name.lower().split("(")[0].strip().replace(" ", "_")


def find_disease_entry(disease_name: str, crop: str) -> Optional[Dict]:
    """Return the catalog entry for exactly this disease and crop, if any."""
    disease_lower = _disease_key(disease_name)
    crop_lower = crop.lower()
    for item in load_diseases_catalog():
        if item.get("crop", "").lower() != crop_lower:
            continue
        item_id = item.get("id", "").lower()
        item_name = _name_key(item.get("name", ""))
        if item_id == disease_lower or item_name == disease_lower:
            return item
    return None


def get_advice(disease_name: str, crop: str = "tomato", language: str = "en") -> AdviceResponse:
    """
    Look up agronomy recommendations for a detected disease and crop.

    There is no cross-crop fallback and no substring matching: an entry must
    name this disease for this crop, otherwise the generic officer referral is
    returned.
    """
    crop_lower = crop.lower()
    disease_lower = _disease_key(disease_name)
    match = find_disease_entry(disease_name, crop)

    if match:
        treatment = match.get("treatment", GENERIC_TREATMENT)
        prevention = match.get("prevention", GENERIC_PREVENTION)
        source = match.get("source", "TODO_VERIFY")
        display_name = match.get("name", disease_name)
    else:
        treatment = GENERIC_TREATMENT
        prevention = GENERIC_PREVENTION
        source = "TODO_VERIFY"
        display_name = disease_name

    if language == "kn":
        display_name = get_localized_disease_string(
            disease_lower, crop_lower, None, language, display_name
        )
        treatment = get_localized_disease_string(
            disease_lower, crop_lower, "treatment", language, treatment
        )
        prevention = get_localized_disease_string(
            disease_lower, crop_lower, "prevention", language, prevention
        )

    return AdviceResponse(
        disease_name=display_name,
        crop=crop,
        treatment=treatment,
        prevention=prevention,
        source=source,
        language=language,
    )
