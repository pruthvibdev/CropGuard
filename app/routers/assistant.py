"""
Symptom Assistant Router (disease symptoms only).

Enables text-based symptom Q&A for farmers without needing an image.
Matches described symptoms against the entries in kb/diseases.json.
"""

import json
import re
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(prefix="/assistant", tags=["Symptom Assistant"])

KB_FILE = Path("kb/diseases.json")

# Static Kannada symptom translations & mappings
KANNADA_KEYWORDS = {
    "ಕಪ್ಪು": "black",
    "ಹಳದಿ": "yellow",
    "ಚುಕ್ಕೆ": "spot",
    "ಸುಟ್ಟ": "blight",
    "ಉದುರುವಿಕೆ": "drop",
    "ಬಾಡುವಿಕೆ": "wilt",
    "ಬಿಳಿ ಪುಡಿ": "white powder",
    "ಉಂಗುರ": "rings",
    "ನೀರಿನ ಕಲೆ": "water-soaked",
    "ಕಂದು": "brown",
    "ಬೂದು": "grey",
    "ಕಾಂಡ": "stems",
}

# A symptom description needs this many distinct matched words before it is
# treated as a confident match. One word ("spots") is not a diagnosis.
MIN_CONFIDENT_MATCHES = 3

NEGATION_CUES = {
    "no",
    "not",
    "without",
    "never",
    "none",
    "cannot",
    "can't",
    "don't",
    "doesn't",
    "isn't",
    "aren't",
    "didn't",
    "won't",
}

STOPWORDS = {
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "crop", "did", "do", "does", "for", "from", "grow",
    "growing", "had", "has", "have", "he", "her", "his", "how", "i", "in", "is",
    "it", "its", "leaf", "leaves", "less", "many", "may", "might", "more",
    "most", "much", "must", "my", "of", "on", "or", "our", "plant", "plants",
    "she", "should", "soil", "some", "symptom", "symptoms", "that", "the",
    "their", "them", "there", "these", "they", "this", "those", "to", "us",
    "very", "was", "we", "were", "what", "when", "where", "which", "why",
    "will", "with", "would", "you", "your",
}

TOKEN_RE = re.compile(r"[^\W\d_]+(?:['-][^\W\d_]+)*", re.UNICODE)


def _replace_kannada(text: str) -> str:
    """Swap recognised Kannada words for English; leave the rest untouched."""
    for kannada, english in KANNADA_KEYWORDS.items():
        text = re.sub(rf"(?<!\w){re.escape(kannada)}(?!\w)", f" {english} ", text)
    return text


def meaningful_tokens(symptoms: str) -> set[str]:
    """Distinct evidence tokens from a symptom description.

    - Recognised Kannada words are replaced by their English terms (not added on
      top, so they can never inflate the score).
    - Unrecognised Kannada (or other non-ASCII) words are not evidence and are
      excluded from both the numerator and the denominator.
    - A negation cue drops the symptoms that follow it in the same phrase:
      "no spots, no rings, older plant" only leaves "older".
    """
    text = _replace_kannada(symptoms.lower())
    tokens: list[str] = []

    for clause in re.split(r"[,.;:!?]", text):
        for phrase in re.split(r"\b(?:and|or|but)\b", clause):
            words = TOKEN_RE.findall(phrase)
            negation = next(
                (i for i, word in enumerate(words) if word in NEGATION_CUES), None
            )
            if negation is not None:
                words = words[:negation]
            tokens.extend(words)

    evidence = set()
    for token in tokens:
        token = token.strip("'-")
        if not token or token in STOPWORDS or not token.isascii():
            continue
        evidence.add(token)
    return evidence

DISCLAIMER_TEXT = "Prototype advice grounded in UAS Bangalore & ICAR extension guides. Not a substitute for an agricultural officer."
DISCLAIMER_TEXT_KN = "ಮಾದರಿ ಸಲಹೆಗಳು ಕೃಷಿ ವಿಸ್ತರಣಾ ಮಾರ್ಗದರ್ಶಿಗಳನ್ನು ಆಧರಿಸಿವೆ. ಅಧಿಕೃತ ಕೃಷಿ ಅಧಿಕಾರಿಯ ಪರ್ಯಾಯವಲ್ಲ."


class SymptomQueryRequest(BaseModel):
    crop: str = Field(..., description="Crop name: tomato, potato, pepper, ragi")
    symptoms: str = Field(..., min_length=3, description="Description of disease symptoms observed on the plant")
    language: str = Field(default="en", pattern="^(en|kn)$")


class SymptomMatch(BaseModel):
    disease_id: str
    disease_name: str
    crop: str
    matched_symptoms: str
    confidence_score: float
    treatment: str
    prevention: str
    source: str


class SymptomQueryResponse(BaseModel):
    query: str
    crop: str
    language: str
    matches: List[SymptomMatch]
    is_uncertain: bool
    guidance: str
    disclaimer: str


def _load_kb() -> List[dict]:
    if KB_FILE.exists():
        with open(KB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@router.post("/chat", response_model=SymptomQueryResponse)
def query_symptoms(payload: SymptomQueryRequest):
    """
    Analyze textual crop symptoms and return agronomy-grounded diagnoses.
    If symptoms are too vague or match poorly, returns an honest uncertain state.
    """
    kb = _load_kb()

    crop_kb = [entry for entry in kb if entry.get("crop", "").lower() == payload.crop.lower()]

    matches: List[SymptomMatch] = []

    evidence = meaningful_tokens(payload.symptoms)

    for entry in crop_kb:
        entry_symptoms = entry.get("symptoms", "").lower()
        entry_name = entry.get("name", "").lower()
        entry_text = f"{entry_symptoms} {entry_name}"

        # Count distinct evidence words present in this entry (word boundaries
        # keep e.g. 'pot' from matching 'spot').
        hits = sum(
            1 for token in evidence if re.search(rf"\b{re.escape(token)}\b", entry_text)
        )

        # Fewer than three distinct symptoms is not a confident diagnosis.
        if hits < MIN_CONFIDENT_MATCHES:
            continue

        score = round(min(0.95, hits / max(MIN_CONFIDENT_MATCHES, len(evidence))), 2)
        if score >= 0.3:
            matches.append(
                SymptomMatch(
                    disease_id=entry.get("id", "unknown"),
                    disease_name=entry.get("name", "Unknown Condition"),
                    crop=entry.get("crop", payload.crop),
                    matched_symptoms=entry.get("symptoms", ""),
                    confidence_score=score,
                    treatment=entry.get("treatment", "Consult local Raitha Samparka Kendra."),
                    prevention=entry.get("prevention", "Maintain crop sanitation."),
                    source=entry.get("source", "ICAR / UAS Extension Guides"),
                )
            )

    # Sort matches by score descending
    matches.sort(key=lambda m: m.confidence_score, reverse=True)

    is_uncertain = len(matches) == 0 or (matches and matches[0].confidence_score < 0.5)

    # Localize match details when language is Kannada. Advice keys are
    # crop-scoped, so a potato match can never show tomato treatment text.
    if payload.language == "kn":
        from app.services.advice_service import get_localized_disease_string

        for m in matches:
            disease = m.disease_id.lower()
            crop = m.crop.lower()
            m.disease_name = get_localized_disease_string(
                disease, crop, None, "kn", m.disease_name
            )
            m.treatment = get_localized_disease_string(
                disease, crop, "treatment", "kn", m.treatment
            )
            m.prevention = get_localized_disease_string(
                disease, crop, "prevention", "kn", m.prevention
            )

    if payload.language == "kn":
        if is_uncertain:
            guidance = "ಸ್ಪಷ್ಟ ರೋಗ ಲಕ್ಷಣ ಕಂಡುಬಂದಿಲ್ಲ. ದಯವಿಟ್ಟು ಹತ್ತಿರದ ರೈತ ಸಂಪರ್ಕ ಕೇಂದ್ರ (RSK) ಅಥವಾ ಕೃಷಿ ವಿಸ್ತರಣಾಧಿಕಾರಿಗಳನ್ನು ಸಂಪರ್ಕಿಸಿ."
        else:
            guidance = f"{matches[0].disease_name} ಲಕ್ಷಣಗಳೊಂದಿಗೆ ಹೊಂದಿಕೆಯಾಗುತ್ತಿದೆ. ತಕ್ಷಣ ಶಿಫಾರಸು ಮಾಡಿದ ಕ್ರಮಗಳನ್ನು ಕೈಗೊಳ್ಳಿ."
        disclaimer = DISCLAIMER_TEXT_KN
    else:
        if is_uncertain:
            guidance = "Symptoms are inconclusive or non-specific. Please visit your nearest Raitha Samparka Kendra (RSK) or consult an agricultural officer."
        else:
            guidance = f"Symptoms strongly suggest {matches[0].disease_name}. Review suggested cultural and chemical measures below."
        disclaimer = DISCLAIMER_TEXT

    return SymptomQueryResponse(
        query=payload.symptoms,
        crop=payload.crop,
        language=payload.language,
        matches=matches[:3],
        is_uncertain=is_uncertain,
        guidance=guidance,
        disclaimer=disclaimer,
    )
