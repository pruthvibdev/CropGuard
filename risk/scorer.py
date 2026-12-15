"""
Weather-only risk assessment engine for CropGuard.

The score describes how favourable the *current weather* is for the diagnosed
disease, using parameters from config/<crop>/risk_params.json. Model confidence
is deliberately NOT part of it: a confident model does not make an environment
more humid.

Rule:
Any entry without a valid 'source' must be marked TODO_VERIFY and excluded.
No sourced rule, no weather, or no disease => no score (None), never a guess.
"""

import json
from pathlib import Path
from typing import List, Optional, Tuple

CONFIG_DIR = Path("config")

# Heuristic weights, not agronomy: the previous rule set weighted humidity and
# temperature 30:20, rescaled here to 60:40 so weather alone spans 0-100.
HUMIDITY_WEIGHT = 60.0
TEMPERATURE_WEIGHT = 40.0


def load_crop_risk_params(crop: str) -> dict:
    """Load crop-specific environmental thresholds."""
    param_path = CONFIG_DIR / crop.lower() / "risk_params.json"
    if not param_path.exists():
        return {}
    with open(param_path, "r", encoding="utf-8") as f:
        return json.load(f)


def calculate_risk_score(
    humidity: Optional[float],
    temperature: Optional[float],
    is_healthy: bool = False,
    is_uncertain: bool = False,
    crop: str = "tomato",
    disease_name: Optional[str] = None,
) -> Tuple[Optional[float], List[str]]:
    """
    Calculate a weather-only disease risk score (0 - 100).

    Returns:
        (risk_score or None, notes)
    """
    notes: List[str] = []

    if is_uncertain:
        notes.append("Weather risk not scored: the diagnosis is uncertain.")
        return None, notes

    if is_healthy:
        notes.append("Weather risk not scored: the leaf appears healthy.")
        return None, notes

    if humidity is None or temperature is None:
        notes.append("Weather risk not scored: weather unavailable.")
        return None, notes

    disease_key = disease_name.lower().replace(" ", "_") if disease_name else None
    params = load_crop_risk_params(crop).get(disease_key) if disease_key else None

    if not params:
        notes.append(
            f"No sourced weather rule for {crop} {disease_name or 'this condition'}; "
            "weather risk not scored."
        )
        return None, notes

    source = params.get("source")
    if not source or source == "TODO_VERIFY":
        notes.append(
            f"TODO_VERIFY: Risk parameters for {crop} {disease_name} lack verified "
            "agronomy source; excluded from risk scoring."
        )
        return None, notes

    critical_humidity = params.get("critical_humidity_percent")
    temp_range = params.get("optimal_temperature_c")
    if critical_humidity is None or not (
        isinstance(temp_range, (list, tuple)) and len(temp_range) == 2
    ):
        notes.append(
            f"TODO_VERIFY: Risk parameters for {crop} {disease_name} are incomplete; "
            "excluded from risk scoring."
        )
        return None, notes

    score = 0.0
    if humidity >= critical_humidity:
        score += HUMIDITY_WEIGHT
    elif humidity >= (critical_humidity - 15.0):
        score += HUMIDITY_WEIGHT / 2.0

    if temp_range[0] <= temperature <= temp_range[1]:
        score += TEMPERATURE_WEIGHT

    return round(min(100.0, score), 2), notes


def get_risk_level(risk_score: Optional[float]) -> Optional[str]:
    """Classify a weather risk score (None stays None: no score, no level)."""
    if risk_score is None:
        return None
    if risk_score >= 75.0:
        return "critical"
    if risk_score >= 50.0:
        return "high"
    if risk_score >= 25.0:
        return "medium"
    return "low"
